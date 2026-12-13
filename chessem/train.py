"""Pretrain a ChessGPT on packed Lichess games with dense, log-spaced checkpoints.

    python -m chessem.train --config configs/S.yaml --name S_s0 --init-seed 0 --data-seed 0

Every value in the YAML config can be overridden on the command line (--key value).
Outputs in runs/<name>/: config.json, metrics.jsonl (train), val.jsonl (per-slot
validation loss at every checkpoint step), ckpt/step_XXXXXX.pt (bf16 weights) and
last.pt (full state for resuming).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from .data import IGNORE, BatchStream, make_batch, oracle_mask
from .lichess import GameStore
from .model import DEVICE, ChessGPT, ModelConfig, autocast
from .tokenizer import SLOT_NAMES

DEFAULTS = dict(
    n_layer=6, d_model=256, n_head=2, oracle_bias=0.0, oracle_heads=1,
    seq_len=1024, batch_rows=64, steps=15260, lr=1e-3, min_lr_frac=0.1, warmup=200,
    weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
    data="data/lichess/train", val="data/lichess/val", val_games=2000,
    pre_data=None, pre_steps=0, upsample_factor=1, upsample_rule=None,
    log_every=10, last_every=500, compile=True, ckpt_steps=None,
    ckpt_dense=None,  # extra checkpoints, "EVERYxUNTIL+...", e.g. "2x400+10x1500"
    stop_at=None,  # stop early without changing the learning-rate schedule
    elo_min=None, elo_max=None,  # train only on games whose mean Elo is in [elo_min, elo_max)
    device=None,  # default: cuda if available, else cpu (also: mps)
)


def checkpoint_steps(total: int) -> list[int]:
    """Dense early, sparse late: half-powers of two to 16, every 8 steps to 200, every
    25 to 1000, every 100 to 3000, every 250 to 6000, every 500 after, and the end."""
    s = {0, total}
    s |= {int(round(2 ** (k / 2))) for k in range(0, 9)}
    s |= set(range(24, 201, 8)) | set(range(225, 1001, 25)) | set(range(1100, 3001, 100))
    s |= set(range(3250, 6001, 250)) | set(range(6500, total + 1, 500))
    return sorted(x for x in s if x <= total)


def lr_at(step: int, cfg: dict) -> float:
    """Learning rate at `step`: linear warmup, then cosine decay to `min_lr_frac` of the
    peak."""
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    frac = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, frac)))
    return cfg["lr"] * (cfg["min_lr_frac"] + (1 - cfg["min_lr_frac"]) * cos)


def dense_steps(spec: str | None) -> set[int]:
    """"2x400+10x1500" -> every 2 steps to 400 and every 10 steps to 1500."""
    out = set()
    for part in (spec or "").split("+"):
        if part:
            every, until = (int(v) for v in part.split("x"))
            out |= set(range(every, until + 1, every))
    return out


def game_weights(store: GameStore, cfg: dict):
    """Integer repeat counts per game (None = uniform): games where `upsample_rule`
    occurs appear `upsample_factor` times; games outside the Elo range get weight 0."""
    rule, factor = cfg["upsample_rule"], cfg["upsample_factor"]
    m = store.meta
    w = np.ones(len(m), dtype=np.int64)
    if rule and factor > 1:
        hit = np.zeros(len(m), dtype=bool)
        for r in rule.split("+"):
            hit |= m[r].values > 0
        w[hit] = factor
        print(f"upsampling {hit.sum():,} games ({hit.mean():.2%}) with {rule} x{factor}", flush=True)
    if cfg["elo_min"] is not None or cfg["elo_max"] is not None:
        elo = (pd.to_numeric(m["white_elo"], errors="coerce") + pd.to_numeric(m["black_elo"], errors="coerce")).values / 2
        keep = (elo >= (cfg["elo_min"] or 0)) & (elo < (cfg["elo_max"] or np.inf))
        w[~keep] = 0
        print(f"Elo filter [{cfg['elo_min']}, {cfg['elo_max']}): {keep.sum():,} games ({keep.mean():.2%})", flush=True)
    return None if (w == 1).all() else w


def slot_losses(logits, tgt, qpos):
    """Mean loss over all target tokens and per predicted slot."""
    loss_tok = F.cross_entropy(logits.float().flatten(0, 1), tgt.flatten(), ignore_index=IGNORE,
                               reduction="none").view_as(tgt)
    valid = tgt != IGNORE
    out = {"loss": (loss_tok * valid).sum() / valid.sum()}
    slot = qpos % 4
    for k, name in enumerate(SLOT_NAMES):
        m = valid & (slot == k)
        out[f"loss_{name}"] = (loss_tok * m).sum() / m.sum().clamp(min=1)
    return out


@torch.no_grad()
def validate(model, val_batches, device, use_oracle):
    """Mean total and per-slot losses over the validation batches."""
    model.eval()
    sums, n = {}, 0
    for tok, tgt, doc, qpos in val_batches:
        tok, tgt, doc, qpos = (torch.from_numpy(a).to(device) for a in (tok, tgt, doc, qpos))
        orc = oracle_mask(tok, doc, qpos) if use_oracle else None
        with autocast(device):
            logits = model(tok, doc, orc)
        for k, v in slot_losses(logits, tgt, qpos).items():
            sums[k] = sums.get(k, 0.0) + v.item()
        n += 1
    model.train()
    return {k: v / n for k, v in sums.items()}


def val_batch_list(path, n_games, seq_len, batch_rows):
    """Pack the first `n_games` games of a split, in order, into fixed validation batches."""
    store = GameStore(path)
    rows, cur, fill = [], [], 0
    for g in range(min(n_games, len(store))):
        L = min(int(store.lengths[g]), seq_len)
        if fill + L > seq_len:
            rows.append(cur)
            cur, fill = [], 0
        cur.append(g)
        fill += L
    rows.append(cur)
    return [make_batch(store, rows[i:i + batch_rows], seq_len) for i in range(0, len(rows), batch_rows)]


def save_eval_ckpt(model, cfg, step, path):
    """Save bf16 weights and the model config for evaluation."""
    sd = {k.replace("_orig_mod.", ""): v.detach().to(torch.bfloat16).cpu()
          for k, v in model.state_dict().items()}
    torch.save({"model": sd, "model_config": cfg["model_config"], "step": step}, path)


def main():
    """Train one run from a config file and `--key value` overrides. Resumes from last.pt and
    writes checkpoints, metrics.jsonl, val.jsonl and DONE to the run directory."""
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init-seed", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--out-root", default="runs")
    args, extra = ap.parse_known_args()

    cfg = dict(DEFAULTS)
    cfg.update(yaml.safe_load(open(args.config)) or {})
    for key, val in zip(extra[::2], extra[1::2]):
        key = key.lstrip("-").replace("-", "_")
        assert key in cfg, f"unknown option {key}"
        cfg[key] = yaml.safe_load(val)
    cfg.update(name=args.name, init_seed=args.init_seed, data_seed=args.data_seed)
    out = Path(args.out_root) / args.name
    (out / "ckpt").mkdir(parents=True, exist_ok=True)

    mcfg = ModelConfig(n_layer=cfg["n_layer"], d_model=cfg["d_model"], n_head=cfg["n_head"],
                       max_len=cfg["seq_len"], oracle_bias=cfg["oracle_bias"],
                       oracle_heads=cfg["oracle_heads"])
    cfg["model_config"] = mcfg.to_dict()
    ckpt_steps = set(cfg["ckpt_steps"] or checkpoint_steps(cfg["steps"])) | dense_steps(cfg["ckpt_dense"])
    stop = min(cfg["stop_at"] or cfg["steps"], cfg["steps"])
    ckpt_steps = sorted(s for s in ckpt_steps if s < stop) + [stop]
    device = cfg["device"] or DEVICE
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(args.init_seed)
    model = ChessGPT(mcfg).to(device)
    cfg["n_params_non_embedding"] = model.n_params()
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), fused=device == "cuda")

    start = 0
    if (out / "last.pt").exists():
        st = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start = st["step"]
        print(f"resuming from step {start}", flush=True)
    else:
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        for f in ("metrics.jsonl", "val.jsonl"):
            (out / f).unlink(missing_ok=True)

    train_store = GameStore(cfg["data"])
    phases = []
    if cfg["pre_data"] and cfg["pre_steps"] > 0:
        phases.append((GameStore(cfg["pre_data"]), cfg["pre_steps"]))
    phases.append((train_store, cfg["steps"] - cfg["pre_steps"]))
    weights = game_weights(train_store, cfg)
    stream = BatchStream(phases, cfg["batch_rows"], cfg["seq_len"], args.data_seed, weights,
                         skip_steps=start)
    val_batches = val_batch_list(cfg["val"], cfg["val_games"], cfg["seq_len"], cfg["batch_rows"])
    use_oracle = cfg["oracle_bias"] != 0

    fwd = torch.compile(model) if cfg["compile"] and device == "cuda" else model
    print(f"{args.name}: {cfg['n_params_non_embedding'] / 1e6:.2f}M non-embedding params, "
          f"{cfg['steps']} steps, {len(ckpt_steps)} checkpoints", flush=True)

    def record_checkpoint(step):
        save_eval_ckpt(model, cfg, step, out / "ckpt" / f"step_{step:06d}.pt")
        v = validate(fwd, val_batches, device, use_oracle)
        v["step"] = step
        with open(out / "val.jsonl", "a") as fh:
            fh.write(json.dumps(v) + "\n")
        return v

    if start == 0:
        record_checkpoint(0)
    tokens_seen = 0
    t0 = time.time()
    metrics_fh = open(out / "metrics.jsonl", "a")
    step = start
    for tok, tgt, doc, qpos in stream:
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        tok, tgt, doc, qpos = (torch.from_numpy(a).to(device, non_blocking=True)
                               for a in (tok, tgt, doc, qpos))
        orc = oracle_mask(tok, doc, qpos) if use_oracle else None
        with autocast(device):
            logits = fwd(tok, doc, orc)
        losses = slot_losses(logits, tgt, qpos)
        opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        step += 1
        tokens_seen += int((tgt != IGNORE).sum())
        if step % cfg["log_every"] == 0:
            rec = {k: round(v.item(), 5) for k, v in losses.items()}
            rec.update(step=step, lr=lr, gnorm=round(gnorm.item(), 4), tokens=tokens_seen,
                       tok_per_s=round(tokens_seen / (time.time() - t0)))
            metrics_fh.write(json.dumps(rec) + "\n")
            metrics_fh.flush()
            if step % (cfg["log_every"] * 20) == 0:
                print(rec, flush=True)
        if step in ckpt_steps:
            v = record_checkpoint(step)
            if step % 1000 == 0 or step == stop:
                print(f"step {step} val {v['loss']:.4f}", flush=True)
        if step % cfg["last_every"] == 0 or step == stop:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step},
                       out / "last.tmp")
            os.replace(out / "last.tmp", out / "last.pt")
        if step >= stop:
            break
    (out / "DONE").write_text(f"{step}\n")
    print(f"finished {args.name} at step {step} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
