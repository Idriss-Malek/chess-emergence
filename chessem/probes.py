"""Linear probes on the residual stream, per layer and checkpoint (RQ4 C, D).

    python -m chessem.probes --run runs/S_s0 [--every 2]

Features: residual stream after each block (and the embeddings) at the position
just before a move, i.e. the representation from which the next piece token is
predicted. Targets (see skills.probe_labels) are relative to the side to move:
board (13 classes per square), castling rights and en passant availability. The
castling probe is also scored on the contrastive castling pairs of the skill suite
(identical boards, rights differ only through history).
Probes are multinomial / binary logistic regressions trained full-batch with AdamW
on standardized features. Output: runs/<run>/probes.csv with test accuracy per
checkpoint, layer and target, plus majority-class baselines.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import oracle_mask
from .evaluate import Suite, _batches, _pad
from .lichess import GameStore
from .model import DEVICE, autocast, load_model


@torch.no_grad()
def residuals(model, seqs: list, pos: np.ndarray, device=DEVICE, max_tokens=1 << 17) -> torch.Tensor:
    """(n_layer + 1, N, d) float32 residual streams at position pos[i] of seqs[i]."""
    n_layer, d = model.cfg.n_layer, model.cfg.d_model
    out = torch.zeros(n_layer + 1, len(seqs), d, device=device)
    lengths = np.array([len(s) for s in seqs])
    for group in _batches(lengths, max_tokens):
        tok, doc = _pad([seqs[i] for i in group])
        tok_t, doc_t = torch.from_numpy(tok).to(device), torch.from_numpy(doc).to(device)
        orc = None
        if model.cfg.oracle_bias != 0:
            qpos = torch.arange(tok.shape[1], device=device).expand_as(tok_t)
            orc = oracle_mask(tok_t, doc_t, qpos)
        with autocast(device):
            _, ex = model(tok_t, doc_t, orc, return_resid=True)
        rows = torch.arange(len(group), device=device)
        p = torch.from_numpy(pos[group]).to(device)
        idx = torch.tensor(group, device=device)
        for li, r in enumerate(ex["resid"]):
            out[li, idx] = r[rows, p].float()
    return out


def game_residuals(model, store: GameStore, games, pos, device=DEVICE):
    """Residuals at positions inside whole test games."""
    return residuals(model, [store.game(g) for g in games], np.asarray(pos), device)


def fit_probe(x_tr, y_tr, x_te, n_out: int, n_cls: int, steps=300, lr=3e-2, wd=1e-3, extra=()):
    """Logistic regression with n_out heads of n_cls classes (n_cls=2 for binary).

    y_tr: (N, n_out) int. Returns test predictions (N_te, n_out), followed by
    predictions for each feature matrix in `extra`."""
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-5
    x_tr, x_te = (x_tr - mu) / sd, (x_te - mu) / sd
    W = torch.zeros(x_tr.shape[1], n_out * n_cls, device=x_tr.device, requires_grad=True)
    b = torch.zeros(n_out * n_cls, device=x_tr.device, requires_grad=True)
    opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=wd)
    for _ in range(steps):
        logits = (x_tr @ W + b).view(-1, n_out, n_cls)
        loss = F.cross_entropy(logits.flatten(0, 1), y_tr.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        preds = [(((x - mu) / sd if i else x) @ W + b).view(-1, n_out, n_cls).argmax(-1)
                 for i, x in enumerate([x_te, *extra])]
    return preds[0] if not extra else preds


def balanced_acc(pred: torch.Tensor, y: torch.Tensor) -> float:
    """Mean of the per-class accuracies."""
    accs = [(pred[y == c] == c).float().mean().item() for c in torch.unique(y)]
    return float(np.mean(accs))


def castle_pair_set(suite: Suite):
    """Contrastive castling contexts: sequences, the position before the king token,
    the own-right index on the castling side (0 kingside, 1 queenside) and the label
    (1 rights intact / allowed, 0 rights lost / denied)."""
    q = suite.queries
    piece_q = q[q["skill"] == "castle_piece"]
    to_q = q[q["skill"].isin(["castle_allowed", "castle_denied"])].set_index("seq")
    seqs = [suite.probe_seq(i) for i in piece_q["seq"].values]
    pos = piece_q["pos"].values.astype(np.int64)
    side = np.array([0 if to_q.loc[i, "castle_sq"] % 8 == 6 else 1 for i in piece_q["seq"].values])
    label = (piece_q["role"].values == "allowed").astype(np.int64)
    return seqs, pos, side, label


def probe_checkpoint(model, store, ps: dict, pairs=None, device=DEVICE) -> list[dict]:
    """Fit linear probes at every layer (0 = embeddings) for the board, castling rights and
    en passant, and test the castling probe on boards that differ only in history; one row
    per (layer, target, metric)."""
    res = game_residuals(model, store, ps["game"], ps["pos"], device)
    pair_res = residuals(model, pairs[0], pairs[1], device) if pairs else None
    tr = torch.from_numpy(ps["split"] == "train").to(device)
    te = ~tr
    rnd = torch.from_numpy(ps["subset"] == "random").to(device)
    rows = []
    sq = torch.from_numpy(ps["squares"]).to(device)
    cs = torch.from_numpy(ps["castling"]).to(device)
    # balanced binary set: en passant positives from the oversampled subset, negatives from random
    ep_y = torch.from_numpy(ps["ep"]).to(device)
    ep_set = torch.from_numpy(ps["subset"] == "ep").to(device) | (rnd & (ep_y == 0))
    for li in range(res.shape[0]):
        x = res[li]
        pred = fit_probe(x[tr & rnd], sq[tr & rnd], x[te & rnd], 64, 13)
        y = sq[te & rnd]
        occ = y != 0
        rows.append(dict(layer=li, target="board", metric="acc", value=(pred == y).float().mean().item()))
        rows.append(dict(layer=li, target="board", metric="acc_occupied", value=(pred[occ] == y[occ]).float().mean().item()))
        extra = (pair_res[li],) if pairs else ()
        out = fit_probe(x[tr & rnd], cs[tr & rnd], x[te & rnd], 4, 2, extra=extra)
        pred = out[0] if pairs else out
        y = cs[te & rnd]
        rows.append(dict(layer=li, target="castling", metric="bal_acc",
                         value=float(np.mean([balanced_acc(pred[:, k], y[:, k]) for k in range(4)]))))
        if pairs:
            # the natural-position castling probe applied to identical boards that differ
            # only in history; a board-only representation scores 0.5
            pp = out[1].cpu().numpy()[np.arange(len(pairs[2])), pairs[2]]
            lab = pairs[3]
            rows.append(dict(layer=li, target="castling_pairs", metric="bal_acc",
                             value=0.5 * ((pp[lab == 1] == 1).mean() + (pp[lab == 0] == 0).mean())))
        pred = fit_probe(x[tr & ep_set], ep_y[tr & ep_set][:, None], x[te & ep_set], 1, 2)
        rows.append(dict(layer=li, target="ep", metric="bal_acc", value=balanced_acc(pred[:, 0], ep_y[te & ep_set])))
    return rows


def baselines(ps: dict) -> list[dict]:
    """Majority-class baseline of the board probe, reported as layer -1."""
    tr, te = ps["split"] == "train", ps["split"] == "test"
    rnd = ps["subset"] == "random"
    sq_tr, sq_te = ps["squares"][tr & rnd], ps["squares"][te & rnd]
    maj = np.array([np.bincount(sq_tr[:, k], minlength=13).argmax() for k in range(64)])
    occ = sq_te != 0
    return [dict(layer=-1, target="board", metric="acc", value=float((sq_te == maj).mean())),
            dict(layer=-1, target="board", metric="acc_occupied", value=float((sq_te == maj)[occ].mean()))]


def main():
    """Probe the checkpoints of a run (every second one and the last by default); writes
    probes.csv in the run directory."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--probe-set", default="data/suite/probe_set.npz")
    ap.add_argument("--suite", default="data/suite")
    ap.add_argument("--test", default="data/lichess/test")
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--max-step", type=int, default=None)
    args = ap.parse_args()
    run = Path(args.run)
    ps = dict(np.load(args.probe_set))
    store = GameStore(args.test)
    pairs = castle_pair_set(Suite(args.suite, args.test))
    rows = baselines(ps)
    ckpts = sorted((run / "ckpt").glob("step_*.pt"))
    ckpts = ckpts[:-1][::args.every] + ckpts[-1:]
    for ck in ckpts:
        step = int(ck.stem.split("_")[1])
        if args.max_step is not None and step > args.max_step:
            continue
        torch.manual_seed(0)
        model = load_model(ck)
        for r in probe_checkpoint(model, store, ps, pairs):
            r["step"] = step
            rows.append(r)
        last = [r for r in rows if r.get("step") == step and r["layer"] == model.cfg.n_layer // 2]
        print(f"{run.name} step {step}: " + ", ".join(f"{r['target']}/{r['metric']}={r['value']:.3f}" for r in last), flush=True)
    df = pd.DataFrame(rows)
    df.insert(0, "run", run.name)
    df.to_csv(run / "probes.csv", index=False)


if __name__ == "__main__":
    main()
