"""Attention-head analysis: taxonomy scores over training and causal head patching.

    python -m chessem.heads taxonomy --run runs/S_s0
    python -m chessem.heads patch --run runs/S_s0 --skill piece_location --pre 300 --post 600

Taxonomy (per layer, head, checkpoint; averaged over queries of 200 test games):
  prev         attention to the previous token
  same_move    attention to earlier tokens of the current move
  prev_move    attention to the four tokens of the previous ply
  sink         attention to BOS
  piece_hist   at piece-token queries: mass on the to-square tokens of earlier moves by
               the same side with the same piece type (the oracle pattern)
  square_hist  at from/to-square queries: mass on the most recent earlier token naming
               the same square
  entropy      attention entropy (nats)

Patching (Baherwani et al., 2026): run the pre-emergence checkpoint with one head's
attention probabilities replaced by the post-emergence checkpoint's, on the skill's
natural queries, and record the change in accuracy and in mean probability on the
correct set. Heads are ranked by that gain and the top-K are patched together.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import oracle_mask
from .evaluate import Suite, _batches, _pad
from .lichess import GameStore
from .model import DEVICE, load_model
from .tokenizer import TOKENS_PER_MOVE


def _pattern_masks(tok: torch.Tensor, doc: torch.Tensor):
    """Boolean (B, T, T) target masks for the taxonomy patterns, plus query masks."""
    B, T = tok.shape
    dev = tok.device
    qpos = torch.arange(T, device=dev).expand(B, T)
    i = torch.arange(T, device=dev)
    valid = doc >= 0
    causal = i[None, :, None] >= i[None, None, :]
    move_q = torch.div(qpos - 1, TOKENS_PER_MOVE, rounding_mode="floor")
    same_mv = (move_q[:, :, None] == move_q[:, None, :]) & causal & (qpos[:, None, :] >= 1)
    prev_mv = (move_q[:, None, :] == move_q[:, :, None] - 1) & (qpos[:, None, :] >= 1)
    prev = (i[None, :, None] - 1 == i[None, None, :]).expand(B, T, T)
    sink = (i[None, None, :] == 0).expand(B, T, T)
    piece_hist = oracle_mask(tok, doc, qpos)
    slot = (qpos - 1) % TOKENS_PER_MOVE
    is_sq = valid & (qpos >= 1) & ((slot == 1) | (slot == 2))
    same_sq = (tok[:, :, None] == tok[:, None, :]) & is_sq[:, :, None] & is_sq[:, None, :]
    same_sq &= i[None, None, :] < i[None, :, None]
    # keep only the most recent earlier key with the same square
    idx = torch.where(same_sq, i[None, None, :].expand(B, T, T), torch.full_like(same_sq, -1, dtype=torch.long))
    last = idx.max(-1).values
    square_hist = (i[None, None, :] == last[:, :, None]) & (last[:, :, None] >= 0)
    is_piece = valid & (qpos >= 1) & (slot == 0)
    return dict(prev=(prev, valid & (qpos >= 1)), same_move=(same_mv, valid & (qpos >= 2)),
                prev_move=(prev_mv, valid & (qpos >= 5)), sink=(sink, valid & (qpos >= 1)),
                piece_hist=(piece_hist, is_piece & piece_hist.any(-1)),
                square_hist=(square_hist, square_hist.any(-1)))


@torch.no_grad()
def taxonomy(model, store: GameStore, games, device=DEVICE, max_tokens=1 << 15) -> pd.DataFrame:
    """Mean attention each head puts on each pattern's target tokens, and its attention
    entropy, over `games`; one row per (layer, head, pattern)."""
    sums, counts = {}, {}
    lengths = store.lengths[games]
    for group in _batches(lengths, max_tokens):
        tok, doc = _pad([store.game(games[g]) for g in group])
        tok_t, doc_t = torch.from_numpy(tok).to(device), torch.from_numpy(doc).to(device)
        _, ex = model(tok_t, doc_t, return_attn=True)
        pats = _pattern_masks(tok_t, doc_t)
        valid = doc_t >= 0
        for li, attn in enumerate(ex["attn"]):  # (B, H, T, T)
            for name, (tgt, qmask) in pats.items():
                mass = (attn * tgt[:, None].float()).sum(-1)  # (B, H, T)
                key = (li, name)
                sums[key] = sums.get(key, 0) + (mass * qmask[:, None]).sum((0, 2))
                counts[key] = counts.get(key, 0) + qmask.sum()
            ent = -(attn.clamp(min=1e-12).log() * attn).sum(-1)
            key = (li, "entropy")
            sums[key] = sums.get(key, 0) + (ent * valid[:, None]).sum((0, 2))
            counts[key] = counts.get(key, 0) + valid.sum()
    rows = []
    for (li, name), s in sums.items():
        v = (s / counts[(li, name)].clamp(min=1)).cpu().numpy()
        for h, val in enumerate(v):
            rows.append(dict(layer=li, head=h, pattern=name, value=float(val)))
    return pd.DataFrame(rows)


def _skill_queries(suite: Suite, skill: str, n_games: int, seed: int = 0):
    nat = suite.nat
    sub = nat[nat["skill"] == skill]
    games = np.unique(sub["game"].values)
    games = np.random.default_rng(seed).permutation(games)[:n_games]
    sub = sub[sub["game"].isin(games)]
    return sub, suite.nat_masks[sub.index.values]


@torch.no_grad()
def _run_queries(model, store, sub, masks, device, override_fn=None, max_tokens=1 << 15):
    """Accuracy and mean p(correct set) on queries; override_fn(tok, doc) -> overrides."""
    games = np.unique(sub["game"].values)
    lengths = store.lengths[games]
    correct, pmass = np.zeros(len(sub), bool), np.zeros(len(sub))
    pos_of = sub.groupby("game").indices
    for group in _batches(lengths, max_tokens):
        gs = games[group]
        tok, doc = _pad([store.game(g) for g in gs])
        tok_t, doc_t = torch.from_numpy(tok).to(device), torch.from_numpy(doc).to(device)
        ov = override_fn(tok_t, doc_t) if override_fn else None
        logits = model(tok_t, doc_t, attn_override=ov) if ov else model(tok_t, doc_t)
        rows, qi = [], []
        for r, g in enumerate(gs):
            for k in pos_of[g]:
                rows.append(r)
                qi.append(k)
        qi = np.array(qi)
        la = logits[torch.tensor(rows, device=device), torch.from_numpy(sub["pos"].values[qi]).to(device)]
        probs = la.float().softmax(-1)
        m = torch.from_numpy(masks[qi]).to(device)
        correct[qi] = m.gather(1, probs.argmax(-1, keepdim=True))[:, 0].cpu().numpy()
        pmass[qi] = (probs * m).sum(-1).cpu().numpy()
    return correct.mean(), pmass.mean()


def _overrides(source, heads, n_layer):
    """override_fn: the attention maps of `source` on the given (layer, head) pairs."""
    def fn(tok, doc):
        _, ex = source(tok, doc, return_attn=True)
        ov = {}
        for li in range(n_layer):
            sel = [h for (l_, h) in heads if l_ == li]
            if sel:
                a = torch.full_like(ex["attn"][li], float("nan"))
                a[:, sel] = ex["attn"][li][:, sel]
                ov[li] = a
        return ov
    return fn


def reverse_patch_heads(pre, post, store, sub, masks, device=DEVICE, ks=(1, 2, 4, 8, 16)):
    """Necessity: put pre-emergence attention maps into the post-emergence model, one
    head at a time and then the top-K heads by single-head loss. frac_gap_p is the share
    of the pre->post gain in p(correct set) that is lost."""
    L, H = post.cfg.n_layer, post.cfg.n_head
    base_acc, base_p = _run_queries(pre, store, sub, masks, device)
    post_acc, post_p = _run_queries(post, store, sub, masks, device)
    rows, losses = [], []
    for li in range(L):
        for h in range(H):
            acc, p = _run_queries(post, store, sub, masks, device, _overrides(pre, [(li, h)], L))
            losses.append(((li, h), post_p - p))
            rows.append(dict(kind="rev_single", layer=li, head=h, acc=acc, p_mask=p))
    ranked = [lh for lh, _ in sorted(losses, key=lambda x: -x[1])]
    for k in ks:
        if k > len(ranked):
            break
        acc, p = _run_queries(post, store, sub, masks, device, _overrides(pre, ranked[:k], L))
        rows.append(dict(kind="rev_topk", k=k, acc=acc, p_mask=p, heads=str(ranked[:k])))
    df = pd.DataFrame(rows)
    gap = post_p - base_p
    df["frac_gap_p"] = (post_p - df["p_mask"]) / gap if abs(gap) > 1e-6 else np.nan
    gap_acc = post_acc - base_acc
    df["frac_gap_acc"] = (post_acc - df["acc"]) / gap_acc if abs(gap_acc) > 1e-6 else np.nan
    return df


def patch_heads(pre, post, store, sub, masks, device=DEVICE, ks=(1, 2, 4, 8, 16)):
    """Sufficiency: single-head patch gains, then cumulative top-K patching of
    post-emergence attention maps into the pre-emergence model."""
    L, H = pre.cfg.n_layer, pre.cfg.n_head

    def overrides(heads):
        return _overrides(post, heads, L)

    base_acc, base_p = _run_queries(pre, store, sub, masks, device)
    post_acc, post_p = _run_queries(post, store, sub, masks, device)
    rows = [dict(kind="pre", k=0, acc=base_acc, p_mask=base_p), dict(kind="post", k=0, acc=post_acc, p_mask=post_p)]
    gains = []
    for li in range(L):
        for h in range(H):
            acc, p = _run_queries(pre, store, sub, masks, device, overrides([(li, h)]))
            gains.append(((li, h), p - base_p))
            rows.append(dict(kind="single", layer=li, head=h, acc=acc, p_mask=p))
    ranked = [lh for lh, _ in sorted(gains, key=lambda x: -x[1])]
    for k in ks:
        if k > len(ranked):
            break
        acc, p = _run_queries(pre, store, sub, masks, device, overrides(ranked[:k]))
        rows.append(dict(kind="topk", k=k, acc=acc, p_mask=p, heads=str(ranked[:k])))
    acc, p = _run_queries(pre, store, sub, masks, device, overrides(ranked))
    rows.append(dict(kind="all", k=len(ranked), acc=acc, p_mask=p))
    df = pd.DataFrame(rows)
    gap = post_p - base_p
    df["frac_gap_p"] = (df["p_mask"] - base_p) / gap if abs(gap) > 1e-6 else np.nan
    gap_acc = post_acc - base_acc
    df["frac_gap_acc"] = (df["acc"] - base_acc) / gap_acc if abs(gap_acc) > 1e-6 else np.nan
    return df


def main():
    """Score attention patterns over a run's checkpoints (taxonomy) or patch heads between
    two of its checkpoints (patch)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["taxonomy", "patch"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--suite", default="data/suite")
    ap.add_argument("--test", default="data/lichess/test")
    ap.add_argument("--n-games", type=int, default=200)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--skill", default="piece_location")
    ap.add_argument("--pre", type=int)
    ap.add_argument("--post", type=int)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    run = Path(args.run)
    store = GameStore(args.test)
    if args.mode == "taxonomy":
        # games outside the probe-set range (the first 4,000), or the last games of a small split
        first = 10_000 if len(store) >= 10_000 + args.n_games else max(0, len(store) - args.n_games)
        games = np.arange(first, min(first + args.n_games, len(store)))
        ckpts = sorted((run / "ckpt").glob("step_*.pt"))
        ckpts = ckpts[:-1][::args.every] + ckpts[-1:]
        frames = []
        for ck in ckpts:
            df = taxonomy(load_model(ck), store, games)
            df["step"] = int(ck.stem.split("_")[1])
            frames.append(df)
            print(f"{run.name} {ck.stem} done", flush=True)
        out = pd.concat(frames)
        out.insert(0, "run", run.name)
        out.to_csv(run / "heads_taxonomy.csv", index=False)
    else:
        suite = Suite(args.suite, args.test)
        sub, masks = _skill_queries(suite, args.skill, args.n_games)
        pre = load_model(run / "ckpt" / f"step_{args.pre:06d}.pt")
        post = load_model(run / "ckpt" / f"step_{args.post:06d}.pt")
        df = patch_heads(pre, post, store, sub, masks)
        df.insert(0, "run", run.name)
        df["skill"], df["pre"], df["post"] = args.skill, args.pre, args.post
        df.to_csv(run / f"patch_{args.skill}{args.tag}.csv", index=False)
        print(df.to_string())


if __name__ == "__main__":
    main()
