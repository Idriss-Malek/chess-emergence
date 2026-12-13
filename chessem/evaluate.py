"""Score every checkpoint of a run on the skill suite.

    python -m chessem.evaluate --run runs/S_s0 [--suite data/suite] [--every 1]

Per checkpoint and item it stores the argmax token, whether it is in the correct set,
the probability mass on the correct set and the probability of the true token, so
any metric or binning can be computed later without rerunning models. Results:
runs/<run>/eval/step_XXXXXX.npz (one per checkpoint) and runs/<run>/skills.csv
(skill-level metrics per step, see `summarize`).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import tokenizer as tk
from .data import oracle_mask
from .lichess import GameStore
from .model import DEVICE, autocast, load_model
from .skills import move_key


class Suite:
    """A skill suite on disk (natural queries, probe sequences, legal-move keys) and the test
    games it was built from."""
    def __init__(self, suite_dir: str, test_prefix: str):
        d = Path(suite_dir)
        self.nat = pd.read_parquet(d / "natural.parquet")
        self.nat_masks = np.load(d / "natural_masks.npy")
        self.seqs = pd.read_parquet(d / "probe_seqs.parquet")
        self.queries = pd.read_parquet(d / "probe_queries.parquet")
        self.q_masks = np.load(d / "probe_masks.npy")
        self.p_tokens = np.load(d / "probe_tokens.npy")
        self.p_offsets = np.load(d / "probe_offsets.npy")
        self.legal_full = np.load(d / "legal_full.npy")
        self.legal_loose = np.load(d / "legal_loose.npy")
        self.legal_off = np.load(d / "legal_offsets.npy")
        self.store = GameStore(test_prefix)
        self.greedy_idx = np.flatnonzero(self.seqs["kind"].values == "greedy")

    def probe_seq(self, i: int) -> np.ndarray:
        """Tokens of probe sequence `i`."""
        return self.p_tokens[self.p_offsets[i]:self.p_offsets[i + 1]]


def _batches(lengths: np.ndarray, max_tokens: int):
    """Groups of indices with similar length whose padded size fits `max_tokens`."""
    order = np.argsort(lengths)
    cur, cur_max = [], 0
    for i in order:
        L = int(lengths[i])
        if cur and max(cur_max, L) * (len(cur) + 1) > max_tokens:
            yield cur
            cur, cur_max = [], 0
        cur.append(int(i))
        cur_max = max(cur_max, L)
    if cur:
        yield cur


def _pad(seqs, length=None):
    T = length or max(len(s) for s in seqs)
    tok = np.zeros((len(seqs), T), dtype=np.int64)
    doc = np.full((len(seqs), T), -1, dtype=np.int64)
    for i, s in enumerate(seqs):
        tok[i, :len(s)] = s
        doc[i, :len(s)] = 0
    return tok, doc


@torch.no_grad()
def _forward(model, tok, doc, device):
    tok_t = torch.from_numpy(tok).to(device)
    doc_t = torch.from_numpy(doc).to(device)
    orc = None
    if model.cfg.oracle_bias != 0:
        qpos = torch.arange(tok.shape[1], device=device).expand_as(tok_t)
        orc = oracle_mask(tok_t, doc_t, qpos)
    with autocast(device):
        return model(tok_t, doc_t, orc).float()


def _score(logits_at, masks, true):
    """logits_at: (N, V) logits at query positions; masks: (N, V) bool; true: (N,)."""
    probs = logits_at.softmax(-1)
    am = probs.argmax(-1)
    m = torch.from_numpy(masks).to(probs.device)
    correct = m.gather(1, am[:, None])[:, 0]
    p_mask = (probs * m).sum(-1)
    t = torch.from_numpy(true).to(probs.device)
    p_true = probs.gather(1, t[:, None].clamp(min=0))[:, 0]
    return am, correct, p_mask, p_true


def _score_queries(model, seqs, q_seq, q_pos, masks, true, device, max_tokens):
    """Score queries (q_seq[i] indexes `seqs`, q_pos[i] the input position)."""
    n = len(q_seq)
    out = {k: np.zeros(n, dt) for k, dt in (("argmax", np.uint8), ("correct", bool),
                                            ("p_mask", np.float16), ("p_true", np.float16))}
    by_seq = pd.Series(np.arange(n)).groupby(q_seq).apply(list).to_dict()
    uniq = np.array(sorted(by_seq))
    lengths = np.array([len(seqs[s]) for s in uniq])
    for group in _batches(lengths, max_tokens):
        sids = uniq[group]
        tok, doc = _pad([seqs[s] for s in sids])
        logits = _forward(model, tok, doc, device)
        rows, qi = [], []
        for r, s in enumerate(sids):
            for q in by_seq[s]:
                rows.append(r)
                qi.append(q)
        qi = np.array(qi)
        la = logits[torch.tensor(rows, device=device), torch.from_numpy(q_pos[qi]).to(device)]
        am, c, pm, pt = _score(la, masks[qi], true[qi])
        out["argmax"][qi] = am.cpu().numpy()
        out["correct"][qi] = c.cpu().numpy()
        out["p_mask"][qi] = pm.cpu().numpy()
        out["p_true"][qi] = pt.cpu().numpy()
    return out


@torch.no_grad()
def greedy_moves(model, contexts, device, max_tokens):
    """Greedily write four tokens after each context; returns (N, 4) int array."""
    out = np.zeros((len(contexts), 4), dtype=np.int64)
    lengths = np.array([len(c) for c in contexts])
    for group in _batches(lengths + 4, max_tokens):
        L = lengths[group]
        tok, doc = _pad([contexts[i] for i in group], int(L.max()) + 4)
        for k in range(4):
            doc[np.arange(len(group)), L - 1 + k] = 0
            logits = _forward(model, tok[:, :int(L.max()) + k], doc[:, :int(L.max()) + k], device)
            nxt = logits[torch.arange(len(group), device=device),
                         torch.from_numpy(L - 1 + k).to(device), :tk.VOCAB_SIZE].argmax(-1).cpu().numpy()
            tok[np.arange(len(group)), L + k] = nxt
        out[group] = tok[np.arange(len(group))[:, None], L[:, None] + np.arange(4)]
    return out


def score_greedy(suite: Suite, moves: np.ndarray):
    """Score the model's greedy moves: right token types (syntax), legal ignoring the check
    flag, and legal with the flag."""
    legal, legal_flag, syntax = [], [], []
    types = ("piece", "square", "square", "flag")
    for j, i in enumerate(suite.greedy_idx):
        lo, hi = suite.legal_off[i], suite.legal_off[i + 1]
        mv = moves[j]
        ok_syntax = all(tk.token_slot(int(t)) == ty for t, ty in zip(mv, types))
        syntax.append(ok_syntax)
        legal.append(ok_syntax and move_key(mv, False) in set(suite.legal_loose[lo:hi].tolist()))
        legal_flag.append(ok_syntax and move_key(mv, True) in set(suite.legal_full[lo:hi].tolist()))
    return dict(g_legal=np.array(legal), g_legal_flag=np.array(legal_flag), g_syntax=np.array(syntax),
                g_moves=moves.astype(np.uint8))


def evaluate_checkpoint(model, suite: Suite, device=DEVICE, max_tokens=1 << 18):
    """Score one model on the suite's natural queries, probe queries and greedy moves;
    returns per-item arrays."""
    nat = suite.nat
    games = {g: suite.store.game(g) for g in np.unique(nat["game"].values)}
    res = {}
    r = _score_queries(model, games, nat["game"].values, nat["pos"].values, suite.nat_masks,
                       nat["true"].values, device, max_tokens)
    res.update({f"nat_{k}": v for k, v in r.items()})
    q = suite.queries
    if len(q):
        seqs = {i: suite.probe_seq(i) for i in np.unique(q["seq"].values)}
        r = _score_queries(model, seqs, q["seq"].values, q["pos"].values, suite.q_masks,
                           q["true"].values, device, max_tokens)
        res.update({f"pq_{k}": v for k, v in r.items()})
    contexts = [suite.probe_seq(i) for i in suite.greedy_idx]
    res.update(score_greedy(suite, greedy_moves(model, contexts, device, max_tokens)))
    return res


def _bal(correct: np.ndarray, strata: np.ndarray) -> float:
    return float(np.mean([correct[strata == v].mean() for v in np.unique(strata)]))


def summarize(suite: Suite, res: dict) -> list[dict]:
    """Skill-level metrics for one checkpoint: rows of (skill, metric, value)."""
    rows = []

    def add(skill, metric, value):
        rows.append(dict(skill=skill, metric=metric, value=float(value)))

    nat = suite.nat
    c, pm, pt = res["nat_correct"], res["nat_p_mask"].astype(np.float32), res["nat_p_true"].astype(np.float32)
    strata_col = {"check_flag": "gives_check", "mate_flag": "mate", "promotion": "positive"}
    for skill, idx in nat.groupby("skill").indices.items():
        if skill in strata_col:
            s = nat[strata_col[skill]].values[idx].astype(int)
            add(skill, "acc", _bal(c[idx], s))
            add(skill, "p_mask", _bal(pm[idx], s))
        elif skill == "loc_lookback":
            for b, sub in nat.iloc[idx].groupby("lookback_bin").indices.items():
                add(f"loc_lookback[{b}]", "acc", c[idx][sub].mean())
                add(f"loc_lookback[{b}]", "p_mask", pm[idx][sub].mean())
            continue
        else:
            add(skill, "acc", c[idx].mean())
            add(skill, "p_mask", pm[idx].mean())
        add(skill, "p_true", pt[idx].mean())
    # piece location split by whether the piece has moved since the start (its square is
    # then named in the history) and by pawn vs. piece (pawns start on the same rank in
    # Chess960 as in standard chess)
    loc = nat["skill"].values == "piece_location"
    moved = nat["lookback"].values != -1
    pawn = nat["piece"].values == 1
    for name, m in (("moved", moved), ("unmoved", ~moved)):
        for kind, k in (("piece", ~pawn), ("pawn", pawn)):
            sel = loc & m & k
            if sel.any():
                add(f"piece_location[{name},{kind}]", "acc", c[sel].mean())
    for b, sub in nat[loc].groupby("ply_bucket").indices.items():  # board tracking vs. game length
        add(f"piece_location[{b}]", "acc", c[np.flatnonzero(loc)[sub]].mean())
    dest = nat["skill"].values == "destination"
    for name, pieces in (("dest_short", (1, 2, 6)), ("dest_sliding", (3, 4, 5))):
        m = dest & np.isin(nat["piece"].values, pieces)
        add(name, "acc", c[m].mean())
        add(name, "p_mask", pm[m].mean())
    m = dest & np.isin(nat["piece"].values, (3, 4, 5)) & nat["blocked"].fillna(False).values.astype(bool)
    add("dest_sliding_blocked", "acc", c[m].mean())

    q = suite.queries
    if not len(q):
        q = pd.DataFrame({"skill": pd.Series(dtype=str), "role": pd.Series(dtype=str),
                          "true": pd.Series(dtype=int), "game": pd.Series(dtype=int),
                          "ply": pd.Series(dtype=int)})
        res = {**res, **{f"pq_{k}": np.zeros(0) for k in ("correct", "p_mask", "p_true", "argmax")}}
    c, pm, pt, am = (res["pq_correct"], res["pq_p_mask"].astype(np.float32),
                     res["pq_p_true"].astype(np.float32), res["pq_argmax"])
    for skill, idx in q.groupby("skill").indices.items():
        if skill in ("castle_piece", "castle_from"):
            continue
        add(skill, "acc", c[idx].mean())
        add(skill, "p_mask", pm[idx].mean())
        add(skill, "p_true", pt[idx].mean())
    # contrastive pairs: probability of the rule-dependent square in both contexts
    for pos_role, neg_role, skill in (("allowed", "denied", "castle"), ("available", "expired", "ep")):
        sub = q[q["skill"].isin([f"{skill}_{pos_role}", f"{skill}_{neg_role}"])]
        if sub.empty:
            continue
        piv = pd.DataFrame({"key": list(zip(sub["game"], sub["ply"])), "role": sub["role"],
                            "lp": np.log(np.clip(pt[sub.index.values], 1e-8, 1))})
        piv = piv.pivot_table(index="key", columns="role", values="lp", aggfunc="first").dropna()
        gap = piv[pos_role] - piv[neg_role]
        add(f"{skill}_pair", "logp_gap", gap.mean())
        add(f"{skill}_pair", "acc", (gap > 0).mean())
    # history use: castling must flip from the castling square (allowed) to another
    # king move (denied); en passant from the capture square (available, capture
    # actually played) to anything else (expired).
    sk, true = q["skill"].values, q["true"].values
    a, b = sk == "castle_allowed", sk == "castle_denied"
    if a.any():
        add("castle_history", "acc", 0.5 * (c[a].mean() + c[b].mean()))
    a, b = sk == "ep_available", sk == "ep_expired"
    if a.any():
        taken = q["taken"].fillna(False).values.astype(bool)
        hit = am == true
        add("ep_available", "argmax_is_ep", hit[a & taken].mean())
        add("ep_expired", "argmax_not_ep", 1 - hit[b & taken].mean())
        add("ep_history", "acc", 0.5 * (hit[a & taken].mean() + 1 - hit[b & taken].mean()))
        add("ep_expired", "argmax_not_ep_all", 1 - hit[b].mean())
    if q["skill"].isin(["shuffle_location", "shuffle_destination"]).any():
        for skill in ("shuffle_location", "shuffle_destination"):
            m = q["skill"].values == skill
            for pad, sub in q[m].groupby("role").indices.items():
                add(f"{skill}[{pad}]", "acc", c[np.flatnonzero(m)[sub]].mean())

    seqs = suite.seqs.iloc[suite.greedy_idx]
    roles = seqs["role"].values
    nat_g = roles == "natural"
    in_check = seqs["in_check"].values.astype(bool)
    add("legal_move", "acc", res["g_legal"][nat_g & ~in_check].mean())
    add("legal_move", "acc_flag", res["g_legal_flag"][nat_g & ~in_check].mean())
    add("legal_move", "syntax", res["g_syntax"][nat_g].mean())
    add("evade_check", "acc", res["g_legal"][nat_g & in_check].mean())
    from .skills import ply_bucket
    buckets = np.array([ply_bucket(p) for p in seqs["ply"].values])
    for b in np.unique(buckets):
        m = nat_g & (buckets == b)
        add(f"legal_move[{b}]", "acc", res["g_legal"][m].mean())
    for r in np.unique(roles):
        if r.startswith("shuffle"):
            add(f"legal_move[{r}]", "acc", res["g_legal"][roles == r].mean())
    return rows


def main():
    """Evaluate the checkpoints of a run on the suite; writes eval<tag>/step_*.npz and
    skills<tag>.csv in the run directory."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--suite", default="data/suite")
    ap.add_argument("--test", default="data/lichess/test")
    ap.add_argument("--every", type=int, default=1, help="evaluate every k-th checkpoint")
    ap.add_argument("--max-tokens", type=int, default=1 << 18)
    ap.add_argument("--tag", default="", help="suffix for outputs (eval<tag>/, skills<tag>.csv)")
    ap.add_argument("--steps", type=int, nargs="*", help="only these checkpoint steps")
    ap.add_argument("--last", type=int, default=0, help="only the last k checkpoints")
    args = ap.parse_args()
    run = Path(args.run)
    suite = Suite(args.suite, args.test)
    eval_dir = run / f"eval{args.tag}"
    eval_dir.mkdir(exist_ok=True)
    all_ckpts = sorted((run / "ckpt").glob("step_*.pt"))
    ckpts = all_ckpts[::args.every]
    if all_ckpts and ckpts[-1] != all_ckpts[-1]:
        ckpts.append(all_ckpts[-1])  # always include the final checkpoint
    if args.steps:
        ckpts = [c for c in ckpts if int(c.stem.split("_")[1]) in set(args.steps)]
    if args.last:
        ckpts = ckpts[-args.last:]
    rows = []
    for ck in ckpts:
        step = int(ck.stem.split("_")[1])
        out = eval_dir / f"{ck.stem}.npz"
        if out.exists():
            res = dict(np.load(out))
        else:
            model = load_model(ck)
            res = evaluate_checkpoint(model, suite, max_tokens=args.max_tokens)
            np.savez_compressed(out, **res)
        for r in summarize(suite, res):
            r["step"] = step
            rows.append(r)
        print(f"{run.name} step {step}: " + ", ".join(
            f"{r['skill']}={r['value']:.3f}" for r in rows[-200:] if r["step"] == step and r["metric"] == "acc"
            and r["skill"] in ("syntax", "piece_location", "destination", "legal_move", "castle_history")), flush=True)
    df = pd.DataFrame(rows)
    df.insert(0, "run", run.name)
    df.to_csv(run / f"skills{args.tag}.csv", index=False)


if __name__ == "__main__":
    main()
