"""Attention maps of one head before and after a skill emerges (insets of Fig. 7).

    python scripts/attention_maps.py --run S_s0                      # automatic choices
    python scripts/attention_maps.py --run S_s0 --pre 40 --post 120 --layer 1 --head 0

Defaults: the head with the highest piece-history score at the final checkpoint
(runs/<run>/heads_taxonomy.csv), and the checkpoints that bracket piece-location
emergence (same rule as scripts/run_patching.py). Shows attention from the piece tokens
of 12 consecutive moves to the preceding 48 plies of one test game; boxes mark the keys
the oracle bias targets (to-squares of earlier same-side moves with that piece type).
Writes results/figures/fig7_attention_<run>.png. Runs on CPU.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chessem.data import oracle_mask  # noqa: E402
from chessem.lichess import GameStore  # noqa: E402
from chessem.model import load_model  # noqa: E402
from scripts.run_patching import pre_post  # noqa: E402

matplotlib.use("Agg")


def pick_head(run: str):
    """Head with the highest piece-history score at the last checkpoint, as (layer, head,
    score)."""
    tax = pd.read_csv(f"runs/{run}/heads_taxonomy.csv")
    t = tax[(tax["pattern"] == "piece_hist") & (tax["step"] == tax["step"].max())]
    r = t.loc[t["value"].idxmax()]
    return int(r["layer"]), int(r["head"]), float(r["value"])


def attention(path, tokens, layer, head, orc):
    """Attention map of one head on one game, computed on the CPU."""
    model = load_model(path, device="cpu")
    tok = torch.from_numpy(tokens[None].astype(np.int64))
    doc = torch.zeros_like(tok)
    with torch.no_grad():  # oracle-bias runs see the bias they were trained with
        _, ex = model(tok, doc, orc[None] if model.cfg.oracle_bias else None, return_attn=True)
    return ex["attn"][layer][0, head].numpy()


def main():
    """Plot one head's attention before and after piece location emerges; writes
    results/figures/fig7_attention_<run><suffix>.png."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pre", type=int)
    ap.add_argument("--post", type=int)
    ap.add_argument("--layer", type=int)
    ap.add_argument("--head", type=int)
    ap.add_argument("--test", default="data/lichess/test")
    ap.add_argument("--game", type=int, default=10_007)
    ap.add_argument("--first-ply", type=int, default=40)
    ap.add_argument("--figsize", type=float, nargs=2, default=(8, 2.8), help="width height (inches)")
    ap.add_argument("--suffix", default="", help="appended to the output file name")
    args = ap.parse_args()
    if args.layer is None:
        args.layer, args.head, score = pick_head(args.run)
        print(f"head L{args.layer}H{args.head}, piece-history score {score:.2f}")
    if args.pre is None:
        sk = pd.read_csv(f"runs/{args.run}/skills.csv")
        c = sk[(sk["skill"] == "piece_location") & (sk["metric"] == "acc")].drop_duplicates("step", keep="last").sort_values("step")
        args.pre, args.post = pre_post(c)
        print(f"pre {args.pre}, post {args.post}")
    store = GameStore(args.test)
    g = args.game
    while store.lengths[g] < 4 * (args.first_ply + 12) + 1:  # need a long enough game
        g += 1
    tokens = np.asarray(store.game(g))
    q = np.array([1 + 4 * p for p in range(args.first_ply, args.first_ply + 12)])  # piece tokens
    k0 = max(0, q[0] - 4 * 48)
    keys = np.arange(k0, q[-1] + 1)
    tok_t = torch.from_numpy(tokens[None].astype(np.int64))
    qpos = torch.arange(len(tokens))[None]
    orc_t = oracle_mask(tok_t, torch.zeros_like(tok_t), qpos)[0]
    orc = orc_t.numpy()
    fig, axes = plt.subplots(1, 2, figsize=tuple(args.figsize), sharey=True)
    for ax, step, title in ((axes[0], args.pre, "before"), (axes[1], args.post, "after")):
        a = attention(f"runs/{args.run}/ckpt/step_{step:06d}.pt", tokens, args.layer, args.head, orc_t)
        im = ax.imshow(a[np.ix_(q, keys)], aspect="auto", cmap="Blues", vmin=0, vmax=1,
                       extent=(keys[0] - 0.5, keys[-1] + 0.5, len(q) - 0.5, -0.5), interpolation="nearest")
        ys, xs = np.nonzero(orc[np.ix_(q, keys)])
        ax.scatter(keys[xs], ys, s=6, facecolors="none", edgecolors="#f47230", linewidths=0.6)
        narrow = args.figsize[0] < 6
        ax.set_title(f"{title} (step {step})" if narrow else f"{title} emergence (step {step})", fontsize=8)
        if not narrow:
            ax.set_xlabel("key position (token index)", fontsize=7)
    axes[0].set_yticks(range(len(q)), [f"ply {p}" for p in range(args.first_ply, args.first_ply + 12)], fontsize=6)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=6)
    fig.colorbar(im, ax=axes, shrink=0.8, label="attention")
    if args.figsize[0] < 6:
        fig.supxlabel("key position (token index)", fontsize=7, x=0.45, y=-0.04)
    else:  # narrow versions leave the explanation to the caption
        fig.suptitle(f"{args.run}, layer {args.layer} head {args.head}, around piece-location emergence; "
                     "orange circles = earlier arrivals of the queried piece type", fontsize=8, y=1.04)
    out = Path("results/figures") / f"fig7_attention_{args.run}{args.suffix}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
