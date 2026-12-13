"""Causal head patching around each skill's emergence (RQ4 B).

    python scripts/run_patching.py --runs S_s0 S_s1 --skills piece_location destination check_flag

For each run and skill, `pre` is the last checkpoint before emergence whose accuracy is
at most 20% of the way from the initial to the final value, and `post` the first
checkpoint at least 80% of the way. Results: results/patching.csv (one row per patched
configuration) and results/patching_heads.csv (top-4 causal heads per run and skill).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chessem.evaluate import Suite  # noqa: E402
from chessem.heads import _skill_queries, patch_heads, reverse_patch_heads  # noqa: E402
from chessem.lichess import GameStore  # noqa: E402
from chessem.model import load_model  # noqa: E402


# balanced binary skills start at chance (0.5) once the flag slot is learned
FLOORS = {"check_flag": 0.5, "mate_flag": 0.5, "promotion": 0.5}


def pre_post(curve: pd.DataFrame, lo=0.2, hi=0.8, floor=0.0):
    """Pre- and post-emergence steps of a skill curve: the last step at or below `lo` of the
    gain before the first step at or above `hi`. None if the gain is below 0.05."""
    steps, y = curve["step"].values, curve["value"].values
    y0, yF = max(y[0], floor), y[-3:].mean()
    if yF - y0 < 0.05:
        return None
    post_idx = np.flatnonzero(y >= y0 + hi * (yF - y0))
    if not len(post_idx):
        return None
    k = post_idx[0]
    pre_idx = np.flatnonzero(y[:k] <= y0 + lo * (yF - y0))
    if not len(pre_idx):
        return None
    return int(steps[pre_idx[-1]]), int(steps[k])


def main():
    """Patch attention heads between the pre- and post-emergence checkpoints of each run and
    skill; writes the results and the top heads to results/."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--skills", nargs="+", default=["piece_location", "destination", "check_flag", "piece_choice", "promotion"])
    ap.add_argument("--suite", default="data/suite")
    ap.add_argument("--test", default="data/lichess/test")
    ap.add_argument("--n-games", type=int, default=300)
    ap.add_argument("--out", default=None, help="default: results/patching.csv (results/patching_reverse.csv)")
    ap.add_argument("--reverse", action="store_true",
                    help="necessity test: pre-emergence attention into the post-emergence model")
    args = ap.parse_args()
    args.out = args.out or ("results/patching_reverse.csv" if args.reverse else "results/patching.csv")
    patch_fn, topk_kind = (reverse_patch_heads, "rev_topk") if args.reverse else (patch_heads, "topk")
    suite = Suite(args.suite, args.test)
    store = GameStore(args.test)
    frames = []
    for run in args.runs:
        if not Path(f"runs/{run}/skills.csv").exists():
            print(f"{run}: not evaluated, skipped", flush=True)
            continue
        sk = pd.read_csv(f"runs/{run}/skills.csv")
        sk = sk[sk["metric"] == "acc"]
        for skill in args.skills:
            curve = sk[sk["skill"] == skill].drop_duplicates("step", keep="last").sort_values("step")
            pp = pre_post(curve, floor=FLOORS.get(skill, 0.0))
            if pp is None:
                print(f"{run} {skill}: no clear transition, skipped", flush=True)
                continue
            pre_step, post_step = pp
            sub, masks = _skill_queries(suite, skill, args.n_games)
            pre = load_model(f"runs/{run}/ckpt/step_{pre_step:06d}.pt")
            post = load_model(f"runs/{run}/ckpt/step_{post_step:06d}.pt")
            df = patch_fn(pre, post, store, sub, masks)
            df.insert(0, "run", run)
            df["skill"], df["pre"], df["post"] = skill, pre_step, post_step
            frames.append(df)
            top = df[df["kind"] == topk_kind]
            print(f"{run} {skill} pre {pre_step} post {post_step}: "
                  + ", ".join(f"top{int(r.k)} {r.frac_gap_p:.2f}" for r in top.itertuples()), flush=True)
    out = pd.concat(frames, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    single = out[out["kind"].isin(["single", "rev_single"])].copy()
    single["gain"] = single["frac_gap_p"]
    top = (single.sort_values("gain", ascending=False).groupby(["run", "skill"]).head(4)
           [["run", "skill", "pre", "post", "layer", "head", "gain"]])
    top.to_csv(args.out.replace(".csv", "_heads.csv"), index=False)


if __name__ == "__main__":
    main()
