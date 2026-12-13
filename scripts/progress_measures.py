"""Weight norms per checkpoint, a cheap progress measure (Appendix E).

    python scripts/progress_measures.py --runs S_s0 S_s1      # default: every run with a DONE file

Writes runs/<run>/weight_norms.csv with the L2 norm of all non-embedding weights and of
the attention (q, k, v, o) and MLP weights, per checkpoint. CPU only.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

GROUPS = {"attn": ("attn",), "mlp": ("mlp",)}


def norms(state: dict) -> dict:
    """L2 norm of all weight matrices together, and of the attention and MLP ones, without
    the embeddings."""
    sq = {"total": 0.0, "attn": 0.0, "mlp": 0.0}
    for name, w in state.items():
        if w.dim() < 2 or name.startswith("embed"):  # matrices only; embeddings are tied
            continue
        v = float(w.float().pow(2).sum())
        sq["total"] += v
        for g, keys in GROUPS.items():
            if any(k in name for k in keys):
                sq[g] += v
    return {f"norm_{k}": v ** 0.5 for k, v in sq.items()}


def main():
    """Write weight_norms.csv for every finished run that does not have one yet."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*")
    args = ap.parse_args()
    runs = args.runs or sorted(p.parent.name for p in Path("runs").glob("*/DONE"))
    for run in runs:
        out = Path("runs") / run / "weight_norms.csv"
        if out.exists():
            continue
        rows = []
        for ck in sorted((Path("runs") / run / "ckpt").glob("step_*.pt")):
            sd = torch.load(ck, map_location="cpu", weights_only=False)["model"]
            rows.append(dict(run=run, step=int(ck.stem.split("_")[1]), **norms(sd)))
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{run}: {len(rows)} checkpoints", flush=True)


if __name__ == "__main__":
    main()
