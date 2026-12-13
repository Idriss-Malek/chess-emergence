"""Build the skill suite and the linear-probe position set from the test split.

    python scripts/build_suite.py --n-games 20000 --workers 32
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chessem import skills  # noqa: E402


def main():
    """Build the skill suite and the probe set from the test split."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/lichess/test")
    ap.add_argument("--out", default="data/suite")
    ap.add_argument("--n-games", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    print(json.dumps(skills.build_suite(args.test, args.out, args.n_games, workers=args.workers),
                     indent=2, default=int), flush=True)
    print(json.dumps(skills.build_probe_set(args.test, args.out, workers=args.workers), indent=2))


if __name__ == "__main__":
    main()
