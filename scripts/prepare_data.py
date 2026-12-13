"""Download, filter and tokenize Lichess games into data/lichess/{train,val,test}.

    python scripts/prepare_data.py --month 2022-01 --target-games 3800000 --workers 32
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chessem import lichess  # noqa: E402


def main():
    """Download and filter one month of Lichess games, then tokenize them into training,
    validation and test splits."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="2022-01")
    ap.add_argument("--source", default=None, help="local .pgn.zst (default: stream from Lichess)")
    ap.add_argument("--target-games", type=int, default=3_800_000)
    ap.add_argument("--bin-cap-frac", type=float, default=0.12,
                    help="max share of games in any 200-point mean-Elo bin")
    ap.add_argument("--max-streamed", type=int, default=40_000_000)
    ap.add_argument("--work-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/lichess")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--skip-stream", action="store_true")
    ap.add_argument("--test-per-mille", type=int, default=6, help="share of games in the test split")
    ap.add_argument("--val-per-mille", type=int, default=3, help="share of games in the validation split")
    args = ap.parse_args()

    url = args.source or f"https://database.lichess.org/standard/lichess_db_standard_rated_{args.month}.pgn.zst"
    work = Path(args.work_dir)
    if not args.skip_stream:
        print(json.dumps(lichess.stream_filter(url, work, args.target_games, args.bin_cap_frac,
                                               args.max_streamed), indent=2), flush=True)
    print(json.dumps(lichess.tokenize_shards(work, Path(args.out_dir), args.workers,
                                             args.test_per_mille, args.val_per_mille), indent=2))


if __name__ == "__main__":
    main()
