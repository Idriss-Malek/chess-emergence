"""Uniformly random legal games for synthetic pre-pretraining (RQ5).

    python -m chessem.synthetic --out data/synthetic/train --tokens 50000000 --workers 32

Each game starts from the standard position and plays a uniformly random legal move
until the game ends or reaches the 255-ply context limit. The output uses the same
token format and store layout as the Lichess splits.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np
import pandas as pd

from . import tokenizer as tk
from .lichess import MAX_PLIES


def random_game(seed: int) -> np.ndarray:
    """Tokens of a game of uniformly random legal moves, up to MAX_PLIES plies."""
    rng = np.random.default_rng(seed)
    board = chess.Board()
    out = [tk.BOS]
    for _ in range(MAX_PLIES):
        legal = list(board.legal_moves)
        if not legal or board.is_game_over(claim_draw=False):
            break
        mv = legal[int(rng.integers(len(legal)))]
        out.extend(tk.encode_move(board, mv))
        board.push(mv)
    return np.asarray(out, dtype=np.uint8)


def _chunk(args):
    start, n = args
    return [random_game(start + i) for i in range(n)]


def main():
    """Write a split of random legal games with about `--tokens` tokens, for pre-pretraining."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic/train")
    ap.add_argument("--tokens", type=int, default=50_000_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=10_000_000)
    args = ap.parse_args()
    est_games = int(args.tokens / 700 * 1.1) + 1000
    chunk = 500
    jobs = [(args.seed + i, chunk) for i in range(0, est_games, chunk)]
    with Pool(args.workers) as pool:
        games = [g for res in pool.imap(_chunk, jobs) for g in res]
    lengths = np.array([len(g) for g in games])
    keep = int(np.searchsorted(np.cumsum(lengths), args.tokens)) + 1
    games = games[:keep]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.concatenate(games).tofile(f"{out}.bin")
    np.save(f"{out}_offsets.npy", np.concatenate([[0], np.cumsum([len(g) for g in games])]).astype(np.int64))
    pd.DataFrame({"n_plies": [(len(g) - 1) // 4 for g in games]}).to_parquet(f"{out}_meta.parquet")
    print(f"{len(games):,} games, {sum(len(g) for g in games):,} tokens, "
          f"mean plies {np.mean([(len(g) - 1) // 4 for g in games]):.1f}")


if __name__ == "__main__":
    main()
