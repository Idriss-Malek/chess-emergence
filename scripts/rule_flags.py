"""Per-game counts of rule-relevant positions for the upsampling experiment (RQ2 D).

    python scripts/rule_flags.py --split data/lichess/train --workers 32

Adds columns to <split>_meta.parquet:
  n_castle_denied  plies where the side to move has king and a rook on their original
                   squares with the squares between them empty, but no castling right
                   on that side (the situation tested by the castling-denied skill)
  n_ep_legal       plies where an en passant capture is legal
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chessem import tokenizer as tk  # noqa: E402
from chessem.lichess import GameStore  # noqa: E402

SIDES = {  # color -> [(rook square, squares between, right mask)]
    chess.WHITE: [(chess.H1, [chess.F1, chess.G1], chess.BB_H1), (chess.A1, [chess.B1, chess.C1, chess.D1], chess.BB_A1)],
    chess.BLACK: [(chess.H8, [chess.F8, chess.G8], chess.BB_H8), (chess.A8, [chess.B8, chess.C8, chess.D8], chess.BB_A8)],
}
KING_HOME = {chess.WHITE: chess.E1, chess.BLACK: chess.E8}


def castle_denied(board: chess.Board) -> bool:
    """True if the side to move has king and rook on their home squares with nothing between
    them, but has lost that castling right."""
    c = board.turn
    if board.piece_at(KING_HOME[c]) != chess.Piece(chess.KING, c):
        return False
    for rook_sq, between, right in SIDES[c]:
        if (board.piece_at(rook_sq) == chess.Piece(chess.ROOK, c)
                and all(board.piece_at(s) is None for s in between)
                and not board.castling_rights & right):
            return True
    return False


def _flags(args):
    prefix, start, stop = args
    store = GameStore(prefix)
    out = np.zeros((stop - start, 2), dtype=np.int32)
    for k, g in enumerate(range(start, stop)):
        board = chess.Board()
        for mv in tk.decode_game(store.game(g)):
            board.push(mv)
            out[k, 0] += castle_denied(board)
            out[k, 1] += board.ep_square is not None and board.has_legal_en_passant()
    return out


def main():
    """Count castling-denied positions and positions with a legal en passant capture in every
    game of a split, and add the counts to its metadata."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/lichess/train")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    store = GameStore(args.split)
    n = len(store)
    chunk = 20000
    jobs = [(args.split, s, min(s + chunk, n)) for s in range(0, n, chunk)]
    with Pool(args.workers) as pool:
        flags = np.concatenate(pool.map(_flags, jobs))
    meta = store.meta
    meta["n_castle_denied"] = flags[:, 0]
    meta["n_ep_legal"] = flags[:, 1]
    meta.to_parquet(f"{args.split}_meta.parquet")
    for c in ("n_castle_denied", "n_ep_legal", "n_ep_capture"):
        print(c, f"games with >0: {(meta[c] > 0).mean():.4f}, total {meta[c].sum():,}")


if __name__ == "__main__":
    main()
