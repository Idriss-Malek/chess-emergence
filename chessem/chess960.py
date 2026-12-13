"""Chess960 test games for the failure analysis (Section 4.6).

    python -m chessem.chess960 --source data/raw/chess960_2022-01.part.pgn.zst --n-games 4000

The models never see Chess960 starts. Unmoved pieces stand on squares the token
history never names, so their location is unknowable; a piece that has moved can be
located only by tracking the history. Games are played from their FEN with castling
rights removed and stop before the first castling move (python-chess encodes 960
castling as king-takes-rook, which our tokens do not cover). Output: a test split at
data/chess960/test (meta includes the start FEN) and a suite at data/suite960.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import chess
import numpy as np
import pandas as pd

from . import tokenizer as tk
from .lichess import ELO_MAX, ELO_MIN, MAX_PLIES, _clean_movetext, _iter_pgn, write_split
from .skills import build_suite

MIN_PLIES_960 = 20


def no_castling_fen(fen: str) -> str:
    """Return `fen` with its castling rights removed."""
    parts = fen.split()
    parts[2] = "-"
    return " ".join(parts)


def parse_960(fen: str, movetext: str):
    """Tokenize a Chess960 game from its start FEN. Stops at the first move that does not
    parse (castling, since the rights are removed) or after MAX_PLIES."""
    board = chess.Board(no_castling_fen(fen), chess960=True)
    tokens = [tk.BOS]
    for san in _clean_movetext(movetext).split()[:MAX_PLIES]:
        try:
            mv = board.parse_san(san)
        except ValueError:
            break  # includes castling, which is illegal without rights
        tokens.extend(tk.encode_move(board, mv))
        board.push(mv)
    return np.asarray(tokens, dtype=np.uint8)


def main():
    """Filter Chess960 games from a Lichess dump into a test split and build its skill suite."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/raw/chess960_2022-01.part.pgn.zst")
    ap.add_argument("--n-games", type=int, default=4000)
    ap.add_argument("--out", default="data/chess960/test")
    ap.add_argument("--suite", default="data/suite960")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    proc = subprocess.Popen(f"zstd -dc {args.source}", shell=True, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    toks, rows = [], []
    for headers, movetext in _iter_pgn(proc.stdout):
        if len(toks) >= args.n_games:
            break
        try:
            w, b = int(headers["WhiteElo"]), int(headers["BlackElo"])
        except (KeyError, ValueError):
            continue
        if not (ELO_MIN <= w < ELO_MAX and ELO_MIN <= b < ELO_MAX) or "FEN" not in headers:
            continue
        if headers["FEN"].split()[0] == chess.STARTING_BOARD_FEN:
            continue  # standard start position drawn by chance
        arr = parse_960(headers["FEN"], movetext)
        if (len(arr) - 1) // 4 < MIN_PLIES_960:
            continue
        toks.append(arr)
        rows.append(dict(site=headers.get("Site", "").rsplit("/", 1)[-1], white_elo=w, black_elo=b,
                         fen=no_castling_fen(headers["FEN"]), n_plies=(len(arr) - 1) // 4))
    proc.kill()
    lengths = np.array([len(t) for t in toks])
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    write_split(Path(args.out), np.concatenate(toks), offsets, np.arange(len(toks)), pd.DataFrame(rows))
    summary = build_suite(args.out, args.suite, len(toks), workers=args.workers,
                          caps={"castle_pair": 0, "ep_pair": 0, "pin": 0, "shuffle": 0, "greedy": 3000})
    print(json.dumps(summary, indent=2, default=int))


if __name__ == "__main__":
    main()
