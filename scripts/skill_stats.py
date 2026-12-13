"""Frequency and lookback of each skill's deciding situation in human games (Fig. 4).

    python scripts/skill_stats.py --n-games 5000 --workers 16

Frequency: share of plies at which the situation that the skill tests arises (e.g. the
move gives check, castling is played, a castling-denied position, en passant is legal).
Lookback: plies between the decision and the move that created the deciding fact,
median over those plies (e.g. plies since the moved piece last moved; plies since
castling rights were lost). Output: results/skill_stats.csv.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chessem import tokenizer as tk  # noqa: E402
from chessem.lichess import GameStore  # noqa: E402
from scripts.rule_flags import castle_denied  # noqa: E402

SHORT, SLIDING = (chess.PAWN, chess.KNIGHT, chess.KING), (chess.BISHOP, chess.ROOK, chess.QUEEN)


def game_events(tokens):
    """Per-ply features of one game: lookbacks, piece kinds and the rule events that occur."""
    board = chess.Board()
    arrived = {sq: 0 for sq in chess.SquareSet(board.occupied)}  # ply the occupant arrived (0 = start)
    changed = {sq: 0 for sq in chess.SQUARES}  # ply the square's content last changed
    king_moved = {chess.WHITE: None, chess.BLACK: None}
    rights_lost = {chess.WHITE: None, chess.BLACK: None}
    ev = []
    for ply, mv in enumerate(tk.decode_game(tokens)):
        c = board.turn
        pt = board.piece_type_at(mv.from_square)
        e = dict(ply=ply, piece_lookback=ply - arrived.get(mv.from_square, 0),
                 dest_lookback=ply - changed[mv.to_square],
                 short=pt in SHORT, sliding=pt in SLIDING,
                 gives_check=board.gives_check(mv), in_check=board.is_check(),
                 king_lookback=ply - (king_moved[not c] if king_moved[not c] is not None else 0),
                 castle=board.is_castling(mv), ep_legal=board.has_legal_en_passant(),
                 promotion=mv.promotion is not None, has_pin=False,
                 castle_denied=castle_denied(board),
                 denied_lookback=ply - rights_lost[c] if rights_lost[c] is not None else np.nan)
        e["has_pin"] = any(board.is_pinned(c, sq) for sq in chess.SquareSet(board.occupied_co[c])
                           if sq != board.king(c))
        had_rights = board.has_castling_rights(c)
        board.push(mv)
        e["mate"] = board.is_checkmate()
        ev.append(e)
        if had_rights and not board.has_castling_rights(c) and not e["castle"]:
            rights_lost[c] = ply
        if pt == chess.KING:
            king_moved[c] = ply
        for sq in (mv.from_square, mv.to_square):
            changed[sq] = ply
        arrived.pop(mv.from_square, None)
        arrived[mv.to_square] = ply
    return ev


def _job(args):
    prefix, games = args
    store = GameStore(prefix)
    return [dict(game=g, **e) for g in games for e in game_events(store.game(g))]


def main():
    """Frequency per ply and median lookback of each skill over test games; writes
    results/skill_stats.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/lichess/test")
    ap.add_argument("--n-games", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    games = np.arange(args.n_games)
    chunks = np.array_split(games, args.workers * 4)
    with Pool(args.workers) as pool:
        df = pd.DataFrame([e for res in pool.map(_job, [(args.test, c.tolist()) for c in chunks]) for e in res])
    n = len(df)
    rows = [
        ("syntax", 1.0, 0),
        ("piece_choice", 1.0, np.nan),
        ("piece_location", 1.0, df["piece_lookback"].median()),
        ("dest_short", df["short"].mean(), df.loc[df["short"], "dest_lookback"].median()),
        ("dest_sliding", df["sliding"].mean(), df.loc[df["sliding"], "dest_lookback"].median()),
        ("check_flag", df["gives_check"].mean(), df.loc[df["gives_check"], "king_lookback"].median()),
        ("mate_flag", df["mate"].mean(), df.loc[df["mate"], "king_lookback"].median()),
        ("evade_check", df["in_check"].mean(), 1),
        ("pin_pinned", df["has_pin"].mean(), np.nan),
        ("castle_allowed", df["castle"].mean(), df.loc[df["castle"], "ply"].median()),
        ("castle_denied", df["castle_denied"].mean(), df.loc[df["castle_denied"], "denied_lookback"].median()),
        ("ep_history", df["ep_legal"].mean(), 1),
        ("promotion", df["promotion"].mean(), df.loc[df["promotion"], "piece_lookback"].median()),
        ("legal_move", 1.0, np.nan),
    ]
    out = pd.DataFrame(rows, columns=["skill", "freq_per_ply", "median_lookback"])
    out["n_plies"] = n
    Path("results").mkdir(exist_ok=True)
    out.to_csv("results/skill_stats.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
