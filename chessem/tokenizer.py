"""Four-token move encoding: piece, from-square, to-square, flag.

A game is the sequence BOS, then four tokens per ply. Side to move is implied by
the ply index, so piece tokens carry no color. The flag token is the product of a
move type (normal, castling, en passant, promotion piece) and the check status
after the move (none, check, mate), so every move is encoded without loss.

Token layout (vocabulary of 93, embedding padded to 96):
    0        PAD
    1        BOS
    2..7     piece type P N B R Q K
    8..71    square a1..h8 (python-chess square index + 8)
    72..92   flag = 72 + 3 * move_type + check_status
"""
from __future__ import annotations

import chess
import numpy as np

PAD, BOS = 0, 1
PIECE_BASE, N_PIECES = 2, 6
SQ_BASE, N_SQUARES = 8, 64
FLAG_BASE = 72
MOVE_TYPES = ("normal", "castle", "ep", "promo_n", "promo_b", "promo_r", "promo_q")
CHECK_STATES = ("none", "check", "mate")
N_FLAGS = len(MOVE_TYPES) * len(CHECK_STATES)
VOCAB_SIZE = FLAG_BASE + N_FLAGS  # 93
EMBED_VOCAB = 96

TOKENS_PER_MOVE = 4
SLOT_NAMES = ("piece", "from", "to", "flag")
PIECE_SYMBOLS = "PNBRQK"

MT_NORMAL, MT_CASTLE, MT_EP = 0, 1, 2
PROMO_TO_MT = {chess.KNIGHT: 3, chess.BISHOP: 4, chess.ROOK: 5, chess.QUEEN: 6}
MT_TO_PROMO = {v: k for k, v in PROMO_TO_MT.items()}
CS_NONE, CS_CHECK, CS_MATE = 0, 1, 2

# Token ranges per slot, as (start, stop) for slicing logits.
SLOT_RANGES = {
    "piece": (PIECE_BASE, PIECE_BASE + N_PIECES),
    "from": (SQ_BASE, SQ_BASE + N_SQUARES),
    "to": (SQ_BASE, SQ_BASE + N_SQUARES),
    "flag": (FLAG_BASE, FLAG_BASE + N_FLAGS),
}


def piece_token(piece_type: int) -> int:
    """Token of a python-chess piece type."""
    return PIECE_BASE + piece_type - 1  # chess.PAWN == 1


def square_token(square: int) -> int:
    """Token of a square (0 = a1, 63 = h8)."""
    return SQ_BASE + square


def flag_token(move_type: int, check_status: int) -> int:
    """Token that encodes a move type and a check status."""
    return FLAG_BASE + 3 * move_type + check_status


def flag_parts(token: int) -> tuple[int, int]:
    """Return (move_type, check_status) of a flag token."""
    return divmod(token - FLAG_BASE, 3)


def token_slot(token: int) -> str:
    """Slot type of a token: special, piece, square or flag."""
    if token in (PAD, BOS):
        return "special"
    if token < SQ_BASE:
        return "piece"
    if token < FLAG_BASE:
        return "square"
    return "flag"


def move_type_of(board: chess.Board, move: chess.Move) -> int:
    """Move type of `move` on `board`: the promotion piece, castling, en passant or normal."""
    if move.promotion:
        return PROMO_TO_MT[move.promotion]
    if board.is_castling(move):
        return MT_CASTLE
    if board.is_en_passant(move):
        return MT_EP
    return MT_NORMAL


def check_status_of(board: chess.Board, move: chess.Move) -> int:
    """Check status after `move`, computed from the position before it."""
    if not board.gives_check(move):
        return CS_NONE
    board.push(move)
    mate = board.is_checkmate()
    board.pop()
    return CS_MATE if mate else CS_CHECK


def encode_move(board: chess.Board, move: chess.Move, check_status: int | None = None) -> list[int]:
    """Tokens for `move` played from `board` (board is not modified)."""
    piece = board.piece_type_at(move.from_square)
    if check_status is None:
        check_status = check_status_of(board, move)
    return [
        piece_token(piece),
        square_token(move.from_square),
        square_token(move.to_square),
        flag_token(move_type_of(board, move), check_status),
    ]


def decode_move(board: chess.Board, tokens) -> chess.Move | None:
    """The legal move matching (piece, from, to, promotion) in `tokens`, or None.

    The check part of the flag is ignored here; compare it separately.
    """
    p, f, t, fl = (int(x) for x in tokens)
    if not (PIECE_BASE <= p < SQ_BASE and SQ_BASE <= f < FLAG_BASE and SQ_BASE <= t < FLAG_BASE
            and FLAG_BASE <= fl < VOCAB_SIZE):
        return None
    from_sq, to_sq = f - SQ_BASE, t - SQ_BASE
    if board.piece_type_at(from_sq) != p - PIECE_BASE + 1:
        return None
    mt, _ = flag_parts(fl)
    move = chess.Move(from_sq, to_sq, promotion=MT_TO_PROMO.get(mt))
    if move not in board.legal_moves:
        return None
    if move_type_of(board, move) != mt:
        return None
    return move


def encode_game(moves: list[chess.Move], board: chess.Board | None = None) -> np.ndarray:
    """BOS followed by four tokens per move, as uint8."""
    board = board or chess.Board()
    out = [BOS]
    for mv in moves:
        out.extend(encode_move(board, mv))
        board.push(mv)
    return np.asarray(out, dtype=np.uint8)


def decode_game(tokens, board: chess.Board | None = None) -> list[chess.Move]:
    """Inverse of encode_game for a well-formed sequence starting with BOS."""
    board = board or chess.Board()
    assert int(tokens[0]) == BOS
    moves = []
    body = np.asarray(tokens[1:])
    for i in range(0, len(body) - len(body) % 4, 4):
        mv = decode_move(board, body[i:i + 4])
        if mv is None:
            raise ValueError(f"illegal token move at ply {i // 4}: {body[i:i + 4]}")
        moves.append(mv)
        board.push(mv)
    return moves


def move_start(ply: int) -> int:
    """Sequence index of the piece token of `ply` (0-based); BOS is index 0."""
    return 1 + TOKENS_PER_MOVE * ply


def position_slot(pos: np.ndarray) -> np.ndarray:
    """Slot of the token that position `pos` predicts: 0 piece, 1 from, 2 to, 3 flag.

    Position p holds the input token whose next token is at p + 1.
    """
    return np.asarray(pos) % TOKENS_PER_MOVE
