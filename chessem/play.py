"""Play with a trained checkpoint: score moves, generate moves and play games.

    from chessem.model import load_model
    from chessem import play
    model = load_model("runs/S_s0/ckpt/step_015260.pt")
    play.top_moves(model, ["e4", "e5", "Nf3"])          # most likely next moves
    play.model_move(model, ["e4", "e5", "Nf3"])         # the move the model plays

A move's probability is the product of the model's probabilities for its four tokens
(piece, from-square, to-square, flag), each predicted with the earlier tokens as context.
`model_move` writes the four tokens greedily, as the full-legal-move skill does; when the
result is not a legal move it falls back to the most likely legal move. Games are limited
to 255 plies, the length of the model's context.
"""
from __future__ import annotations

import chess
import numpy as np
import torch

from . import tokenizer as tk
from .evaluate import _forward, _pad, greedy_moves
from .lichess import MAX_PLIES
from .model import DEVICE


def board_and_tokens(moves, start: chess.Board | None = None):
    """Play `moves` (SAN strings or chess.Move) from the start and return the board and the
    token sequence (BOS plus four tokens per move)."""
    board = start.copy() if start is not None else chess.Board()
    tokens = [tk.BOS]
    for mv in moves:
        if isinstance(mv, str):
            mv = board.parse_san(mv)
        tokens.extend(tk.encode_move(board, mv))
        board.push(mv)
    return board, np.asarray(tokens, dtype=np.int64)


@torch.no_grad()
def move_logprobs(model, tokens, board: chess.Board, device=DEVICE) -> dict:
    """Log-probability of every legal move of `board` after the context `tokens`."""
    legal = list(board.legal_moves)
    if not legal:
        return {}
    seqs = [np.concatenate([tokens, tk.encode_move(board, mv)]) for mv in legal]
    tok, doc = _pad(seqs)
    logp = _forward(model, tok, doc, device).log_softmax(-1)
    T = len(tokens)
    tgt = torch.from_numpy(tok[:, T:T + 4]).to(logp.device)
    lp = logp[:, T - 1:T + 3].gather(-1, tgt[..., None])[..., 0].sum(-1).cpu().numpy()
    return dict(zip(legal, lp.tolist()))


def top_moves(model, moves, k: int = 5, device=DEVICE):
    """The k most likely legal next moves as (SAN, probability) pairs."""
    board, tokens = board_and_tokens(moves)
    lp = move_logprobs(model, tokens, board, device)
    best = sorted(lp.items(), key=lambda kv: -kv[1])[:k]
    return [(board.san(mv), float(np.exp(v))) for mv, v in best]


@torch.no_grad()
def next_token_probs(model, tokens, device=DEVICE) -> np.ndarray:
    """Probabilities over the vocabulary for the token after `tokens`."""
    tok, doc = _pad([np.asarray(tokens, dtype=np.int64)])
    return _forward(model, tok, doc, device)[0, -1].softmax(-1).cpu().numpy()


def square_probs(model, tokens, device=DEVICE) -> dict:
    """Probability of each square when the next token is a square (from- or to-square)."""
    p = next_token_probs(model, tokens, device)
    return {chess.square_name(s): float(p[tk.SQ_BASE + s]) for s in chess.SQUARES}


def model_move(model, moves, device=DEVICE, legal_only: bool = True, temperature: float = 0.0):
    """The model's move after `moves`, as (chess.Move, raw_was_legal).

    temperature 0 writes the four tokens greedily; if they do not form a legal move and
    `legal_only` is set, the most likely legal move is played instead (raw_was_legal is
    then False). With temperature > 0 a legal move is sampled from the move probabilities.
    """
    board, tokens = board_and_tokens(moves)
    if temperature > 0:
        lp = move_logprobs(model, tokens, board, device)
        mvs = list(lp)
        w = np.exp((np.array([lp[m] for m in mvs]) - max(lp.values())) / temperature)
        return mvs[int(np.random.default_rng().choice(len(mvs), p=w / w.sum()))], True
    raw = tk.decode_move(board, greedy_moves(model, [tokens], device, 1 << 16)[0])
    if raw is not None or not legal_only:
        return raw, raw is not None
    lp = move_logprobs(model, tokens, board, device)
    return max(lp, key=lp.get), False


def self_play(model, n_plies: int = 40, opening=(), device=DEVICE, temperature: float = 0.0):
    """Let the model play both sides; returns the SAN moves and how many of the model's
    greedy moves were illegal (and replaced by its best legal move)."""
    board, _ = board_and_tokens(opening)
    moves, illegal = list(opening), 0
    while len(moves) < min(n_plies, MAX_PLIES) and not board.is_game_over():
        mv, ok = model_move(model, moves, device, temperature=temperature)
        illegal += not ok
        moves.append(board.san(mv))
        board.push(mv)
    return moves, illegal


def play_against(model, color: str = "white", device=DEVICE, show=None):
    """Play a game against the model in a notebook or terminal. Enter moves in SAN (e4,
    Nf3, O-O); 'undo' takes back your last move, 'quit' stops. `show(board)` displays the
    board after each model move (default: print it as text)."""
    show = show or (lambda b: print(b, "\n"))
    me = chess.WHITE if color.startswith("w") else chess.BLACK
    board, moves = chess.Board(), []
    while not board.is_game_over() and len(moves) < MAX_PLIES:
        if board.turn == me:
            text = input(f"your move ({'white' if me else 'black'}): ").strip()
            if text == "quit":
                break
            if text == "undo" and len(moves) >= 2:
                for _ in range(2):
                    board.pop()
                    moves.pop()
                show(board)
                continue
            try:
                mv = board.parse_san(text)
            except ValueError:
                print("not a legal move here; legal moves:",
                      ", ".join(board.san(m) for m in board.legal_moves))
                continue
        else:
            mv, ok = model_move(model, moves, device)
            print(f"model plays {board.san(mv)}" + ("" if ok else " (its first choice was illegal)"))
        moves.append(board.san(mv))
        board.push(mv)
        if board.turn == me or board.is_game_over():
            show(board)
    print("result:", board.result(claim_draw=True), "| moves:", " ".join(moves))
    return moves
