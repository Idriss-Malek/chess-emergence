"""Training batches: games packed into fixed-length rows with per-token document ids.

Seeds: `data_seed` alone fixes the order in which games are drawn, so initialization
and data order can be varied independently (RQ1 seed decomposition).
"""
from __future__ import annotations

import threading
import queue

import numpy as np
import torch

from .lichess import GameStore
from .tokenizer import PAD, TOKENS_PER_MOVE

IGNORE = -100


def game_order(n_games: int, rng: np.random.Generator, weights: np.ndarray | None = None):
    """Endless stream of game indices: shuffled epochs; with integer `weights`, game i
    appears weights[i] times per epoch (used for rule upsampling)."""
    base = np.arange(n_games) if weights is None else np.repeat(np.arange(n_games), weights)
    while True:
        yield from rng.permutation(base)


class Packer:
    """Best-fit packing of variable-length games into rows of length `seq_len`."""

    def __init__(self, store: GameStore, order, seq_len: int, n_open: int = 16):
        self.store, self.order, self.seq_len, self.n_open = store, order, seq_len, n_open
        self.open: list[list[int]] = []  # each: [fill, game ids...]

    def _emit_fullest(self):
        k = max(range(len(self.open)), key=lambda i: self.open[i][0])
        return self.open.pop(k)[1:]

    def rows(self):
        """Yield packed rows as lists of game ids. Each game goes to the open row with the
        least room that still fits it; when none fits and `n_open` rows are open, the
        fullest row is emitted. Rows still open at the end are dropped."""
        lengths = self.store.lengths
        for g in self.order:
            L = min(int(lengths[g]), self.seq_len)
            best, best_left = None, None
            for i, row in enumerate(self.open):
                left = self.seq_len - row[0]
                if left >= L and (best_left is None or left < best_left):
                    best, best_left = i, left
            if best is None:
                if len(self.open) >= self.n_open:
                    yield self._emit_fullest()
                self.open.append([0])
                best = len(self.open) - 1
            self.open[best][0] += L
            self.open[best].append(int(g))


def make_batch(store: GameStore, rows: list[list[int]], seq_len: int):
    """tokens, targets, doc ids and position-in-game arrays of shape (B, seq_len)."""
    B = len(rows)
    tok = np.full((B, seq_len), PAD, dtype=np.int64)
    tgt = np.full((B, seq_len), IGNORE, dtype=np.int64)
    doc = np.full((B, seq_len), -1, dtype=np.int64)
    qpos = np.full((B, seq_len), -1, dtype=np.int64)
    for b, games in enumerate(rows):
        p = 0
        for d, g in enumerate(games):
            seq = store.game(g)[:seq_len]
            L = len(seq)
            tok[b, p:p + L] = seq
            tgt[b, p:p + L - 1] = seq[1:]
            doc[b, p:p + L] = d
            qpos[b, p:p + L] = np.arange(L)
            p += L
    return tok, tgt, doc, qpos


class BatchStream:
    """Background thread producing batches from one or more (store, n_steps) phases."""

    def __init__(self, phases, batch_rows: int, seq_len: int, data_seed: int,
                 weights=None, skip_steps: int = 0, prefetch: int = 8):
        self.q: queue.Queue = queue.Queue(maxsize=prefetch)
        self.args = (phases, batch_rows, seq_len, data_seed, weights, skip_steps)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        phases, B, T, seed, weights, skip = self.args
        step = 0
        for pi, (store, n_steps) in enumerate(phases):
            rng = np.random.default_rng([seed, pi])
            w = weights if pi == len(phases) - 1 else None
            rows = Packer(store, game_order(len(store), rng, w), T).rows()
            for _ in range(n_steps):
                batch_rows = [next(rows) for _ in range(B)]
                if step >= skip:
                    self.q.put(make_batch(store, batch_rows, T))
                step += 1
        self.q.put(None)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            yield item


def oracle_mask(tok: torch.Tensor, doc: torch.Tensor, qpos: torch.Tensor) -> torch.Tensor:
    """(B, T, T) bool: query at a piece token -> to-square tokens of earlier moves by the
    same side with the same piece type, in the same game.

    These keys hold where the pieces of the queried type last arrived, which is the
    information the next (from-square) prediction needs.
    """
    is_piece = (qpos >= 1) & ((qpos - 1) % TOKENS_PER_MOVE == 0)
    is_to = (qpos >= 3) & ((qpos - 3) % TOKENS_PER_MOVE == 0)
    move_q = torch.div(qpos - 1, TOKENS_PER_MOVE, rounding_mode="floor")
    move_k = torch.div(qpos - 3, TOKENS_PER_MOVE, rounding_mode="floor")
    piece_of_to = torch.roll(tok, shifts=2, dims=1)  # token two positions earlier
    m = is_piece[:, :, None] & is_to[:, None, :]
    m &= doc[:, :, None] == doc[:, None, :]
    m &= move_k[:, None, :] < move_q[:, :, None]
    m &= (move_k[:, None, :] % 2) == (move_q[:, :, None] % 2)
    m &= piece_of_to[:, None, :] == tok[:, :, None]
    return m
