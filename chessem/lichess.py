"""Stream, filter and tokenize Lichess standard games.

Stage 1 (`stream_filter`) reads the monthly .pgn.zst over HTTP through `curl | zstd`,
keeps rated blitz and rapid games whose players are both rated 800-3000, caps each
200-point bin of mean Elo so the rating mix is closer to uniform, and writes one game
per line to text shards. Stage 2 (`tokenize_shards`) parses the SAN moves with
python-chess in parallel and writes the token stream, offsets and per-game metadata.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np
import pandas as pd

from . import tokenizer as tk

ELO_MIN, ELO_MAX, ELO_BIN = 800, 3000, 200
N_ELO_BINS = (ELO_MAX - ELO_MIN) // ELO_BIN
KEEP_EVENTS = ("Rated Blitz game", "Rated Rapid game")
DROP_TERMINATIONS = ("Abandoned", "Rules infraction", "Unterminated")
MIN_PLIES = 10
MAX_PLIES = 255  # 1 + 4 * 255 = 1021 tokens, fits a 1024-token context

_COMMENT = re.compile(r"\{[^}]*\}")
_MOVE_NUM = re.compile(r"\d+\.(\.\.)?")
_ANNOT = re.compile(r"[!?]+")
_RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}

META_FIELDS = ("site", "white_elo", "black_elo", "event", "time_control", "result", "termination")


def _clean_movetext(text: str) -> str:
    text = _COMMENT.sub(" ", text)
    text = _MOVE_NUM.sub(" ", text)
    text = _ANNOT.sub("", text)
    return " ".join(tok for tok in text.split() if tok not in _RESULTS)


def _elo_bin(white: int, black: int) -> int | None:
    if not (ELO_MIN <= white < ELO_MAX and ELO_MIN <= black < ELO_MAX):
        return None
    return int(((white + black) / 2 - ELO_MIN) // ELO_BIN)


_HEADER = re.compile(rb'\[(\w+) "([^"]*)"\]')


def _iter_pgn(raw, block_size: int = 1 << 25):
    """Yield (headers, movetext) pairs from a binary PGN stream.

    Splits large blocks at game boundaries instead of looping over lines, which is
    about 20x faster than line-by-line parsing in Python.
    """
    buf = b""
    while True:
        chunk = raw.read(block_size)
        if not chunk:
            break
        buf += chunk
        games = buf.split(b"\n[Event ")
        buf = games.pop()  # possibly incomplete
        for g in games:
            yield _split_game(g)
    if buf.strip():
        yield _split_game(buf)


def _split_game(g: bytes):
    if not g.startswith(b"[Event "):
        g = b"[Event " + g
    head, _, moves = g.partition(b"\n\n")
    headers = {k.decode(): v.decode("utf-8", "replace") for k, v in _HEADER.findall(head)}
    return headers, moves.decode("utf-8", "replace").replace("\n", " ")


def stream_filter(url: str, out_dir: Path, target_games: int, bin_cap_frac: float,
                  max_streamed: int, shard_size: int = 200_000) -> dict:
    """Stage 1: stream `url` (HTTP or a local, possibly truncated .zst file) and write
    filtered games to text shards in `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = int(bin_cap_frac * target_games)
    counts = [0] * N_ELO_BINS
    cmd = f"curl -sL --retry 5 {url} | zstd -dc" if url.startswith("http") else f"zstd -dc {url}"
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            bufsize=1 << 24)
    stream = proc.stdout
    streamed = kept = shard_idx = 0
    shard = open(out_dir / f"raw_{shard_idx:04d}.tsv", "w")
    stats = {"event": 0, "elo": 0, "termination": 0, "bin_full": 0}
    for headers, movetext in _iter_pgn(stream):
        streamed += 1
        if streamed % 1_000_000 == 0:
            print(f"streamed {streamed:,} kept {kept:,} bins {counts}", flush=True)
        if streamed >= max_streamed or kept >= target_games:
            break
        if headers.get("Event", "") not in KEEP_EVENTS:
            stats["event"] += 1
            continue
        if headers.get("Termination", "") in DROP_TERMINATIONS:
            stats["termination"] += 1
            continue
        try:
            b = _elo_bin(int(headers["WhiteElo"]), int(headers["BlackElo"]))
        except (KeyError, ValueError):
            b = None
        if b is None:
            stats["elo"] += 1
            continue
        if counts[b] >= cap:
            stats["bin_full"] += 1
            continue
        moves = movetext.replace("\t", " ")
        counts[b] += 1
        kept += 1
        site = headers.get("Site", "").rsplit("/", 1)[-1]
        fields = [site, headers["WhiteElo"], headers["BlackElo"], headers["Event"],
                  headers.get("TimeControl", ""), headers.get("Result", ""),
                  headers.get("Termination", ""), moves]
        shard.write("\t".join(fields) + "\n")
        if kept % shard_size == 0:
            shard.close()
            shard_idx += 1
            shard = open(out_dir / f"raw_{shard_idx:04d}.tsv", "w")
    shard.close()
    proc.kill()
    summary = {"url": url, "streamed": streamed, "kept": kept, "bin_counts": counts,
               "bin_cap": cap, "rejected": stats}
    (out_dir / "stream_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def parse_movetext(movetext: str):
    """Tokens and rule statistics for one game, or None if a move fails to parse."""
    board = chess.Board()
    tokens = [tk.BOS]
    st = dict(n_ep_capture=0, n_ep_available=0, n_castle=0, n_promotion=0, n_check=0,
              n_rights_lost_by_move=0, mate=0)
    for ply, san in enumerate(movetext.split()):
        if ply >= MAX_PLIES:
            break
        try:
            move = board.parse_san(san)
        except ValueError:
            return None
        check = tk.CS_MATE if san.endswith("#") else tk.CS_CHECK if san.endswith("+") else tk.CS_NONE
        mt = tk.move_type_of(board, move)
        tokens.extend((tk.piece_token(board.piece_type_at(move.from_square)),
                       tk.square_token(move.from_square), tk.square_token(move.to_square),
                       tk.flag_token(mt, check)))
        st["n_ep_capture"] += mt == tk.MT_EP
        st["n_castle"] += mt == tk.MT_CASTLE
        st["n_promotion"] += move.promotion is not None
        st["n_check"] += check != tk.CS_NONE
        st["mate"] = int(check == tk.CS_MATE)
        mover = board.turn
        rights_before = board.has_castling_rights(mover)
        board.push(move)
        if rights_before and not board.has_castling_rights(mover) and mt != tk.MT_CASTLE:
            st["n_rights_lost_by_move"] += 1
        if board.ep_square is not None and board.has_legal_en_passant():
            st["n_ep_available"] += 1
    return np.asarray(tokens, dtype=np.uint8), st


def _tokenize_shard(path: str) -> str:
    rows, toks = [], []
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(META_FIELDS) + 1:
                continue
            parsed = parse_movetext(_clean_movetext(parts[-1]))
            if parsed is None:
                continue
            arr, st = parsed
            if (len(arr) - 1) // 4 < MIN_PLIES:
                continue
            row = dict(zip(META_FIELDS, parts[:-1]))
            row.update(st, n_plies=(len(arr) - 1) // 4)
            rows.append(row)
            toks.append(arr)
    out = path.replace("raw_", "tok_").replace(".tsv", ".npz")
    lengths = np.array([len(t) for t in toks], dtype=np.int64)
    np.savez(out, tokens=np.concatenate(toks) if toks else np.zeros(0, np.uint8), lengths=lengths)
    pd.DataFrame(rows).to_parquet(out.replace(".npz", ".parquet"))
    return out


def split_of(site: str, test_per_mille: int = 6, val_per_mille: int = 3) -> str:
    """Deterministic split by hashing the Lichess game id."""
    h = int(hashlib.md5(site.encode()).hexdigest(), 16) % 1000
    if h < test_per_mille:
        return "test"
    if h < test_per_mille + val_per_mille:
        return "val"
    return "train"


def tokenize_shards(work_dir: Path, out_dir: Path, workers: int, test_per_mille: int = 6,
                    val_per_mille: int = 3) -> dict:
    """Stage 2: tokenize all raw shards, then write train/val/test splits to `out_dir`."""
    shards = sorted(str(p) for p in work_dir.glob("raw_*.tsv"))
    with Pool(workers) as pool:
        outs = pool.map(_tokenize_shard, shards, chunksize=1)
    metas, tok_list, len_list = [], [], []
    for out in outs:
        z = np.load(out)
        tok_list.append(z["tokens"])
        len_list.append(z["lengths"])
        metas.append(pd.read_parquet(out.replace(".npz", ".parquet")))
    meta = pd.concat(metas, ignore_index=True)
    tokens = np.concatenate(tok_list)
    lengths = np.concatenate(len_list)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    meta["split"] = [split_of(s, test_per_mille, val_per_mille) for s in meta["site"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in ("train", "val", "test"):
        idx = np.flatnonzero(meta["split"].values == split)
        write_split(out_dir / split, tokens, offsets, idx, meta.iloc[idx].reset_index(drop=True))
        summary[split] = {"games": int(len(idx)), "tokens": int(lengths[idx].sum())}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def write_split(prefix: Path, tokens, offsets, idx, meta: pd.DataFrame) -> None:
    """Write games `idx` of a token array to <prefix>.bin, <prefix>_offsets.npy and
    <prefix>_meta.parquet."""
    lengths = offsets[idx + 1] - offsets[idx]
    new_offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    out = np.empty(int(new_offsets[-1]), dtype=np.uint8)
    for k, i in enumerate(idx):
        out[new_offsets[k]:new_offsets[k + 1]] = tokens[offsets[i]:offsets[i + 1]]
    prefix.parent.mkdir(parents=True, exist_ok=True)
    out.tofile(f"{prefix}.bin")
    np.save(f"{prefix}_offsets.npy", new_offsets)
    meta.to_parquet(f"{prefix}_meta.parquet")


class GameStore:
    """Read-only access to a tokenized split: tokens (memmap), offsets and metadata."""

    def __init__(self, prefix: str | os.PathLike):
        prefix = str(prefix)
        self.tokens = np.memmap(f"{prefix}.bin", dtype=np.uint8, mode="r")
        self.offsets = np.load(f"{prefix}_offsets.npy")
        meta_path = f"{prefix}_meta.parquet"
        self.meta = pd.read_parquet(meta_path) if os.path.exists(meta_path) else None

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @property
    def lengths(self) -> np.ndarray:
        """Number of tokens in each game."""
        return np.diff(self.offsets)

    def game(self, i: int) -> np.ndarray:
        """Tokens of game `i`."""
        return np.asarray(self.tokens[self.offsets[i]:self.offsets[i + 1]])
