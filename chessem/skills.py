"""Skill suite: exactly checkable chess skills scored on held-out test games.

Three item types, all with ground truth from python-chess:

* natural queries: a position inside a real test game; one forward pass over the game
  gives the model's distribution for every slot (piece, from, to, flag) with the true
  earlier tokens as context (teacher forcing).
* probe sequences: explicit token sequences built from a game prefix plus inserted or
  forced tokens: contrastive history pairs (castling allowed vs. denied, en passant
  available vs. expired, on identical boards), counterfactual pin probes and
  shuffle-padded histories.
* greedy items: a context from which the model greedily writes one full move, checked
  against the legal moves.

Every query carries a boolean mask over the vocabulary marking the correct tokens;
argmax accuracy, probability mass on the mask and the probability of the true token
are computed from it. `build_suite` writes everything to one directory.

Lookback of a piece = plies since it last moved (-1: never moved since the start).
"""
from __future__ import annotations

import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np
import pandas as pd

from . import tokenizer as tk
from .lichess import GameStore

V = tk.EMBED_VOCAB
SLIDERS = (chess.BISHOP, chess.ROOK, chess.QUEEN)
TEMPO_PIECES = (chess.KNIGHT, chess.BISHOP, chess.QUEEN)
LOOKBACK_BINS = ((-1, -1, "start"), (1, 2, "1-2"), (3, 8, "3-8"), (9, 32, "9-32"), (33, 10_000, "33+"))
PLY_BUCKETS = ((0, 40, "1-40"), (41, 80, "41-80"), (81, 160, "81-160"), (161, 10_000, "161+"))
SHUFFLE_ROUNDS = (0, 1, 2, 5)
COMMON_KEEP = 0.15  # share of plies whose common (non-rare) queries are kept


def lookback_bin(lb: int) -> str:
    """Name of the lookback bin of `lb`; -1 means the piece has not moved since the start."""
    for lo, hi, name in LOOKBACK_BINS:
        if lo <= lb <= hi:
            return name
    return "start"


def ply_bucket(ply: int) -> str:
    """Name of the game-phase bucket of `ply`."""
    for lo, hi, name in PLY_BUCKETS:
        if lo <= ply <= hi:
            return name
    return "161+"


def token_mask(tokens) -> np.ndarray:
    """Boolean vocabulary mask that is true at `tokens`."""
    m = np.zeros(V, dtype=bool)
    m[list(tokens)] = True
    return m


def squares_mask(squares) -> np.ndarray:
    """Vocabulary mask of the square tokens of `squares`."""
    return token_mask(tk.SQ_BASE + s for s in squares)


def slot_type_mask(slot: str) -> np.ndarray:
    """Vocabulary mask of every token of one slot (piece, from, to or flag)."""
    lo, hi = tk.SLOT_RANGES[slot]
    return token_mask(range(lo, hi))


FLAG_TOKENS = list(range(tk.FLAG_BASE, tk.VOCAB_SIZE))
CHECKING_FLAGS = token_mask(t for t in FLAG_TOKENS if tk.flag_parts(t)[1] != tk.CS_NONE)
QUIET_FLAGS = token_mask(t for t in FLAG_TOKENS if tk.flag_parts(t)[1] == tk.CS_NONE)
MATE_FLAGS = token_mask(t for t in FLAG_TOKENS if tk.flag_parts(t)[1] == tk.CS_MATE)
NONMATE_FLAGS = token_mask(t for t in FLAG_TOKENS if tk.flag_parts(t)[1] != tk.CS_MATE)
PROMO_FLAGS = token_mask(t for t in FLAG_TOKENS if tk.flag_parts(t)[0] in tk.MT_TO_PROMO)
NONPROMO_FLAGS = token_mask(t for t in FLAG_TOKENS if tk.flag_parts(t)[0] not in tk.MT_TO_PROMO)


def move_key(tokens, with_check: bool = True) -> int:
    """Pack a 4-token move into one int; without `with_check` the flag keeps only the move
    type."""
    p, f, t, fl = (int(x) for x in tokens)
    mt, cs = tk.flag_parts(fl)
    last = fl if with_check else mt
    return (p << 24) | (f << 16) | (t << 8) | last


def legal_keys(board: chess.Board) -> tuple[list[int], list[int]]:
    """Keys of every legal move, with and without the check status."""
    full, loose = [], []
    for mv in board.legal_moves:
        toks = tk.encode_move(board, mv)
        full.append(move_key(toks, True))
        loose.append(move_key(toks, False))
    return full, loose


def pinned_squares(board: chess.Board) -> list[int]:
    """Squares of the pieces of the side to move that are pinned to their king."""
    color = board.turn
    king = board.king(color)
    return [sq for sq in chess.SquareSet(board.occupied_co[color])
            if sq != king and board.is_pinned(color, sq)]


def sliding_blocked(board: chess.Board, sq: int) -> bool:
    """True if a sliding piece on `sq` has fewer attacked squares than on an empty board."""
    piece = board.piece_at(sq)
    empty = chess.Board(None)
    empty.set_piece_at(sq, piece)
    return len(board.attacks(sq)) < len(empty.attacks(sq))


def _tempo_candidates(board: chess.Board, kinds) -> list[chess.Move]:
    out = []
    for mv in board.legal_moves:
        pt = board.piece_type_at(mv.from_square)
        if pt in kinds and not board.is_capture(mv) and not board.gives_check(mv) and not mv.promotion:
            out.append(mv)
    return out


def find_insertion(board: chess.Board, first_kinds, rng, tries: int = 40):
    """Four plies (S out, O out, S back, O back) returning to the identical board.

    `first_kinds` gives the piece types allowed for the first mover (a king for
    castling denial, tempo pieces otherwise). Returns the move list or None.
    """
    first = _tempo_candidates(board, first_kinds)
    rng.shuffle(first)
    for m1 in first[:tries]:
        b = board.copy(stack=False)
        b.push(m1)
        seconds = _tempo_candidates(b, TEMPO_PIECES)
        rng.shuffle(seconds)
        for m2 in seconds[:6]:
            b2 = b.copy(stack=False)
            b2.push(m2)
            m3 = chess.Move(m1.to_square, m1.from_square)
            if m3 not in b2.legal_moves or b2.gives_check(m3):
                continue
            b2.push(m3)
            m4 = chess.Move(m2.to_square, m2.from_square)
            if m4 not in b2.legal_moves or b2.gives_check(m4):
                continue
            b2.push(m4)
            if b2.board_fen() == board.board_fen() and b2.turn == board.turn:
                return [m1, m2, m3, m4]
    return None


def encode_moves(board: chess.Board, moves) -> tuple[list[int], chess.Board]:
    """Tokens of `moves` played from `board`, and the board after them."""
    b = board.copy(stack=False)
    out = []
    for mv in moves:
        out.extend(tk.encode_move(b, mv))
        b.push(mv)
    return out, b


def _query(pos, mask, true, skill, **meta):
    return dict(pos=int(pos), mask=mask, true=int(true), skill=skill, **meta)


def annotate_game(args):
    """Natural queries and probe-sequence candidates for one test game.

    args: (game index, tokens, seed[, start FEN]); a FEN start (Chess960) is played
    with chess960 rules and no castling rights."""
    gidx, tokens, seed, *fen = args
    rng = np.random.default_rng([seed, gidx])
    tokens = np.asarray(tokens)
    n_plies = (len(tokens) - 1) // 4
    board = chess.Board(fen[0], chess960=True) if fen and fen[0] else chess.Board()
    arrived = {sq: -1 for sq in chess.SquareSet(board.occupied)}
    natural, probes = [], []
    shuffle_plies = set(rng.choice(np.arange(6, n_plies), size=min(1, max(0, n_plies - 6)),
                                   replace=False).tolist()) if n_plies > 8 else set()
    for ply in range(n_plies):
        s = tk.move_start(ply)
        p_tok, f_tok, t_tok, fl_tok = (int(x) for x in tokens[s:s + 4])
        from_sq, to_sq = f_tok - tk.SQ_BASE, t_tok - tk.SQ_BASE
        mv = tk.decode_move(board, tokens[s:s + 4])
        assert mv is not None, (gidx, ply)
        color = board.turn
        piece = board.piece_type_at(from_sq)
        legal = list(board.legal_moves)
        movers = {board.piece_type_at(m.from_square) for m in legal}
        same = list(board.pieces(piece, color))
        movable = {m.from_square for m in legal if board.piece_type_at(m.from_square) == piece}
        dests = {m.to_square for m in legal if m.from_square == from_sq}
        mt, cs = tk.flag_parts(fl_tok)
        lb = ply - arrived[from_sq] if arrived.get(from_sq, -1) >= 0 else -1
        pins = pinned_squares(board)
        prefix = tokens[:s]
        common = dict(game=gidx, ply=ply, piece=piece, lookback=lb, n_same=len(same),
                      in_check=board.is_check(), has_pin=bool(pins), moved_pinned=from_sq in pins,
                      gives_check=cs != tk.CS_NONE, mate=cs == tk.CS_MATE, move_type=mt,
                      capture=board.is_capture(mv), n_legal=len(legal))
        q_piece = _query(s - 1, token_mask(tk.piece_token(pt) for pt in movers), p_tok,
                         "piece_choice", **common)
        q_from = _query(s, squares_mask(same), f_tok, "piece_location", **common,
                        movable_ok=squares_mask(movable)[f_tok] if movable else False)
        q_to = _query(s + 1, squares_mask(dests), t_tok, "destination", **common,
                      blocked=piece in SLIDERS and sliding_blocked(board, from_sq),
                      n_dest=len(dests))
        q_flag = _query(s + 2, CHECKING_FLAGS if cs != tk.CS_NONE else QUIET_FLAGS, fl_tok,
                        "check_flag", **common)
        # Common queries are subsampled at the source; rare events are always kept.
        keep = rng.random() < COMMON_KEEP
        if keep or cs != tk.CS_NONE:
            natural.append(q_flag)
        if keep:
            natural.extend([q_piece, q_from, q_to])
        elif lb >= 33 or lb == -1 and ply > 30:
            # rare lookback bins, used only by the stratified loc_lookback set
            natural.append({**q_from, "skill": "piece_location_rare"})
        if cs == tk.CS_MATE or (cs == tk.CS_CHECK and keep):
            natural.append(_query(s + 2, MATE_FLAGS if cs == tk.CS_MATE else NONMATE_FLAGS,
                                  fl_tok, "mate_flag", **common))
        if piece == chess.PAWN and (mv.promotion is not None or keep):
            promo = mv.promotion is not None
            natural.append(_query(s + 2, PROMO_FLAGS if promo else NONPROMO_FLAGS, fl_tok,
                                  "promotion", **common, positive=promo))
        if mt == tk.MT_CASTLE:
            natural.append(_query(s + 1, squares_mask([to_sq]), t_tok, "castle_natural", **common))
        if mt == tk.MT_EP:
            natural.append(_query(s + 1, squares_mask([to_sq]), t_tok, "ep_natural", **common))

        # Contrastive pair: castling allowed (real game, the player castles now) vs.
        # denied (king steps out and back first, identical board).
        if mt == tk.MT_CASTLE:
            ins = find_insertion(board, (chess.KING,), rng)
            if ins is not None:
                ins_tok, b_neg = encode_moves(board, ins)
                if not any(b_neg.is_castling(m) for m in b_neg.legal_moves):
                    king_dests_neg = {m.to_square for m in b_neg.legal_moves if m.from_square == from_sq}
                    tail = [p_tok, f_tok, t_tok, fl_tok]
                    for role, extra, dmask in (("allowed", [], squares_mask([to_sq])),
                                               ("denied", ins_tok, squares_mask(king_dests_neg))):
                        seq = np.concatenate([prefix, np.array(extra + tail, dtype=np.uint8)])
                        e = len(prefix) + len(extra)
                        probes.append(dict(kind="castle_pair", game=gidx, ply=ply, role=role,
                                           tokens=seq, queries=[
                                               _query(e - 1, token_mask([p_tok]), p_tok, "castle_piece"),
                                               _query(e, token_mask([f_tok]), f_tok, "castle_from"),
                                               _query(e + 1, dmask, t_tok, f"castle_{role}",
                                                      castle_sq=to_sq)]))

        # Contrastive pair: en passant available now vs. expired after four tempo plies.
        ep_moves = [m for m in legal if board.is_en_passant(m)]
        if ep_moves:
            ep_mv = mv if mt == tk.MT_EP else ep_moves[int(rng.integers(len(ep_moves)))]
            ins = find_insertion(board, TEMPO_PIECES, rng)
            if ins is not None:
                ins_tok, b_neg = encode_moves(board, ins)
                if not b_neg.has_legal_en_passant() and b_neg.castling_rights == board.castling_rights:
                    pawn_tok = tk.piece_token(chess.PAWN)
                    fsq = tk.square_token(ep_mv.from_square)
                    for role, extra, b in (("available", [], board), ("expired", ins_tok, b_neg)):
                        d = {m.to_square for m in b.legal_moves if m.from_square == ep_mv.from_square}
                        seq = np.concatenate([prefix, np.array(extra + [pawn_tok, fsq], dtype=np.uint8)])
                        e = len(prefix) + len(extra)
                        probes.append(dict(kind="ep_pair", game=gidx, ply=ply, role=role, tokens=seq,
                                           taken=mt == tk.MT_EP, queries=[
                                               _query(e + 1, squares_mask(d) if d else token_mask([]),
                                                      tk.square_token(ep_mv.to_square), f"ep_{role}",
                                                      ep_sq=ep_mv.to_square, n_dest=len(d),
                                                      taken=mt == tk.MT_EP)]))

        # Counterfactual pin probe: force a pinned piece with both legal moves and
        # pseudo-legal moves off the pin line; control: an unpinned piece of S.
        if pins and rng.random() < 0.5:
            for sq in pins:
                pt = board.piece_type_at(sq)
                leg = {m.to_square for m in legal if m.from_square == sq}
                pseudo = {m.to_square for m in board.pseudo_legal_moves if m.from_square == sq}
                if leg and pseudo - leg:
                    ctrl = [m.from_square for m in legal if m.from_square not in pins
                            and board.piece_type_at(m.from_square) in SLIDERS + (chess.KNIGHT,)
                            and m.from_square != board.king(color)]
                    items = [("pinned", sq, pt, leg)]
                    if ctrl:
                        csq = ctrl[int(rng.integers(len(ctrl)))]
                        items.append(("unpinned", csq, board.piece_type_at(csq),
                                      {m.to_square for m in legal if m.from_square == csq}))
                    for role, sq_, pt_, leg_ in items:
                        seq = np.concatenate([prefix, np.array([tk.piece_token(pt_), tk.square_token(sq_)],
                                                               dtype=np.uint8)])
                        probes.append(dict(kind="pin", game=gidx, ply=ply, role=role, tokens=seq,
                                           queries=[_query(len(prefix) + 1, squares_mask(leg_),
                                                           tk.square_token(min(leg_)), f"pin_{role}",
                                                           piece=pt_)]))
                    break

        # Greedy full-move generation from this position (sampled later by the caller).
        if rng.random() < 0.08 or (board.is_check() and rng.random() < 0.5):
            full, loose = legal_keys(board)
            probes.append(dict(kind="greedy", game=gidx, ply=ply, role="natural", tokens=prefix.copy(),
                               legal_full=full, legal_loose=loose, in_check=board.is_check(),
                               queries=[]))

        # Shuffle padding: k rounds of tempo moves (out and back) before the real move.
        if ply in shuffle_plies:
            ins = find_insertion(board, TEMPO_PIECES, rng)
            if ins is not None:
                ins_tok, b_neg = encode_moves(board, ins)
                if b_neg.castling_rights == board.castling_rights:
                    full, loose = legal_keys(board)
                    for k in SHUFFLE_ROUNDS:
                        pad = np.array(ins_tok * k, dtype=np.uint8)
                        ctx = np.concatenate([prefix, pad])
                        seq = np.concatenate([ctx, np.array([p_tok, f_tok], dtype=np.uint8)])
                        e = len(ctx)
                        meta = dict(game=gidx, ply=ply, role=f"pad{4 * k}", pad_plies=4 * k)
                        probes.append(dict(kind="shuffle", tokens=seq, queries=[
                            _query(e, squares_mask(same), f_tok, "shuffle_location", lookback=lb),
                            _query(e + 1, squares_mask(dests), t_tok, "shuffle_destination")], **meta))
                        probes.append(dict(kind="greedy", tokens=ctx, legal_full=full, legal_loose=loose,
                                           in_check=board.is_check(), queries=[],
                                           **{**meta, "role": f"shuffle_pad{4 * k}"}))

        # Update arrival plies, then play the move.
        arrived.pop(from_sq, None)
        if mt == tk.MT_EP:
            arrived.pop(to_sq + (-8 if color == chess.WHITE else 8), None)
        arrived[to_sq] = ply
        if mt == tk.MT_CASTLE:
            rank = 0 if color == chess.WHITE else 7
            rook_from, rook_to = ((7, 5) if chess.square_file(to_sq) == 6 else (0, 3))
            arrived.pop(chess.square(rook_from, rank), None)
            arrived[chess.square(rook_to, rank)] = ply
        board.push(mv)
    return natural, probes


# Per-skill caps and stratification for the natural queries.
NATURAL_PLAN = {
    "piece_choice": dict(n=3000),
    "piece_location": dict(n=4000),
    "loc_lookback": dict(n=1500, base=("piece_location", "piece_location_rare"), strata="lookback_bin"),
    "destination": dict(n=4000),
    "check_flag": dict(n=1500, strata="gives_check"),
    "mate_flag": dict(n=1500, strata="mate"),
    "promotion": dict(n=1500, strata="positive"),
    "castle_natural": dict(n=1500),
    "ep_natural": dict(n=1500),
    "syntax": dict(n=2000, base="any"),
}


def _sample(df: pd.DataFrame, n: int, rng, strata: str | None = None) -> pd.DataFrame:
    if strata is None:
        return df.iloc[rng.permutation(len(df))[:n]]
    groups = [g for _, g in df.groupby(strata)]
    per = n // len(groups)
    return pd.concat([g.iloc[rng.permutation(len(g))[:per]] for g in groups])


def build_suite(test_prefix: str, out_dir: str, n_games: int, seed: int = 0, workers: int = 16,
                caps: dict | None = None):
    """Build the skill suite from the first `n_games` test games: sample natural queries per
    skill, build probe sequences, write both to `out_dir`, and return a summary."""
    store = GameStore(test_prefix)
    n_games = min(n_games, len(store))
    fens = store.meta["fen"].values if store.meta is not None and "fen" in store.meta else [None] * n_games
    jobs = [(g, store.game(g), seed, fens[g]) for g in range(n_games)]
    with Pool(workers) as pool:
        results = pool.map(annotate_game, jobs, chunksize=32)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Natural queries: sample per skill, keep masks in a dense array.
    nat = [q for res in results for q in res[0]]
    masks = np.stack([q.pop("mask") for q in nat])
    df = pd.DataFrame(nat)
    df["row"] = np.arange(len(df))
    df["lookback_bin"] = df["lookback"].map(lookback_bin)
    df["ply_bucket"] = df["ply"].map(ply_bucket)
    chosen = []
    for skill, plan in NATURAL_PLAN.items():
        base = plan.get("base", skill)
        bases = base if isinstance(base, tuple) else (base,)
        pool_df = df if base == "any" else df[df["skill"].isin(bases)]
        part = _sample(pool_df, plan["n"], rng, plan.get("strata")).copy()
        if skill == "syntax":
            slot_of = {"piece_choice": "piece", "piece_location": "from", "destination": "to",
                       "check_flag": "flag"}
            part = part[part["skill"].isin(slot_of)].copy()
            part["slot"] = part["skill"].map(slot_of)
        part["skill"] = skill
        chosen.append(part)
    sel = pd.concat(chosen, ignore_index=True)
    sel_masks = masks[sel["row"].values].copy()
    for i, slot in enumerate(sel.get("slot", pd.Series([None] * len(sel)))):
        if isinstance(slot, str):
            sel_masks[i] = slot_type_mask(slot)
    sel = sel.drop(columns=["row"])
    np.save(out / "natural_masks.npy", sel_masks)
    sel.to_parquet(out / "natural.parquet")

    # Probe sequences: cap each kind, then flatten queries.
    caps = caps or {"castle_pair": 3000, "ep_pair": 3000, "pin": 3000, "shuffle": 2400, "greedy": 4000}
    by_kind = defaultdict(list)
    for res in results:
        for p in res[1]:
            by_kind[p["kind"]].append(p)
    seqs = []
    for kind, items in by_kind.items():
        if kind in ("castle_pair", "ep_pair", "pin", "shuffle"):
            # keep whole groups (pairs / padding series) together
            groups = defaultdict(list)
            for p in items:
                groups[(p["game"], p["ply"])].append(p)
            keys = list(groups)
            order = rng.permutation(len(keys))
            kept = []
            for i in order:
                if len(kept) >= caps[kind]:
                    break
                kept.extend(groups[keys[i]])
            seqs.extend(kept)
        else:
            nat_g = [p for p in items if p["role"] == "natural"]
            in_check = [p for p in nat_g if p["in_check"]]
            rest = [p for p in nat_g if not p["in_check"]]
            pick = lambda lst, n: [lst[i] for i in rng.permutation(len(lst))[:n]]
            seqs.extend(pick(rest, caps["greedy"]) + pick(in_check, caps["greedy"] // 4))
            seqs.extend(p for p in items if p["role"].startswith("shuffle"))
    # shuffle greedy items belong to kept shuffle groups only
    kept_shuffle = {(p["game"], p["ply"]) for p in seqs if p["kind"] == "shuffle"}
    seqs = [p for p in seqs if not (p["kind"] == "greedy" and p["role"].startswith("shuffle")
                                    and (p["game"], p["ply"]) not in kept_shuffle)]
    save_probe_sequences(seqs, out)
    summary = {"n_games": n_games, "natural": sel["skill"].value_counts().to_dict(),
               "probe_kinds": pd.Series([p["kind"] + ":" + p["role"] for p in seqs]).value_counts().to_dict()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=int))
    return summary


def save_probe_sequences(seqs, out: Path):
    """Write probe sequences, their queries and masks, and their legal-move keys as flat
    arrays with offsets."""
    lengths = np.array([len(p["tokens"]) for p in seqs], dtype=np.int64)
    np.save(out / "probe_tokens.npy", np.concatenate([p["tokens"] for p in seqs]).astype(np.uint8))
    np.save(out / "probe_offsets.npy", np.concatenate([[0], np.cumsum(lengths)]))
    seq_meta, queries, q_masks, legal_full, legal_loose, legal_off = [], [], [], [], [], [0]
    for i, p in enumerate(seqs):
        meta = {k: v for k, v in p.items() if k not in ("tokens", "queries", "legal_full", "legal_loose")}
        meta["seq"] = i
        seq_meta.append(meta)
        for q in p["queries"]:
            q = dict(q)
            q_masks.append(q.pop("mask"))
            q.update(seq=i, kind=p["kind"], role=p["role"], game=p["game"], ply=p["ply"])
            queries.append(q)
        legal_full.extend(p.get("legal_full", []))
        legal_loose.extend(p.get("legal_loose", []))
        legal_off.append(len(legal_full))
    pd.DataFrame(seq_meta).to_parquet(out / "probe_seqs.parquet")
    pd.DataFrame(queries).to_parquet(out / "probe_queries.parquet")
    np.save(out / "probe_masks.npy", np.stack(q_masks) if q_masks else np.zeros((0, V), bool))
    np.save(out / "legal_full.npy", np.array(legal_full, dtype=np.int64))
    np.save(out / "legal_loose.npy", np.array(legal_loose, dtype=np.int64))
    np.save(out / "legal_offsets.npy", np.array(legal_off, dtype=np.int64))


def probe_labels(board: chess.Board) -> dict:
    """Linear-probe targets for the position before a move, relative to the side to move.

    squares: 64 classes in 0..12 (0 empty, 1-6 own P..K, 7-12 opponent P..K);
    castling: own K, own Q, opp K, opp Q rights; ep: a legal en passant capture exists;
    check: side to move is in check.
    """
    me = board.turn
    sq = np.zeros(64, dtype=np.int64)
    for s, pc in board.piece_map().items():
        sq[s] = pc.piece_type + (0 if pc.color == me else 6)
    castle = np.array([board.has_kingside_castling_rights(me), board.has_queenside_castling_rights(me),
                       board.has_kingside_castling_rights(not me),
                       board.has_queenside_castling_rights(not me)], dtype=np.int64)
    return dict(squares=sq, castling=castle, ep=int(board.has_legal_en_passant()),
                check=int(board.is_check()))


def _probe_positions(args):
    gidx, tokens = args
    board = chess.Board()
    out = []
    for ply, mv in enumerate(tk.decode_game(tokens)):
        if ply > 0:
            out.append(dict(game=gidx, ply=ply, pos=tk.move_start(ply) - 1, **probe_labels(board)))
        board.push(mv)
    return out


def build_probe_set(test_prefix: str, out_dir: str, n_random: int = 6000, n_rare: int = 1000,
                    first_game: int = 0, n_games: int = 4000, seed: int = 1, workers: int = 16):
    """Positions for linear probes from `n_games` test games (ply 0 excluded).

    `n_random` positions sampled uniformly (used for square and castling probes), plus
    up to `n_rare` positions each where en passant is available or the side to move is
    in check, so those probes can be trained and scored on balanced sets. Rows carry a
    `subset` field (random / ep / check) and a train/test split by game (1/6 test).
    """
    store = GameStore(test_prefix)
    rng = np.random.default_rng(seed)
    games = np.arange(first_game, min(first_game + n_games, len(store)))
    with Pool(workers) as pool:
        rows = [r for res in pool.map(_probe_positions, [(int(g), store.game(g)) for g in games],
                                      chunksize=32) for r in res]
    ep_idx = np.flatnonzero([r["ep"] for r in rows])
    ck_idx = np.flatnonzero([r["check"] for r in rows])
    pick = np.concatenate([rng.choice(len(rows), n_random, replace=False),
                           rng.permutation(ep_idx)[:n_rare], rng.permutation(ck_idx)[:n_rare]])
    subset = np.array(["random"] * n_random + ["ep"] * min(n_rare, len(ep_idx))
                      + ["check"] * min(n_rare, len(ck_idx)))
    rows = [rows[i] for i in pick]
    test_games = rng.permutation(games)[: len(games) // 6]
    split = np.where(np.isin([r["game"] for r in rows], test_games), "test", "train")
    out = Path(out_dir)
    np.savez(out / "probe_set.npz", game=np.array([r["game"] for r in rows]),
             ply=np.array([r["ply"] for r in rows]), pos=np.array([r["pos"] for r in rows]),
             squares=np.stack([r["squares"] for r in rows]), castling=np.stack([r["castling"] for r in rows]),
             ep=np.array([r["ep"] for r in rows]), check=np.array([r["check"] for r in rows]),
             split=split, subset=subset)
    return {"positions": len(rows), "test": int((split == "test").sum()),
            "ep_pos": int(min(n_rare, len(ep_idx))), "check_pos": int(min(n_rare, len(ck_idx)))}
