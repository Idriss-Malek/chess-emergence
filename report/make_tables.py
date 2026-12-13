"""LaTeX table bodies for the report, generated from the CSV tables in results/.

    python report/make_tables.py        # -> report/tables/*.tex

Each output file holds only the rows of a tabular (no header), so the layout stays in
report.tex and every number comes straight from results/.
"""
from pathlib import Path

import numpy as np
import pandas as pd

R, OUT = Path("results"), Path("report/tables")
NAMES = {
    "syntax": "Syntax", "piece_choice": "Piece choice", "piece_location": "Piece location",
    "dest_short": "Short-range destination", "dest_sliding": "Sliding destination",
    "check_flag": "Check flag", "mate_flag": "Mate flag", "evade_check": "Evading check",
    "pin_pinned": "Respecting pins", "castle_allowed": "Castling allowed",
    "castle_denied": "Castling denied", "ep_history": "En passant", "promotion": "Promotion",
    "legal_move": "Full legal move", "destination": "Destination (any piece)",
}
SKILLS = list(NAMES)[:14]
KEY = ["piece_location", "legal_move", "dest_sliding", "check_flag", "mate_flag", "castle_allowed",
       "castle_denied", "ep_history"]


def fmt(v, digits=2):
    return "--" if pd.isna(v) else f"{v:.{digits}f}"


def step(v):
    return "--" if pd.isna(v) else f"{v:.0f}"


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join(rows) + "\n")
    print(f"wrote {OUT / name} ({len(rows)} rows)")


def emergence():
    s = pd.read_csv(R / "seed_summary.csv").set_index(["group", "skill"])
    order = s.loc["S"].loc[SKILLS].sort_values("median_step").index
    rows = []
    for sk in order:
        a = s.loc[("S", sk)]
        rows.append(f"{NAMES[sk]} & {step(a.median_step)} & {step(a.min_step)}--{step(a.max_step)} & "
                    f"{fmt(a.spread_ratio, 1)} & {fmt(a.cv)} & {fmt(a.median_width)} & {fmt(a.final_acc)} & "
                    f"{step(s.loc[('M', sk)].median_step)} & {step(s.loc[('L', sk)].median_step)} \\\\")
    write("emergence.tex", rows)


def ratio_table(name, groups, skills=KEY, col="median_ratio"):
    """Median emergence-step ratio to the same-seed baseline; a group given as (group, column)
    reads that column instead of `col` (e.g. the ratio in tokens seen)."""
    iv = pd.read_csv(R / "interventions_summary.csv").set_index(["group", "skill"])
    groups = [g if isinstance(g, tuple) else (g, col) for g in groups]
    rows = []
    for sk in skills:
        cells = [fmt(iv.loc[(g, sk), c]) if (g, sk) in iv.index else "--" for g, c in groups]
        rows.append(f"{NAMES[sk]} & " + " & ".join(cells) + " \\\\")
    write(name, rows)


def patching():
    fwd = pd.read_csv(R / "patching.csv")
    rev = pd.read_csv(R / "patching_reverse.csv")
    f = fwd[fwd["kind"] == "topk"].groupby(["skill", "k"])["frac_gap_p"].median()
    r = rev[rev["kind"] == "rev_topk"].groupby(["skill", "k"])["frac_gap_p"].median()
    rows = []
    for sk in ["piece_location", "destination", "check_flag", "promotion", "piece_choice"]:
        cells = [f.get((sk, 8), np.nan)] + [r.get((sk, k), np.nan) for k in (1, 8, 16)]  # k=16: M, L only
        rows.append(f"{NAMES[sk]} & " + " & ".join(f"{100 * c:.0f}\\%" for c in cells) + " \\\\")
    write("patching.tex", rows)


def chess960():
    rows = []
    frames = []
    for suite, fname in (("standard", "skills.csv"), ("chess960", "skills960.csv")):
        for f in Path("runs").glob(f"*/{fname}"):
            d = pd.read_csv(f)
            d = d[d["metric"] == "acc"]
            frames.append(d[d["step"] == d["step"].max()].assign(suite=suite))
    d = pd.concat(frames)
    d["group"] = d["run"].str.replace(r"_s\d+$", "", regex=True)
    m = d.groupby(["group", "skill", "suite"])["value"].mean()
    items = [("legal_move", "Full legal move"), ("legal_move[1-40]", "\\quad plies 1--40"),
             ("legal_move[81-160]", "\\quad plies 81--160"), ("piece_location", "Piece location"),
             ("piece_location[moved,piece]", "\\quad moved piece"),
             ("piece_location[unmoved,piece]", "\\quad unmoved piece$^\\dagger$")]
    for sk, label in items:
        cells = []
        for g in ("S", "M", "L", "S_orc3"):
            cells += [fmt(m.get((g, sk, "standard"), np.nan)), fmt(m.get((g, sk, "chess960"), np.nan))]
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    write("chess960.tex", rows)


def castle_denied_curve():
    """Castling-denial accuracy over training for Figure 1: the S run with the smoothest curve
    (least total variation), as a pgfplots table, and its emergence step."""
    em = pd.read_csv(R / "emergence.csv")
    e = em[(em["skill"] == "castle_denied") & em["run"].str.fullmatch(r"S_s\d+")].set_index("run")
    curves = {}
    for run in e.index:
        d = pd.read_csv(Path("runs") / run / "skills.csv")
        d = d[(d["metric"] == "acc") & (d["skill"] == "castle_denied")].drop_duplicates("step", keep="last")
        curves[run] = d.set_index("step")["value"]
    run = min(curves, key=lambda r: curves[r].diff().abs().sum())
    t = curves[run].rename("acc").to_frame()
    t = t[t.index >= 1]                      # log step axis
    t.insert(0, "x", t.index)
    OUT.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(OUT / "castle_denied_S.dat", sep=" ", index=False)
    step = e.loc[run, "emergence_step"]
    write("castle_denied_steps.tex", [f"\\def\\CdStep{{{step:.1f}}}% {run}"])


def main():
    castle_denied_curve()
    emergence()
    ratio_table("interventions.tex", ["oracle=1", "oracle=3", "heads=1", "heads=4", "heads=8", "heads=16",
                                      "depth=2", "depth=4", "depth=8", "upsample", "prepretrain"])
    patching()
    chess960()


if __name__ == "__main__":
    main()
