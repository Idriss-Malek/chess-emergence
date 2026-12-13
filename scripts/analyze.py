"""Collect run outputs into results/ tables and figures.

    python scripts/analyze.py            # everything available under runs/

Tables (results/):
  curves.csv          skill metrics per run, step (all runs, long format)
  val_loss.csv        per-slot validation loss per run, step
  emergence.csv       emergence step, sharpness, final value per run x skill
  emergence_thr.csv   emergence steps at 25/50/75% thresholds (Appendix D)
  seed_summary.csv    per model group x skill: median step, CV, fraction emerged, CI
  order.csv           Kendall's W of the acquisition order per model size
  interventions.csv   emergence step relative to the baseline per intervention x skill
Figures (results/figures/): see the functions named fig_*.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chessem import emergence as em  # noqa: E402

matplotlib.use("Agg")
RUNS, OUT = Path("runs"), Path("results")
FIG = OUT / "figures"

# Fixed categorical order (validated default palette); sizes take the first three slots.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SIZE_COLOR = {"S": BLUE, "M": ORANGE, "L": AQUA}
ORDINAL_BLUE = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
TEXT, GRID = "#191919", "#d9d9d9"

# The 14 skills of Table 1, in the order the report lists them.
SKILLS = [
    ("syntax", "Syntax"), ("piece_choice", "Piece choice"), ("piece_location", "Piece location"),
    ("dest_short", "Short-range destination"), ("dest_sliding", "Sliding destination"),
    ("check_flag", "Check flag"), ("mate_flag", "Mate flag"), ("evade_check", "Evading check"),
    ("pin_pinned", "Respecting pins"), ("castle_allowed", "Castling allowed"),
    ("castle_denied", "Castling denied"), ("ep_history", "En passant"),
    ("promotion", "Promotion"), ("legal_move", "Full legal move"),
]
SKILL_NAMES = dict(SKILLS) | {"destination": "Destination (any piece)"}
# Chance level reached as soon as the model emits a token of the right type
# (balanced binary skills): emergence is measured from here, not from step 0.
FLOORS = {"check_flag": 0.5, "mate_flag": 0.5, "promotion": 0.5, "ep_history": 0.5,
          "castle_history": 0.5, "castle_pair": 0.5, "ep_pair": 0.5}


def style():
    """Matplotlib settings shared by all figures."""
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 8,
        "axes.edgecolor": "#8c8c8c", "axes.labelcolor": TEXT, "axes.titlesize": 8.5,
        "axes.titleweight": "bold", "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.5,
    })


def run_group(name: str) -> str | None:
    """Experiment group of a run name, or None for runs outside the analysis."""
    if m := re.fullmatch(r"([SML])_s\d+", name):
        return m.group(1)
    if re.fullmatch(r"S_i\d+_d\d+", name):
        return "S_seeddecomp"
    for pat, fmt in ((r"S_h(\d+)_s\d+", "heads={}"), (r"S_d(\d+)_s\d+", "depth={}"),
                     (r"S_orc(\d+)_s\d+", "oracle={}")):
        if m := re.fullmatch(pat, name):
            return fmt.format(m.group(1))
    if re.fullmatch(r"S_up_s\d+", name):
        return "upsample"
    for pat, fmt in ((r"S_lr([0-9e.-]+)_s\d+", "lr={}"), (r"S_wd(\d+)_s\d+", "wd={}"),
                     (r"S_b(\d+)_s\d+", "batch={}")):
        if m := re.fullmatch(pat, name):
            return fmt.format(m.group(1))
    if m := re.fullmatch(r"S_elo(lo|hi)_s\d+", name):
        return {"lo": "elo<1500", "hi": "elo>=2000"}[m.group(1)]
    if re.fullmatch(r"S_dense_s\d+", name):
        return "dense"
    if re.fullmatch(r"S_pre_s\d+", name):
        return "prepretrain"
    return None


def seed_of(name: str) -> int | None:
    """Seed number at the end of a run name, or None."""
    m = re.search(r"_s(\d+)$", name)
    return int(m.group(1)) if m else None


def load_all():
    """Read skills.csv and val.jsonl of every analysed run."""
    skills, vals = [], []
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or run_group(d.name) is None:
            continue
        if (d / "skills.csv").exists():
            skills.append(pd.read_csv(d / "skills.csv"))
        if (d / "val.jsonl").exists():
            v = pd.read_json(d / "val.jsonl", lines=True).drop_duplicates("step", keep="last")
            v.insert(0, "run", d.name)
            vals.append(v)
    curves = pd.concat(skills, ignore_index=True) if skills else pd.DataFrame()
    val = pd.concat(vals, ignore_index=True) if vals else pd.DataFrame()
    return curves, val


def acc_curves(curves, metric="acc"):
    """One metric of the skill curves, with one value per (run, skill, step)."""
    c = curves[curves["metric"] == metric]
    return c.drop_duplicates(["run", "skill", "step"], keep="last").sort_values(["run", "skill", "step"])


def logx(ax):
    """Symmetric log x-axis for training steps, linear below step 10."""
    ax.set_xscale("symlog", linthresh=10, linscale=0.4)
    ax.set_xlim(0, None)


# ---------------------------------------------------------------- figures
def fig_curves(acc, groups=("S",), fname="fig2_skill_curves.png", skills=SKILLS, title_suffix=""):
    """One panel per skill, one thin line per seed, colored by model size."""
    n = len(skills)
    cols = 5 if n > 8 else 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(1.9 * cols, 1.55 * rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (sk, name) in zip(axes, skills):
        for g in groups:
            runs = sorted(r for r in acc["run"].unique() if run_group(r) == g)
            for r in runs:
                c = acc[(acc["run"] == r) & (acc["skill"] == sk)]
                ax.plot(c["step"], c["value"], color=SIZE_COLOR.get(g, BLUE), lw=0.8, alpha=0.7,
                        label=g if r == runs[0] else None)
        ax.set_title(name)
        logx(ax)
        ax.set_ylim(-0.03, 1.03)
    for ax in axes[n:]:
        ax.axis("off")
    for ax in axes[(rows - 1) * cols:]:
        ax.set_xlabel("training step")
    if len(groups) > 1:
        axes[0].legend(loc="lower right", fontsize=7)
    fig.suptitle(f"Skill accuracy over training, one line per seed{title_suffix}", fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def fig_emergence_steps(table, fname="fig3_emergence_steps.png"):
    """Emergence step per skill and size; seeds as points; not-emerged at the right edge."""
    sizes = [g for g in ("S", "M", "L") if (table["group"] == g).any()]
    skills = [s for s, _ in SKILLS if s in set(table["skill"])]
    fig, ax = plt.subplots(figsize=(5.2, 0.28 * len(skills) + 0.8))
    xmax = table["emergence_step"].max() * 2.5 if table["emergence_step"].notna().any() else 20000
    for k, g in enumerate(sizes):
        t = table[table["group"] == g]
        for i, sk in enumerate(skills):
            s = t[t["skill"] == sk]
            y = i + (k - (len(sizes) - 1) / 2) * 0.22
            steps = s["emergence_step"].values
            ok = ~np.isnan(steps)
            ax.scatter(steps[ok], np.full(ok.sum(), y), s=10, color=SIZE_COLOR[g],
                       label=g if i == 0 else None, zorder=3, edgecolor="white", linewidth=0.4)
            if (~ok).any():
                ax.scatter(np.full((~ok).sum(), xmax), np.full((~ok).sum(), y), s=10, marker="x",
                           color=SIZE_COLOR[g], zorder=3)
    ax.set_yticks(range(len(skills)), [SKILL_NAMES[s] for s in skills])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("emergence step (midpoint crossing; x = not emerged)")
    ax.legend(title="model", loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def fig_lookback(acc, groups=("S", "upsample"), fname="fig5_lookback.png"):
    """Piece-location accuracy by lookback bin over training."""
    bins = ["start", "1-2", "3-8", "9-32", "33+"]
    groups = [g for g in groups if any(run_group(r) == g for r in acc["run"].unique())]
    if not groups:
        return
    fig, axes = plt.subplots(1, len(groups), figsize=(3.2 * len(groups), 2.3), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        runs = [r for r in acc["run"].unique() if run_group(r) == g]
        for b, col in zip(bins, ORDINAL_BLUE):
            c = acc[acc["run"].isin(runs) & (acc["skill"] == f"loc_lookback[{b}]")]
            m = c.groupby("step")["value"].agg(["mean", "min", "max"])
            ax.plot(m.index, m["mean"], color=col, label="not yet moved" if b == "start" else f"{b} plies")
            ax.fill_between(m.index, m["min"], m["max"], color=col, alpha=0.15, lw=0)
        logx(ax)
        ax.set_title({"S": "natural data", "upsample": "rare rules upsampled ×10"}.get(g, g) + f" ({len(runs)} seeds)")
        ax.set_xlabel("training step")
    axes[0][0].set_ylabel("accuracy (mean, min-max over seeds)" if len(groups) > 1 else "accuracy (min-max over seeds)")
    axes[0][-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5), title="plies since the\npiece last moved",
                       title_fontsize=7)
    if len(groups) > 1:
        fig.suptitle("Piece-location accuracy by lookback (model S)", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def fig_metrics(curves, val, run, fname="fig6_metric_artifact.png", dense="S_dense_s0"):
    """Argmax accuracy vs. continuous metrics, each rescaled to [0, 1]; the rerun of the
    same seed with dense checkpoints is overlaid as dots (rescaled with the main run)."""
    panels = [("piece_location", "from"), ("dest_sliding", "to"), ("castle_denied", "to")]
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.3), sharey=True)
    for ax, (sk, slot) in zip(axes, panels):
        for metric, col, lab in (("acc", BLUE, "argmax accuracy"), ("p_mask", ORANGE, "p(correct set)"),
                                 ("p_true", AQUA, "p(true token)")):
            c = curves[(curves["run"] == run) & (curves["skill"] == sk) & (curves["metric"] == metric)]
            if c.empty:
                continue
            y = c["value"].values
            lo, hi = np.nanmin(y), np.nanmax(y)  # min-max: non-monotonic curves stay in [0, 1]
            ax.plot(c["step"], (y - lo) / (hi - lo + 1e-9), color=col, label=lab)
            d = curves[(curves["run"] == dense) & (curves["skill"] == sk) & (curves["metric"] == metric)]
            if metric == "acc" and not d.empty:
                ax.scatter(d["step"], (d["value"] - lo) / (hi - lo + 1e-9), s=2, color=BLUE, alpha=0.5,
                           lw=0, label="argmax accuracy, dense rerun", zorder=3)
        v = val[val["run"] == run]
        if not v.empty and f"loss_{slot}" in v:
            y = v[f"loss_{slot}"].values
            y = (y.max() - y) / (y.max() - y.min() + 1e-9)
            ax.plot(v["step"], y, color=VIOLET, label=f"{slot}-slot loss (inverted)")
        logx(ax)
        ax.set_title(SKILL_NAMES.get(sk, sk))
        ax.set_xlabel("training step")
        if sk == "castle_denied":
            ax.text(0.03, 0.97, "true token = castling square,\nillegal in these positions", transform=ax.transAxes,
                    ha="left", va="top", fontsize=5.5, color=TEXT)
    axes[0].set_ylabel("rescaled to [0, 1] (min-max)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def positive_values(t, col):
    """Finite positive values of column `col`."""
    v = t[col].values.astype(float)
    return v[np.isfinite(v) & (v > 0)]


def fig_interventions(rel, fname="fig9_interventions.png", col="ratio", xlabel="emergence step / baseline (same seed)"):
    """Emergence step relative to the matched baseline, seeds as points."""
    if rel.empty:
        return
    groups = list(dict.fromkeys(rel["group"]))
    skills = [s for s, _ in SKILLS if s in set(rel["skill"])]
    fig, axes = plt.subplots(1, len(groups), figsize=(1.6 * len(groups) + 1.6, 0.25 * len(skills) + 1),
                             sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        t = rel[rel["group"] == g]
        for i, sk in enumerate(skills):
            r = t[t["skill"] == sk][col].values
            ax.scatter(r, np.full(len(r), i), s=9, color=BLUE, zorder=3, edgecolor="white", linewidth=0.3)
        ax.axvline(1, color="#666666", ls="--", lw=0.8)
        ax.set_xscale("log")
        vals = positive_values(t, col)
        ticks = [1]
        if vals.size:
            ticks = [x for x in (0.1, 0.25, 0.5, 1, 2, 4, 10, 30) if vals.min() / 1.5 <= x <= vals.max() * 1.5] or [1]
        ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(g)
    axes[0][0].set_yticks(range(len(skills)), [SKILL_NAMES[s] for s in skills])
    axes[0][0].invert_yaxis()
    fig.supxlabel(xlabel, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def fig_failures(acc, groups=("S", "M", "L"), fname="fig10_failures.png"):
    """Final legal-move rate by ply bucket and by shuffle padding, per model size."""
    final = acc.sort_values("step").groupby(["run", "skill"]).tail(3).groupby(["run", "skill"])["value"].mean().reset_index()
    final["group"] = final["run"].map(run_group)
    panels = [("legal_move[{}]", ["1-40", "41-80", "81-160", "161+"], "ply of the position"),
              ("legal_move[shuffle_pad{}]", ["0", "4", "8", "20"], "inserted shuffle plies"),
              ("shuffle_location[pad{}]", ["0", "4", "8", "20"], "inserted shuffle plies")]
    titles = ["Legal-move rate by game length", "Legal-move rate, shuffle-padded", "Piece location, shuffle-padded"]
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.3))
    for ax, (pat, xs, xl), title in zip(axes, panels, titles):
        for g in groups:
            f = final[final["group"] == g]
            if f.empty:
                continue
            ys = [f[f["skill"] == pat.format(x)]["value"] for x in xs]
            ax.errorbar(range(len(xs)), [y.mean() for y in ys], yerr=[y.std() if len(y) > 1 else 0 for y in ys],
                        color=SIZE_COLOR[g], marker="o", ms=3, capsize=2, label=g)
        ax.set_xticks(range(len(xs)), xs)
        ax.set_xlabel(xl)
        ax.set_title(title)
    axes[0].set_ylabel("final accuracy (mean ± sd over seeds)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def fig_pairs(curves, groups=("S", "M", "L"), fname="fig_history_pairs.png"):
    """Contrastive history pairs: log-prob gap of the rule-dependent square over training."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), sharey=False)
    for ax, sk, title in zip(axes, ("castle_pair", "ep_pair"),
                             ("Castling: allowed vs. denied", "En passant: available vs. expired")):
        c = curves[(curves["skill"] == sk) & (curves["metric"] == "logp_gap")]
        for g in groups:
            runs = [r for r in c["run"].unique() if run_group(r) == g]
            for k, r in enumerate(runs):
                cc = c[c["run"] == r]
                ax.plot(cc["step"], cc["value"], color=SIZE_COLOR[g], lw=0.8, alpha=0.7,
                        label=g if k == 0 else None)
        ax.axhline(0, color="#666666", lw=0.8)
        logx(ax)
        ax.set_title(title)
        ax.set_xlabel("training step")
    axes[0].set_ylabel("log p(rule move | legal) - log p(... | illegal)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def fig_val_loss(val, groups=("S", "M", "L"), fname="fig1_slot_loss.png"):
    """Validation loss per token slot over training: abrupt drops mark skill onsets."""
    slots = [("loss_piece", "piece slot"), ("loss_from", "from-square slot"),
             ("loss_to", "to-square slot"), ("loss_flag", "flag slot")]
    fig, axes = plt.subplots(1, 4, figsize=(8, 2.1), sharex=True)
    for ax, (col, title) in zip(axes, slots):
        for g in groups:
            runs = sorted(r for r in val["run"].unique() if run_group(r) == g)
            for k, r in enumerate(runs):
                v = val[val["run"] == r].sort_values("step")
                ax.plot(v["step"], v[col], color=SIZE_COLOR[g], lw=0.7, alpha=0.7, label=g if k == 0 else None)
        logx(ax)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("training step")
    axes[0].set_ylabel("validation loss (nats)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


# Label positions (points, alignment) for skills whose markers sit close together in Fig. 4.
LABEL_OFFSETS = {("freq_per_ply", "dest_sliding"): (0, 4, "center"), ("freq_per_ply", "dest_short"): (3, -7, "left"),
                 ("freq_per_ply", "legal_move"): (-4, 3, "right"), ("freq_per_ply", "piece_location"): (-4, -3, "right"),
                 ("freq_per_ply", "pin_pinned"): (-3, -8, "right"),
                 ("freq_per_ply", "syntax"): (-3, 2, "right"), ("freq_per_ply", "piece_choice"): (-3, -4, "right"),
                 ("median_lookback", "ep_history"): (3, 4, "left"), ("median_lookback", "evade_check"): (-3, -7, "right"),
                 ("median_lookback", "dest_short"): (-3, -7, "right"), ("median_lookback", "dest_sliding"): (3, 3, "left"),
                 ("median_lookback", "check_flag"): (-3, 3, "right"), ("median_lookback", "castle_denied"): (-3, -9, "right"),
                 ("median_lookback", "castle_allowed"): (-3, -7, "right")}


def fig_freq_lookback(summ, stats, group="S", fname="fig4_freq_lookback.png"):
    """Median emergence step against how often the skill's situation occurs and how far
    back its deciding fact lies (RQ2)."""
    s = summ[summ["group"] == group].merge(stats, on="skill")
    s = s[s["median_step"].notna()]
    if s.empty:
        return pd.DataFrame()
    from scipy.stats import spearmanr
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    out = []
    for ax, col, xl, xscale in ((axes[0], "freq_per_ply", "share of plies where the situation arises", "log"),
                                (axes[1], "median_lookback", "median lookback (plies)", "symlog")):
        t = s[s[col].notna()]
        ax.scatter(t[col], t["median_step"], s=14, color=BLUE, zorder=3, edgecolor="white", linewidth=0.4)
        ax.errorbar(t[col], t["median_step"], yerr=[t["median_step"] - t["min_step"], t["max_step"] - t["median_step"]],
                    fmt="none", ecolor=BLUE, alpha=0.35, lw=0.8)
        for _, r in t.iterrows():
            dx, dy, ha = LABEL_OFFSETS.get((col, r["skill"]), (3, 2, "left"))
            ax.annotate(SKILL_NAMES.get(r["skill"], r["skill"]), (r[col], r["median_step"]), fontsize=5.5,
                        color=TEXT, xytext=(dx, dy), textcoords="offset points", ha=ha)
        rho, p = spearmanr(t[col], t["median_step"]) if len(t) > 2 else (np.nan, np.nan)
        out.append(dict(group=group, variable=col, spearman_rho=rho, p_value=p, n_skills=len(t)))
        ax.set_xscale(xscale)
        ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.set_title(f"Spearman ρ = {rho:.2f} (n = {len(t)})")
    axes[0].set_ylabel(f"median emergence step ({group}, min-max)")
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)
    return pd.DataFrame(out)


HEAD_PATTERNS = [("piece_hist", "piece history"), ("square_hist", "square history"), ("prev", "previous token"),
                 ("same_move", "same move"), ("prev_move", "previous move"), ("sink", "first token")]


def fig_heads(tax, table, group="S", fname="fig7_heads.png"):
    """Strongest head per attention pattern over training; dots mark each seed's
    piece-location emergence step (RQ4 A)."""
    runs = sorted(r for r in tax["run"].unique() if run_group(r) == group)
    if not runs:
        return
    best = tax[tax["run"].isin(runs)].groupby(["run", "step", "pattern"])["value"].max().reset_index()
    fig, axes = plt.subplots(1, len(HEAD_PATTERNS), figsize=(9, 1.9), sharex=True, sharey=True)
    for ax, (pat, title) in zip(axes, HEAD_PATTERNS):
        for r in runs:
            b = best[(best["run"] == r) & (best["pattern"] == pat)].sort_values("step")
            ax.plot(b["step"], b["value"], color=BLUE, lw=0.7, alpha=0.6)
            e = table[(table["run"] == r) & (table["skill"] == "piece_location")]["emergence_step"]
            if len(e) and not np.isnan(e.iloc[0]) and len(b):
                ax.scatter([e.iloc[0]], [np.interp(e.iloc[0], b["step"], b["value"])], s=8, color=ORANGE, zorder=3)
        logx(ax)
        ax.set_title(title)
        ax.set_xlabel("training step")
    axes[0].set_ylabel("attention mass, best head")
    fig.suptitle(f"Attention patterns over training ({group}, {len(runs)} seeds; "
                 "orange = piece-location emergence)", fontsize=8.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


# probe target -> behavioral skill it should precede
PROBE_SKILL = {("board", "acc_occupied"): "piece_location", ("castling_pairs", "bal_acc"): "castle_denied",
               ("ep", "bal_acc"): "ep_history"}


def probe_lead(probes, table):
    """Early warning: emergence step of the best-layer probe curve vs. the behavior."""
    rows = []
    p = probes[probes["layer"] >= 0]
    best = p.groupby(["run", "target", "metric", "step"])["value"].max().reset_index()
    for (run, tgt, met), g in best.groupby(["run", "target", "metric"]):
        if (tgt, met) not in PROBE_SKILL:
            continue
        g = g.sort_values("step")
        floor = 0.5 if met == "bal_acc" else 0.0
        s, stable, y0, yF, ok = em.emergence_step(g["step"].values, g["value"].values, floor=floor)
        skill = PROBE_SKILL[(tgt, met)]
        b = table[(table["run"] == run) & (table["skill"] == skill)]
        bs = b["emergence_step"].iloc[0] if len(b) else np.nan
        rows.append(dict(run=run, group=run_group(run), probe=f"{tgt}/{met}", skill=skill, probe_step=s,
                         probe_y0=y0, probe_final=yF, behavior_step=bs,
                         lead_ratio=bs / s if s and not np.isnan(s) and not np.isnan(bs) else np.nan))
    return pd.DataFrame(rows)


def fig_probes(probes, acc, run, fname="fig8_probes.png"):
    """Probe accuracy per layer over training against the behavioral curve for one run."""
    panels = [("board", "acc_occupied", "piece_location", "Board state (occupied squares)"),
              ("castling_pairs", "bal_acc", "castle_denied", "Castling rights (history pairs)"),
              ("ep", "bal_acc", "ep_history", "En passant available")]
    p = probes[(probes["run"] == run) & (probes["layer"] >= 0)]
    if p.empty:
        return
    layers = sorted(p["layer"].unique())
    ramp = (ORDINAL_BLUE * 3)[:len(layers)] if len(layers) <= 5 else plt.cm.Blues(np.linspace(0.35, 0.95, len(layers)))
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.4), sharey=True)
    for ax, (tgt, met, skill, title) in zip(axes, panels):
        for li, col in zip(layers, ramp):
            c = p[(p["target"] == tgt) & (p["metric"] == met) & (p["layer"] == li)].sort_values("step")
            ax.plot(c["step"], c["value"], color=col, lw=0.9, label=f"layer {li}" if li in (layers[0], layers[-1]) else None)
        b = acc[(acc["run"] == run) & (acc["skill"] == skill)]
        ax.plot(b["step"], b["value"], color=ORANGE, lw=1.4, ls="--", label="behavioral accuracy (matching skill)")
        ax.text(0.98, 0.03, f"behavior: {SKILL_NAMES[skill]}", transform=ax.transAxes, ha="right", fontsize=6, color=TEXT)
        logx(ax)
        ax.set_title(title)
        ax.set_xlabel("training step")
    axes[0].set_ylabel("probe accuracy / skill accuracy")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Linear probes vs. behavior ({run}; layer 0 = embeddings)", fontsize=8.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


SEED_SETS = {"init varies (data 0)": ["S_s0", "S_i1_d0", "S_i2_d0"],
             "data order varies (init 0)": ["S_s0", "S_i0_d1", "S_i0_d2"],
             "both vary": ["S_s0", "S_s1", "S_s2"]}


def seed_decomposition(table):
    """Spread of log10 emergence step when only the initialization or only the data
    order changes (RQ1)."""
    rows = []
    skills = [s for s, _ in SKILLS]
    for name, runs in SEED_SETS.items():
        t = table[table["run"].isin(runs) & table["skill"].isin(skills)]
        if t["run"].nunique() < len(runs):
            continue
        for sk, g in t.groupby("skill"):
            x = np.log10(g["emergence_step"].values + 1)
            rows.append(dict(set=name, skill=sk, n=len(g), n_emerged=int((~np.isnan(x)).sum()),
                             sd_log10=np.nanstd(x, ddof=1) if (~np.isnan(x)).sum() > 1 else np.nan,
                             range_ratio=10 ** (np.nanmax(x) - np.nanmin(x)) if (~np.isnan(x)).sum() > 1 else np.nan))
    return pd.DataFrame(rows)


def fig_seed_decomp(dec, fname="fig_seed_decomp.png"):
    """Bar chart of the max/min emergence step of each skill, for the initialization and
    data-order seed sets."""
    if dec.empty:
        return
    sets = [s for s in SEED_SETS if s in set(dec["set"])]
    skills = [s for s, _ in SKILLS if s in set(dec["skill"])]
    fig, ax = plt.subplots(figsize=(4.8, 0.25 * len(skills) + 0.9))
    for k, (st, col) in enumerate(zip(sets, (BLUE, ORANGE, AQUA))):
        d = dec[dec["set"] == st].set_index("skill").reindex(skills)
        y = np.arange(len(skills)) + (k - (len(sets) - 1) / 2) * 0.25
        ax.barh(y, d["range_ratio"].values, height=0.22, color=col, label=st, left=0)
    ax.set_yticks(range(len(skills)), [SKILL_NAMES[s] for s in skills])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("max / min emergence step over 3 runs")
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


ARCH_SKILLS = ["piece_location", "dest_sliding", "check_flag", "castle_denied", "legal_move"]


def arch_table(table):
    """Emergence step by number of heads and depth (baselines: S_s0, S_s1)."""
    rows = []
    for _, r in table[table["skill"].isin(ARCH_SKILLS)].iterrows():
        g = r["group"]
        if g == "S" and seed_of(r["run"]) in (0, 1):
            rows += [dict(axis="heads", value=2, **r[["run", "skill", "emergence_step", "yF"]].to_dict()),
                     dict(axis="depth", value=6, **r[["run", "skill", "emergence_step", "yF"]].to_dict())]
        elif isinstance(g, str) and g.split("=")[0] in ("heads", "depth"):
            ax_, v = g.split("=")
            rows.append(dict(axis=ax_, value=int(v), **r[["run", "skill", "emergence_step", "yF"]].to_dict()))
    return pd.DataFrame(rows)


def fig_arch(arch, fname="fig_arch.png"):
    """Emergence step and final accuracy against the number of heads and of layers."""
    if arch.empty or arch["axis"].nunique() < 1:
        return
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.2), sharex="col")
    cols = dict(zip(ARCH_SKILLS, (BLUE, ORANGE, AQUA, YELLOW, MAGENTA)))
    for j, axis in enumerate(("heads", "depth")):
        a = arch[arch["axis"] == axis]
        for sk in ARCH_SKILLS:
            s = a[a["skill"] == sk]
            if s.empty:
                continue
            for i, (col, yl) in enumerate((("emergence_step", "emergence step"), ("yF", "final accuracy"))):
                ax = axes[i, j]
                m = s.groupby("value")[col].median()
                ax.plot(m.index, m.values, color=cols[sk], marker="o", ms=3, label=SKILL_NAMES[sk] if i == 0 else None)
                ax.scatter(s["value"], s[col], color=cols[sk], s=5, alpha=0.5)
                ax.set_ylabel(yl)
        axes[0, j].set_yscale("log")
        axes[1, j].set_xlabel("attention heads (width 256)" if axis == "heads" else "layers (width 256)")
        if axis == "heads":
            axes[1, j].set_xscale("log", base=2)
    axes[0, 0].legend(fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def chess960_table():
    """Final legal-move rate on Chess960 starts vs. standard games (failure case)."""
    rows = []
    for d in sorted(RUNS.iterdir()):
        f960, fstd = d / "skills960.csv", d / "skills.csv"
        if run_group(d.name) is None or not f960.exists() or not fstd.exists():
            continue
        a, b = pd.read_csv(f960), pd.read_csv(fstd)
        for df, tag in ((a, "chess960"), (b, "standard")):
            keep = df["skill"].isin(["legal_move", "piece_location", "destination", "syntax"])
            keep |= df["skill"].str.match(r"legal_move\[\d")  # by ply bucket
            df = df[(df["metric"] == "acc") & keep]
            last = df[df["step"] == df["step"].max()]
            for _, r in last.iterrows():
                rows.append(dict(run=d.name, group=run_group(d.name), suite=tag, skill=r["skill"], step=r["step"],
                                 value=r["value"]))
    return pd.DataFrame(rows)


def fig_chess960(c960, groups=("S", "M", "L"), fname="fig10b_chess960.png"):
    """Final legal-move rate by ply bucket: standard games (solid) vs. Chess960 starts (dashed)."""
    buckets = ["1-40", "41-80", "81-160"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for g in groups:
        for suite, ls in (("standard", "-"), ("chess960", "--")):
            t = c960[(c960["group"] == g) & (c960["suite"] == suite)]
            if t.empty:
                continue
            ys = [t[t["skill"] == f"legal_move[{b}]"]["value"] for b in buckets]
            ax.errorbar(range(len(buckets)), [y.mean() for y in ys], yerr=[y.std() if len(y) > 1 else 0 for y in ys],
                        color=SIZE_COLOR[g], ls=ls, marker="o", ms=3, capsize=2, label=f"{g}, {suite}")
    ax.set_xticks(range(len(buckets)), buckets)
    ax.set_xlabel("ply of the position")
    ax.set_ylabel("final legal-move rate")
    ax.set_title("Chess960 starts vs. standard games")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def fig_patching(patch, fname="fig_patching.png", kinds=("topk", "all"),
                 ylabel="share of p(correct) gap closed", xlabel="heads patched (top-k, all)"):
    """Share of the pre->post gap closed by patching the top-k post heads into the pre
    model (or, reverse, lost by patching pre heads into the post model)."""
    if patch.empty:
        return
    t = patch[patch["kind"].isin(kinds)]
    skills = list(dict.fromkeys(t["skill"]))
    fig, axes = plt.subplots(1, len(skills), figsize=(2.2 * len(skills), 2.2), sharey=True, squeeze=False)
    for ax, sk in zip(axes[0], skills):
        for r, g in t[t["skill"] == sk].groupby("run"):
            g = g.sort_values("k")
            ax.plot(g["k"], g["frac_gap_p"], color=SIZE_COLOR.get(run_group(r), BLUE), marker="o", ms=2.5, lw=0.8, alpha=0.7)
        ax.axhline(1, color="#666666", lw=0.8, ls="--")
        ax.set_xscale("log", base=2)
        ax.set_title(SKILL_NAMES.get(sk, sk))
    axes[0][0].set_ylabel(ylabel)
    fig.supxlabel(xlabel)  # one shared label: per-panel labels overlap
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def fig_progress(norms, tax, table, group="S", fname="figE_progress.png"):
    """Cheap progress measures (weight norm, mean attention entropy) against the
    emergence steps of three skills (Appendix E)."""
    runs = sorted(r for r in norms["run"].unique() if run_group(r) == group) if not norms.empty else []
    if not runs:
        return
    marks = [("piece_location", ORANGE), ("check_flag", AQUA), ("castle_denied", MAGENTA)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharex=True)
    for r in runs:
        n = norms[norms["run"] == r].sort_values("step")
        axes[0].plot(n["step"], n["norm_total"], color=BLUE, lw=0.7, alpha=0.6)
        if not tax.empty:
            e = tax[(tax["run"] == r) & (tax["pattern"] == "entropy")].groupby("step")["value"].mean()
            axes[1].plot(e.index, e.values, color=BLUE, lw=0.7, alpha=0.6)
        for sk, col in marks:
            t = table[(table["run"] == r) & (table["skill"] == sk)]["emergence_step"]
            if len(t) and not np.isnan(t.iloc[0]):
                for ax in axes:
                    ax.axvline(t.iloc[0], color=col, lw=0.5, alpha=0.5,
                               label=SKILL_NAMES[sk] if r == runs[0] and ax is axes[0] else None)
    axes[0].set_ylabel("L2 norm of weight matrices")
    axes[1].set_ylabel("mean attention entropy (nats)")
    for ax in axes:
        logx(ax)
        ax.set_xlabel("training step")
    axes[0].legend(fontsize=6, title="emergence step", title_fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def patching_overlap(patch, k=4, single_kind="single"):
    """RQ4 B: IoU of the top-k causal head sets across skills (same run) and across
    seeds (same skill), and how often seeds agree on the layer of the top head."""
    single = patch[patch["kind"] == single_kind].copy()
    if single.empty:
        return pd.DataFrame()
    single["head_id"] = list(zip(single["layer"].astype(int), single["head"].astype(int)))
    top = (single.sort_values("frac_gap_p", ascending=False).groupby(["run", "skill"])
           .head(k).groupby(["run", "skill"])["head_id"].apply(set))
    rows = []
    iou = lambda a, b: len(a & b) / max(len(a | b), 1)
    for run, g in top.groupby(level=0):
        sk = list(g.index.get_level_values(1))
        for i in range(len(sk)):
            for j in range(i + 1, len(sk)):
                rows.append(dict(kind="across_skills", group=run_group(run), a=sk[i], b=sk[j], run=run,
                                 iou=iou(g.iloc[i], g.iloc[j])))
    for skill, g in top.groupby(level=1):
        runs = list(g.index.get_level_values(0))
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                if run_group(runs[i]) != run_group(runs[j]):
                    continue
                rows.append(dict(kind="across_seeds", group=run_group(runs[i]), a=runs[i], b=runs[j], skill=skill,
                                 iou=iou(g.iloc[i], g.iloc[j])))
    best = single.sort_values("frac_gap_p", ascending=False).groupby(["run", "skill"]).head(1)
    best["group"] = best["run"].map(run_group)
    for (grp, skill), g in best.groupby(["group", "skill"]):
        rows.append(dict(kind="top_head_layer_agreement", group=grp, skill=skill,
                         iou=g["layer"].value_counts(normalize=True).iloc[0], a=str(g["layer"].astype(int).tolist())))
    return pd.DataFrame(rows)


def probe_summary(lead, probes):
    """RQ4 C/D: median lag per probe, Spearman correlation of probe and behavioral
    emergence steps across seeds, and the first layer that encodes the board."""
    from scipy.stats import spearmanr
    rows = []
    for (grp, probe), g in lead.groupby(["group", "probe"]):
        ok = g["probe_step"].notna() & g["behavior_step"].notna()
        rho, pv = spearmanr(g.loc[ok, "probe_step"], g.loc[ok, "behavior_step"]) if ok.sum() > 2 else (np.nan, np.nan)
        rows.append(dict(group=grp, probe=probe, n=int(ok.sum()),
                         median_lag_steps=float(np.median(g.loc[ok, "behavior_step"] - g.loc[ok, "probe_step"])) if ok.any() else np.nan,
                         median_lead_ratio=float(np.median(g.loc[ok, "lead_ratio"])) if ok.any() else np.nan,
                         spearman_rho=rho, p_value=pv))
    out = pd.DataFrame(rows)
    p = probes[(probes["target"] == "board") & (probes["metric"] == "acc_occupied") & (probes["layer"] >= 0)]
    if not p.empty:
        last = p[p["step"] == p.groupby("run")["step"].transform("max")]
        first = {}
        for run, g in last.groupby("run"):
            g = g.sort_values("layer")
            first[run] = int(g["layer"].values[np.argmax(g["value"].values >= 0.9 * g["value"].max())])
        out = pd.concat([out, pd.DataFrame([dict(group=run_group(r), probe="first_layer_90pct_board", n=1,
                                                  median_lag_steps=v) for r, v in first.items()])])
    return out


def intervention_summary(rel, val):
    """Per intervention x skill: median ratio to baseline with bootstrap CI, final
    accuracy; per intervention: final validation loss relative to baseline."""
    rows = []
    for (g, sk), t in rel.groupby(["group", "skill"]):
        lo, hi = em.bootstrap_ci(t["ratio"].values)
        rows.append(dict(group=g, skill=sk, n=len(t), median_ratio=np.nanmedian(t["ratio"]) if t["ratio"].notna().any() else np.nan,
                         ci_lo=lo, ci_hi=hi, median_ratio_tokens=np.nanmedian(t["ratio_tokens"]) if t["ratio_tokens"].notna().any() else np.nan,
                         frac_emerged=t["step"].notna().mean(), final=t["final"].mean()))
    out = pd.DataFrame(rows)
    if not val.empty:
        fin = val.sort_values("step").groupby("run").tail(1).set_index("run")["loss"]
        vl = []
        for run, loss in fin.items():
            g, k = run_group(run), seed_of(run)
            if g == "dense":  # stopped at step 1500: not comparable
                continue
            b = fin.get(f"S_s{k}", np.nan)
            vl.append(dict(group=g, run=run, final_val_loss=loss, baseline_val_loss=b, delta=loss - b))
        vl = pd.DataFrame(vl)
        vl.to_csv(OUT / "final_val_loss.csv", index=False)
    return out


def fig_prepretrain(acc, fname="fig9b_prepretrain.png"):
    """Pre-pretrained runs vs. same-seed baselines; the dashed line marks the switch from
    random legal games to human games (step 763)."""
    pre = sorted(r for r in acc["run"].unique() if run_group(r) == "prepretrain")
    if not pre:
        return
    base = [f"S_s{seed_of(r)}" for r in pre]
    panels = [("castle_denied", "Castling denied"), ("legal_move", "Full legal move"), ("check_flag", "Check flag"),
              ("piece_location", "Piece location")]
    fig, axes = plt.subplots(1, 4, figsize=(8.5, 2.2), sharey=True)
    for ax, (sk, title) in zip(axes, panels):
        for runs, col, lab in ((base, BLUE, "human games only"), (pre, ORANGE, "random legal games first")):
            for k, r in enumerate(runs):
                c = acc[(acc["run"] == r) & (acc["skill"] == sk)]
                ax.plot(c["step"], c["value"], color=col, lw=0.8, alpha=0.8, label=lab if k == 0 else None)
        ax.axvline(763, color="#666666", ls="--", lw=0.8)
        logx(ax)
        ax.set_title(title)
        ax.set_xlabel("training step")
    axes[0].set_ylabel("accuracy")
    axes[0].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / fname)
    plt.close(fig)


def load_extra(name):
    """Concatenate one per-run CSV file over the analysed runs."""
    frames = [pd.read_csv(d / name) for d in sorted(RUNS.iterdir())
              if d.is_dir() and run_group(d.name) and (d / name).exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------- tables
def intervention_table(table):
    """Ratio of each intervention run's emergence step to its baseline with the same seed.

    Baselines: S_s{k} for every intervention run with seed k. Steps count all training
    tokens, synthetic ones included (equal total tokens); `step_human` is the step counted
    from the start of human games (negative: emerged during synthetic pre-pretraining).
    """
    base = table[table["group"] == "S"].set_index(["run", "skill"])["emergence_step"]
    rows = []
    for _, r in table.iterrows():
        if r["group"] in (None, "S", "M", "L", "S_seeddecomp", "dense") or pd.isna(r["group"]):
            continue
        k = seed_of(r["run"])
        b = base.get((f"S_s{k}", r["skill"]), np.nan)
        step = r["emergence_step"]
        step_human = step - 763 if r["group"] == "prepretrain" else step
        rows_per_step = int(r["group"].split("=")[1]) if r["group"].startswith("batch=") else 64
        ratio = step / b if b and not np.isnan(b) and not np.isnan(step) else np.nan
        rows.append(dict(group=r["group"], run=r["run"], skill=r["skill"], step=step, step_human=step_human,
                         baseline=b, ratio=ratio, ratio_tokens=ratio * rows_per_step / 64, final=r["yF"]))
    return pd.DataFrame(rows, columns=["group", "run", "skill", "step", "step_human", "baseline", "ratio",
                                       "ratio_tokens", "final"])


def main():
    """Compute the result tables in results/ and the figures in results/figures/ from runs/."""
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    curves, val = load_all()
    if curves.empty:
        print("no evaluated runs yet")
        return
    curves.to_csv(OUT / "curves.csv", index=False)
    val.to_csv(OUT / "val_loss.csv", index=False)
    acc = acc_curves(curves)
    skills = [s for s, _ in SKILLS]
    table = em.emergence_table(acc[acc["skill"].isin(skills + [f"loc_lookback[{b}]" for b in
                                                                ("start", "1-2", "3-8", "9-32", "33+")])],
                               floors=FLOORS)
    table["group"] = table["run"].map(run_group)
    table.to_csv(OUT / "emergence.csv", index=False)
    thr = []
    for frac in (0.25, 0.5, 0.75):
        t = em.emergence_table(acc[acc["skill"].isin(skills)], frac=frac, floors=FLOORS)
        t["threshold"] = frac
        thr.append(t)
    pd.concat(thr).to_csv(OUT / "emergence_thr.csv", index=False)
    # RQ3: the same statistics on continuous metrics (probability mass on correct tokens)
    cont = [table.assign(metric="acc")]
    for metric in ("p_mask", "p_true"):
        c = acc_curves(curves, metric)
        t = em.emergence_table(c[c["skill"].isin(skills)], floors={})
        cont.append(t.assign(metric=metric, group=t["run"].map(run_group)))
    cont = pd.concat(cont, ignore_index=True)
    cont = cont[cont["skill"].isin(skills)]
    cont.to_csv(OUT / "emergence_by_metric.csv", index=False)
    (cont.groupby(["group", "skill", "metric"])[["emergence_step", "width_decades"]].median()
     .unstack("metric").to_csv(OUT / "metric_artifact.csv"))
    summ = em.seed_summary(table, run_group)
    summ.to_csv(OUT / "seed_summary.csv", index=False)
    rows = []
    for g in ("S", "M", "L"):
        runs = [r for r in table["run"].unique() if run_group(r) == g]
        if len(runs) >= 2:
            w, _ = em.order_agreement(table, runs, skills)
            rows.append(dict(group=g, n_runs=len(runs), kendalls_w=w))
    pd.DataFrame(rows).to_csv(OUT / "order.csv", index=False)
    rel = intervention_table(table)
    rel.to_csv(OUT / "interventions.csv", index=False)
    intervention_summary(rel, val).to_csv(OUT / "interventions_summary.csv", index=False)

    fig_curves(acc, groups=("S",), fname="fig2_skill_curves_S.png", title_suffix=" (model S)")
    fig_curves(acc, groups=("S", "M", "L"), fname="fig2_skill_curves_scale.png")
    fig_emergence_steps(table)
    fig_lookback(acc)
    first_s = sorted(r for r in acc["run"].unique() if run_group(r) == "S")
    if first_s:
        fig_metrics(curves, val, first_s[0])
    main_groups = ["oracle=1", "oracle=3", "upsample", "prepretrain"]
    fig_interventions(rel[rel["group"].isin(main_groups)])
    fig_prepretrain(acc)
    reg = table[(table["max_drop"] > 0.15) & table["skill"].isin(skills)]
    reg.sort_values("max_drop", ascending=False).to_csv(OUT / "regression.csv", index=False)
    fig_interventions(rel[rel["group"].str.match(r"(heads|depth)=")], fname="fig_arch_ratio.png")
    train_groups = rel[rel["group"].str.match(r"(lr|wd|batch)=|elo")]
    fig_interventions(train_groups, fname="figE_training_steps.png")
    fig_interventions(train_groups, fname="figE_training_tokens.png", col="ratio_tokens",
                      xlabel="emergence (tokens seen) / baseline (same seed)")
    fig_failures(acc)
    fig_pairs(curves)
    if not val.empty:
        fig_val_loss(val)
    if (OUT / "skill_stats.csv").exists():
        corr = fig_freq_lookback(summ, pd.read_csv(OUT / "skill_stats.csv"))
        corr.to_csv(OUT / "freq_lookback_corr.csv", index=False)
    dec = seed_decomposition(table)
    dec.to_csv(OUT / "seed_decomposition.csv", index=False)
    fig_seed_decomp(dec)
    arch = arch_table(table)
    arch.to_csv(OUT / "architecture.csv", index=False)
    fig_arch(arch)
    tax = load_extra("heads_taxonomy.csv")
    if not tax.empty:
        tax.to_csv(OUT / "heads_taxonomy.csv", index=False)
        fig_heads(tax, table)
    probes = load_extra("probes.csv")
    if not probes.empty:
        probes.to_csv(OUT / "probes.csv", index=False)
        lead = probe_lead(probes, table)
        lead.to_csv(OUT / "probe_lead.csv", index=False)
        if not lead.empty:
            probe_summary(lead, probes).to_csv(OUT / "probe_summary.csv", index=False)
        s_runs = sorted(r for r in probes["run"].unique() if run_group(r) == "S")
        fig_probes(probes, acc, s_runs[0] if s_runs else probes["run"].iloc[0])
    norms = load_extra("weight_norms.csv")
    if not norms.empty:
        norms.to_csv(OUT / "weight_norms.csv", index=False)
        fig_progress(norms, tax, table)
    c960 = chess960_table()
    if not c960.empty:
        c960.to_csv(OUT / "chess960.csv", index=False)
        fig_chess960(c960)
    if (OUT / "patching.csv").exists():
        patch = pd.read_csv(OUT / "patching.csv")
        fig_patching(patch)
        patching_overlap(patch).to_csv(OUT / "patching_overlap.csv", index=False)
    if (OUT / "patching_reverse.csv").exists():
        rev = pd.read_csv(OUT / "patching_reverse.csv")
        fig_patching(rev, fname="fig_patching_reverse.png", kinds=("rev_topk",),
                     ylabel="share of p(correct) gain lost", xlabel="heads reverted to pre-emergence attention")
        patching_overlap(rev, single_kind="rev_single").to_csv(OUT / "patching_reverse_overlap.csv", index=False)
    print(summ[summ["group"].isin(["S", "M", "L"])].to_string(max_rows=100))


if __name__ == "__main__":
    main()
