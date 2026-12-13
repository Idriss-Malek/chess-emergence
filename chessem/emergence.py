"""Emergence metrics computed from per-checkpoint skill curves (Section 3.5).

* emergence step: first checkpoint at which the curve passes y0 + frac * (yF - y0),
  linearly interpolated in log(step + 1); y0 = value at step 0 (at least the skill's
  chance level), yF = mean of the last three checkpoints. Curves that gain less than
  `min_gain` are "not emerged". The stable step is the last upward crossing.
* sharpness: logistic fit y = a + (b - a) / (1 + exp(-(log10 s - m) / w)); the 10-90%
  width in decades of training steps is 2 * ln(9) * w.
* seed variability: coefficient of variation of the emergence step, fraction of seeds
  that emerge, bootstrap 95% CI of the median.
* order: Kendall's W of skill ranks across seeds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


def load_curves(skills_csv_paths, metric="acc") -> pd.DataFrame:
    """Concatenate skills.csv files and keep one metric, with one value per (run, skill,
    step)."""
    frames = [pd.read_csv(p) for p in skills_csv_paths]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["metric"] == metric]
    return df.drop_duplicates(["run", "skill", "step"], keep="last").sort_values(["run", "skill", "step"])


def _crossing(x, y, k, thr):
    """log-interpolated step between checkpoints k-1 and k where y crosses thr."""
    t = (thr - y[k - 1]) / (y[k] - y[k - 1])
    return float(10 ** (x[k - 1] + t * (x[k] - x[k - 1])) - 1)


def emergence_step(steps, values, frac=0.5, min_gain=0.05, floor=0.0):
    """Returns (first-crossing step, stable step, y0, yF, emerged).

    y0 is the value at step 0, raised to `floor` (the chance level of a skill that a
    model gets for free once it emits the right token type, e.g. 0.5 for balanced
    binary skills). The stable step is the crossing after which the curve never falls
    back below the threshold."""
    steps, values = np.asarray(steps, float), np.asarray(values, float)
    ok = ~np.isnan(values)
    steps, values = steps[ok], values[ok]
    if len(values) < 4:
        return np.nan, np.nan, np.nan, np.nan, False
    y0, yF = max(values[0], floor), values[-3:].mean()
    if yF - y0 < min_gain:
        return np.nan, np.nan, y0, yF, False
    thr = y0 + frac * (yF - y0)
    x = np.log10(steps + 1)
    above = values >= thr
    k = int(np.argmax(above))
    first = 0.0 if k == 0 else _crossing(x, values, k, thr)
    below = np.flatnonzero(~above[:-3]) if len(values) > 3 else np.array([])
    if not len(below):
        stable = first
    else:
        j = below[-1] + 1
        stable = _crossing(x, values, j, thr) if j < len(values) and above[j] else np.nan
    return first, stable, y0, yF, True


def _logistic(x, a, b, m, w):
    with np.errstate(over="ignore"):  # exp overflows to inf far below the midpoint, which gives the right limit, a
        return a + (b - a) / (1 + np.exp(-(x - m) / w))


def logistic_fit(steps, values):
    """(midpoint step, 10-90% width in decades) of a logistic fit in log10(step + 1)."""
    x = np.log10(np.asarray(steps, float) + 1)
    y = np.asarray(values, float)
    ok = ~np.isnan(y)
    x, y = x[ok], y[ok]
    if len(y) < 6 or y.max() - y.min() < 0.05:
        return np.nan, np.nan
    m0 = x[np.argmin(np.abs(y - (y.min() + y.max()) / 2))]
    try:
        p, _ = curve_fit(_logistic, x, y, p0=[y[0], y[-3:].mean(), m0, 0.2],
                         bounds=([-1, -1, 0, 1e-3], [2, 2, x.max() + 1, 3]), maxfev=20000)
    except (RuntimeError, ValueError):
        return np.nan, np.nan
    return float(10 ** p[2] - 1), float(2 * np.log(9) * p[3])


def max_drop(steps, values, after=np.nan):
    """Largest fall below the running maximum after the emergence step (regression after
    emergence; noise-sized for stable skills). Returns (drop, step of the lowest point)."""
    steps, values = np.asarray(steps, float), np.asarray(values, float)
    if np.isnan(after) or len(values) < 2:
        return np.nan, np.nan
    m = steps >= after
    if m.sum() < 2:
        return np.nan, np.nan
    v, st = values[m], steps[m]
    gap = np.maximum.accumulate(v) - v
    k = int(np.nanargmax(gap))
    return float(gap[k]), float(st[k])


def emergence_table(curves: pd.DataFrame, frac=0.5, min_gain=0.05, floors=None) -> pd.DataFrame:
    """floors: {skill: chance level} for skills whose free baseline is above zero."""
    floors = floors or {}
    rows = []
    for (run, skill), g in curves.groupby(["run", "skill"]):
        s, stable, y0, yF, em = emergence_step(g["step"].values, g["value"].values, frac, min_gain,
                                               floors.get(skill, 0.0))
        floor = floors.get(skill, 0.0)
        mid, width = (logistic_fit(g["step"].values, np.maximum(g["value"].values, floor))
                      if em else (np.nan, np.nan))
        drop, drop_step = max_drop(g["step"].values, g["value"].values, s if em else np.nan)
        rows.append(dict(run=run, skill=skill, emergence_step=s, stable_step=stable, y0=y0, yF=yF, emerged=em,
                         logistic_mid=mid, width_decades=width,
                         peak=g["value"].max(), regression=g["value"].max() - g["value"].values[-3:].mean(),
                         max_drop=drop, max_drop_step=drop_step))
    return pd.DataFrame(rows)


def bootstrap_ci(x, stat=np.median, n=2000, seed=0):
    """95% percentile bootstrap interval of `stat` over the non-NaN values of `x`."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(x, len(x))) for _ in range(n)]
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def seed_summary(table: pd.DataFrame, group_of_run) -> pd.DataFrame:
    """Per (group, skill): median step, CV, fraction emerged, bootstrap CI, width."""
    t = table.copy()
    t["group"] = t["run"].map(group_of_run)
    rows = []
    for (grp, skill), g in t.groupby(["group", "skill"]):
        s = g["emergence_step"].values
        em = ~np.isnan(s)
        lo, hi = bootstrap_ci(s)
        rows.append(dict(group=grp, skill=skill, n_runs=len(g), frac_emerged=em.mean(),
                         median_step=np.nanmedian(s) if em.any() else np.nan,
                         min_step=np.nanmin(s) if em.any() else np.nan,
                         max_step=np.nanmax(s) if em.any() else np.nan,
                         spread_ratio=np.nanmax(s) / max(np.nanmin(s), 1) if em.sum() > 1 else np.nan,
                         cv=np.nanstd(s) / np.nanmean(s) if em.sum() > 1 else np.nan,
                         ci_lo=lo, ci_hi=hi, median_width=np.nanmedian(g["width_decades"]) if em.any() else np.nan,
                         final_acc=g["yF"].mean()))
    return pd.DataFrame(rows)


def kendalls_w(rank_matrix: np.ndarray) -> float:
    """rank_matrix: (m raters = seeds, n items = skills) of ranks (1..n)."""
    m, n = rank_matrix.shape
    R = rank_matrix.sum(0)
    S = ((R - R.mean()) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))


def order_agreement(table: pd.DataFrame, runs, skills) -> tuple[float, pd.DataFrame]:
    """Kendall's W of emergence-step ranks across `runs`; non-emerged skills rank last."""
    t = table[table["run"].isin(runs) & table["skill"].isin(skills)]
    piv = t.pivot(index="run", columns="skill", values="emergence_step").reindex(columns=skills)
    piv = piv.fillna(np.inf)
    ranks = piv.rank(axis=1, method="average").values
    return kendalls_w(ranks), piv
