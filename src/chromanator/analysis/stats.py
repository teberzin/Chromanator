"""Shared statistical machinery for Chromanator's comparative reports.

Centralized so that every comparison tool applies the same rules:
  * the unit of inference is the TITLE, never the scene (scenes within one work
    share art direction and are not independent — treating them as independent
    is pseudo-replication and inflates significance dramatically);
  * effect sizes are bias-corrected (Hedges' g) and reported with bootstrap CIs;
  * testing several metrics at once is corrected for multiplicity (Holm);
  * when the design cannot support inference (too few titles), the tools say so
    instead of printing a p-value anyway.
"""
from __future__ import annotations

from typing import Sequence, Dict, List

import numpy as np
from scipy import stats as sps

# Minimum titles per group before any inferential test is meaningful
MIN_TITLES_PER_GROUP = 3


# ---------------------------------------------------------------------------
# Effect sizes
# ---------------------------------------------------------------------------
def cohens_d(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    dof = nx + ny - 2
    if dof <= 0:
        return float("nan")
    pooled = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / dof)
    # Treat numerically-zero spread as zero. Identical values can leave a
    # pooled SD of ~1e-17, which would turn any mean difference into an
    # effect of 10^15 standard deviations instead of "undefined".
    scale = max(abs(float(np.mean(x))), abs(float(np.mean(y))), 1.0)
    if not np.isfinite(pooled) or pooled <= 1e-9 * scale:
        return float("nan")
    return float((np.mean(x) - np.mean(y)) / pooled)


def hedges_g(x: Sequence[float], y: Sequence[float]) -> float:
    """Cohen's d with small-sample bias correction — appropriate for few titles."""
    d = cohens_d(x, y)
    dof = len(x) + len(y) - 2
    if not np.isfinite(d) or dof <= 1:
        return d
    return float(d * (1.0 - 3.0 / (4.0 * dof - 1.0)))


def bootstrap_ci_g(x: Sequence[float], y: Sequence[float],
                   n_boot: int = 5000, alpha: float = 0.05,
                   random_state: int = 42) -> tuple[float, float]:
    """Percentile bootstrap CI for Hedges' g (resampling titles within group)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(y) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(random_state)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        bx = rng.choice(x, size=len(x), replace=True)
        by = rng.choice(y, size=len(y), replace=True)
        boots[i] = hedges_g(bx, by)
    finite = boots[np.isfinite(boots)]
    # If many resamples have no spread (common with 3-4 titles and a metric
    # that is often exactly 0), the surviving resamples are a biased subset
    # and their percentiles are not a CI. Report "not estimable" instead.
    if finite.size < 0.9 * n_boot:
        return (float("nan"), float("nan"))
    boots = finite
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def analytic_ci_g(g: float, n_x: int, n_y: int,
                  alpha: float = 0.05) -> tuple[float, float]:
    """Normal-approximation CI for Hedges' g (Hedges & Olkin, 1985):
    SE = sqrt((n1+n2)/(n1*n2) + g^2 / (2*(n1+n2))).

    Used for small groups, where a percentile bootstrap fails: with 3-4
    titles, many resamples repeat one title, the pooled SD collapses and the
    interval runs to absurd values such as [-1208, 0.6]."""
    if not np.isfinite(g) or n_x < 2 or n_y < 2:
        return (float("nan"), float("nan"))
    se = np.sqrt((n_x + n_y) / (n_x * n_y) + g * g / (2.0 * (n_x + n_y)))
    z = sps.norm.ppf(1 - alpha / 2)
    return (float(g - z * se), float(g + z * se))


# Below this many titles per group the bootstrap CI is unreliable, so the
# analytic CI is reported instead. The method used is stored per result
# ("ci_method") and stated in the drafted Methods text.
BOOTSTRAP_MIN_N = 10


def interpret_g(g: float) -> str:
    """Conventional (Cohen) magnitude labels — deliberately unexcited wording."""
    if not np.isfinite(g):
        return "undefined"
    a = abs(g)
    if a < 0.2:
        return "negligible"
    if a < 0.5:
        return "small"
    if a < 0.8:
        return "medium"
    return "large"


# ---------------------------------------------------------------------------
# Multiplicity
# ---------------------------------------------------------------------------
def holm_bonferroni(pvals: Sequence[float], alpha: float = 0.05) -> List[dict]:
    """
    Holm-Bonferroni step-down correction.
    Returns, in the ORIGINAL order, dicts with p_adjusted and reject flags.
    """
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    out = [{"p_raw": float(v), "p_adjusted": float("nan"), "reject": False} for v in p]
    if m == 0:
        return out
    order = np.argsort(p)
    running = 0.0
    for rank, idx in enumerate(order):
        adj = (m - rank) * p[idx]
        running = max(running, adj)  # enforce monotonicity
        p_adj = min(1.0, running)
        out[idx]["p_adjusted"] = float(p_adj)
        out[idx]["reject"] = bool(p_adj < alpha)
    return out


# ---------------------------------------------------------------------------
# Test selection
# ---------------------------------------------------------------------------
def compare_groups(x: Sequence[float], y: Sequence[float],
                   alpha: float = 0.05) -> Dict:
    """
    Run the appropriate two-sample test on independent observations
    (i.e. per-title means), with effect size and CI.
    """
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    y = np.asarray([v for v in y if np.isfinite(v)], float)
    res = {
        "n_x": int(len(x)), "n_y": int(len(y)),
        "mean_x": float(np.mean(x)) if len(x) else float("nan"),
        "mean_y": float(np.mean(y)) if len(y) else float("nan"),
        "sd_x": float(np.std(x, ddof=1)) if len(x) > 1 else float("nan"),
        "sd_y": float(np.std(y, ddof=1)) if len(y) > 1 else float("nan"),
        "test": None, "statistic": float("nan"), "p_raw": float("nan"),
        "g": float("nan"), "g_ci": (float("nan"), float("nan")),
        "shapiro_x": float("nan"), "shapiro_y": float("nan"),
        "sufficient": False, "note": "",
    }
    if len(x) < MIN_TITLES_PER_GROUP or len(y) < MIN_TITLES_PER_GROUP:
        res["note"] = (f"Insufficient titles for inference "
                       f"(n={len(x)}/{len(y)}, need >={MIN_TITLES_PER_GROUP} per group). "
                       f"Descriptive statistics only.")
        res["g"] = hedges_g(x, y) if len(x) > 1 and len(y) > 1 else float("nan")
        return res

    sw_x = sps.shapiro(x).pvalue if len(x) >= 3 else float("nan")
    sw_y = sps.shapiro(y).pvalue if len(y) >= 3 else float("nan")
    res["shapiro_x"], res["shapiro_y"] = float(sw_x), float(sw_y)

    normal = (np.isfinite(sw_x) and sw_x > 0.05) and (np.isfinite(sw_y) and sw_y > 0.05)
    if normal:
        stat, p = sps.ttest_ind(x, y, equal_var=False)
        res["test"] = "Welch's t-test"
    else:
        stat, p = sps.mannwhitneyu(x, y, alternative="two-sided")
        res["test"] = "Mann-Whitney U"
    res["statistic"], res["p_raw"] = float(stat), float(p)
    res["g"] = hedges_g(x, y)
    if min(len(x), len(y)) >= BOOTSTRAP_MIN_N:
        res["g_ci"] = bootstrap_ci_g(x, y)
        res["ci_method"] = "percentile bootstrap"
    else:
        res["g_ci"] = analytic_ci_g(res["g"], len(x), len(y))
        res["ci_method"] = "Hedges-Olkin normal approximation"
    res["sufficient"] = True
    return res


# ---------------------------------------------------------------------------
# Design sensitivity (power)
# ---------------------------------------------------------------------------
def min_detectable_effect(n_x: int, n_y: int, alpha: float = 0.05,
                          power: float = 0.80) -> float:
    """
    Smallest standardized difference (Cohen's d) detectable with the given
    group sizes at the requested power, for a two-sided two-sample t-test.
    Normal approximation — adequate for a design-sensitivity statement.
    """
    if n_x < 2 or n_y < 2:
        return float("nan")
    z_a = sps.norm.ppf(1 - alpha / 2)
    z_b = sps.norm.ppf(power)
    return float((z_a + z_b) * np.sqrt(1.0 / n_x + 1.0 / n_y))


def power_note(n_x: int, n_y: int, unit: str = "titles") -> str:
    """
    `unit` must name what n actually counts. In a single-work comparison the
    observations are scenes, not titles — calling them titles there would
    overstate the generality of the design.
    """
    mde = min_detectable_effect(n_x, n_y)
    if not np.isfinite(mde):
        return f"Design sensitivity: not computable (too few {unit})."
    return (f"Design sensitivity: with n={n_x} vs n={n_y} {unit}, this design can "
            f"detect effects of about d>={mde:.2f} at 80% power (alpha=.05). "
            f"Smaller true differences would likely go undetected — a null result "
            f"here is not evidence of equivalence.")


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def format_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    return "< .001" if p < 0.001 else f"= {p:.3f}".replace("0.", ".", 1)


def apa_sentence(metric: str, label_x: str, label_y: str, r: Dict) -> str:
    """One APA-style results sentence for a single metric."""
    if not r["sufficient"]:
        return (f"{metric}: {label_x} M={r['mean_x']:.2f} (SD={r['sd_x']:.2f}), "
                f"{label_y} M={r['mean_y']:.2f} (SD={r['sd_y']:.2f}). {r['note']}")
    test_abbr = "t" if r["test"].startswith("Welch") else "U"
    p_txt = format_p(r.get("p_adjusted", r["p_raw"]))
    verdict = "differed significantly" if r.get("reject", r["p_raw"] < 0.05) else \
              "did not differ significantly"
    ci_lo, ci_hi = r["g_ci"]
    ci_txt = (f", 95% CI [{ci_lo:.2f}, {ci_hi:.2f}]"
              if np.isfinite(ci_lo) and np.isfinite(ci_hi) else "")
    return (f"{label_x} (M={r['mean_x']:.2f}, SD={r['sd_x']:.2f}, n={r['n_x']}) and "
            f"{label_y} (M={r['mean_y']:.2f}, SD={r['sd_y']:.2f}, n={r['n_y']}) "
            f"{verdict} in {metric}, {test_abbr}={r['statistic']:.2f}, "
            f"p{p_txt} (Holm-adjusted), Hedges' g={r['g']:.2f}{ci_txt} "
            f"({interpret_g(r['g'])}).")


# ---------------------------------------------------------------------------
# Title-level aggregation (the unit of inference)
# ---------------------------------------------------------------------------
TITLE_WEIGHTINGS = ("duration", "equal")
DEFAULT_TITLE_WEIGHTING = "duration"


def segment_durations(df) -> "np.ndarray":
    """Seconds per row from start_time/end_time; 1.0 where unavailable (stills)."""
    if "start_time" in df.columns and "end_time" in df.columns:
        d = (df["end_time"].astype(float) - df["start_time"].astype(float)).to_numpy()
        return np.where(np.isfinite(d) & (d > 0), d, 1.0)
    return np.ones(len(df))


def title_means(df, metrics, title_col, by=(), weighting: str = DEFAULT_TITLE_WEIGHTING):
    """One row per title (and per `by` columns) with the mean of each metric.

    weighting="duration" (default) weights every segment by its length, so a
    title's value describes what is on screen over its running time: a
    2-second segment no longer counts as much as a 2-minute one.
    weighting="equal" gives every segment the same weight (pre-1.0 behaviour).
    NaNs are skipped per metric. Image sets weight every image equally either way.
    """
    import pandas as pd
    if weighting not in TITLE_WEIGHTINGS:
        raise ValueError(f"weighting must be one of {TITLE_WEIGHTINGS}")
    keys = [*by, title_col]
    metrics = [m for m in metrics if m in df.columns]
    if weighting == "equal":
        return df.groupby(keys, dropna=False)[metrics].mean().reset_index()
    w = pd.Series(segment_durations(df), index=df.index)
    rows = []
    for key, sub in df.groupby(keys, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(keys, key))
        ws = w.loc[sub.index]
        for m in metrics:
            v = pd.to_numeric(sub[m], errors="coerce")
            ok = v.notna()
            rec[m] = float(np.average(v[ok], weights=ws[ok])) if ok.any() else np.nan
        rows.append(rec)
    return pd.DataFrame(rows, columns=keys + metrics)
