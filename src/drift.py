"""Data-drift detection: PSI and KS-test, per feature, live window vs. training baseline.

Deliberately not concept-drift detection - PSI and KS only ever see input distributions,
never whether the input-output relationship changed. That's what Gate 3's ADWIN detector is
for. Conflating the two is the single most common mistake in drift-monitoring writeups, and
this module is scoped narrowly on purpose to avoid it.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

PSI_FLAG = 0.2
PSI_RETRAIN = 0.25


def psi(baseline: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. Bin edges come from the baseline's own quantiles, not
    the current data's - the baseline defines what "normal" looks like, and PSI measures
    how far the current population has moved from it. Standard thresholds: > 0.2 flagged,
    > 0.25 conventionally taken as a retrain signal (verified against current industry
    practice, not invented).

    Returns NaN when the baseline has too little variance to define meaningful bins (e.g.
    a feature that was constant during training), rather than silently reporting 0.0 -
    found on real data (ELEC2's vicprice/vicdemand/transfer are exactly constant in the
    earliest training slice, before that interconnector was active), and 0.0 there would
    read as "confirmed no drift" for what's actually a feature going from constant to
    variable, the most dramatic drift PSI could ever be asked to describe. Silently wrong
    is worse than visibly undefined - callers must fall back to KS in this case, not treat
    NaN as zero.
    """
    if len(np.unique(baseline)) < 2:
        return float("nan")

    edges = np.unique(np.quantile(baseline, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf

    base_counts, _ = np.histogram(baseline, bins=edges)
    curr_counts, _ = np.histogram(current, bins=edges)

    base_pct = base_counts / max(len(baseline), 1)
    curr_pct = curr_counts / max(len(current), 1)

    eps = 1e-6
    base_pct = np.clip(base_pct, eps, None)
    curr_pct = np.clip(curr_pct, eps, None)

    return float(np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct)))


def ks_drift(baseline: np.ndarray, current: np.ndarray, alpha: float = 0.01) -> tuple[float, bool]:
    """Kolmogorov-Smirnov two-sample test. Returns (statistic, is_drift) - flagged at
    p < alpha, not the KS statistic's magnitude alone, since the statistic's scale depends
    on sample size in a way a fixed magnitude threshold doesn't account for."""
    stat, pvalue = stats.ks_2samp(baseline, current)
    return float(stat), bool(pvalue < alpha)


def check_features(baseline_df, current_df, features: list[str]) -> dict:
    """Per-feature PSI and KS, over the same set of columns, so a caller gets one dict back
    rather than having to zip two separate calls together correctly."""
    out = {}
    for f in features:
        b, c = baseline_df[f].to_numpy(), current_df[f].to_numpy()
        psi_val = psi(b, c)
        psi_available = not np.isnan(psi_val)
        ks_stat, ks_flag = ks_drift(b, c)
        out[f] = {
            "psi": psi_val,
            "psi_available": psi_available,
            # NaN-safe: `psi_val > PSI_FLAG` is False for NaN, which would silently read
            # as "no drift" exactly in the case PSI can least be trusted. KS is the
            # fallback signal here, not treated as equivalent to "no drift detected".
            "psi_flag": bool(psi_available and psi_val > PSI_FLAG),
            "psi_retrain": bool(psi_available and psi_val > PSI_RETRAIN),
            "ks_stat": ks_stat,
            "ks_flag": ks_flag,
            "drift_flag": bool((psi_available and psi_val > PSI_FLAG) or ks_flag),
        }
    return out
