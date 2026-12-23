"""Data drift detection with PSI and the KS test, for each feature.

These methods compare the distribution of the inputs with the training data. Concept drift
is detected separately in concept_drift.py.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

PSI_FLAG = 0.2
PSI_RETRAIN = 0.25


def psi(baseline: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. The limits of the bins are the quantiles of the training
    data. A value above 0.2 is marked as a change, and a value above 0.25 is commonly used
    as a signal to retrain.

    Returns NaN when the training data does not have enough variance to define the bins. In
    ELEC2, the features vicprice, vicdemand and transfer are constant in the training data.
    A value of 0.0 would be interpreted as no change, although these features become
    variable later. In this case the KS test should be used.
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
    """Kolmogorov-Smirnov test for two samples. Returns (statistic, is_drift). The decision
    uses the p-value, because the scale of the statistic depends on the number of samples.
    """
    stat, pvalue = stats.ks_2samp(baseline, current)
    return float(stat), bool(pvalue < alpha)


def check_features(baseline_df, current_df, features: list[str]) -> dict:
    """PSI and KS for each feature, in one dictionary."""
    out = {}
    for f in features:
        b, c = baseline_df[f].to_numpy(), current_df[f].to_numpy()
        psi_val = psi(b, c)
        psi_available = not np.isnan(psi_val)
        ks_stat, ks_flag = ks_drift(b, c)
        out[f] = {
            "psi": psi_val,
            "psi_available": psi_available,
            # psi_val > PSI_FLAG is False when PSI is NaN. In that case the result depends
            # only on the KS test.
            "psi_flag": bool(psi_available and psi_val > PSI_FLAG),
            "psi_retrain": bool(psi_available and psi_val > PSI_RETRAIN),
            "ks_stat": ks_stat,
            "ks_flag": ks_flag,
            "drift_flag": bool((psi_available and psi_val > PSI_FLAG) or ks_flag),
        }
    return out
