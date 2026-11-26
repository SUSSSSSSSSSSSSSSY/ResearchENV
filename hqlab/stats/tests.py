from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats
from statsmodels.stats.multitest import multipletests


def mcnemar_test(correct_a: ArrayLike, correct_b: ArrayLike, exact: bool | None = None) -> dict:
    """Test the discordant pairs in two aligned correctness vectors."""
    a, other = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    if a.shape != other.shape:
        raise ValueError("Correctness arrays must have matching shapes")
    b, c = int(np.count_nonzero(a & ~other)), int(np.count_nonzero(~a & other))
    total = b + c
    if exact is None:
        exact = total < 25
    if not total:
        statistic, pvalue = 0.0, 1.0
    elif exact:
        statistic = min(b, c)
        pvalue = min(1.0, 2 * stats.binom.cdf(statistic, total, 0.5))
    else:
        statistic = (abs(b - c) - 1) ** 2 / total
        pvalue = stats.chi2.sf(statistic, 1)
    return {
        "b": b, "c": c, "statistic": statistic, "pvalue": float(pvalue),
        "method": "exact" if exact else "chi2",
    }


def holm(pvalues: ArrayLike) -> np.ndarray:
    """Adjust a vector of p-values using Holm's method."""
    values = np.asarray(pvalues, dtype=float)
    return multipletests(values, method="holm")[1] if values.size else values


def welch_t(a: ArrayLike, b: ArrayLike) -> dict[str, float]:
    """Apply Welch's t-test to two independent samples."""
    result = stats.ttest_ind(a, b, equal_var=False)
    return {"statistic": float(result.statistic), "pvalue": float(result.pvalue)}


def mann_whitney(a: ArrayLike, b: ArrayLike) -> dict[str, float]:
    """Apply the two-sided Mann-Whitney U test."""
    result = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"statistic": float(result.statistic), "pvalue": float(result.pvalue)}


def bootstrap_ci(
    x: ArrayLike, statistic: Callable[..., float] = np.mean,
    n_resamples: int = 10000, confidence: float = 0.95, seed: int = 0,
) -> tuple[float, float]:
    """Return the percentile bootstrap interval of a scalar statistic."""
    sample = np.asarray(x)
    if len(sample) == 0:
        return float("nan"), float("nan")
    if len(sample) == 1:
        value = float(statistic(sample))
        return value, value
    interval = stats.bootstrap(
        (sample,), statistic, n_resamples=n_resamples, confidence_level=confidence,
        method="percentile", rng=np.random.default_rng(seed), batch=256,
    ).confidence_interval
    return float(interval.low), float(interval.high)


def paired_bootstrap_diff(
    correct_a: ArrayLike, correct_b: ArrayLike, n_resamples: int = 10000,
    confidence: float = 0.95, seed: int = 0,
) -> tuple[float, float, float]:
    """Estimate and bootstrap the mean accuracy difference over paired images."""
    a, b = np.asarray(correct_a, dtype=float), np.asarray(correct_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Correctness arrays must have matching shapes")
    differences = a - b
    low, high = bootstrap_ci(differences, n_resamples=n_resamples, confidence=confidence, seed=seed)
    return float(differences.mean()), low, high
