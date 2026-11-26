from math import ceil

import numpy as np
import pandas as pd

from hqlab.stats.tests import bootstrap_ci, holm, mann_whitney, mcnemar_test, welch_t

_SEED_COLUMNS = ["seed", "acc_a", "acc_b", "b", "c", "pvalue"]


def _mean_std(values: np.ndarray) -> tuple[float, float]:
    mean = float(values.mean()) if len(values) else float("nan")
    std = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
    return mean, std


def compare_variants(
    df: pd.DataFrame, experiment: str, variant_a: str, variant_b: str, alpha: float = 0.05,
) -> dict:
    """Compare aligned classification predictions and report paired seed statistics."""
    available = df[(df["experiment"] == experiment) & df["test_acc"].notna()]
    a = available[available["variant"] == variant_a].drop_duplicates("seed", keep="last").set_index("seed")
    b = available[available["variant"] == variant_b].drop_duplicates("seed", keep="last").set_index("seed")
    records = []
    for seed in a.index.intersection(b.index).sort_values():
        row_a, row_b = a.loc[seed], b.loc[seed]
        with np.load(row_a["predictions_path"]) as pred_a, np.load(row_b["predictions_path"]) as pred_b:
            assert np.array_equal(pred_a["idx"], pred_b["idx"]), f"Prediction indices differ for seed {seed}"
            test = mcnemar_test(pred_a["y_pred"] == pred_a["y_true"], pred_b["y_pred"] == pred_b["y_true"])
        records.append((seed, row_a["test_acc"], row_b["test_acc"], test["b"], test["c"], test["pvalue"]))

    per_seed = pd.DataFrame(records, columns=_SEED_COLUMNS)
    per_seed["pvalue_holm"] = holm(per_seed["pvalue"])
    per_seed["significant"] = per_seed["pvalue_holm"] < alpha
    n_seeds = len(per_seed)
    n_significant = int(per_seed["significant"].sum())
    acc_a, acc_b = (per_seed[name].to_numpy(dtype=float) for name in ("acc_a", "acc_b"))
    mean_a, std_a = _mean_std(acc_a)
    mean_b, std_b = _mean_std(acc_b)
    diffs = acc_a - acc_b
    # A direction is declared only when enough seeds are significant IN THAT SAME direction; seeds that
    # are significant in opposite directions do not add up.
    n_sig_a = int((per_seed["significant"] & (per_seed["acc_a"] > per_seed["acc_b"])).sum())
    n_sig_b = int((per_seed["significant"] & (per_seed["acc_b"] > per_seed["acc_a"])).sum())
    needed = ceil(0.8 * n_seeds)
    direction = "none"
    if n_seeds and n_sig_a >= needed:
        direction = "a>b"
    elif n_seeds and n_sig_b >= needed:
        direction = "b>a"
    return {
        "per_seed": per_seed, "n_seeds": n_seeds, "n_significant": n_significant,
        "n_significant_a_better": n_sig_a, "n_significant_b_better": n_sig_b,
        "mean_a": mean_a, "std_a": std_a, "mean_b": mean_b, "std_b": std_b,
        "diff_ci": bootstrap_ci(diffs), "direction": direction,
    }


def compare_returns(df: pd.DataFrame, experiment: str, variant_a: str, variant_b: str) -> dict:
    """Compare independent per-run returns for two experiment variants."""
    selected = df[df["experiment"] == experiment]
    a, b = (
        selected.loc[selected["variant"] == variant, "mean_return"].dropna().to_numpy(dtype=float)
        for variant in (variant_a, variant_b)
    )
    mean_a, std_a = _mean_std(a)
    mean_b, std_b = _mean_std(b)
    return {
        "welch": welch_t(a, b), "mann_whitney": mann_whitney(a, b),
        "mean_a": mean_a, "std_a": std_a, "mean_b": mean_b, "std_b": std_b,
        "n_a": len(a), "n_b": len(b),
    }
