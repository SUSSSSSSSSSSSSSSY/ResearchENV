"""M6 - eval + stats: metrics, shot sweep, McNemar, bootstrap, Holm, Welch, Mann-Whitney, results row.

Milestone test: McNemar and bootstrap match SciPy / statsmodels on synthetic data.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.stats as st
import torch
from sklearn.metrics import confusion_matrix as sk_confusion
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from statsmodels.stats.multitest import multipletests

from hqlab.eval import (confusion_matrix, evaluate, expected_calibration_error, pair_accuracy,
                        per_class_f1, shot_sweep)
from hqlab.results import COLUMNS, append_result, load_results, set_outcome
from hqlab.stats import (bootstrap_ci, compare_returns, holm, mann_whitney, mcnemar_test,
                         paired_bootstrap_diff, welch_t)


# ---------------------------------------------------------------- statistics vs references

@pytest.mark.parametrize("seed", range(20))
def test_mcnemar_matches_statsmodels(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 400))
    a = rng.random(n) < rng.uniform(0.5, 0.95)
    b = np.where(rng.random(n) < rng.uniform(0.0, 0.3), ~a, a)
    r = mcnemar_test(a, b)
    nb, nc = int(np.sum(a & ~b)), int(np.sum(~a & b))
    assert (r["b"], r["c"]) == (nb, nc)
    table = [[np.sum(a & b), nb], [nc, np.sum(~a & ~b)]]
    exact = nb + nc < 25
    ref = sm_mcnemar(table, exact=exact, correction=True)
    assert r["method"] == ("exact" if exact else "chi2")
    if nb + nc > 0:
        assert r["pvalue"] == pytest.approx(ref.pvalue, rel=1e-9, abs=1e-12)
        assert r["statistic"] == pytest.approx(ref.statistic, rel=1e-9)
    for forced in (True, False):
        if nb + nc > 0:
            ref2 = sm_mcnemar(table, exact=forced, correction=True)
            assert mcnemar_test(a, b, exact=forced)["pvalue"] == pytest.approx(ref2.pvalue, rel=1e-9, abs=1e-12)


def test_mcnemar_no_discordant_pairs():
    a = np.array([True, False, True])
    r = mcnemar_test(a, a)
    assert r["b"] == r["c"] == 0 and r["pvalue"] == 1.0


def test_holm_matches_statsmodels():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.random(int(rng.integers(1, 12))) ** 2
        assert np.allclose(holm(p), multipletests(p, method="holm")[1])


def test_welch_and_mann_whitney_match_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 10), rng.normal(0.5, 2, 12)
    w = welch_t(a, b)
    ref = st.ttest_ind(a, b, equal_var=False)
    assert w["statistic"] == pytest.approx(ref.statistic) and w["pvalue"] == pytest.approx(ref.pvalue)
    m = mann_whitney(a, b)
    ref = st.mannwhitneyu(a, b, alternative="two-sided")
    assert m["statistic"] == pytest.approx(ref.statistic) and m["pvalue"] == pytest.approx(ref.pvalue)


def test_bootstrap_ci_matches_scipy_percentile():
    rng = np.random.default_rng(2)
    for _ in range(5):
        x = rng.normal(rng.uniform(-1, 1), rng.uniform(0.5, 2), 200)
        lo, hi = bootstrap_ci(x, n_resamples=20000, confidence=0.95, seed=3)
        ref = st.bootstrap((x,), np.mean, n_resamples=20000, confidence_level=0.95, method="percentile",
                           random_state=np.random.default_rng(4)).confidence_interval
        width = ref.high - ref.low
        assert abs(lo - ref.low) < 0.05 * width and abs(hi - ref.high) < 0.05 * width
        assert lo < x.mean() < hi
    assert bootstrap_ci(x, seed=7) == bootstrap_ci(x, seed=7)


def test_paired_bootstrap_diff():
    rng = np.random.default_rng(5)
    a = rng.random(2000) < 0.9
    b = rng.random(2000) < 0.8
    d, lo, hi = paired_bootstrap_diff(a, b, n_resamples=5000, seed=0)
    assert d == pytest.approx(a.mean() - b.mean())
    assert lo < d < hi and lo > 0


# ---------------------------------------------------------------- metrics

def test_confusion_f1_pairs():
    rng = np.random.default_rng(6)
    y = rng.integers(0, 10, 500)
    yh = np.where(rng.random(500) < 0.7, y, rng.integers(0, 10, 500))
    assert np.array_equal(confusion_matrix(y, yh, 10), sk_confusion(y, yh, labels=range(10)))
    assert np.allclose(per_class_f1(y, yh, 10), f1_score(y, yh, labels=range(10), average=None, zero_division=0))
    pa = pair_accuracy(y, yh, [[3, 5], [4, 9]])
    m = np.isin(y, [3, 5])
    assert pa["3-5"] == pytest.approx(np.mean(yh[m] == y[m]))
    assert set(pa) == {"3-5", "4-9"}


def test_ece_definition():
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(1000, 10)) * 3
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = rng.integers(0, 10, 1000)
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, 16)
    ref = 0.0
    for b in range(15):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.any():
            ref += m.mean() * abs(np.mean(pred[m] == y[m]) - conf[m].mean())
    assert expected_calibration_error(probs, y, bins=15) == pytest.approx(ref)


class _Toy(torch.nn.Module):
    """Dressed-like toy model with a quantum slot, for evaluation tests."""

    def __init__(self, quantum=True):
        super().__init__()
        from hqlab.layers import QuantumLayer
        torch.manual_seed(0)
        self.encoder = torch.nn.Linear(4, 2)
        q = QuantumLayer(2, 2, "angle_y", "strong", "z")
        self.quantum = q if quantum else q.twin(generator=torch.Generator().manual_seed(0))
        self.head = torch.nn.Linear(2, 3)

    def forward(self, x):
        return self.head(self.quantum(torch.tanh(self.encoder(x)) * 1.5))


def _split(n=300):
    from hqlab.data import Split
    g = torch.Generator().manual_seed(0)
    x = torch.rand(n, 4, generator=g)
    y = torch.randint(0, 3, (n,), generator=g)
    return Split(x=x, y=y, idx=torch.arange(n))


def test_evaluate_outputs():
    s = _split()
    r = evaluate(_Toy(), s, n_classes=3, batch=128, pairs=[[0, 1]])
    assert set(r) >= {"acc", "loss", "y_pred", "probs", "confusion", "f1", "ece", "pair_acc"}
    assert r["probs"].shape == (300, 3) and np.allclose(r["probs"].sum(1), 1, atol=1e-5)
    assert r["acc"] == pytest.approx(np.mean(r["y_pred"] == s.y.numpy()))
    assert r["confusion"].sum() == 300


def test_shot_sweep():
    s = _split(200)
    model = _Toy()
    res = shot_sweep(model, s, shots_list=[50, 100000], repeats=3, seed=0, batch=64)
    assert set(res["per_shots"]) == {50, 100000}
    lo, hi = res["per_shots"][50], res["per_shots"][100000]
    assert set(lo) >= {"acc_mean", "acc_std", "flip_rate"}
    assert 0 <= hi["flip_rate"] <= lo["flip_rate"] and lo["flip_rate"] > 0
    assert hi["flip_rate"] < 0.05
    again = shot_sweep(model, s, shots_list=[50], repeats=3, seed=0, batch=64)
    assert again["per_shots"][50] == lo                                   # deterministic for a seed
    assert all(q.shots is None for q in model.modules() if hasattr(q, "set_shots"))  # restored to exact
    assert shot_sweep(_Toy(quantum=False), s, shots_list=[50], repeats=2) is None


# ---------------------------------------------------------------- results file

def test_results_schema_and_append(tmp_path):
    names = [c for c, _ in COLUMNS]
    for col in ("run_id", "experiment", "variant", "is_quantum", "seed", "git_hash", "config_path", "dataset",
                "subset", "n_qubits", "circuit_layers", "params_classical", "params_quantum", "params_slot",
                "backend", "shots", "noise_model", "epochs_run", "test_acc", "test_loss", "val_acc_best", "ece",
                "label_flip_rate_1k", "grad_var_quantum_init", "mean_return", "return_std", "wall_clock_s",
                "circuit_evals", "epoch_time_s", "predictions_path", "outcome", "created"):
        assert col in names, col
    p = tmp_path / "results" / "results.parquet"
    append_result({"run_id": "E9-q-s0", "experiment": "E9", "variant": "q", "is_quantum": True, "seed": 0,
                   "test_acc": 0.9, "shots": None}, p)
    append_result({"run_id": "E9-t-s0", "experiment": "E9", "variant": "t", "is_quantum": False, "seed": 0,
                   "test_acc": 0.8, "shots": 1000}, p)
    df = load_results(p)
    assert list(df.columns) == names and len(df) == 2
    assert df["test_acc"].tolist() == [0.9, 0.8]
    assert pd.isna(df["outcome"]).all()
    with pytest.raises(ValueError):
        append_result({"run_id": "x", "not_a_column": 1}, p)
    set_outcome(p, "E9", "null")
    assert load_results(p)["outcome"].tolist() == ["null", "null"]
    with pytest.raises(ValueError):
        set_outcome(p, "E9", "maybe")


def test_compare_returns_on_synthetic_rows():
    rng = np.random.default_rng(8)
    rows = []
    for v, mu in (("q", 300.0), ("c", 250.0)):
        for s in range(10):
            rows.append({"experiment": "E5", "variant": v, "seed": s, "mean_return": mu + rng.normal(0, 30)})
    df = pd.DataFrame(rows)
    r = compare_returns(df, "E5", "q", "c")
    a = df[df.variant == "q"].mean_return.values
    b = df[df.variant == "c"].mean_return.values
    assert r["welch"]["pvalue"] == pytest.approx(st.ttest_ind(a, b, equal_var=False).pvalue)
    assert r["mann_whitney"]["pvalue"] == pytest.approx(st.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    assert r["mean_a"] == pytest.approx(a.mean()) and r["std_a"] == pytest.approx(a.std(ddof=1))
    assert r["n_a"] == r["n_b"] == 10
