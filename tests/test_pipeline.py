"""End-to-end pipeline: run_experiment -> run folder -> results row; pre-registration gate; run.py CLI;
variant comparison from results.parquet."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from hqlab.config import load_config
from hqlab.pipeline import check_preregistration, run_experiment
from hqlab.results import COLUMNS, load_results
from hqlab.stats import compare_variants

E0 = "configs/experiments/E0_dressed.yaml"


@pytest.fixture(scope="module", autouse=True)
def _cwd(repo_root):
    old = os.getcwd()
    os.chdir(repo_root)
    yield
    os.chdir(old)


def tiny(tmp_path, variant, seed, *extra):
    return load_config(E0, variant=variant, seed=seed, overrides=[
        "data.subset=0.02", "train.stages=[{name: main, epochs: 1, lr: 0.002, lr_quantum: 0.02}]",
        "eval.shots_sweep=[100, 1000]", "eval.repeats=2", "eval.shots_subset=150",
        f"logging.runs_dir={(tmp_path / 'runs').as_posix()}",
        f"logging.results_path={(tmp_path / 'results.parquet').as_posix()}", *extra])


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pipe")
    out = {}
    for variant in ("quantum", "twin"):
        for seed in (101, 102):
            out[(variant, seed)] = run_experiment(tiny(tmp, variant, seed))
    return tmp, out


def test_run_folder_contents(two_runs):
    tmp, out = two_runs
    s = out[("quantum", 101)]
    d = Path(s["run_dir"])
    for f in ("config.yaml", "env.json", "metrics.csv", "summary.json", "test_preds.npz", "shots.json"):
        assert (d / f).is_file(), f
    assert (d / "checkpoints" / "best.pt").is_file()
    preds = np.load(d / "test_preds.npz")
    assert set(preds.files) >= {"idx", "y_true", "y_pred", "probs"}
    assert len(preds["y_pred"]) == s["n_test"]
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    assert summary["test_acc"] == pytest.approx(s["test_acc"])
    assert not (Path(out[("twin", 101)]["run_dir"]) / "shots.json").exists()   # twin: no shot sweep


def test_results_rows(two_runs):
    tmp, out = two_runs
    df = load_results(tmp / "results.parquet")
    assert list(df.columns) == [c for c, _ in COLUMNS]
    assert len(df) == 4
    q = df[(df.variant == "quantum") & (df.seed == 101)].iloc[0]
    t = df[(df.variant == "twin") & (df.seed == 101)].iloc[0]
    assert bool(q.is_quantum) and not bool(t.is_quantum)
    assert q.experiment == "E0" and q.dataset == "mnist" and q.subset == pytest.approx(0.02)
    assert q.n_qubits == 4 and q.circuit_layers == 4
    assert q.params_quantum == 48 and q.params_slot == 48 and t.params_quantum == 0 and t.params_slot == 48
    assert q.params_classical == t.params_classical == 50500 + 50
    assert q.backend == "torchsim" and pd.isna(q.shots)
    assert 0.0 < q.test_acc <= 1.0 and q.epochs_run == 1
    assert q.label_flip_rate_1k is not None and not pd.isna(q.label_flip_rate_1k)
    assert pd.isna(t.label_flip_rate_1k)
    assert q.grad_var_quantum_init > 0
    assert q.circuit_evals > 0 and t.circuit_evals == 0
    assert q.wall_clock_s > 0 and q.epoch_time_s > 0
    assert Path(q.predictions_path).is_file()
    assert pd.isna(q.outcome)
    assert q.git_hash == json.loads((Path(out[("quantum", 101)]["run_dir"]) / "env.json").read_text())["git_hash"]


def test_rerun_same_seed_reproduces(two_runs, tmp_path):
    tmp, out = two_runs
    again = run_experiment(tiny(tmp_path, "quantum", 101))
    assert again["test_acc"] == out[("quantum", 101)]["test_acc"]
    assert again["test_loss"] == out[("quantum", 101)]["test_loss"]


def test_compare_variants(two_runs):
    tmp, out = two_runs
    df = load_results(tmp / "results.parquet")
    r = compare_variants(df, "E0", "quantum", "twin")
    ps = r["per_seed"]
    assert list(ps["seed"]) == [101, 102]
    for col in ("acc_a", "acc_b", "b", "c", "pvalue", "pvalue_holm", "significant"):
        assert col in ps.columns, col
    assert np.all(ps["pvalue_holm"] >= ps["pvalue"] - 1e-12)
    assert r["n_seeds"] == 2 and 0 <= r["n_significant"] <= 2
    for k in ("mean_a", "std_a", "mean_b", "std_b", "diff_ci", "direction"):
        assert k in r, k


# ---------------------------------------------------------------- pre-registration gate

def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture()
def fake_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "hypotheses").mkdir(parents=True)
    (repo / "hqlab").mkdir()
    (repo / "hqlab" / "x.py").write_text("a = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_prereg_dev_seed_always_allowed(fake_repo):
    ok, why = check_preregistration({"experiment": "E7", "seed": 100}, repo=fake_repo)
    assert ok


def test_prereg_requires_committed_card(fake_repo):
    cfg = {"experiment": "E7", "seed": 0}
    ok, why = check_preregistration(cfg, repo=fake_repo)
    assert not ok and "hypotheses/E7.md" in why
    (fake_repo / "hypotheses" / "E7.md").write_text("# E7\n")
    ok, why = check_preregistration(cfg, repo=fake_repo)
    assert not ok and "commit" in why.lower()
    _git(fake_repo, "add", "-A")
    _git(fake_repo, "commit", "-q", "-m", "card")
    assert check_preregistration(cfg, repo=fake_repo)[0]
    (fake_repo / "hypotheses" / "E7.md").write_text("# E7 edited after the fact\n")
    assert not check_preregistration(cfg, repo=fake_repo)[0]


def test_prereg_requires_clean_code_for_final_runs(fake_repo):
    (fake_repo / "hypotheses" / "E7.md").write_text("# E7\n")
    _git(fake_repo, "add", "-A")
    _git(fake_repo, "commit", "-q", "-m", "card")
    (fake_repo / "hqlab" / "x.py").write_text("a = 2\n")
    cfg = {"experiment": "E7", "seed": 3}
    ok, why = check_preregistration(cfg, repo=fake_repo)
    assert not ok and "uncommitted" in why.lower()
    assert check_preregistration(cfg, repo=fake_repo, allow_dirty=True)[0]


# ---------------------------------------------------------------- CLI

def test_cli_single_run_and_final_seed_gate(tmp_path, repo_root, python_exe):
    base = [python_exe, "run.py", E0, "--set", "data.subset=0.01",
            "--set", "train.stages=[{epochs: 1, lr: 0.002, lr_quantum: 0.02}]",
            "--set", "eval.shots_sweep=[100]", "--set", "eval.repeats=1", "--set", "eval.shots_subset=50",
            "--set", f"logging.runs_dir={(tmp_path / 'runs').as_posix()}",
            "--set", f"logging.results_path={(tmp_path / 'r.parquet').as_posix()}"]
    p = subprocess.run(base + ["--variant", "twin", "--seed", "105"], cwd=repo_root, capture_output=True,
                       text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip().splitlines()[-1].startswith("run_dir: ")
    assert len(load_results(tmp_path / "r.parquet")) == 1
    # final seeds against an experiment without a hypothesis card -> refused with exit code 2
    p = subprocess.run(base + ["--variant", "twin", "--seed", "0", "--set", "experiment=E_NO_CARD"],
                       cwd=repo_root, capture_output=True, text=True, timeout=600)
    assert p.returncode == 2 and "hypotheses/E_NO_CARD.md" in p.stderr


def test_cli_all_runs_every_variant_and_seed(tmp_path, repo_root, python_exe):
    exp = tmp_path / "EX.yaml"
    cfg = yaml.safe_load((repo_root / E0).read_text(encoding="utf-8"))
    cfg["seeds"] = [101, 102]
    exp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    p = subprocess.run([python_exe, "run.py", str(exp), "--all", "--set", "data.subset=0.01",
                        "--set", "train.stages=[{epochs: 1, lr: 0.002, lr_quantum: 0.02}]",
                        "--set", "eval.shots_sweep=[100]", "--set", "eval.repeats=1",
                        "--set", "eval.shots_subset=50",
                        "--set", f"logging.runs_dir={(tmp_path / 'runs').as_posix()}",
                        "--set", f"logging.results_path={(tmp_path / 'r.parquet').as_posix()}"],
                       cwd=repo_root, capture_output=True, text=True, timeout=1200)
    assert p.returncode == 0, p.stderr
    df = load_results(tmp_path / "r.parquet")
    assert sorted(zip(df.variant, df.seed)) == [("quantum", 101), ("quantum", 102), ("twin", 101), ("twin", 102)]
