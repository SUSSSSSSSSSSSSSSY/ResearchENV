"""M9 - RL module: Gymnasium CartPole, A2C loop, quantum critic, return statistics (needed for E5)."""
import os

import numpy as np
import pandas as pd
import pytest
import torch

from hqlab.config import load_config
from hqlab.layers import QuantumLayer, count_trainable
from hqlab.layers.twin import MaskedMLP
from hqlab.models import build_model
from hqlab.pipeline import run_experiment
from hqlab.results import load_results
from hqlab.rl import make_env, train_a2c
from hqlab.stats import compare_returns

E5 = "configs/experiments/E5_critic.yaml"


@pytest.fixture(scope="module", autouse=True)
def _cwd(repo_root):
    old = os.getcwd()
    os.chdir(repo_root)
    yield
    os.chdir(old)


def cfg(variant, seed=101, *extra, steps=2000):
    return load_config(E5, variant=variant, seed=seed,
                       overrides=[f"rl.total_steps={steps}", "rl.log_every=1000", "rl.eval_episodes=3", *extra])


def test_env_seeding():
    a, b = make_env("CartPole-v1", seed=3), make_env("CartPole-v1", seed=3)
    oa, _ = a.reset(seed=3)
    ob, _ = b.reset(seed=3)
    assert np.array_equal(oa, ob)


def test_e5_config_variants():
    c = load_config(E5)
    assert c["task"] == "rl" and c["model"]["name"] == "actor_critic"
    assert set(c["variants"]) == {"mlp", "quantum_exact", "quantum_shots"}
    assert c["seeds"] == list(range(10))
    assert load_config(E5, variant="mlp")["model"]["quantum"] is False
    assert load_config(E5, variant="quantum_shots")["backend"]["shots"] == 1000


def test_actor_critic_model_and_pairing():
    mq = build_model(cfg("quantum_exact", seed=5), (4,), 2)
    mt = build_model(cfg("mlp", seed=5), (4,), 2)
    assert isinstance(mq.critic.quantum, QuantumLayer) and isinstance(mt.critic.quantum, MaskedMLP)
    assert count_trainable(mq.critic.quantum) == count_trainable(mt.critic.quantum)
    for (k, a), (_, b) in zip(mq.actor.state_dict().items(), mt.actor.state_dict().items()):
        assert torch.equal(a, b), k                       # identical actor initialisation across variants
    obs = torch.rand(7, 4)
    logits, value = mq(obs)
    assert logits.shape == (7, 2) and value.shape == (7,)


def test_a2c_short_run_is_deterministic(tmp_path):
    r1 = train_a2c(cfg("mlp"), run_dir=tmp_path / "a")
    r2 = train_a2c(cfg("mlp"), run_dir=tmp_path / "b")
    assert r1["eval_returns"] == r2["eval_returns"]
    m1, m2 = pd.read_csv(tmp_path / "a" / "metrics.csv"), pd.read_csv(tmp_path / "b" / "metrics.csv")
    cols = [c for c in m1.columns if not c.endswith("time_s")]
    pd.testing.assert_frame_equal(m1[cols], m2[cols])
    for c in ("step", "episode_return_mean", "td_error_var", "actor_loss", "critic_loss", "entropy"):
        assert c in m1.columns, c
    assert set(r1) >= {"eval_returns", "mean_return", "return_std", "wall_clock_s", "circuit_evals", "steps"}
    assert r1["steps"] >= 2000 and len(r1["eval_returns"]) == 3


def test_quantum_critic_runs_and_counts_circuits(tmp_path):
    r = train_a2c(cfg("quantum_exact", steps=800), run_dir=None)
    assert r["circuit_evals"] > 0
    rs = train_a2c(cfg("quantum_shots", steps=800), run_dir=None)
    assert rs["circuit_evals"] > 0 and np.isfinite(rs["mean_return"])


@pytest.mark.slow
def test_a2c_learns_cartpole_with_mlp_critic():
    finals = [train_a2c(cfg("mlp", seed=s, steps=50000), run_dir=None)["mean_return"] for s in (101, 102)]
    assert np.mean(finals) >= 100, finals                          # random policy: about 22


def test_rl_pipeline_row_and_return_statistics(tmp_path):
    rows = []
    for variant in ("mlp", "quantum_exact"):
        for seed in (101, 102):
            c = cfg(variant, seed, f"logging.runs_dir={(tmp_path / 'runs').as_posix()}",
                    f"logging.results_path={(tmp_path / 'r.parquet').as_posix()}", steps=1000)
            rows.append(run_experiment(c))
    df = load_results(tmp_path / "r.parquet")
    assert len(df) == 4
    assert df["mean_return"].notna().all() and df["return_std"].notna().all()
    assert df["test_acc"].isna().all()
    assert set(df["variant"]) == {"mlp", "quantum_exact"}
    r = compare_returns(df, "E5", "quantum_exact", "mlp")
    for k in ("welch", "mann_whitney", "mean_a", "std_a", "mean_b", "std_b", "n_a", "n_b"):
        assert k in r, k
    assert r["n_a"] == r["n_b"] == 2
