"""M1 - skeleton: config loading/resolving, run folders, git hash capture, run.py entry point."""
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from hqlab.config import deep_merge, load_config, parse_override, save_config
from hqlab.runlog import create_run_dir, git_info, make_run_id, package_versions

E0 = "configs/experiments/E0_dressed.yaml"


def test_parse_override_types():
    assert parse_override("train.batch=32") == (["train", "batch"], 32)
    assert parse_override("model.quantum=false") == (["model", "quantum"], False)
    assert parse_override("backend.shots=null") == (["backend", "shots"], None)
    assert parse_override("train.stages.0.lr=1e-3")[1] == pytest.approx(1e-3)
    assert parse_override("eval.shots_sweep=[10, 20]") == (["eval", "shots_sweep"], [10, 20])
    assert parse_override("data.name=fashion_mnist") == (["data", "name"], "fashion_mnist")
    with pytest.raises(ValueError):
        parse_override("no_equals_sign")


def test_deep_merge_recurses_dicts_and_replaces_lists():
    a = {"x": {"y": 1, "z": [1, 2]}, "k": 1}
    b = {"x": {"z": [3]}, "new": 2}
    out = deep_merge(a, b)
    assert out == {"x": {"y": 1, "z": [3]}, "k": 1, "new": 2}
    assert a == {"x": {"y": 1, "z": [1, 2]}, "k": 1}, "deep_merge must not mutate its inputs"


def test_load_config_precedence(repo_root):
    cfg = load_config(repo_root / E0)
    # from base.yaml only
    assert cfg["data"]["split_seed"] == 12345
    assert cfg["backend"]["dtype"] == "complex64"
    # experiment file overrides base
    assert cfg["experiment"] == "E0"
    assert cfg["model"]["encoder_hidden"] == [64]
    assert cfg["model"]["qlayer"]["n_qubits"] == 4
    assert cfg["model"]["qlayer"]["readout"] == "z"   # nested key kept from merge
    assert cfg["model"]["twin"]["mode"] == "masked"   # nested key from base survives
    # variant < --set < seed
    cfg2 = load_config(repo_root / E0, overrides=["model.quantum=true", "train.batch=128"],
                       variant="twin", seed=7)
    assert cfg2["variant"] == "twin"
    assert cfg2["model"]["quantum"] is True           # --set wins over variant
    assert cfg2["train"]["batch"] == 128
    assert cfg2["seed"] == 7
    cfg3 = load_config(repo_root / E0, variant="twin")
    assert cfg3["model"]["quantum"] is False
    assert cfg3["seed"] == 100                        # base default
    with pytest.raises((KeyError, ValueError)):
        load_config(repo_root / E0, variant="does_not_exist")


def test_list_index_override(repo_root):
    cfg = load_config(repo_root / E0, overrides=["train.stages.0.epochs=1"])
    assert cfg["train"]["stages"][0]["epochs"] == 1
    assert cfg["train"]["stages"][0]["lr_quantum"] == pytest.approx(1e-2)


def test_resolved_config_roundtrip(tmp_path, repo_root):
    cfg = load_config(repo_root / E0, variant="quantum", seed=101)
    p = tmp_path / "c.yaml"
    save_config(cfg, p)
    assert yaml.safe_load(p.read_text(encoding="utf-8")) == cfg
    # a saved resolved config reloads to the same dict (rerun from the run folder)
    assert load_config(p, variant="quantum", seed=101) == cfg


def test_make_run_id():
    cfg = {"experiment": "E2", "variant": "q-reup", "seed": 3}
    rid = make_run_id(cfg, now=datetime(2026, 11, 27, 10, 12, 5))
    assert rid == "E2-q-reup-s3-20261127T101205"


def test_create_run_dir(tmp_path, repo_root):
    cfg = load_config(repo_root / E0, variant="quantum", seed=101,
                      overrides=[f"logging.runs_dir={tmp_path.as_posix()}"])
    now = datetime(2026, 11, 27, 10, 12, 5)
    d1 = create_run_dir(cfg, now=now)
    d2 = create_run_dir(cfg, now=now)  # same second -> must not collide
    assert d1 != d2
    assert d1.parent == tmp_path / "E0"
    assert d1.name == "E0-quantum-s101-20261127T101205"
    assert yaml.safe_load((d1 / "config.yaml").read_text(encoding="utf-8")) == cfg
    env = json.loads((d1 / "env.json").read_text(encoding="utf-8"))
    for key in ("git_hash", "git_dirty", "python", "platform", "packages", "cuda_available", "command"):
        assert key in env, key
    for pkg in ("torch", "pennylane", "numpy", "scipy", "pandas"):
        assert env["packages"][pkg], pkg


def test_package_versions_match_installed():
    import pennylane
    import torch
    v = package_versions()
    assert v["torch"] == torch.__version__
    assert v["pennylane"] == pennylane.__version__


def test_git_info_in_temp_repo(tmp_path):
    def git(*args):
        return subprocess.run(["git", "-C", str(tmp_path), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "a.txt").write_text("1")
    git("add", "a.txt")
    git("commit", "-q", "-m", "init")
    info = git_info(tmp_path)
    assert info["git_hash"] == git("rev-parse", "--short", "HEAD")
    assert re.fullmatch(r"[0-9a-f]{7,40}", info["git_hash"])
    assert info["git_dirty"] is False
    (tmp_path / "a.txt").write_text("2")
    assert git_info(tmp_path)["git_dirty"] is True


def test_git_info_outside_repo(tmp_path):
    info = git_info(tmp_path)
    assert info["git_hash"] is None


def test_run_py_dry_run(tmp_path, repo_root, python_exe):
    proc = subprocess.run(
        [python_exe, "run.py", E0, "--variant", "twin", "--seed", "101", "--dry-run",
         "--set", f"logging.runs_dir={tmp_path.as_posix()}"],
        cwd=repo_root, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    last = proc.stdout.strip().splitlines()[-1]
    assert last.startswith("run_dir: "), proc.stdout
    run_dir = Path(last[len("run_dir: "):].strip())
    assert run_dir.is_dir() and run_dir.parent == tmp_path / "E0"
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["variant"] == "twin" and cfg["seed"] == 101 and cfg["model"]["quantum"] is False
    assert (run_dir / "env.json").is_file()
