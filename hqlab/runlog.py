import json
import math
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from itertools import count
from pathlib import Path
from typing import Any

import torch

import hqlab
from hqlab.config import save_config

_PACKAGES = (
    "torch",
    "torchvision",
    "pennylane",
    "pennylane_lightning",
    "numpy",
    "scipy",
    "statsmodels",
    "pandas",
    "pyarrow",
    "PyYAML",
    "scikit-learn",
    "gymnasium",
    "qiskit",
    "qiskit-aer",
)


def repo_root() -> Path:
    """Return the repository containing hqlab."""
    return Path(hqlab.__file__).resolve().parents[1]


def git_info(path: str | Path | None = None) -> dict:
    """Return the short commit hash and tracked-file status when available."""
    if path is None:
        path = repo_root()
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=path, check=True, capture_output=True, text=True,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=path, check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError, ValueError):
        return {"git_hash": None, "git_dirty": None}
    return {"git_hash": commit.stdout.strip(), "git_dirty": bool(status.stdout.strip())}


def package_versions() -> dict[str, str | None]:
    """Return installed versions for the experiment dependencies."""
    versions = {}
    for name in _PACKAGES:
        try:
            versions[name.lower()] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name.lower()] = None
    return versions


def make_run_id(cfg: dict, now: datetime | None = None) -> str:
    """Build a run identifier from the resolved config and start time."""
    if now is None:
        now = datetime.now()
    experiment = cfg.get("experiment") or "adhoc"
    return f"{experiment}-{cfg['variant']}-s{cfg['seed']}-{now:%Y%m%dT%H%M%S}"


def create_run_dir(cfg: dict, now: datetime | None = None) -> Path:
    """Create a unique run directory and record config and environment."""
    if now is None:
        now = datetime.now()
    parent = Path(cfg["logging"]["runs_dir"]) / (cfg.get("experiment") or "adhoc")
    run_id = make_run_id(cfg, now)
    for suffix in count():
        run_dir = parent / (f"{run_id}-{suffix}" if suffix else run_id)
        try:
            run_dir.mkdir(parents=True)
        except FileExistsError:
            continue
        break

    save_config(cfg, run_dir / "config.yaml")
    env = {
        **git_info(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "cuda_available": torch.cuda.is_available(),
        "command": " ".join(sys.argv),
        "created": now.isoformat(),
    }
    with (run_dir / "env.json").open("w", encoding="utf-8") as stream:
        json.dump(env, stream, indent=2)
    return run_dir


def json_safe(value: Any) -> Any:
    """Return ``value`` with NaN/inf floats replaced by None (recursively), so JSON output is strict."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value
