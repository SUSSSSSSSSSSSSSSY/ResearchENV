from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

import hqlab


def deep_merge(a: dict, b: dict) -> dict:
    """Merge nested dictionaries into an independent copy."""
    merged = deepcopy(a)
    for key, value in b.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def parse_override(s: str) -> tuple[list[str], Any]:
    """Parse a dotted key and its YAML value from an override."""
    key, separator, raw = s.partition("=")
    if not separator:
        raise ValueError(f"Expected KEY=VALUE, got {s!r}")
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            pass
    return key.split("."), value


def set_by_path(cfg: dict, path: list[str], value: Any) -> None:
    """Set a dotted-path value, with numeric components indexing lists."""
    current = cfg
    for key in path[:-1]:
        if key.isdigit():
            current = current[int(key)]
        else:
            current = current.setdefault(key, {})
    key = path[-1]
    current[int(key) if key.isdigit() else key] = value


def load_config(
    path: str | Path,
    overrides: Sequence[str] = (),
    variant: str | None = None,
    seed: int | None = None,
    base_path: str | Path | None = None,
) -> dict:
    """Resolve defaults, experiment, variant, overrides and seed in order."""
    if base_path is None:
        base_path = Path(hqlab.__file__).parents[1] / "configs" / "base.yaml"
    base = yaml.safe_load(Path(base_path).read_text(encoding="utf-8"))
    experiment = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = deep_merge(base or {}, experiment or {})
    if variant is not None:
        for key, value in cfg["variants"][variant].items():
            set_by_path(cfg, key.split("."), deepcopy(value))
        cfg["variant"] = variant
    for override in overrides:
        key, value = parse_override(override)
        set_by_path(cfg, key, value)
    if seed is not None:
        cfg["seed"] = seed
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    """Write the resolved configuration as UTF-8 YAML."""
    with Path(path).open("w", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False, allow_unicode=True)
