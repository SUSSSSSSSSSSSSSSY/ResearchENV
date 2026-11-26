import os
from collections.abc import Sequence
from pathlib import Path
from tempfile import mkstemp

import pandas as pd

COLUMNS: list[tuple[str, str]] = [
    ("run_id", "str"), ("experiment", "str"), ("variant", "str"), ("is_quantum", "bool"),
    ("seed", "int"), ("git_hash", "str"), ("config_path", "str"), ("dataset", "str"),
    ("subset", "float"), ("n_qubits", "int"), ("circuit_layers", "int"), ("params_classical", "int"),
    ("params_quantum", "int"), ("params_slot", "int"), ("backend", "str"), ("shots", "int"),
    ("noise_model", "str"), ("epochs_run", "int"), ("test_acc", "float"), ("test_loss", "float"),
    ("val_acc_best", "float"), ("ece", "float"), ("label_flip_rate_1k", "float"),
    ("grad_var_quantum_init", "float"), ("mean_return", "float"), ("return_std", "float"),
    ("wall_clock_s", "float"), ("circuit_evals", "int"), ("epoch_time_s", "float"),
    ("predictions_path", "str"), ("outcome", "str"), ("created", "str"),
]
_DTYPES = {"str": "string", "bool": "boolean", "int": "Int64", "float": "Float64"}
_SCHEMA = {name: _DTYPES[kind] for name, kind in COLUMNS}


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    return df.reindex(columns=list(_SCHEMA)).astype(_SCHEMA)


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        df.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def append_result(row: dict, path: str | Path) -> None:
    """Append one nullable result row and atomically replace the parquet file."""
    unknown = row.keys() - _SCHEMA.keys()
    if unknown:
        raise ValueError(f"Unknown result columns: {sorted(unknown)}")
    path = Path(path)
    updated = pd.concat([load_results(path), _normalize(pd.DataFrame([row]))], ignore_index=True)
    _write(updated, path)


def load_results(path: str | Path) -> pd.DataFrame:
    """Load result rows in schema order with nullable column types."""
    path = Path(path)
    df = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    return _normalize(df)


def set_outcome(
    path: str | Path, experiment: str, outcome: str, variants: Sequence[str] | None = None,
) -> None:
    """Set the outcome for matching result rows."""
    if outcome not in {"positive", "negative", "null"}:
        raise ValueError(f"Unknown outcome: {outcome!r}")
    path = Path(path)
    df = load_results(path)
    selected = df["experiment"] == experiment
    if variants is not None:
        selected &= df["variant"].isin(variants)
    df.loc[selected, "outcome"] = outcome
    _write(df, path)
