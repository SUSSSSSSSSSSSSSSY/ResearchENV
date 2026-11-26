import json
import subprocess
from pathlib import Path

import numpy as np

from hqlab import runlog
from hqlab.data import load_data
from hqlab.eval import evaluate, shot_sweep
from hqlab.layers import count_trainable
from hqlab.layers.twin import MaskedMLP
from hqlab.models import build_model, quantum_layers
from hqlab.results import append_result
from hqlab.sim.noise import noise_model_name
from hqlab.train import Trainer, set_seed


class PreregistrationError(RuntimeError):
    """Raised when a reserved seed fails the pre-registration gate."""


def check_preregistration(
    cfg: dict, repo: str | Path | None = None, allow_dirty: bool = False,
) -> tuple[bool, str]:
    """Verify the hypothesis card and tracked code for a reserved seed."""
    if cfg["seed"] >= 100:
        return True, "dev seed"

    repo = runlog.repo_root() if repo is None else Path(repo)
    card = f"hypotheses/{cfg['experiment']}.md"
    if not (repo / card).is_file():
        return False, f"{card} is missing"

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)

    try:
        committed = git("cat-file", "-e", f"HEAD:{card}")
        card_status = git("status", "--porcelain", "--untracked-files=all", "--", card)
        if committed.returncode or card_status.returncode or card_status.stdout.strip():
            return False, f"commit {card} and leave it unchanged before using a final seed"
        if not allow_dirty:
            code_status = git(
                "status", "--porcelain", "--untracked-files=no", "--", "hqlab/", "configs/", "run.py",
            )
            if code_status.returncode:
                return False, "could not verify that tracked code is clean"
            if code_status.stdout.strip():
                return False, "uncommitted changes in hqlab/, configs/, or run.py"
    except OSError:
        return False, f"could not verify the commit for {card}"
    return True, f"{card} is committed and unchanged"


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(runlog.json_safe(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _result_metadata(cfg: dict, run_dir: Path, model) -> dict:
    metadata = json.loads((run_dir / "env.json").read_text(encoding="utf-8"))
    layers = quantum_layers(model)
    slots = [module for _, module in layers]
    slots.extend(child for child in model.modules() if isinstance(child, MaskedMLP))
    params_slot = sum(count_trainable(slot) for slot in slots)
    settings = cfg["model"]["qlayer"]
    backend = cfg["backend"]
    return {
        "run_id": run_dir.name, "experiment": cfg["experiment"], "variant": cfg["variant"],
        "is_quantum": cfg["model"]["quantum"], "seed": cfg["seed"], "git_hash": metadata["git_hash"],
        "config_path": str(run_dir / "config.yaml"), "n_qubits": settings["n_qubits"],
        "circuit_layers": settings["layers"], "params_classical": count_trainable(model) - params_slot,
        "params_quantum": sum(layer.n_params for _, layer in layers), "params_slot": params_slot,
        "backend": backend["name"], "shots": backend["shots"],
        "noise_model": noise_model_name(backend.get("noise")), "created": metadata["created"],
    }


def _run_rl(cfg: dict, run_dir: Path) -> dict:
    from hqlab.rl import make_env, run_rl

    summary = run_rl(cfg, run_dir)
    env = make_env(cfg["rl"]["env"], cfg["seed"] * 1000)
    try:
        model = build_model(cfg, env.observation_space.shape, int(env.action_space.n))
    finally:
        env.close()
    result = _result_metadata(cfg, run_dir, model)
    result.update(
        dataset=cfg["rl"]["env"], subset=None, epochs_run=None, mean_return=summary["mean_return"],
        return_std=summary["return_std"], wall_clock_s=summary["wall_clock_s"],
        circuit_evals=summary["circuit_evals"],
    )
    append_result(result, cfg["logging"]["results_path"])
    return summary


def run_experiment(cfg: dict, allow_dirty: bool = False) -> dict:
    """Train and evaluate one resolved config and record the run artifacts."""
    accepted, reason = check_preregistration(cfg, allow_dirty=allow_dirty)
    if not accepted:
        raise PreregistrationError(reason)
    run_dir = runlog.create_run_dir(cfg).resolve()
    if cfg["task"] == "rl":
        return _run_rl(cfg, run_dir)

    set_seed(cfg["seed"])
    data = load_data(cfg["data"])
    model = build_model(cfg, data.feature_shape, data.n_classes)
    device = cfg["device"]
    fit = Trainer(model, data, cfg, run_dir, device=device).fit()
    evaluation = cfg["eval"]
    test = evaluate(
        model, data.test, data.n_classes, batch=evaluation["batch"], pairs=evaluation["pairs"],
        ece_bins=evaluation["ece_bins"], device=device,
    )
    predictions = run_dir / "test_preds.npz"
    np.savez(
        predictions, idx=data.test.idx.cpu().numpy(), y_true=data.test.y.cpu().numpy(),
        y_pred=test["y_pred"], probs=test["probs"],
    )

    layers = quantum_layers(model)
    flip_rate_1k = None
    if layers:
        shots = shot_sweep(
            model, data.test, evaluation["shots_sweep"], evaluation["repeats"], seed=cfg["seed"],
            batch=evaluation["batch"], subset=evaluation["shots_subset"], device=device,
        )
        _write_json(run_dir / "shots.json", shots)
        flip_rate_1k = shots["per_shots"].get(1000, {}).get("flip_rate")

    summary = {
        "run_dir": str(run_dir), "run_id": run_dir.name, "experiment": cfg["experiment"],
        "variant": cfg["variant"], "seed": cfg["seed"], "test_acc": test["acc"],
        "test_loss": test["loss"], "n_test": len(data.test), "ece": test["ece"],
        "pair_acc": test["pair_acc"], "confusion": test["confusion"].tolist(), "f1": test["f1"].tolist(),
    }
    training_fields = (
        "val_acc_best", "best_val_loss", "epochs_run", "wall_clock_s", "epoch_time_s",
        "circuit_evals", "grad_var_init",
    )
    summary.update({key: fit[key] for key in training_fields})
    _write_json(run_dir / "summary.json", summary)

    result = _result_metadata(cfg, run_dir, model)
    result.update({
        "dataset": cfg["data"]["name"], "subset": cfg["data"]["subset"],
        "epochs_run": fit["epochs_run"], "test_acc": test["acc"], "test_loss": test["loss"],
        "val_acc_best": fit["val_acc_best"], "ece": test["ece"], "label_flip_rate_1k": flip_rate_1k,
        "grad_var_quantum_init": fit["grad_var_init"].get("quantum"), "wall_clock_s": fit["wall_clock_s"],
        "circuit_evals": fit["circuit_evals"], "epoch_time_s": fit["epoch_time_s"],
        "predictions_path": str(predictions),
    })
    append_result(result, cfg["logging"]["results_path"])
    return summary
