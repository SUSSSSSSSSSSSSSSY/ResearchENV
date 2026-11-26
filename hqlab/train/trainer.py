import csv
import os
import random
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Adam, Optimizer, SGD

from hqlab.data import DataSplits, Split
from hqlab.diagnostics import count_circuit_evals, grad_variance
from hqlab.layers.twin import MaskedMLP
from hqlab.models import quantum_layers


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed the Python, NumPy and torch random number generators."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def resolve_stages(stages: list[dict]) -> list[dict]:
    """Resolve stage defaults, inherited learning rates and rate scaling."""
    resolved = []
    for k, stage in enumerate(stages):
        lr = stage.get("lr", resolved[-1]["lr"] if resolved else 1e-3)
        lr_quantum = stage.get("lr_quantum", resolved[-1]["lr_quantum"] if resolved else lr)
        scale = stage.get("lr_scale", 1.0)
        resolved.append({
            "name": stage.get("name", f"stage{k}"),
            "epochs": stage["epochs"],
            "lr": lr * scale,
            "lr_quantum": lr_quantum * scale,
            "freeze": list(stage.get("freeze", [])),
            "quantum": stage.get("quantum", True),
            "init_quantum": stage.get("init_quantum"),
        })
    return resolved


_METRIC_COLUMNS = (
    "stage", "stage_epoch", "epoch", "train_loss", "train_acc", "val_loss", "val_acc",
    "lr", "lr_quantum", "epoch_time_s", "circuit_evals",
)


class Trainer:
    """Train a classifier through ordered stages on in-memory data splits."""

    def __init__(
        self, model: nn.Module, data: DataSplits, cfg: dict, run_dir: Path | None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.data = data
        self.cfg = cfg
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.device = torch.device(device)
        self.on_stage_start: Callable[[int, dict, nn.Module], None] | None = None

    def make_optimizer(self, stage: dict) -> Optimizer:
        """Build the stage optimizer from the currently trainable parameters."""
        layers = quantum_layers(self.model)
        for _, layer in layers:
            if layer.classical_mode:
                layer._get_stage_twin()
        slot_params = {id(layer.weights) for _, layer in layers}
        config = self.cfg["train"]
        if config.get("twin_lr", "quantum") == "quantum":
            slot_params.update(
                id(param) for child in self.model.modules() if isinstance(child, MaskedMLP)
                for param in child.parameters()
            )
        classical, quantum = [], []
        for param in self.model.parameters():
            if param.requires_grad:
                (quantum if id(param) in slot_params else classical).append(param)
        groups = [
            {"name": name, "params": params, "lr": lr}
            for name, params, lr in (
                ("classical", classical, stage["lr"]), ("quantum", quantum, stage["lr_quantum"]),
            ) if params
        ]
        optimizer = config.get("optimizer", "adam")
        if optimizer == "adam":
            return Adam(groups)
        if optimizer == "sgd":
            return SGD(groups, momentum=0.9)
        raise ValueError(f"Unknown optimizer: {optimizer!r}")

    def _run_epoch(
        self, split: Split, batch: int, order: Tensor | None = None,
        optimizer: Optimizer | None = None,
    ) -> tuple[float, float]:
        training = optimizer is not None
        self.model.train(training)
        loss_sum = 0.0
        correct = 0
        with torch.set_grad_enabled(training):
            for start in range(0, len(split), batch):
                ids = slice(start, start + batch) if order is None else order[start:start + batch]
                x, y = split.x[ids].to(self.device), split.y[ids].to(self.device)
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                out = self.model(x)
                logits = out["logits"] if isinstance(out, dict) else out
                loss = F.cross_entropy(logits, y)
                if isinstance(out, dict):
                    loss = loss + out.get("aux_loss", 0)
                if optimizer is not None:
                    loss.backward()
                    optimizer.step()
                loss_sum += float(loss.detach()) * len(y)
                correct += int((logits.argmax(dim=1) == y).sum())
        if not len(split):
            return float("nan"), float("nan")
        return loss_sum / len(split), correct / len(split)

    def _fixed_batches(self) -> list[tuple[Tensor, Tensor]]:
        config = self.cfg.get("diagnostics", {})
        if not config.get("grad_var", False):
            return []
        train = self.data.train
        generator = torch.Generator().manual_seed(self.cfg["seed"] + 1)
        order = torch.randperm(len(train), generator=generator)
        batch = self.cfg["train"]["batch"]
        return [
            (train.x[ids].to(self.device), train.y[ids].to(self.device))
            for ids in order.split(batch)[:config["grad_var_batches"]] if len(ids)
        ]

    def _snapshot(self) -> dict[str, Tensor]:
        # Stage twins are discarded at the end of each stage. Save the state
        # of the persistent model even when the best epoch used a stage twin.
        transient = tuple(
            f"{name + '.' if name else ''}stage_twin."
            for name, layer in quantum_layers(self.model) if layer.classical_mode
        )
        return {
            name: value.detach().cpu().clone()
            for name, value in self.model.state_dict().items()
            if not name.startswith(transient)
        }

    def fit(self) -> dict:
        """Fit all stages and return epoch metrics and checkpoint statistics."""
        start = perf_counter()
        start_evals = count_circuit_evals(self.model)
        train = self.cfg["train"]
        seed = self.cfg["seed"]
        generator = torch.Generator().manual_seed(seed)
        batches = self._fixed_batches()
        initial = grad_variance(self.model, batches) if batches else {}
        history = []
        best_loss, best_acc, best_state = float("inf"), float("nan"), None
        patience = train.get("early_stopping", {}).get("patience")
        stages = resolve_stages(train["stages"])
        any_quantum_stage = any(s["quantum"] is not False for s in stages)
        checkpoint_dir = None if self.run_dir is None else self.run_dir / "checkpoints"
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        fields = list(_METRIC_COLUMNS)
        if batches:
            fields.extend(
                f"grad_var_{name}" for name, child in self.model.named_children()
                if any(True for _ in child.parameters())
            )
        metrics = nullcontext(None) if self.run_dir is None else (self.run_dir / "metrics.csv").open(
            "w", newline="", encoding="utf-8",
        )
        with metrics as stream:
            writer = csv.DictWriter(stream, fields) if stream is not None else None
            if writer is not None:
                writer.writeheader()
            for k, stage in enumerate(stages):
                if self.on_stage_start is not None:
                    self.on_stage_start(k, stage, self.model)
                layers = [layer for _, layer in quantum_layers(self.model)]
                if stage["init_quantum"] is not None:
                    init_generator = torch.Generator().manual_seed(seed + 31 * k)
                    for layer in layers:
                        layer.reset_parameters(stage["init_quantum"], init_generator)
                frozen = {
                    p: p.requires_grad
                    for name in stage["freeze"] for p in self.model.get_submodule(name).parameters()
                }
                for p in frozen:
                    p.requires_grad_(False)
                try:
                    for layer in layers:
                        layer.set_classical_mode(stage["quantum"] is False)
                    optimizer = self.make_optimizer(stage) if stage["epochs"] else None
                    stage_best, stale = float("inf"), 0
                    for stage_epoch in range(1, stage["epochs"] + 1):
                        epoch_start = perf_counter()
                        before = count_circuit_evals(self.model)
                        order = torch.randperm(len(self.data.train), generator=generator)
                        train_loss, train_acc = self._run_epoch(self.data.train, train["batch"], order, optimizer)
                        val_loss, val_acc = self._run_epoch(self.data.val, self.cfg["eval"]["batch"])
                        variances = grad_variance(self.model, batches) if batches else {}
                        row = {
                            "stage": stage["name"], "stage_epoch": stage_epoch, "epoch": len(history) + 1,
                            "train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss,
                            "val_acc": val_acc, "lr": stage["lr"], "lr_quantum": stage["lr_quantum"],
                            "epoch_time_s": perf_counter() - epoch_start,
                            "circuit_evals": count_circuit_evals(self.model) - before,
                            **{f"grad_var_{name}": value for name, value in variances.items()},
                        }
                        history.append(row)
                        if writer is not None:
                            writer.writerow(row)
                            stream.flush()
                        # Best-epoch selection ignores classical-pretraining stages (quantum: false), judged
                        # by the stage config so quantum and twin variants follow the same rule.
                        eligible = stage["quantum"] is not False or not any_quantum_stage
                        if eligible and val_loss < best_loss:
                            best_loss, best_acc = val_loss, val_acc
                            state = self._snapshot()
                            if checkpoint_dir is not None:
                                torch.save(state, checkpoint_dir / "best.pt")
                            else:
                                best_state = state
                        if val_loss < stage_best:
                            stage_best, stale = val_loss, 0
                        else:
                            stale += 1
                            if patience is not None and stale >= patience:
                                break
                finally:
                    for layer in layers:
                        layer.set_classical_mode(False)
                    for p, requires_grad in frozen.items():
                        p.requires_grad_(requires_grad)
                if checkpoint_dir is not None:
                    name = stage["name"]
                    torch.save(
                        {"model": self.model.state_dict(), "stage": k, "epoch": len(history)},
                        checkpoint_dir / f"stage{k}_{name}.pt",
                    )
        if train.get("restore_best", True) and best_loss < float("inf"):
            if checkpoint_dir is not None:
                best_state = torch.load(checkpoint_dir / "best.pt", map_location="cpu", weights_only=True)
            self.model.load_state_dict(best_state)
        return {
            "history": history, "epochs_run": len(history), "best_val_loss": best_loss,
            "val_acc_best": best_acc, "wall_clock_s": perf_counter() - start,
            "circuit_evals": count_circuit_evals(self.model) - start_evals,
            "grad_var_init": initial,
            "epoch_time_s": sum(row["epoch_time_s"] for row in history) / len(history) if history else 0.0,
        }

    @torch.no_grad()
    def predict(self, split_name: str) -> Tensor:
        """Return CPU logits (N, n_classes) for the selected split."""
        self.model.eval()
        split = getattr(self.data, split_name)
        outputs = []
        for x in split.x.split(self.cfg["eval"]["batch"]):
            if len(x):
                out = self.model(x.to(self.device))
                outputs.append((out["logits"] if isinstance(out, dict) else out).cpu())
        return torch.cat(outputs) if outputs else torch.empty((0, self.data.n_classes))
