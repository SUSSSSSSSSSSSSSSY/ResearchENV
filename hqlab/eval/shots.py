from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from hqlab.data import Split
from hqlab.eval.metrics import _predict_logits
from hqlab.models import quantum_layers


def set_shots(
    model: nn.Module, shots: int | None, seed_or_generator: int | torch.Generator | None = None,
) -> None:
    """Set the shot count and shared sampling generator on all quantum layers."""
    generator = seed_or_generator
    if isinstance(seed_or_generator, int):
        generator = torch.Generator().manual_seed(seed_or_generator)
    for _, layer in quantum_layers(model):
        layer.set_shots(shots, generator)


def shot_sweep(
    model: nn.Module, split: Split, shots_list: Sequence[int], repeats: int,
    seed: int = 0, batch: int = 1000, subset: int | None = None,
    device: str | torch.device = "cpu",
) -> dict | None:
    """Compare exact and finite-shot labels on the selected evaluation images."""
    if not quantum_layers(model):
        return None
    if repeats < 1 and len(shots_list):
        raise ValueError("repeats must be positive")
    x, y = split.x[:subset], split.y[:subset].cpu()
    model.eval()
    try:
        set_shots(model, None)
        exact = _predict_logits(model, x, batch, device).argmax(1) if len(y) else y
        accuracy = float((exact == y).double().mean())
        per_shots = {}
        for count in shots_list:
            n = int(count)
            accuracies, flips = [], []
            for r in range(repeats):
                set_shots(model, n, seed * 1_000_003 + n * 101 + r)
                pred = _predict_logits(model, x, batch, device).argmax(1) if len(y) else y
                accuracies.append(float((pred == y).double().mean()))
                flips.append(float((pred != exact).double().mean()))
            per_shots[n] = {
                "acc_mean": float(np.mean(accuracies)),
                "acc_std": float(np.std(accuracies)),
                "flip_rate": float(np.mean(flips)),
            }
        return {"exact_acc": accuracy, "per_shots": per_shots}
    finally:
        set_shots(model, None)
