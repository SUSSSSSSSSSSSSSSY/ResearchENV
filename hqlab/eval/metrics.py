from collections.abc import Sequence

import numpy as np
import torch
from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix
from sklearn.metrics import f1_score
from torch import Tensor, nn
from torch.nn import functional as F

from hqlab.data import Split


def confusion_matrix(y: np.ndarray, y_pred: np.ndarray, C: int) -> np.ndarray:
    """Return a (C, C) confusion matrix with true labels as rows."""
    return sklearn_confusion_matrix(y, y_pred, labels=range(C))


def per_class_f1(y: np.ndarray, y_pred: np.ndarray, C: int) -> np.ndarray:
    """Return a (C,) vector of F1 scores ordered by class index."""
    return f1_score(y, y_pred, labels=range(C), average=None, zero_division=0)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Calculate ECE from (N, C) probabilities and (N,) labels."""
    if bins < 1:
        raise ValueError("bins must be positive")
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, bins + 1)
    error = 0.0
    for k in range(bins):
        above = confidence >= 0 if k == 0 else confidence > edges[k]
        selected = above & (confidence <= edges[k + 1])
        if selected.any():
            error += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    return float(error)


def pair_accuracy(
    y: np.ndarray, y_pred: np.ndarray, pairs: Sequence[Sequence[int]],
) -> dict[str, float | None]:
    """Calculate accuracy for examples whose true labels belong to each pair."""
    result = {}
    for a, b in pairs:
        selected = (y == a) | (y == b)
        result[f"{a}-{b}"] = float((y[selected] == y_pred[selected]).mean()) if selected.any() else None
    return result


@torch.no_grad()
def _predict_logits(model: nn.Module, x: Tensor, batch: int, device: str | torch.device) -> Tensor:
    chunks = []
    for inputs in x.split(batch):
        out = model(inputs.to(device))
        logits = out["logits"] if isinstance(out, dict) else out
        chunks.append(logits.cpu())
    return torch.cat(chunks)


def evaluate(
    model: nn.Module, split: Split, n_classes: int, batch: int = 1000,
    pairs: Sequence[Sequence[int]] | None = None, ece_bins: int = 15,
    device: str | torch.device = "cpu",
) -> dict:
    """Evaluate a split and return aggregate metrics and per-example predictions."""
    model.eval()
    logits = _predict_logits(model, split.x, batch, device) if len(split) else torch.empty((0, n_classes))
    labels = split.y.cpu()
    y = labels.numpy()
    probs = logits.float().softmax(dim=1).numpy()
    y_pred = logits.argmax(dim=1).numpy()
    return {
        "acc": float((y == y_pred).mean()) if len(y) else float("nan"),
        "loss": float(F.cross_entropy(logits, labels)) if len(y) else float("nan"),
        "y_pred": y_pred,
        "probs": probs,
        "confusion": confusion_matrix(y, y_pred, n_classes),
        "f1": per_class_f1(y, y_pred, n_classes),
        "ece": expected_calibration_error(probs, y, ece_bins),
        "pair_acc": pair_accuracy(y, y_pred, pairs) if n_classes == 10 and pairs is not None else None,
    }
