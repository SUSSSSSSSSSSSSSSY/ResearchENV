import re
from dataclasses import dataclass
from math import ceil

import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import Tensor
from torch.nn import functional as F
from torchvision.datasets import FashionMNIST, MNIST

from hqlab.data.transforms import downsample, extract_patches


@dataclass
class Split:
    """Features (N, ...), labels (N,) and official split indices (N,)."""

    x: Tensor
    y: Tensor
    idx: Tensor

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class DataSplits:
    """Train, validation and test splits with feature and label metadata."""

    train: Split
    val: Split
    test: Split
    n_classes: int
    feature_shape: tuple[int, ...]
    meta: dict


def _labels(targets: Tensor, classes: list[int] | None) -> np.ndarray:
    if not isinstance(classes, list):
        return targets.numpy()
    mapped = np.full(len(targets), -1, dtype=np.int64)
    original = targets.numpy()
    for label, original_label in enumerate(classes):
        mapped[original == original_label] = label
    return mapped


def _subset(
    ids: np.ndarray, labels: np.ndarray, n_classes: int,
    fraction: float, rng: np.random.Generator,
) -> np.ndarray:
    selected = []
    for label in range(n_classes):
        perm = rng.permutation(ids[labels[ids] == label])
        selected.append(perm[:max(1, round(fraction * len(perm)))])
    return np.concatenate(selected)


def _make_split(images: Tensor, labels: np.ndarray, ids: np.ndarray) -> Split:
    idx = torch.from_numpy(np.sort(ids)).to(torch.int64)
    x = images[idx].to(torch.float32).div_(255)
    y = torch.from_numpy(labels[idx.numpy()]).to(torch.int64)
    return Split(x, y, idx)


def _pca_features(splits: tuple[Split, ...], k: int) -> dict:
    pca = PCA(n_components=k, svd_solver="full")
    pca.fit(splits[0].x.flatten(1).numpy())
    projected = [
        torch.from_numpy(pca.transform(split.x.flatten(1).numpy())).to(torch.float32)
        if len(split) else split.x.new_empty((0, k))
        for split in splits
    ]
    minimum = projected[0].amin(dim=0)
    maximum = projected[0].amax(dim=0)
    span = maximum - minimum
    span = torch.where(span == 0, 1, span)
    for split, values in zip(splits, projected):
        split.x = (values - minimum) / span
    return {"pca": {"model": pca, "min": minimum, "max": maximum}}


def _apply_features(splits: tuple[Split, ...], features: str) -> dict:
    if features == "flat784":
        for split in splits:
            split.x = split.x.flatten(1)
        return {}
    if features == "image":
        for split in splits:
            split.x = split.x.unsqueeze(1)
        return {}

    match = re.fullmatch(r"down([1-9][0-9]*)x\1", features)
    if match:
        k = int(match[1])
        for split in splits:
            split.x = downsample(split.x, k)
        return {}

    match = re.fullmatch(r"pca([1-9][0-9]*)", features)
    if match:
        return _pca_features(splits, int(match[1]))

    match = re.fullmatch(r"patches([1-9][0-9]*)s([1-9][0-9]*)", features)
    if match:
        k, stride = map(int, match.groups())
        m = ceil((28 - k) / stride) + 1
        total_pad = (m - 1) * stride + k - 28
        before = total_pad // 2
        after = total_pad - before
        for split in splits:
            padded = F.pad(split.x, (before, after, before, after)) if total_pad else split.x
            split.x, positions = extract_patches(padded, k, stride)
        return {"patch_positions": positions}

    raise ValueError(f"Unknown features: {features!r}")


def load_data(data_cfg: dict) -> DataSplits:
    """Build deterministic splits with original indices and configured features."""
    datasets = {"mnist": MNIST, "fashion_mnist": FashionMNIST}
    name = data_cfg["name"]
    if name not in datasets:
        raise ValueError(f"Unknown dataset: {name!r}")
    dataset = datasets[name]
    root = data_cfg["root"]
    download = data_cfg.get("download", False)
    official_train = dataset(root, train=True, download=download)
    official_test = dataset(root, train=False, download=download)

    classes = data_cfg.get("classes")
    n_classes = len(classes) if classes else 10
    train_labels = _labels(official_train.targets, classes)
    test_labels = _labels(official_test.targets, classes)
    split_seed = data_cfg["split_seed"]
    val_fraction = data_cfg["val_fraction"]
    rng = np.random.default_rng(split_seed)
    train_by_class, val_by_class = [], []
    for label in range(n_classes):
        ids = np.flatnonzero(train_labels == label)
        perm = rng.permutation(ids)
        n_val = round(val_fraction * len(ids))
        val_by_class.append(perm[:n_val])
        train_by_class.append(perm[n_val:])

    train_ids = np.concatenate(train_by_class)
    val_ids = np.concatenate(val_by_class)
    test_ids = np.flatnonzero(test_labels >= 0)
    subset = data_cfg["subset"]
    if subset < 1.0:
        rng = np.random.default_rng(split_seed + 1)
        train_ids = _subset(train_ids, train_labels, n_classes, subset, rng)
        val_ids = _subset(val_ids, train_labels, n_classes, subset, rng)
        test_ids = _subset(test_ids, test_labels, n_classes, subset, rng)

    train = _make_split(official_train.data, train_labels, train_ids)
    val = _make_split(official_train.data, train_labels, val_ids)
    test = _make_split(official_test.data, test_labels, test_ids)
    meta = _apply_features((train, val, test), data_cfg.get("features", "flat784"))
    return DataSplits(train, val, test, n_classes, tuple(train.x.shape[1:]), meta)
