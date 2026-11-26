"""M2 - data: loaders, fixed splits, stratified subset, transforms (downsample, PCA, patches, 3-vectors)."""
import numpy as np
import pytest
import torch

from hqlab.data import load_data
from hqlab.data.transforms import downsample, extract_patches, group_vectors


def cfg(**kw):
    base = {"root": "data/raw", "download": False, "name": "mnist", "classes": None, "subset": 0.05,
            "split_seed": 12345, "val_fraction": 0.1, "features": "flat784"}
    base.update(kw)
    return base


@pytest.fixture(scope="module", autouse=True)
def _cwd(repo_root):
    import os
    old = os.getcwd()
    os.chdir(repo_root)
    yield
    os.chdir(old)


def _same(a, b):
    for s in ("train", "val", "test"):
        A, B = getattr(a, s), getattr(b, s)
        assert torch.equal(A.x, B.x) and torch.equal(A.y, B.y) and torch.equal(A.idx, B.idx), s


def test_two_loads_identical():
    _same(load_data(cfg()), load_data(cfg()))


def test_different_split_seed_differs():
    a, b = load_data(cfg()), load_data(cfg(split_seed=999))
    assert not torch.equal(a.val.idx, b.val.idx)


def test_full_split_partition_and_stratification():
    d = load_data(cfg(subset=1.0))
    assert len(d.train) + len(d.val) == 60000
    assert len(d.test) == 10000
    tr, va = set(d.train.idx.tolist()), set(d.val.idx.tolist())
    assert not tr & va and len(tr | va) == 60000
    assert d.n_classes == 10
    # stratified validation split: per class, round(0.1 * n_c)
    full_counts = torch.bincount(torch.cat([d.train.y, d.val.y]), minlength=10)
    val_counts = torch.bincount(d.val.y, minlength=10)
    for c in range(10):
        assert abs(int(val_counts[c]) - round(0.1 * int(full_counts[c]))) <= 1
    # indices sorted ascending within each split; x float32 in [0, 1]; y int64
    for s in (d.train, d.val, d.test):
        assert torch.all(s.idx[1:] > s.idx[:-1])
        assert s.x.dtype == torch.float32 and s.y.dtype == torch.int64 and s.idx.dtype == torch.int64
        assert s.x.shape[1:] == (784,)
        assert float(s.x.min()) >= 0.0 and float(s.x.max()) <= 1.0


def test_labels_match_official_dataset():
    import torchvision
    d = load_data(cfg(subset=0.02))
    ref_tr = torchvision.datasets.MNIST("data/raw", train=True, download=False)
    ref_te = torchvision.datasets.MNIST("data/raw", train=False, download=False)
    assert torch.equal(d.train.y, ref_tr.targets[d.train.idx])
    assert torch.equal(d.test.y, ref_te.targets[d.test.idx])
    assert torch.allclose(d.test.x, ref_te.data[d.test.idx].reshape(-1, 784).float() / 255.0)


def test_subset_stratified_all_splits():
    full = load_data(cfg(subset=1.0))
    sub = load_data(cfg(subset=0.1))
    for s in ("train", "val", "test"):
        F, S = getattr(full, s), getattr(sub, s)
        assert set(S.idx.tolist()) <= set(F.idx.tolist()), s
        fc, sc = torch.bincount(F.y, minlength=10), torch.bincount(S.y, minlength=10)
        for c in range(10):
            assert abs(int(sc[c]) - round(0.1 * int(fc[c]))) <= 1, (s, c)


def test_binary_classes_relabelled():
    d = load_data(cfg(classes=[3, 5], subset=0.2))
    assert d.n_classes == 2
    import torchvision
    ref = torchvision.datasets.MNIST("data/raw", train=False, download=False).targets
    orig = ref[d.test.idx]
    assert set(orig.tolist()) == {3, 5}
    assert torch.equal(d.test.y, (orig == 5).long())  # 3 -> 0, 5 -> 1 (listed order)


def test_fashion_mnist_loads():
    d = load_data(cfg(name="fashion_mnist", subset=0.02))
    assert d.n_classes == 10 and d.train.x.shape[1] == 784


def test_feature_variants():
    img = load_data(cfg(features="image", subset=0.02))
    assert img.train.x.shape[1:] == (1, 28, 28)
    d7 = load_data(cfg(features="down7x7", subset=0.02))
    assert d7.train.x.shape[1:] == (49,)
    expect = torch.nn.functional.avg_pool2d(img.train.x, 4).reshape(-1, 49)
    assert torch.allclose(d7.train.x, expect, atol=1e-6)
    d4 = load_data(cfg(features="down4x4", subset=0.02))
    assert d4.train.x.shape[1:] == (16,)
    pca = load_data(cfg(features="pca16", subset=0.05))
    assert pca.train.x.shape[1:] == (16,)
    assert torch.allclose(pca.train.x.min(0).values, torch.zeros(16), atol=1e-6)
    assert torch.allclose(pca.train.x.max(0).values, torch.ones(16), atol=1e-6)
    pca2 = load_data(cfg(features="pca16", subset=0.05))
    assert torch.equal(pca.test.x, pca2.test.x)
    pt = load_data(cfg(features="patches3s3", subset=0.02))
    # 28x28 padded to 30x30 so that a 3x3 / stride-3 grid covers it: 10x10 = 100 patches
    assert pt.train.x.shape[1:] == (100, 9)
    assert pt.meta["patch_positions"].shape == (100, 2)


def test_downsample_function():
    x = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
    assert torch.allclose(downsample(x, 2), torch.tensor([[2.5, 4.5, 10.5, 12.5]]))


def test_extract_patches_values_and_positions():
    x = torch.arange(25, dtype=torch.float32).reshape(1, 5, 5)
    p, pos = extract_patches(x, k=2, stride=2, pad=0)
    assert p.shape == (1, 4, 4)
    assert torch.equal(p[0, 0], torch.tensor([0., 1., 5., 6.]))
    assert torch.equal(p[0, 3], torch.tensor([12., 13., 17., 18.]))
    assert pos.tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    p2, pos2 = extract_patches(x, k=3, stride=3, pad=1)  # padded 7x7 -> 2x2 grid
    assert p2.shape == (1, 4, 9)
    assert torch.equal(p2[0, 0], torch.tensor([0., 0., 0., 0., 0., 1., 0., 5., 6.]))


def test_group_vectors():
    x = torch.arange(1, 8, dtype=torch.float32).reshape(1, 7)
    g = group_vectors(x, 3)
    assert g.shape == (1, 3, 3)
    assert torch.equal(g[0, 2], torch.tensor([7., 0., 0.]))
    rows = group_vectors(torch.ones(2, 9), 3)
    assert rows.shape == (2, 3, 3)
