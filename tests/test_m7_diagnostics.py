"""M7 - diagnostics: gradient variance, barren-plateau probe, Bloch lengths, profiling counters."""
import numpy as np
import pytest
import torch

from hqlab.diagnostics import barren_plateau_probe, bloch_lengths, count_circuit_evals, grad_variance
from hqlab.layers import QuantumLayer


class _M(torch.nn.Module):
    def __init__(self, quantum=True):
        super().__init__()
        torch.manual_seed(0)
        self.encoder = torch.nn.Linear(6, 3)
        q = QuantumLayer(3, 2, "angle_y", "strong", "z")
        self.quantum = q if quantum else q.twin(generator=torch.Generator().manual_seed(0))
        self.head = torch.nn.Linear(3, 4)

    def forward(self, x):
        return self.head(self.quantum(self.encoder(x)))


def _batches(k=6):
    g = torch.Generator().manual_seed(1)
    return [(torch.rand(16, 6, generator=g), torch.randint(0, 4, (16,), generator=g)) for _ in range(k)]


def test_grad_variance_matches_manual_computation():
    m = _M()
    batches = _batches()
    gv = grad_variance(m, batches)
    assert set(gv) == {"encoder", "quantum", "head"}
    assert all(p.grad is None or torch.all(p.grad == 0) for p in m.parameters())  # leaves no gradients behind
    grads = []
    for x, y in batches:
        m.zero_grad()
        torch.nn.functional.cross_entropy(m(x), y).backward()
        grads.append(m.quantum.weights.grad.detach().clone())
    ref = torch.stack(grads).var(0, unbiased=True).mean()
    assert gv["quantum"] == pytest.approx(float(ref), rel=1e-5)


def test_grad_variance_ignores_masked_twin_entries():
    m = _M(quantum=False)
    gv = grad_variance(m, _batches())
    grads = []
    for x, y in _batches():
        m.zero_grad()
        torch.nn.functional.cross_entropy(m(x), y).backward()
        flat = []
        masks = m.quantum.masks()
        for name, p in m.quantum.named_parameters():
            flat.append(p.grad.detach().flatten()[masks[name].flatten()] if name in masks else p.grad.detach().flatten())
        grads.append(torch.cat(flat))
    ref = torch.stack(grads).var(0, unbiased=True).mean()
    assert gv["quantum"] == pytest.approx(float(ref), rel=1e-5)


def test_barren_plateau_probe_variance_decays_with_qubits():
    df = barren_plateau_probe([2, 4, 6, 8], layers=8, ansatz="strong", encoder="angle_y", n_inits=200, seed=0)
    assert list(df.columns)[:4] == ["n", "layers", "var_grad", "mean_grad"]
    assert df["n"].tolist() == [2, 4, 6, 8]
    v = df.set_index("n")["var_grad"]
    assert v[2] > 0 and v[8] < 0.5 * v[2]
    again = barren_plateau_probe([2, 4], layers=8, ansatz="strong", encoder="angle_y", n_inits=200, seed=0)
    assert np.allclose(again["var_grad"].values, df["var_grad"].values[:2])


def test_bloch_lengths():
    q = QuantumLayer(1, 2, "angle_y", "hardware_efficient", "z")
    lens = bloch_lengths(q, torch.rand(5, 1))
    assert lens.shape == (5, 1) and torch.allclose(lens, torch.ones(5, 1), atol=1e-5)   # single qubit: pure
    q4 = QuantumLayer(4, 3, "angle_y", "strong", "z")
    lens = bloch_lengths(q4, torch.rand(20, 4))
    assert lens.shape == (20, 4)
    assert float(lens.min()) >= 0 and float(lens.max()) <= 1 + 1e-5
    assert float(lens.mean()) < 0.99                                                    # entangled: mixed reduced states


def test_count_circuit_evals():
    m = _M()
    m(torch.rand(8, 6)); m(torch.rand(2, 6))
    assert count_circuit_evals(m) == 10
    assert count_circuit_evals(_M(quantum=False)) == 0
