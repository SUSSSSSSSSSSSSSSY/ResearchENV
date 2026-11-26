"""M3 - torchsim: gates, batched apply, expectations, shot sampling.

Guarantee 4 (simulator-verified): 1,000 random circuits on 1-8 qubits match PennyLane to 1e-6,
and gradients match central finite differences to 1e-4.
"""
import math
import time

import numpy as np
import pennylane as qml
import pytest
import torch

from hqlab.backends import get_backend
from hqlab.sim import gates, measure, state
from hqlab.sim.circuit import GATES, C, Circuit, D, Op, W

C128 = torch.complex128

ONE_Q = ["RX", "RY", "RZ", "Rot", "AxisAngle", "H", "X", "Y", "Z"]
TWO_Q = ["CNOT", "CZ"]


def random_circuit(rng, n, readout):
    """Random circuit in the IR. Each gate parameter is drawn from data, weight or constant."""
    ops, nd, nw = [], 0, 0
    for _ in range(rng.integers(2 * n, 4 * n + 4)):
        name = rng.choice(ONE_Q + (TWO_Q if n > 1 else []))
        if name in TWO_Q:
            wires = tuple(int(w) for w in rng.choice(n, size=2, replace=False))
        else:
            wires = (int(rng.integers(n)),)
        params = []
        for _ in range(GATES[name]):
            src = rng.integers(3)
            if src == 0:
                params.append(D(nd)); nd += 1
            elif src == 1:
                params.append(W(nw)); nw += 1
            else:
                params.append(C(float(rng.uniform(-math.pi, math.pi))))
        ops.append(Op(name, wires, tuple(params)))
    return Circuit(n, ops, readout=readout)


def inputs(rng, circ, B):
    data = torch.tensor(rng.uniform(-math.pi, math.pi, size=(B, circ.n_data)), dtype=torch.float64)
    w = torch.tensor(rng.uniform(0, 2 * math.pi, size=(circ.n_weights,)), dtype=torch.float64)
    return data, w


# ---------------------------------------------------------------- IR

def test_gate_table():
    assert GATES == {"RX": 1, "RY": 1, "RZ": 1, "Rot": 3, "AxisAngle": 3, "H": 0, "X": 0, "Y": 0,
                     "Z": 0, "CNOT": 0, "CZ": 0}


def test_circuit_counts_and_out_dim():
    ops = [Op("RY", (0,), (D(0),)), Op("Rot", (1,), (W(0), W(1), W(2))), Op("CNOT", (0, 1)),
           Op("RZ", (2,), (D(3),)), Op("RX", (1,), (C(0.5),))]
    c = Circuit(3, ops, readout="z")
    assert (c.n_data, c.n_weights, c.out_dim) == (4, 3, 3)
    assert Circuit(3, ops, readout="bloch").out_dim == 9
    assert Circuit(3, ops, readout="probs").out_dim == 8


# ---------------------------------------------------------------- gates and primitives

def _np(m):
    return m.detach().cpu().numpy()


def test_gates_match_pennylane_matrices():
    a, b, c = 0.3, -1.1, 2.4
    t = lambda x: torch.tensor(x, dtype=torch.float64)
    assert np.allclose(_np(gates.rx(t(a))), qml.matrix(qml.RX(a, 0)))
    assert np.allclose(_np(gates.ry(t(a))), qml.matrix(qml.RY(a, 0)))
    assert np.allclose(_np(gates.rz(t(a))), qml.matrix(qml.RZ(a, 0)))
    assert np.allclose(_np(gates.rot(t(a), t(b), t(c))), qml.matrix(qml.Rot(a, b, c, 0)))
    # axis-angle: exp(-i |v|/2 (v/|v|).sigma), i.e. rotation by |v| about axis v
    v = np.array([0.4, -0.7, 1.3]); th = np.linalg.norm(v); nv = v / th
    X, Y, Z = (qml.matrix(qml.PauliX(0)), qml.matrix(qml.PauliY(0)), qml.matrix(qml.PauliZ(0)))
    ref = math.cos(th / 2) * np.eye(2) - 1j * math.sin(th / 2) * (nv[0] * X + nv[1] * Y + nv[2] * Z)
    assert np.allclose(_np(gates.axis_angle(torch.tensor(v))), ref)
    assert np.allclose(_np(gates.axis_angle(torch.zeros(3, dtype=torch.float64))), np.eye(2))
    # batched angles -> batched matrices, complex dtype follows the real dtype
    m = gates.ry(torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32))
    assert m.shape == (3, 2, 2) and m.dtype == torch.complex64
    assert gates.axis_angle(torch.rand(5, 3, dtype=torch.float64)).shape == (5, 2, 2)


def test_axis_angle_gradient_finite_at_zero():
    v = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    gates.axis_angle(v).real.sum().backward()
    assert torch.all(torch.isfinite(v.grad))


def test_wire_ordering_wire0_is_msb():
    s = state.zero_state(1, 3, dtype=C128)
    assert s.shape == (1, 2, 2, 2)
    s = state.apply_1q(s, gates.matrix("X"), 0)
    p = measure.probs(s)
    assert p.shape == (1, 8) and p[0, 4] == pytest.approx(1.0)  # |100>
    assert measure.probs(s, wires=[2, 0])[0].tolist() == pytest.approx([0, 1, 0, 0])


def test_apply_2q_and_cnot_agree():
    rng = np.random.default_rng(1)
    s = torch.tensor(rng.normal(size=(4, 16)) + 1j * rng.normal(size=(4, 16)), dtype=C128)
    s = (s / s.norm(dim=1, keepdim=True)).reshape(4, 2, 2, 2, 2)
    a = state.apply_cnot(s, 3, 1)
    b = state.apply_2q(s, gates.matrix("CNOT"), 3, 1)
    assert torch.allclose(a, b, atol=1e-12)
    a = state.apply_cz(s, 0, 2)
    b = state.apply_2q(s, gates.matrix("CZ"), 0, 2)
    assert torch.allclose(a, b, atol=1e-12)


def test_expvals_and_bloch():
    s = state.zero_state(2, 2, dtype=C128)
    U = gates.ry(torch.tensor([0.0, math.pi / 2], dtype=torch.float64))
    s = state.apply_1q(s, U, 1)
    assert measure.expval_z(s, 1).tolist() == pytest.approx([1.0, 0.0], abs=1e-12)
    assert measure.expval_x(s, 1).tolist() == pytest.approx([0.0, 1.0], abs=1e-12)
    assert measure.expval_y(s, 1).tolist() == pytest.approx([0.0, 0.0], abs=1e-12)
    b = measure.bloch(s)
    assert b.shape == (2, 2, 3)
    assert b[1, 1].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)  # order X, Y, Z
    assert b[1, 0].tolist() == pytest.approx([0.0, 0.0, 1.0], abs=1e-12)


# ---------------------------------------------------------------- torchsim vs PennyLane

@pytest.fixture(scope="module")
def ts():
    return get_backend("torchsim", dtype=C128)


@pytest.fixture(scope="module")
def pl():
    return get_backend("pennylane", device_name="default.qubit", diff_method="backprop", dtype=C128)


def test_1000_random_circuits_match_pennylane(ts, pl):
    rng = np.random.default_rng(2026)
    worst = 0.0
    for k in range(1000):
        n = 1 + k % 8
        readout = ["z", "bloch", "probs"][k % 3]
        circ = random_circuit(rng, n, readout)
        data, w = inputs(rng, circ, B=3)
        s_ts, s_pl = ts.state(circ, data, w), pl.state(circ, data, w)
        assert s_ts.shape == (3, 2 ** n)
        worst = max(worst, float((s_ts - s_pl).abs().max()))
        o_ts, o_pl = ts.execute(circ, data, w), pl.execute(circ, data, w)
        assert o_ts.shape == o_pl.shape == (3, circ.out_dim)
        worst = max(worst, float((o_ts - o_pl).abs().max()))
    assert worst < 1e-6, worst


def test_gradients_match_finite_differences_and_pennylane(ts, pl):
    rng = np.random.default_rng(7)
    eps = 1e-6
    for k in range(40):
        n = 1 + k % 5
        circ = random_circuit(rng, n, ["z", "bloch", "probs"][k % 3])
        if circ.n_weights == 0 or circ.n_data == 0:
            continue
        data, w = inputs(rng, circ, B=2)
        coef = torch.tensor(rng.normal(size=(2, circ.out_dim)), dtype=torch.float64)
        f = lambda d, ww: (ts.execute(circ, d, ww) * coef).sum()
        d_ = data.clone().requires_grad_(True); w_ = w.clone().requires_grad_(True)
        f(d_, w_).backward()
        for j in range(circ.n_weights):
            e = torch.zeros_like(w); e[j] = eps
            fd = (f(data, w + e) - f(data, w - e)) / (2 * eps)
            assert abs(float(w_.grad[j]) - float(fd)) < 1e-4
        for j in range(circ.n_data):
            e = torch.zeros_like(data); e[:, j] = eps
            fd = (f(data + e, w) - f(data - e, w)) / (2 * eps)
            assert abs(float(d_.grad[:, j].sum()) - float(fd)) < 1e-4
        d2 = data.clone().requires_grad_(True); w2 = w.clone().requires_grad_(True)
        (pl.execute(circ, d2, w2) * coef).sum().backward()
        assert torch.allclose(w_.grad, w2.grad, atol=1e-6)
        assert torch.allclose(d_.grad, d2.grad, atol=1e-6)


def test_weights_only_circuit_broadcasts_over_batch(ts):
    ops = [Op("H", (0,)), Op("RY", (0,), (W(0),)), Op("CNOT", (0, 1))]
    circ = Circuit(2, ops, readout="z")
    out = ts.execute(circ, torch.zeros(5, 0, dtype=torch.float64), torch.tensor([0.3], dtype=torch.float64))
    assert out.shape == (5, 2)
    assert torch.allclose(out, out[:1].expand(5, 2))


def test_default_dtype_is_complex64():
    b = get_backend("torchsim")
    circ = Circuit(1, [Op("RX", (0,), (D(0),))], readout="z")
    data = torch.rand(4, 1)
    out = b.execute(circ, data, torch.zeros(0))
    assert out.dtype == torch.float32
    assert torch.allclose(out[:, 0], torch.cos(data[:, 0]), atol=1e-6)  # <Z> after RX(t) = cos t


# ---------------------------------------------------------------- shots

def test_sample_counts():
    p = torch.tensor([[0.1, 0.2, 0.3, 0.4], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    c = measure.sample_counts(p, 1000, g)
    assert c.dtype == torch.int64 and c.shape == (2, 4)
    assert c.sum(1).tolist() == [1000, 1000]
    assert c[1].tolist() == [1000, 0, 0, 0]
    big = measure.sample_counts(p[:1].expand(2000, 4), 1000, torch.Generator().manual_seed(1))
    mean = big.double().mean(0) / 1000
    assert torch.allclose(mean, p[0], atol=0.003)
    again = measure.sample_counts(p[:1].expand(2000, 4), 1000, torch.Generator().manual_seed(1))
    assert torch.equal(big, again)


def test_shot_expectations_unbiased_with_binomial_variance(ts):
    ops = [Op("RY", (0,), (D(0),)), Op("RX", (1,), (D(1),)), Op("CNOT", (0, 1))]
    circ = Circuit(2, ops, readout="z")
    B, N = 4000, 1000
    data = torch.tensor([[1.1, 0.4]], dtype=torch.float64).expand(B, 2)
    w = torch.zeros(0, dtype=torch.float64)
    exact = ts.execute(circ, data, w)[0]
    s1 = ts.execute(circ, data, w, shots=N, generator=torch.Generator().manual_seed(5))
    s2 = ts.execute(circ, data, w, shots=N, generator=torch.Generator().manual_seed(5))
    assert torch.equal(s1, s2)
    grid = (s1 + 1) * N / 2
    assert torch.allclose(grid, grid.round(), atol=1e-6)        # values on the k/N grid
    sd = torch.sqrt((1 - exact ** 2) / N)
    assert torch.all((s1.mean(0) - exact).abs() < 5 * sd / math.sqrt(B) + 1e-12)
    var = s1.var(0)
    assert torch.allclose(var, (1 - exact ** 2) / N, rtol=0.1)


def test_shot_bloch_and_probs_readouts(ts, pl):
    ops = [Op("Rot", (0,), (D(0), D(1), D(2))), Op("RY", (1,), (W(0),)), Op("CZ", (0, 1))]
    data = torch.tensor([[0.3, 1.2, -0.7]], dtype=torch.float64).expand(3000, 3)
    w = torch.tensor([0.9], dtype=torch.float64)
    for readout in ("bloch", "probs"):
        circ = Circuit(2, ops, readout=readout)
        exact = ts.execute(circ, data, w)[0]
        s = ts.execute(circ, data, w, shots=500, generator=torch.Generator().manual_seed(3))
        assert s.shape == (3000, circ.out_dim)
        assert torch.allclose(s.mean(0), exact, atol=0.01)
        if readout == "probs":
            assert torch.allclose(s.sum(1), torch.ones(3000, dtype=s.dtype))
        # PennyLane backend samples from its exact probabilities with the same sampler
        s_pl = pl.execute(circ, data, w, shots=500, generator=torch.Generator().manual_seed(3))
        assert torch.allclose(s, s_pl, atol=1e-9)


# ---------------------------------------------------------------- speed (one call per minibatch)

def test_torchsim_speed_dressed_sized_circuit():
    ts32 = get_backend("torchsim")
    n, L = 4, 4
    ops = [Op("RY", (i,), (D(i),)) for i in range(n)]
    k = 0
    for l in range(L):
        for i in range(n):
            ops.append(Op("Rot", (i,), (W(k), W(k + 1), W(k + 2)))); k += 3
        r = l % (n - 1) + 1
        ops += [Op("CNOT", (i, (i + r) % n)) for i in range(n)]
    circ = Circuit(n, ops, readout="z")
    w = torch.rand(circ.n_weights, requires_grad=True)
    data = torch.rand(64, n)
    t0 = time.perf_counter()
    for _ in range(200):
        ts32.execute(circ, data, w).sum().backward()
    assert time.perf_counter() - t0 < 10.0
