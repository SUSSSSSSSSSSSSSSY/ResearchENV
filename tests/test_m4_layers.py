"""M4 - QuantumLayer + twins: encoders, ansatze, readouts, twin().

Guarantee 2 (matched baseline): twin has the same input/output shapes and value range, and (mode "masked")
exactly the circuit's number of trainable parameters (well within the spec's 10%).
"""
import math

import numpy as np
import pennylane as qml
import pytest
import torch

from hqlab.layers import QuantumLayer, build_circuit, count_trainable
from hqlab.layers.ansatze import ANSATZE, get_ansatz
from hqlab.layers.encoders import ENCODERS, get_encoder
from hqlab.layers.twin import MaskedMLP, choose_hidden
from hqlab.models import MODELS, build_model

VEC = ("euler3", "axis_angle", "bloch_state")


def mlp_count(i, o, h):
    return i * o + o if h == 0 else h * (i + o + 1) + o


# ---------------------------------------------------------------- encoders / ansatze / circuits

def test_registries():
    assert set(ENCODERS) == {"angle_y", "euler3", "axis_angle", "bloch_state"}
    assert set(ANSATZE) == {"strong", "hardware_efficient", "qcnn_pool"}


@pytest.mark.parametrize("name,in_dim", [("angle_y", 5), ("euler3", 15), ("axis_angle", 15), ("bloch_state", 15)])
def test_encoder_in_dim(name, in_dim):
    assert get_encoder(name).in_dim(5) == in_dim


def test_param_counts():
    assert get_ansatz("strong").n_weights(4, 4) == 48
    assert get_ansatz("hardware_efficient").n_weights(4, 4) == 16
    assert QuantumLayer(4, 4, "angle_y", "strong", "z").n_params == 48
    q = QuantumLayer(3, 2, "euler3", "strong", "bloch")
    assert (q.in_dim, q.out_dim, q.n_params) == (9, 9, 18)
    assert QuantumLayer(3, 1, "angle_y", "hardware_efficient", "probs").out_dim == 8


def test_qcnn_pool_is_documented_stub():
    with pytest.raises(NotImplementedError):
        QuantumLayer(4, 1, "angle_y", "qcnn_pool", "z")


def test_reupload_repeats_encoder():
    c1 = build_circuit(3, 2, "euler3", "strong", "z", reupload=False)
    c2 = build_circuit(3, 2, "euler3", "strong", "z", reupload=True)
    enc_ops = len(get_encoder("euler3").ops(3))
    assert len(c2.ops) - len(c1.ops) == enc_ops
    assert c1.n_data == c2.n_data == 9 and c1.n_weights == c2.n_weights == 18


def test_strong_ansatz_equals_pennylane_template():
    n, L = 4, 3
    torch.manual_seed(0)
    q = QuantumLayer(n, L, "angle_y", "strong", "z", backend="torchsim", backend_options={"dtype": "complex128"})
    x = torch.rand(6, n) * 2 - 1
    out = q(x).double()
    w = q.weights.detach().double().reshape(L, n, 3)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="torch")
    def ref(x):
        for i in range(n):
            qml.RY(x[:, i], wires=i)
        qml.StronglyEntanglingLayers(w, wires=range(n))
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    assert torch.allclose(out, torch.stack(ref(x.double()), 1), atol=1e-5)


def test_hardware_efficient_layout():
    c = build_circuit(3, 2, "angle_y", "hardware_efficient", "z")
    names = [(o.name, o.wires) for o in c.ops]
    assert names == [("RY", (0,)), ("RY", (1,)), ("RY", (2,)),
                     ("RY", (0,)), ("RY", (1,)), ("RY", (2,)), ("CNOT", (0, 1)), ("CNOT", (1, 2)),
                     ("RY", (0,)), ("RY", (1,)), ("RY", (2,)), ("CNOT", (0, 1)), ("CNOT", (1, 2))]


def test_bloch_state_encoder_points_along_vector():
    q = QuantumLayer(2, 1, "bloch_state", "hardware_efficient", "bloch",
                     backend_options={"dtype": "complex128"})
    v = torch.tensor([[0.3, -0.4, 1.2, 0.0, 0.0, 2.0]])
    # bloch_vectors of the encoder alone (no ansatz) must equal v / |v| per qubit
    b = q.encoder_bloch_vectors(v)
    assert b.shape == (1, 2, 3)
    ref = v.reshape(1, 2, 3) / v.reshape(1, 2, 3).norm(dim=-1, keepdim=True)
    assert torch.allclose(b.float(), ref, atol=1e-5)
    vz = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, -1.0]], requires_grad=True)
    q(vz).sum().backward()
    assert torch.all(torch.isfinite(vz.grad))


def test_axis_angle_encoder_rotates_zero_state():
    q = QuantumLayer(1, 1, "axis_angle", "hardware_efficient", "bloch", backend_options={"dtype": "complex128"})
    v = torch.tensor([[math.pi / 2, 0.0, 0.0]])   # rotate |0> by pi/2 about X -> Bloch (0, -1, 0)
    assert torch.allclose(q.encoder_bloch_vectors(v).float(), torch.tensor([[[0.0, -1.0, 0.0]]]), atol=1e-6)


def test_forward_shapes_range_dtype_and_backends_agree():
    torch.manual_seed(1)
    for enc in ("angle_y", "euler3", "axis_angle", "bloch_state"):
        for ro in ("z", "bloch", "probs"):
            q = QuantumLayer(3, 2, enc, "strong", ro, reupload=True)
            x = torch.rand(5, q.in_dim) * 3 - 1.5
            y = q(x)
            assert y.shape == (5, q.out_dim) and y.dtype == torch.float32
            assert float(y.abs().max()) <= 1 + 1e-5
            qp = QuantumLayer(3, 2, enc, "strong", ro, reupload=True, backend="pennylane")
            qp.load_state_dict(q.state_dict())
            assert torch.allclose(qp(x).float(), y, atol=1e-5)


def test_circuit_eval_counter_and_shots():
    q = QuantumLayer(2, 1, "angle_y", "strong", "z")
    q(torch.rand(7, 2)); q(torch.rand(3, 2))
    assert q.circuit_evals == 10
    q.set_shots(100, torch.Generator().manual_seed(0))
    y = q(torch.rand(4, 2))
    assert torch.allclose((y + 1) * 50, ((y + 1) * 50).round(), atol=1e-4)
    q.set_shots(None)
    assert q.shots is None


def test_shots_forward_is_straight_through():
    q = QuantumLayer(2, 2, "angle_y", "strong", "z")
    x = torch.rand(256, 2)
    exact = q(x)
    q.set_shots(1000, torch.Generator().manual_seed(0))
    y = q(x)
    assert not torch.allclose(y, exact)                           # forward value carries shot noise
    y.sum().backward()
    g_shots = q.weights.grad.clone()
    q.weights.grad = None
    q.set_shots(None)
    q(x).sum().backward()
    assert torch.allclose(g_shots, q.weights.grad, atol=1e-5)     # gradient of the exact expectation


def test_init_modes():
    g = torch.Generator().manual_seed(0)
    q = QuantumLayer(4, 4, "angle_y", "strong", "z", init="uniform")
    assert 0 <= float(q.weights.min()) and float(q.weights.max()) <= 2 * math.pi
    q.reset_parameters("near_identity", generator=g)
    assert float(q.weights.abs().max()) < 0.05


# ---------------------------------------------------------------- twins

def _grid():
    for enc in ENCODERS:
        for ans in ("strong", "hardware_efficient"):
            for ro in ("z", "bloch", "probs"):
                for n in range(1, 9):
                    if ro == "probs" and n > 6:
                        continue
                    for L in (1, 2, 3, 4):
                        yield enc, ans, ro, n, L


def test_choose_hidden_rules():
    # masked: smallest count >= target, ties -> smaller h
    assert choose_hidden(4, 4, 48, "masked") == (5, 49)
    assert choose_hidden(9, 3, 18, "masked") == (2, 29)       # h=0: 30, h=1: 16 (<18), h=2: 29 -> 29 < 30
    for i, o, t in [(4, 4, 48), (9, 3, 18), (3, 9, 18), (2, 2, 6), (10, 1024, 30), (12, 12, 7)]:
        h, c = choose_hidden(i, o, t, "masked")
        cands = [(mlp_count(i, o, k), k) for k in range(0, 4 * t + 2) if mlp_count(i, o, k) >= t]
        assert (c, h) == min(cands)
        h, c = choose_hidden(i, o, t, "closest")
        cands = [(abs(mlp_count(i, o, k) - t), mlp_count(i, o, k), k) for k in range(0, 4 * t + 2)]
        best = min(cands)
        assert (h, c) == (best[2], best[1])


def test_masked_twin_matches_param_count_exactly_on_grid():
    for enc, ans, ro, n, L in _grid():
        q = QuantumLayer(n, L, enc, ans, ro)
        t = q.twin()
        assert isinstance(t, MaskedMLP)
        assert t.n_trainable == q.n_params, (enc, ans, ro, n, L)
        assert count_trainable(t) == q.n_params
        x = torch.rand(3, q.in_dim)
        y = t(x)
        assert y.shape == (3, q.out_dim)
        assert float(y.abs().max()) <= 1.0


def test_closest_twin_within_10_percent_where_achievable():
    hits = 0
    for enc, ans, ro, n, L in _grid():
        q = QuantumLayer(n, L, enc, ans, ro, twin_mode="closest")
        t = q.twin()
        h, c = choose_hidden(q.in_dim, q.out_dim, q.n_params, "closest")
        assert t.n_trainable == c and t.hidden == h
        hits += abs(c - q.n_params) <= 0.1 * q.n_params
    assert hits > 0


def test_masked_entries_stay_zero_under_training():
    q = QuantumLayer(3, 2, "euler3", "strong", "z")
    t = q.twin(generator=torch.Generator().manual_seed(3))
    masks = t.masks()  # dict: parameter name -> bool tensor (True = trainable)
    assert sum(int(m.sum()) for m in masks.values()) == q.n_params
    opt = torch.optim.Adam(t.parameters(), lr=0.1)
    for _ in range(5):
        opt.zero_grad()
        t(torch.rand(8, q.in_dim)).pow(2).sum().backward()
        opt.step()
    params = dict(t.named_parameters())
    for name, m in masks.items():
        assert torch.all(params[name].detach()[~m] == 0), name


def test_twin_init_is_deterministic_given_generator():
    q = QuantumLayer(4, 4, "angle_y", "strong", "z")
    a = q.twin(generator=torch.Generator().manual_seed(5))
    b = q.twin(generator=torch.Generator().manual_seed(5))
    for (_, p), (_, r) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(p, r)


# ---------------------------------------------------------------- models

def _cfg(quantum=True, seed=0, name="dressed", **q):
    qcfg = {"n_qubits": 4, "layers": 4, "encoder": "angle_y", "ansatz": "strong", "readout": "z",
            "reupload": False, "init": "uniform"}
    qcfg.update(q)
    return {"seed": seed, "model": {"name": name, "quantum": quantum, "encoder_hidden": [64],
                                    "angle_act": "tanh_pi_2", "qlayer": qcfg,
                                    "twin": {"mode": "masked", "activation": "tanh"}},
            "backend": {"name": "torchsim", "shots": None, "dtype": "complex64", "noise": None,
                        "pennylane_device": "default.qubit", "pennylane_diff_method": "backprop"}}


def test_model_registry():
    for name in ("dressed", "vector_dressed", "patch_kernel", "patch_experts", "tree_measured",
                 "tree_coherent", "tree_fractal"):
        assert name in MODELS, name
    for stub in ("patch_kernel", "patch_experts", "tree_measured", "tree_coherent", "tree_fractal"):
        with pytest.raises(NotImplementedError, match="docs/MODELS.md"):
            build_model(_cfg(name=stub), (784,), 10)


def test_dressed_structure_and_counts():
    m = build_model(_cfg(), (784,), 10)
    assert [n for n, _ in m.named_children()][:1] == ["encoder"]
    assert isinstance(m.quantum, QuantumLayer)
    assert count_trainable(m.encoder) == 784 * 64 + 64 + 64 * 4 + 4
    assert count_trainable(m.quantum) == 48
    assert count_trainable(m.head) == 4 * 10 + 10
    out = m(torch.rand(5, 784))
    assert out.shape == (5, 10)
    m2 = build_model(_cfg(), (1, 28, 28), 10)   # image input is flattened
    assert m2(torch.rand(2, 1, 28, 28)).shape == (2, 10)


def test_quantum_switch_swaps_only_the_quantum_slot():
    mq = build_model(_cfg(quantum=True, seed=3), (784,), 10)
    mt = build_model(_cfg(quantum=False, seed=3), (784,), 10)
    assert isinstance(mt.quantum, MaskedMLP)
    assert not any(isinstance(mod, QuantumLayer) for mod in mt.modules())
    assert count_trainable(mt.quantum) == count_trainable(mq.quantum) == 48
    for part in ("encoder", "head"):   # paired comparisons: identical classical initialisation
        for (k, a), (_, b) in zip(getattr(mq, part).state_dict().items(), getattr(mt, part).state_dict().items()):
            assert torch.equal(a, b), (part, k)
    md = build_model(_cfg(quantum=True, seed=4), (784,), 10)
    assert not torch.equal(md.encoder[0].weight, mq.encoder[0].weight)
    again = build_model(_cfg(quantum=True, seed=3), (784,), 10)
    assert torch.equal(again.quantum.weights, mq.quantum.weights)


def test_vector_dressed_requires_vector_encoder():
    m = build_model(_cfg(name="vector_dressed", n_qubits=3, layers=2, encoder="euler3", readout="bloch"), (784,), 10)
    assert m.quantum.in_dim == 9 and m.quantum.out_dim == 9
    assert m(torch.rand(2, 784)).shape == (2, 10)
    with pytest.raises(ValueError):
        build_model(_cfg(name="vector_dressed", encoder="angle_y"), (784,), 10)
