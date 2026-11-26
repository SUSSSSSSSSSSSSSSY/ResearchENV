"""M10 - noise + hardware backend: density-matrix noise path, Qiskit export, transpiled depth report,
Aer noisy simulation, readout-error mitigation, IBM runner (never contacted in tests)."""
import math

import numpy as np
import pennylane as qml
import pytest
import torch
from qiskit.quantum_info import Statevector

from hqlab.backends import get_backend
from hqlab.backends.qiskit_backend import (IBMRunner, ReadoutMitigator, depth_report, run_aer, to_qiskit,
                                           transpile_report)
from hqlab.layers import QuantumLayer
from hqlab.sim.circuit import GATES, C, Circuit, D, Op, W
from hqlab.sim.noise import noise_model_name

C128 = torch.complex128
ONE_Q = ["RX", "RY", "RZ", "Rot", "AxisAngle", "H", "X", "Y", "Z"]


def random_circuit(rng, n, readout):
    ops, nd, nw = [], 0, 0
    for _ in range(rng.integers(2 * n, 3 * n + 3)):
        name = rng.choice(ONE_Q + (["CNOT", "CZ"] if n > 1 else []))
        wires = tuple(int(w) for w in rng.choice(n, size=2, replace=False)) if name in ("CNOT", "CZ") \
            else (int(rng.integers(n)),)
        params = []
        for _ in range(GATES[name]):
            s = rng.integers(3)
            if s == 0:
                params.append(D(nd)); nd += 1
            elif s == 1:
                params.append(W(nw)); nw += 1
            else:
                params.append(C(float(rng.uniform(-3, 3))))
        ops.append(Op(name, wires, tuple(params)))
    return Circuit(n, ops, readout=readout)


def inputs(rng, circ, B):
    return (torch.tensor(rng.uniform(-3, 3, (B, circ.n_data)), dtype=torch.float64),
            torch.tensor(rng.uniform(0, 6.3, circ.n_weights), dtype=torch.float64))


# ---------------------------------------------------------------- density-matrix noise path

def test_noise_model_name():
    assert noise_model_name(None) is None
    assert noise_model_name({"depolarizing": 0.01}) == "depolarizing_p0.01"
    assert noise_model_name({"depolarizing": 0.01, "readout": 0.02}) == "depolarizing_p0.01_readout_p0.02"
    assert noise_model_name({"readout": 0.05}) == "readout_p0.05"


def test_density_noiseless_equals_torchsim():
    rng = np.random.default_rng(0)
    ts = get_backend("torchsim", dtype=C128)
    dm = get_backend("density", dtype=C128, depolarizing=0.0, readout=0.0)
    for k in range(60):
        n = 1 + k % 5
        circ = random_circuit(rng, n, ["z", "bloch", "probs"][k % 3])
        d, w = inputs(rng, circ, 3)
        assert torch.allclose(dm.execute(circ, d, w), ts.execute(circ, d, w), atol=1e-8)
        rho = dm.density(circ, d, w)
        psi = ts.state(circ, d, w)
        assert rho.shape == (3, 2 ** n, 2 ** n)
        assert torch.allclose(rho, psi[:, :, None] * psi[:, None, :].conj(), atol=1e-8)


def _pl_mixed(circ, d, w, p, q):
    n = circ.n_qubits
    dev = qml.device("default.mixed", wires=n)
    from hqlab.sim import gates

    def val(par, row):
        if par.src == "data":
            return d[row, par.index]
        if par.src == "weight":
            return w[par.index]
        return torch.tensor(par.value, dtype=torch.float64)

    outs = []
    for row in range(d.shape[0]):
        @qml.qnode(dev, interface="torch")
        def f():
            for op in circ.ops:
                a = [val(par, row) for par in op.params]
                if op.name == "AxisAngle":
                    qml.QubitUnitary(gates.axis_angle(torch.stack(a)), wires=op.wires)
                elif op.name in ("RX", "RY", "RZ", "Rot"):
                    getattr(qml, op.name)(*a, wires=op.wires)
                else:
                    {"H": qml.Hadamard, "X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ,
                     "CNOT": qml.CNOT, "CZ": qml.CZ}[op.name](wires=op.wires)
                for wire in op.wires:
                    qml.DepolarizingChannel(p, wires=wire)
            if circ.readout in ("z", "probs"):
                for wire in range(n):
                    qml.BitFlip(q, wires=wire)   # classical flip of each Z-basis outcome
            if circ.readout == "probs":
                return qml.probs(wires=range(n))
            if circ.readout == "z":
                return [qml.expval(qml.PauliZ(i)) for i in range(n)]
            obs = []
            for i in range(n):
                obs += [qml.expval(qml.PauliX(i)), qml.expval(qml.PauliY(i)), qml.expval(qml.PauliZ(i))]
            return obs
        r = f()
        r = r if isinstance(r, torch.Tensor) else torch.stack(r)
        if circ.readout == "bloch":
            r = r * (1 - 2 * q)   # outcome flips in the rotated basis scale every Pauli expectation
        outs.append(r)
    return torch.stack(outs)


def test_density_noise_matches_pennylane_default_mixed():
    rng = np.random.default_rng(1)
    p, q = 0.03, 0.05
    dm = get_backend("density", dtype=C128, depolarizing=p, readout=q)
    for k in range(24):
        n = 1 + k % 4
        circ = random_circuit(rng, n, ["z", "bloch", "probs"][k % 3])
        d, w = inputs(rng, circ, 2)
        ref = _pl_mixed(circ, d, w, p, q)
        assert torch.allclose(dm.execute(circ, d, w), ref.to(torch.float64), atol=1e-6), (k, circ.readout)


def test_density_gradients_match_finite_differences():
    rng = np.random.default_rng(2)
    dm = get_backend("density", dtype=C128, depolarizing=0.02, readout=0.01)
    for k in range(8):
        circ = random_circuit(rng, 1 + k % 3, "z")
        if circ.n_weights == 0:
            continue
        d, w = inputs(rng, circ, 2)
        w_ = w.clone().requires_grad_(True)
        dm.execute(circ, d, w_).sum().backward()
        for j in range(circ.n_weights):
            e = torch.zeros_like(w); e[j] = 1e-6
            fd = (dm.execute(circ, d, w + e).sum() - dm.execute(circ, d, w - e).sum()) / 2e-6
            assert abs(float(w_.grad[j]) - float(fd)) < 1e-4


def test_noise_shrinks_expectations_and_layer_uses_noise_config():
    torch.manual_seed(0)
    q_clean = QuantumLayer(3, 2, "angle_y", "strong", "z", backend="torchsim")
    q_noisy = QuantumLayer(3, 2, "angle_y", "strong", "z", backend="density",
                           backend_options={"depolarizing": 0.05, "readout": 0.0})
    q_noisy.load_state_dict(q_clean.state_dict())
    x = torch.rand(10, 3)
    assert float(q_noisy(x).abs().mean()) < float(q_clean(x).abs().mean())


# ---------------------------------------------------------------- Qiskit export

def _ours_from_qiskit(vec, n):
    # qiskit index bit i = qubit i (little endian); hqlab index MSB = wire 0
    return np.array([vec[int(format(k, f"0{n}b")[::-1], 2)] for k in range(2 ** n)])


def test_to_qiskit_matches_torchsim_states():
    rng = np.random.default_rng(3)
    ts = get_backend("torchsim", dtype=C128)
    for k in range(200):
        n = 1 + k % 6
        circ = random_circuit(rng, n, "z")
        d, w = inputs(rng, circ, 1)
        qc = to_qiskit(circ, d[0], w)
        assert qc.num_qubits == n
        mine = ts.state(circ, d, w)[0].numpy()
        theirs = _ours_from_qiskit(Statevector(qc).data, n)
        assert abs(np.vdot(mine, theirs)) == pytest.approx(1.0, abs=1e-9)


def test_transpile_report_and_depth_report():
    q = QuantumLayer(4, 4, "angle_y", "strong", "z")
    circ = q.circuit
    d = torch.rand(1, circ.n_data, dtype=torch.float64)
    rep = transpile_report(circ, d[0], q.weights.detach().double(), backend="fake_brisbane", optimization_level=1, seed=0)
    for key in ("depth", "size", "n_2q", "ops", "depth_logical", "backend"):
        assert key in rep, key
    assert rep["depth"] >= rep["depth_logical"] > 0 and rep["n_2q"] >= 16
    assert rep == transpile_report(circ, d[0], q.weights.detach().double(), backend="fake_brisbane",
                                   optimization_level=1, seed=0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), q)
    df = depth_report(model, backend="fake_manila")
    assert len(df) == 1 and {"module", "n_qubits", "depth", "n_2q"} <= set(df.columns)
    assert df["module"].iloc[0] == "1"


def test_run_aer_noiseless_matches_exact_within_shot_noise():
    rng = np.random.default_rng(4)
    ts = get_backend("torchsim", dtype=C128)
    for readout in ("z", "bloch", "probs"):
        circ = random_circuit(rng, 3, readout)
        d, w = inputs(rng, circ, 4)
        exact = ts.execute(circ, d, w)
        est = run_aer(circ, d, w, shots=20000, noise_backend=None, seed=1)
        assert est.shape == exact.shape
        assert torch.allclose(est.double(), exact, atol=0.03)
        again = run_aer(circ, d, w, shots=20000, noise_backend=None, seed=1)
        assert torch.equal(est, again)


def test_run_aer_with_fake_backend_noise_runs():
    circ = Circuit(2, [Op("H", (0,)), Op("CNOT", (0, 1))], readout="probs")
    est = run_aer(circ, torch.zeros(1, 0, dtype=torch.float64), torch.zeros(0, dtype=torch.float64),
                  shots=4000, noise_backend="fake_manila", seed=0)
    assert est.shape == (1, 4)
    assert float(est[0, 1] + est[0, 2]) > 0      # noise puts weight on |01>, |10>
    assert float(est[0, 0] + est[0, 3]) > 0.8


def test_readout_mitigation_inverts_tensored_confusion():
    rng = np.random.default_rng(5)
    n = 3
    conf = []
    for _ in range(n):
        p01, p10 = rng.uniform(0.01, 0.1, 2)          # P(read 1 | 0), P(read 0 | 1)
        conf.append(np.array([[1 - p01, p10], [p01, 1 - p10]]))
    true = rng.dirichlet(np.ones(2 ** n), size=4)
    A = conf[0]
    for m in conf[1:]:
        A = np.kron(A, m)                              # wire 0 = most significant
    noisy = true @ A.T
    mit = ReadoutMitigator(conf)
    assert np.allclose(mit.apply(noisy), true, atol=1e-9)
    clipped = mit.apply(noisy + rng.normal(0, 0.01, noisy.shape), clip=True)
    assert np.all(clipped >= 0) and np.allclose(clipped.sum(1), 1)


def test_ibm_runner_requires_token(monkeypatch):
    monkeypatch.delenv("QISKIT_IBM_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="QISKIT_IBM_TOKEN"):
        IBMRunner(backend_name="ibm_brisbane")
