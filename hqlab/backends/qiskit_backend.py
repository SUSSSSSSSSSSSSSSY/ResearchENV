import os
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit.providers import Backend as QiskitBackend
from qiskit_aer import AerSimulator
from torch import Tensor, nn

from hqlab.backends.base import _parameters
from hqlab.models import quantum_layers
from hqlab.sim import gates, measure
from hqlab.sim.circuit import Circuit


def to_qiskit(
    circuit: Circuit, data_row: Tensor, weights: Tensor, measure: bool = False, basis: str = "Z",
) -> QuantumCircuit:
    """Export one circuit with bound (n_data,) inputs and (n_weights,) weights."""
    data = data_row.detach().to(device="cpu", dtype=torch.float64).unsqueeze(0)
    weights = weights.detach().to(device="cpu", dtype=torch.float64)
    exported = QuantumCircuit(circuit.n_qubits)
    for op in circuit.ops:
        params = [float(value) for value in _parameters(op.params, data, weights)]
        if op.name == "Rot":
            a, b, c = params
            exported.rz(a, *op.wires)
            exported.ry(b, *op.wires)
            exported.rz(c, *op.wires)
        elif op.name == "AxisAngle":
            vector = torch.tensor(params, dtype=torch.float64)
            exported.append(UnitaryGate(gates.axis_angle(vector).numpy()), op.wires)
        else:
            method = "cx" if op.name == "CNOT" else op.name.lower()
            getattr(exported, method)(*params, *op.wires)
    if measure:
        if basis == "Y":
            exported.sdg(range(circuit.n_qubits))
        if basis in ("X", "Y"):
            exported.h(range(circuit.n_qubits))
        elif basis != "Z":
            raise ValueError(f"Unknown measurement basis: {basis!r}")
        exported.measure_all()
    return exported


def _fake_backend(name: str) -> QiskitBackend:
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane, FakeManilaV2

    factories = {"fake_brisbane": FakeBrisbane, "fake_manila": FakeManilaV2}
    if name not in factories:
        raise ValueError(f"Unknown fake backend: {name!r}")
    return factories[name]()


def transpile_report(
    circuit: Circuit, data_row: Tensor, weights: Tensor, backend: str = "fake_brisbane",
    optimization_level: int = 1, seed: int = 0,
) -> dict:
    """Report logical and transpiled gate counts and depths for one circuit."""
    logical = to_qiskit(circuit, data_row, weights)
    compiled = transpile(logical, _fake_backend(backend), optimization_level=optimization_level,
                         seed_transpiler=seed)
    return {
        "backend": backend, "depth_logical": logical.depth(), "depth": compiled.depth(),
        "size": compiled.size(), "n_2q": sum(len(instruction.qubits) == 2 for instruction in compiled.data),
        "ops": {name: int(count) for name, count in compiled.count_ops().items()},
    }


def depth_report(model: nn.Module, backend: str = "fake_brisbane", seed: int = 0) -> pd.DataFrame:
    """Return one row of transpiled depth metrics per quantum layer."""
    depths = ("depth_logical", "depth", "size", "n_2q")
    columns = ("module", "n_qubits", "layers", "n_params", *depths)
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for name, layer in quantum_layers(model):
        features = torch.empty((1, layer.in_dim), dtype=layer.weights.dtype, device="cpu")
        features.uniform_(-1, 1, generator=generator)
        data_row = layer.encoder.angles(features)[0]
        report = transpile_report(layer.circuit, data_row, layer.weights, backend=backend, seed=seed)
        rows.append((name, layer.n_qubits, layer.layers, layer.n_params, *(report[key] for key in depths)))
    return pd.DataFrame(rows, columns=columns)


def _measurement_circuits(circuit: Circuit, data: Tensor, weights: Tensor) -> list[QuantumCircuit]:
    bases = ("X", "Y", "Z") if circuit.readout == "bloch" else ("Z",)
    return [to_qiskit(circuit, row, weights, measure=True, basis=basis) for row in data for basis in bases]


def _ordered_counts(counts: Sequence[dict[str, int]], n: int) -> Tensor:
    histograms = torch.zeros((len(counts), 2 ** n), dtype=torch.int64)
    for row, histogram in enumerate(counts):
        for bits, count in histogram.items():
            histograms[row, int(bits[::-1], 2)] = count
    return histograms


def _readouts(circuit: Circuit, histograms: Tensor, shots: int) -> Tensor:
    if circuit.readout == "probs":
        return histograms.to(torch.float64) / shots
    n = circuit.n_qubits
    expectations = measure.expvals_from_counts(histograms, n, shots)
    if circuit.readout == "bloch":
        return expectations.reshape(-1, 3, n).transpose(1, 2).reshape(-1, 3 * n)
    return expectations


def _aer_counts(
    circuits: list[QuantumCircuit], shots: int, noise_backend: str | None, seed: int,
    initial_layout: list[int] | None = None,
) -> list[dict[str, int]]:
    if noise_backend is None:
        target = simulator = AerSimulator(seed_simulator=seed)
    else:
        target = _fake_backend(noise_backend)
        simulator = AerSimulator.from_backend(target, seed_simulator=seed)
    compiled = transpile(circuits, target, optimization_level=1, seed_transpiler=seed,
                         initial_layout=initial_layout, num_processes=1)
    result = simulator.run(compiled, shots=shots).result()
    return [result.get_counts(i) for i in range(len(compiled))]


def run_aer(
    circuit: Circuit, data: Tensor, weights: Tensor, shots: int,
    noise_backend: str | None = None, seed: int = 0,
) -> Tensor:
    """Return seeded Aer readouts (B, out_dim) from (B, n_data) inputs."""
    if shots <= 0:
        raise ValueError("shots must be positive")
    if data.shape[0] == 0:
        return torch.empty((0, circuit.out_dim), dtype=torch.float64)
    circuits = _measurement_circuits(circuit, data, weights)
    counts = _aer_counts(circuits, shots, noise_backend, seed)
    return _readouts(circuit, _ordered_counts(counts, circuit.n_qubits), shots)


class ReadoutMitigator:
    """Invert independent per-wire readout confusion matrices."""

    def __init__(self, confusions: list[np.ndarray]) -> None:
        self.confusions = [np.array(matrix, dtype=np.float64, copy=True) for matrix in confusions]

    def apply(self, probs: np.ndarray, clip: bool = False) -> np.ndarray:
        """Correct (B, 2**n) probabilities in most-significant-wire order."""
        n = len(self.confusions)
        corrected = probs.reshape(probs.shape[0], *((2,) * n))
        for wire, matrix in enumerate(self.confusions):
            moved = np.moveaxis(corrected, wire + 1, -1)
            solved = np.linalg.solve(matrix, moved.reshape(-1, 2).T).T.reshape(moved.shape)
            corrected = np.moveaxis(solved, -1, wire + 1)
        corrected = corrected.reshape(probs.shape)
        if clip:
            corrected = np.maximum(corrected, 0)
            corrected /= corrected.sum(axis=1, keepdims=True)
        return corrected

    @classmethod
    def calibrate(cls, n: int, noise_backend: str, shots: int, seed: int = 0) -> "ReadoutMitigator":
        """Estimate n wire confusions from all-zero and all-one Aer circuits."""
        if n <= 0 or shots <= 0:
            raise ValueError("Calibration requires positive qubit and shot counts")
        zero, one = QuantumCircuit(n), QuantumCircuit(n)
        one.x(range(n))
        for circuit in (zero, one):
            circuit.measure_all()
        counts = _aer_counts([zero, one], shots, noise_backend, seed, initial_layout=list(range(n)))
        expectations = measure.expvals_from_counts(_ordered_counts(counts, n), n, shots).numpy()
        p_zero = (1 + expectations.T) / 2
        return cls([np.stack((row, 1 - row)) for row in p_zero])


class IBMRunner:
    """Run measured circuits with IBM Runtime SamplerV2."""

    def __init__(
        self, backend_name: str, token_env: str = "QISKIT_IBM_TOKEN",
        channel: str = "ibm_quantum_platform", instance: str | None = None,
    ) -> None:
        token = os.environ.get(token_env)
        if not token:
            raise RuntimeError(f"Set {token_env} before using IBMRunner")
        self.backend_name = backend_name
        self.token, self.channel, self.instance = token, channel, instance

    def run(self, circuit: Circuit, data: Tensor, weights: Tensor, shots: int) -> Tensor:
        """Return hardware readouts (B, out_dim) from (B, n_data) inputs."""
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

        if shots <= 0:
            raise ValueError("shots must be positive")
        if data.shape[0] == 0:
            return torch.empty((0, circuit.out_dim), dtype=torch.float64)
        service = QiskitRuntimeService(channel=self.channel, token=self.token, instance=self.instance)
        backend = service.backend(self.backend_name)
        circuits = transpile(_measurement_circuits(circuit, data, weights), backend, optimization_level=1)
        results = SamplerV2(mode=backend).run(circuits, shots=shots).result()
        counts = [result.data.meas.get_counts() for result in results]
        return _readouts(circuit, _ordered_counts(counts, circuit.n_qubits), shots)
