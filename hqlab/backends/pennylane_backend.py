from weakref import WeakKeyDictionary

import pennylane as qml
import torch
from torch import Tensor

from hqlab.backends.base import Backend, _parameters
from hqlab.sim import gates
from hqlab.sim.circuit import Circuit

_GATES = {
    "RX": qml.RX, "RY": qml.RY, "RZ": qml.RZ, "Rot": qml.Rot,
    "H": qml.Hadamard, "X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ,
    "CNOT": qml.CNOT, "CZ": qml.CZ,
}
_OBSERVABLES = {"z": (qml.PauliZ,), "bloch": (qml.PauliX, qml.PauliY, qml.PauliZ)}


class PennyLaneBackend(Backend):
    """PennyLane reference backend using broadcast QNodes."""

    def __init__(
        self, device_name: str = "default.qubit", diff_method: str = "backprop",
        dtype: torch.dtype | str = torch.complex128,
    ) -> None:
        super().__init__(dtype)
        self.device_name = device_name
        self.diff_method = diff_method
        self._qnodes: WeakKeyDictionary[Circuit, dict[str, qml.QNode]] = WeakKeyDictionary()

    def _qnode(self, circuit: Circuit, kind: str) -> qml.QNode:
        cached = self._qnodes.setdefault(circuit, {})
        if kind in cached:
            return cached[kind]

        wires = range(circuit.n_qubits)
        ops = circuit.ops
        device = qml.device(self.device_name, wires=circuit.n_qubits)

        def quantum_function(data: Tensor, weights: Tensor):
            for op in ops:
                params = _parameters(op.params, data, weights)
                if op.name == "AxisAngle":
                    vector = torch.stack(torch.broadcast_tensors(*params), dim=-1)
                    qml.QubitUnitary(gates.axis_angle(vector), wires=op.wires)
                else:
                    _GATES[op.name](*params, wires=op.wires)

            if kind == "state":
                return qml.state()
            if kind == "probs":
                return qml.probs(wires=wires)
            return tuple(qml.expval(obs(wire)) for wire in wires for obs in _OBSERVABLES[kind])

        node = qml.QNode(
            quantum_function, device, interface="torch", diff_method=self.diff_method,
        )
        cached[kind] = node
        return node

    def _run(self, circuit: Circuit, data: Tensor, weights: Tensor, kind: str) -> Tensor:
        data = data.to(dtype=self.real_dtype)
        weights = weights.to(device=data.device, dtype=self.real_dtype)
        result = self._qnode(circuit, kind)(data, weights)
        if kind in _OBSERVABLES:
            result = torch.stack(result, dim=-1)
        dtype = self.dtype if kind == "state" else self.real_dtype
        result = result.to(dtype=dtype)
        return result.expand(data.shape[0], -1) if result.ndim == 1 else result

    def state(self, circuit: Circuit, data: Tensor, weights: Tensor) -> Tensor:
        """Return the final complex statevectors (B, 2**n)."""
        return self._run(circuit, data, weights, "state")

    def execute(
        self, circuit: Circuit, data: Tensor, weights: Tensor,
        shots: int | None = None, generator: torch.Generator | None = None,
    ) -> Tensor:
        """Return exact or sampled real readouts (B, out_dim)."""
        if shots is not None:
            with torch.no_grad():
                return self._sample_readout(circuit, self.state(circuit, data, weights), shots, generator)
        return self._run(circuit, data, weights, circuit.readout)
