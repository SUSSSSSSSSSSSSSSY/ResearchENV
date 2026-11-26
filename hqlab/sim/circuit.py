from dataclasses import dataclass


@dataclass(frozen=True)
class P:
    """Reference to a data column, a weight, or a scalar constant."""

    src: str
    index: int = -1
    value: float = 0.0


def D(i: int) -> P:
    """Reference data[:, i] from a (B, n_data) tensor."""
    return P("data", index=i)


def W(i: int) -> P:
    """Reference weights[i] from a (n_weights,) tensor."""
    return P("weight", index=i)


def C(v: float) -> P:
    """Reference a constant scalar."""
    return P("const", value=v)


@dataclass(frozen=True)
class Op:
    """Gate with ordered wires and parameter references."""

    name: str
    wires: tuple[int, ...]
    params: tuple[P, ...] = ()


GATES: dict[str, int] = {
    "RX": 1, "RY": 1, "RZ": 1, "Rot": 3, "AxisAngle": 3,
    "H": 0, "X": 0, "Y": 0, "Z": 0, "CNOT": 0, "CZ": 0,
}


class Circuit:
    """Ordered gates and readout for an n_qubits register."""

    out_dim: int

    def __init__(
        self,
        n_qubits: int,
        ops: list[Op],
        readout: str = "z",
        n_data: int | None = None,
        n_weights: int | None = None,
    ) -> None:
        if n_qubits < 1:
            raise ValueError("A circuit must have at least one qubit")
        out_dims = {"z": n_qubits, "bloch": 3 * n_qubits, "probs": 2 ** n_qubits}
        if readout not in out_dims:
            raise ValueError(f"Unknown readout: {readout!r}")

        required = {"data": 0, "weight": 0}
        for op in ops:
            if op.name not in GATES:
                raise ValueError(f"Unknown gate: {op.name!r}")
            if len(op.params) != GATES[op.name]:
                raise ValueError(f"Incorrect parameter count for {op.name}")
            wire_count = 2 if op.name in {"CNOT", "CZ"} else 1
            if len(op.wires) != wire_count or len(set(op.wires)) != wire_count:
                raise ValueError(f"{op.name} requires {wire_count} distinct wires")
            if any(wire not in range(n_qubits) for wire in op.wires):
                raise ValueError(f"Wires out of range for {op.name}: {op.wires}")
            for param in op.params:
                if param.src == "const":
                    continue
                if param.src not in required or param.index < 0:
                    raise ValueError(f"Invalid parameter reference: {param}")
                required[param.src] = max(required[param.src], param.index + 1)

        self.n_data = required["data"] if n_data is None else n_data
        self.n_weights = required["weight"] if n_weights is None else n_weights
        if self.n_data < required["data"] or self.n_weights < required["weight"]:
            raise ValueError("Circuit references more inputs than declared")
        self.n_qubits = n_qubits
        self.ops = list(ops)
        self.readout = readout
        self.out_dim = out_dims[readout]
