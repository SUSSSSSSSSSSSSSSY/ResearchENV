from hqlab.sim.circuit import Op, W

_QCNN_STUB = "qcnn_pool: architecture to be specified for E4, see docs/MODELS.md"


class Ansatz:
    """Describe the weights and operations of a variational circuit."""

    def __init__(self, name: str, weights_per_wire: int) -> None:
        self.name = name
        self.weights_per_wire = weights_per_wire

    def n_weights(self, n: int, layers: int) -> int:
        """Return the total number of variational weights."""
        if self.name == "qcnn_pool":
            raise NotImplementedError(_QCNN_STUB)
        return n * layers * self.weights_per_wire

    def layer_ops(self, n: int, l: int, weight_offset: int) -> list[Op]:
        """Return layer l's operations starting at the supplied weight offset."""
        if self.name == "qcnn_pool":
            raise NotImplementedError(_QCNN_STUB)
        if self.name == "hardware_efficient":
            return [
                *(Op("RY", (i,), (W(weight_offset + i),)) for i in range(n)),
                *(Op("CNOT", (i, i + 1)) for i in range(n - 1)),
            ]

        rotations = [
            Op("Rot", (i,), tuple(W(weight_offset + 3 * i + k) for k in range(3)))
            for i in range(n)
        ]
        if n > 1:
            step = l % (n - 1) + 1
            rotations.extend(Op("CNOT", (i, (i + step) % n)) for i in range(n))
        return rotations


ANSATZE: dict[str, Ansatz] = {
    "strong": Ansatz("strong", 3),
    "hardware_efficient": Ansatz("hardware_efficient", 1),
    "qcnn_pool": Ansatz("qcnn_pool", 0),
}


def get_ansatz(name: str) -> Ansatz:
    """Look up the named variational ansatz."""
    try:
        return ANSATZE[name]
    except KeyError:
        raise ValueError(f"Unknown ansatz: {name!r}") from None
