from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from hqlab.sim.circuit import D, Op


def _identity(x: Tensor) -> Tensor:
    return x


def _bloch_angles(x: Tensor) -> Tensor:
    vx, vy, vz = x.unflatten(1, (-1, 3)).unbind(-1)
    on_axis = (vx == 0) & (vy == 0)
    safe_x = torch.where(on_axis, 1.0, vx)
    radius = torch.where(on_axis, 0.0, torch.sqrt(safe_x.square() + vy.square()))
    phi = torch.where(on_axis, 0.0, torch.atan2(vy, safe_x))
    safe_z = torch.where(on_axis & (vz == 0), 1.0, vz)
    theta = torch.atan2(radius, safe_z)
    return torch.stack((theta, phi), dim=-1).flatten(1)


@dataclass(frozen=True)
class Encoder:
    """Map input features to gate parameters for each qubit."""

    name: str
    inputs_per_wire: int
    gates: tuple[tuple[str, int], ...]
    transform: Callable[[Tensor], Tensor] = _identity

    def in_dim(self, n: int) -> int:
        """Return the number of input features for n wires."""
        return n * self.inputs_per_wire

    def n_data(self, n: int) -> int:
        """Return the number of circuit data columns for n wires."""
        return n * sum(arity for _, arity in self.gates)

    def angles(self, x: Tensor) -> Tensor:
        """Transform (B, in_dim) features to (B, n_data) gate parameters."""
        return self.transform(x)

    def ops(self, n: int, data_offset: int = 0) -> list[Op]:
        """Return encoder operations on n wires."""
        ops = []
        for wire in range(n):
            for name, arity in self.gates:
                refs = tuple(D(j) for j in range(data_offset, data_offset + arity))
                ops.append(Op(name, (wire,), refs))
                data_offset += arity
        return ops


ENCODERS: dict[str, Encoder] = {
    "angle_y": Encoder("angle_y", 1, (("RY", 1),)),
    "euler3": Encoder("euler3", 3, (("RX", 1), ("RY", 1), ("RZ", 1))),
    "axis_angle": Encoder("axis_angle", 3, (("AxisAngle", 3),)),
    "bloch_state": Encoder("bloch_state", 3, (("RY", 1), ("RZ", 1)), _bloch_angles),
}


def get_encoder(name: str) -> Encoder:
    """Look up the named data encoder."""
    try:
        return ENCODERS[name]
    except KeyError:
        raise ValueError(f"Unknown encoder: {name!r}") from None
