from math import sqrt

import torch
from torch import Tensor

_H = 1 / sqrt(2)
_CONSTANTS = {
    "H": ((_H, _H), (_H, -_H)),
    "X": ((0, 1), (1, 0)),
    "Y": ((0, -1j), (1j, 0)),
    "Z": ((1, 0), (0, -1)),
    "S": ((1, 0), (0, 1j)),
    "Sdg": ((1, 0), (0, -1j)),
    "CNOT": ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1), (0, 0, 1, 0)),
    "CZ": ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, -1)),
}


def _matrix_2x2(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> Tensor:
    return torch.stack((a, b, c, d), dim=-1).unflatten(-1, (2, 2))


def rx(theta: Tensor) -> Tensor:
    """Return X rotations with shape (..., 2, 2) for angles (...,)."""
    half = theta / 2
    cosine = half.cos()
    sine = half.sin()
    diagonal = torch.complex(cosine, torch.zeros_like(cosine))
    off_diagonal = torch.complex(torch.zeros_like(sine), -sine)
    return _matrix_2x2(diagonal, off_diagonal, off_diagonal, diagonal)


def ry(theta: Tensor) -> Tensor:
    """Return Y rotations with shape (..., 2, 2) for angles (...,)."""
    half = theta / 2
    cosine = half.cos()
    sine = half.sin()
    real = _matrix_2x2(cosine, -sine, sine, cosine)
    return torch.complex(real, torch.zeros_like(real))


def rz(theta: Tensor) -> Tensor:
    """Return Z rotations with shape (..., 2, 2) for angles (...,)."""
    half = theta / 2
    phase = torch.complex(half.cos(), half.sin())
    zero = torch.zeros_like(phase)
    return _matrix_2x2(phase.conj(), zero, zero, phase)


def rot(phi: Tensor, theta: Tensor, omega: Tensor) -> Tensor:
    """Return Euler rotations (..., 2, 2) with broadcastable angles."""
    return rz(omega) @ ry(theta) @ rz(phi)


def axis_angle(v: Tensor) -> Tensor:
    """Return rotations (..., 2, 2) for axis-angle vectors (..., 3)."""
    squared = v.square().sum(dim=-1)
    small = squared < 1e-6
    # Keep sqrt off the zero branch so autograd never differentiates sqrt(0).
    angle = torch.where(small, 1, squared).sqrt()
    cosine = torch.where(small, 1 - squared / 8 + squared.square() / 384, (angle / 2).cos())
    scale = torch.where(small, 0.5 - squared / 48 + squared.square() / 3840,
                        (angle / 2).sin() / angle)
    x, y, z = (v * scale.unsqueeze(-1)).unbind(-1)
    return _matrix_2x2(
        torch.complex(cosine, -z), torch.complex(-y, -x),
        torch.complex(y, -x), torch.complex(cosine, z),
    )


def matrix(name: str, dtype: torch.dtype = torch.complex128) -> Tensor:
    """Return a constant gate matrix (2, 2) or (4, 4) in wire order."""
    return torch.tensor(_CONSTANTS[name], dtype=dtype)
