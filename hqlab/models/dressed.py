from math import pi, prod

import torch
from torch import Tensor, nn

from hqlab.layers import QuantumLayer
from hqlab.models import register_model


class _Angle(nn.Module):
    def __init__(self, activation: str) -> None:
        super().__init__()
        scales = {"tanh_pi_2": pi / 2, "tanh_pi": pi, "none": None}
        if activation not in scales:
            raise ValueError(f"Unknown angle activation: {activation!r}")
        self.scale = scales[activation]

    def forward(self, x: Tensor) -> Tensor:
        """Apply the angle activation to (B, in_dim) features."""
        return x if self.scale is None else torch.tanh(x) * self.scale


class Dressed(nn.Module):
    """Compressor, quantum slot and classification head."""

    def __init__(self, cfg: dict, feature_shape: tuple[int, ...], n_classes: int) -> None:
        super().__init__()
        model, backend = cfg["model"], cfg["backend"]
        backend_options = {"dtype": backend["dtype"]}
        if backend["name"] == "pennylane":
            backend_options.update(
                device_name=backend["pennylane_device"], diff_method=backend["pennylane_diff_method"],
            )
        twin = model["twin"]
        quantum = QuantumLayer(
            **model["qlayer"], backend=backend["name"], shots=backend["shots"],
            backend_options=backend_options, twin_mode=twin["mode"], twin_activation=twin["activation"],
        )
        widths = [prod(feature_shape), *model["encoder_hidden"], quantum.in_dim]
        encoder = []
        for i, (in_dim, out_dim) in enumerate(zip(widths, widths[1:])):
            if i:
                encoder.append(nn.ReLU())
            encoder.append(nn.Linear(in_dim, out_dim))

        self.encoder = nn.Sequential(*encoder)
        self.angle = _Angle(model["angle_act"])
        self.quantum = quantum
        self.head = nn.Linear(quantum.out_dim, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        """Classify (B, ...) features and return (B, n_classes) logits."""
        return self.head(self.quantum(self.angle(self.encoder(x.flatten(1)))))


register_model("dressed")(Dressed)


@register_model("vector_dressed")
def vector_dressed(cfg: dict, feature_shape: tuple[int, ...], n_classes: int) -> Dressed:
    """Build the dressed model with a three-component encoder per wire."""
    if cfg["model"]["qlayer"]["encoder"] not in {"euler3", "axis_angle", "bloch_state"}:
        raise ValueError("vector_dressed requires euler3, axis_angle or bloch_state")
    return Dressed(cfg, feature_shape, n_classes)
