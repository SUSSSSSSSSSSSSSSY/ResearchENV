from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def choose_hidden(in_dim: int, out_dim: int, target: int, mode: str) -> tuple[int, int]:
    """Return the hidden width and unmasked parameter count."""
    if target < 0:
        raise ValueError("target must be nonnegative")
    candidates = [(in_dim * out_dim + out_dim, 0)]
    candidates.extend((h * (in_dim + out_dim + 1) + out_dim, h) for h in range(1, target + 3))
    if mode == "masked":
        count, hidden = min(candidate for candidate in candidates if candidate[0] >= target)
    elif mode == "closest":
        count, hidden = min(candidates, key=lambda candidate: (abs(candidate[0] - target), candidate))
    else:
        raise ValueError(f"Unknown twin mode: {mode!r}")
    return hidden, count


class MaskedMLP(nn.Module):
    """Classical twin mapping (B, in_dim) inputs to (B, out_dim) outputs."""

    is_twin = True

    def __init__(
        self, in_dim: int, out_dim: int, target_params: int, mode: str = "masked",
        activation: str = "tanh", generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if activation not in {"tanh", "relu"}:
            raise ValueError(f"Unknown twin activation: {activation!r}")
        self.hidden, self.full_params = choose_hidden(in_dim, out_dim, target_params, mode)
        self.n_trainable = target_params if mode == "masked" else self.full_params
        self.activation = torch.tanh if activation == "tanh" else torch.relu
        self._mask_names: dict[str, str] = {}

        # Linear's default initialization uses the global RNG. Keep that RNG
        # independent when the caller supplies a dedicated twin generator.
        with torch.random.fork_rng(devices=[], enabled=generator is not None):
            if self.hidden:
                self.fc1 = nn.Linear(in_dim, self.hidden)
                self.fc2 = nn.Linear(self.hidden, out_dim)
            else:
                self.fc = nn.Linear(in_dim, out_dim)
        if generator is not None:
            with torch.no_grad():
                for layer in self.children():
                    bound = 1 / sqrt(layer.in_features)
                    layer.weight.uniform_(-bound, bound, generator=generator)
                    layer.bias.uniform_(-bound, bound, generator=generator)

        if mode == "masked":
            self._make_masks(self.full_params - target_params)

    def _make_masks(self, surplus: int) -> None:
        params = dict(self.named_parameters())
        with torch.no_grad():
            for kind, seed in (("weight", 0), ("bias", 1)):
                group = [(name, p) for name, p in params.items() if name.endswith(kind)]
                size = sum(p.numel() for _, p in group)
                n_masked = min(surplus, size)
                flat = torch.ones(size, dtype=torch.bool)
                if n_masked:
                    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed))
                    flat[order[:n_masked]] = False
                surplus -= n_masked
                offset = 0
                for name, param in group:
                    mask = flat[offset:offset + param.numel()].reshape_as(param).to(param.device)
                    buffer_name = name.replace(".", "_") + "_mask"
                    self.register_buffer(buffer_name, mask)
                    self._mask_names[name] = buffer_name
                    param.mul_(mask)
                    offset += param.numel()

    def masks(self) -> dict[str, Tensor]:
        """Return Boolean trainability masks keyed by parameter name."""
        return {name: getattr(self, attr) for name, attr in self._mask_names.items()}

    def _linear(self, x: Tensor, name: str) -> Tensor:
        layer = getattr(self, name)
        if not self._mask_names:
            return layer(x)
        weight = layer.weight * getattr(self, f"{name}_weight_mask")
        bias = layer.bias * getattr(self, f"{name}_bias_mask")
        return F.linear(x, weight, bias)

    def forward(self, x: Tensor) -> Tensor:
        """Map (B, in_dim) to bounded (B, out_dim) twin readouts."""
        if self.hidden:
            return torch.tanh(self._linear(self.activation(self._linear(x, "fc1")), "fc2"))
        return torch.tanh(self._linear(x, "fc"))


def count_trainable(module: nn.Module) -> int:
    """Count trainable scalar entries, excluding permanently masked entries."""
    masked = {
        id(param): mask
        for child in module.modules()
        if isinstance(child, MaskedMLP)
        for name, mask in child.masks().items()
        for param in (child.get_parameter(name),)
    }
    return sum(
        int(masked[id(param)].sum()) if id(param) in masked else param.numel()
        for param in module.parameters() if param.requires_grad
    )
