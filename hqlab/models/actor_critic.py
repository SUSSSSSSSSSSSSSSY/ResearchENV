from itertools import pairwise
from math import prod

import torch
from torch import Tensor, nn

from hqlab.models import _configure_density, register_model
from hqlab.models.dressed import Dressed


@register_model("actor_critic")
class ActorCritic(nn.Module):
    """Policy and dressed value function for batched observations."""

    def __init__(self, cfg: dict, feature_shape: tuple[int, ...], n_actions: int) -> None:
        super().__init__()
        rl = cfg["rl"]
        widths = [prod(feature_shape), *rl["actor_hidden"], n_actions]
        layers = []
        for i, (in_dim, out_dim) in enumerate(pairwise(widths)):
            if i:
                layers.append(nn.Tanh())
            layers.append(nn.Linear(in_dim, out_dim))
        self.actor = nn.Sequential(*layers)
        self.critic = Dressed(cfg, feature_shape, 1)
        _configure_density(self.critic, cfg["backend"])
        self.register_buffer("obs_scale", torch.as_tensor(rl["obs_scale"], dtype=torch.float32))
        self.value_scale = rl["value_scale"]

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """Map (B, obs_dim) observations to (B, n_actions) logits and (B,) values."""
        logits = self.actor(obs)
        values = self.value_scale * self.critic(obs / self.obs_scale)[:, 0]
        return logits, values
