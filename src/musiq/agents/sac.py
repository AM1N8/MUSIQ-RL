"""Soft actor-critic in the track embedding space.

The policy outputs a "proto-track", a point in embedding space, and the closest candidate is
played (as in Dulac-Arnold et al., 2015). The critic is trained on the embedding of the track
that was *actually* played. The original trained it on the raw proto-track, so it credited
rewards to points where no song exists.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import Tensor, nn

from musiq.agents.base import NeuralAgent, clip_and_step, soft_update
from musiq.agents.networks import ActionValue, GaussianPolicy
from musiq.config import AgentConfig
from musiq.data.catalog import EMBED_DIM, Catalog
from musiq.envs.session import SessionBatch
from musiq.training.replay import Batch


class SACAgent(NeuralAgent):
    name = "sac"

    def __init__(self, catalog: Catalog, config: AgentConfig, seed: int = 0) -> None:
        super().__init__(catalog, config, seed)
        net, lr = config.network, config.learning_rate
        self.policy = GaussianPolicy(net, EMBED_DIM)
        self.critics = nn.ModuleList([ActionValue(net, EMBED_DIM) for _ in range(2)])
        self.targets = copy.deepcopy(self.critics).requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(0.1), requires_grad=True)
        self.target_entropy = -config.target_entropy_scale * EMBED_DIM
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=lr)
        # Snapping ignores the length of a proto-track, so entropy starts far above any target and
        # the temperature has a long way to fall. At the networks' rate it never gets there.
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.alpha_learning_rate)

    @property
    def modules(self) -> dict[str, nn.Module]:
        return {"policy": self.policy, "critics": self.critics}

    def load_modules(self, state: dict[str, dict[str, Tensor]]) -> None:
        super().load_modules(state)
        self.targets.load_state_dict(self.critics.state_dict())

    @torch.no_grad()
    def score(self, sessions: SessionBatch) -> np.ndarray:
        state, items = self.featurize(sessions)
        proto = torch.tanh(self.policy(state)[0])
        return self._closeness(proto, items).numpy()

    @torch.no_grad()
    def explore(self, sessions: SessionBatch, progress: float) -> np.ndarray:
        state, items = self.featurize(sessions)
        proto, _ = self.policy.sample(state, self.generator)
        return self._closeness(proto, items).argmax(1).numpy()

    @staticmethod
    def _closeness(proto: Tensor, items: Tensor) -> Tensor:
        direction = nn.functional.normalize(proto, dim=-1)
        return torch.einsum("bkd,bd->bk", items[..., :EMBED_DIM], direction)

    def learn(self, batch: Batch) -> tuple[dict[str, float], np.ndarray]:
        cfg = self.config
        rows = torch.arange(len(batch.sessions))
        state, items = self.featurize(batch.sessions)
        action = items[rows, torch.from_numpy(batch.positions), :EMBED_DIM]
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_state, next_items = self.featurize(batch.next_sessions)
            proto, log_prob = self.policy.sample(next_state, self.generator)
            snapped = next_items[rows, self._closeness(proto, next_items).argmax(1), :EMBED_DIM]
            future = torch.min(*(critic(next_state, snapped) for critic in self.targets))
            target = torch.from_numpy(batch.returns) + torch.from_numpy(batch.bootstrap) * (
                future - alpha * log_prob
            )
        first, second = (critic(state, action) for critic in self.critics)
        weights = torch.from_numpy(batch.weights)
        critic_loss = (weights * ((first - target) ** 2 + (second - target) ** 2)).mean()
        clip_and_step(self.critic_optimizer, critic_loss, cfg.max_grad_norm)

        proto, log_prob = self.policy.sample(state, self.generator)
        direction = nn.functional.normalize(proto, dim=-1)
        value = torch.min(*(critic(state, direction) for critic in self.critics))
        policy_loss = (alpha * log_prob - value).mean()
        clip_and_step(self.policy_optimizer, policy_loss, cfg.max_grad_norm)

        entropy_gap = (log_prob + self.target_entropy).detach().mean()
        clip_and_step(self.alpha_optimizer, -self.log_alpha * entropy_gap, cfg.max_grad_norm)
        for critic, frozen in zip(self.critics, self.targets, strict=True):
            soft_update(critic, frozen, cfg.target_tau)
        self.updates += 1
        metrics = {
            "loss": critic_loss.item(),
            "policy_loss": policy_loss.item(),
            "alpha": alpha.item(),
            "entropy": -log_prob.mean().item(),
            "q_mean": first.mean().item(),
        }
        return metrics, (first - target).detach().numpy()
