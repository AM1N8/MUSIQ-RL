"""Policy-gradient agents: A2C, and PPO as proposed in docs/papers/DeepRl.pdf."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from musiq.agents.base import NeuralAgent, clip_and_step
from musiq.agents.networks import CandidateScorer, StateValue
from musiq.config import AgentConfig
from musiq.data.catalog import Catalog
from musiq.envs.session import SessionBatch


@dataclass
class Rollout:
    """``(T, B, ...)`` on-policy experience."""

    states: Tensor
    items: Tensor
    positions: Tensor
    log_probs: Tensor
    rewards: Tensor
    left: Tensor  # no future value
    ended: Tensor  # the next row belongs to another session
    values: Tensor
    next_values: Tensor  # V of the true outcome state, also where the session was cut off


class A2CAgent(NeuralAgent):
    """Softmax policy over the slate with a separate value network and GAE."""

    name = "a2c"

    def __init__(self, catalog: Catalog, config: AgentConfig, seed: int = 0) -> None:
        super().__init__(catalog, config, seed)
        self.policy = CandidateScorer(config.network)
        self.value = StateValue(config.network)
        self.optimizer = torch.optim.Adam(
            [*self.policy.parameters(), *self.value.parameters()], lr=config.learning_rate
        )

    @property
    def modules(self) -> dict[str, nn.Module]:
        return {"policy": self.policy, "value": self.value}

    @torch.no_grad()
    def score(self, sessions: SessionBatch) -> np.ndarray:
        return self.policy(*self.featurize(sessions)).numpy()

    @torch.no_grad()
    def sample(self, sessions: SessionBatch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sampled positions with their log-probabilities, and the features used."""
        state, items = self.featurize(sessions)
        log_probs = self.policy(state, items).log_softmax(-1)
        positions = torch.multinomial(log_probs.exp(), 1, generator=self.generator)
        return positions.squeeze(1), log_probs.gather(1, positions).squeeze(1), state, items

    def advantages(self, rollout: Rollout) -> Tensor:
        """Generalised advantage estimation that respects session boundaries."""
        cfg = self.config
        delta = rollout.rewards + cfg.gamma * rollout.next_values * ~rollout.left - rollout.values
        advantage = torch.zeros_like(delta)
        running = torch.zeros(delta.shape[1])
        for t in reversed(range(len(delta))):
            running = delta[t] + cfg.gamma * cfg.gae_lambda * running * ~rollout.ended[t]
            advantage[t] = running
        return advantage

    def learn(self, rollout: Rollout) -> dict[str, float]:
        advantage = self.advantages(rollout)
        data = {
            "states": rollout.states,
            "items": rollout.items,
            "positions": rollout.positions,
            "log_probs": rollout.log_probs,
            "advantage": (advantage - advantage.mean()) / (advantage.std() + 1e-6),
            "returns": advantage + rollout.values,
        }
        data = {name: tensor.flatten(0, 1) for name, tensor in data.items()}
        history = [self._update(part) for part in self._minibatches(data)]
        self.updates += len(history)
        return {key: float(np.mean([h[key] for h in history])) for key in history[0]}

    def _minibatches(self, data: dict[str, Tensor]):
        yield data

    def _update(self, data: dict[str, Tensor]) -> dict[str, float]:
        cfg = self.config
        log_probs = self.policy(data["states"], data["items"]).log_softmax(-1)
        chosen = log_probs.gather(1, data["positions"][:, None]).squeeze(1)
        entropy = -(log_probs.exp() * log_probs).sum(-1).mean()
        policy_loss = self._policy_loss(chosen, data)
        value_loss = nn.functional.mse_loss(self.value(data["states"]), data["returns"])
        loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy * entropy
        norm = clip_and_step(self.optimizer, loss, cfg.max_grad_norm)
        return {
            "loss": loss.item(),
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "grad_norm": norm,
        }

    def _policy_loss(self, chosen: Tensor, data: dict[str, Tensor]) -> Tensor:
        return -(chosen * data["advantage"]).mean()


class PPOAgent(A2CAgent):
    """A2C with several epochs per rollout, kept in check by the clipped objective."""

    name = "ppo"

    def _minibatches(self, data: dict[str, Tensor]):
        total = len(data["states"])
        for _ in range(self.config.ppo_epochs):
            order = torch.randperm(total, generator=self.generator)
            for index in order.split(self.config.batch_size):
                yield {name: tensor[index] for name, tensor in data.items()}

    def _policy_loss(self, chosen: Tensor, data: dict[str, Tensor]) -> Tensor:
        ratio = (chosen - data["log_probs"]).exp()
        clip = self.config.ppo_clip
        clipped = ratio.clamp(1 - clip, 1 + clip)
        return -torch.minimum(ratio * data["advantage"], clipped * data["advantage"]).mean()
