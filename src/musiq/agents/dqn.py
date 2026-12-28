"""Deep Q-learning over candidate slates: double, dueling, n-step, optionally prioritised."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import Tensor, nn

from musiq.agents.base import NeuralAgent, clip_and_step, soft_update
from musiq.agents.networks import CandidateScorer
from musiq.config import AgentConfig
from musiq.data.catalog import Catalog
from musiq.envs.session import SessionBatch
from musiq.training.replay import Batch


class DQNAgent(NeuralAgent):
    """``Q(s, a)`` is the discounted satisfaction expected for the *rest of the session* if
    track ``a`` is played now, which is what makes its choices different from a bandit's."""

    name = "dqn"

    def __init__(self, catalog: Catalog, config: AgentConfig, seed: int = 0) -> None:
        super().__init__(catalog, config, seed)
        self.online = CandidateScorer(config.network, config.dueling)
        self.target = copy.deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)

    @property
    def modules(self) -> dict[str, nn.Module]:
        return {"online": self.online}

    def load_modules(self, state: dict[str, dict[str, Tensor]]) -> None:
        super().load_modules(state)
        self.target.load_state_dict(self.online.state_dict())

    @torch.no_grad()
    def score(self, sessions: SessionBatch) -> np.ndarray:
        return self.online(*self.featurize(sessions)).numpy()

    def epsilon(self, progress: float) -> float:
        cfg = self.config
        annealed = min(progress / max(cfg.epsilon_fraction, 1e-6), 1.0)
        return cfg.epsilon_start + annealed * (cfg.epsilon_end - cfg.epsilon_start)

    def explore(self, sessions: SessionBatch, progress: float) -> np.ndarray:
        greedy = self.act(sessions)
        anything = self.rng.integers(0, sessions.candidates.shape[1], len(sessions))
        return np.where(self.rng.random(len(sessions)) < self.epsilon(progress), anything, greedy)

    def learn(self, batch: Batch) -> tuple[dict[str, float], np.ndarray]:
        """One gradient step. Returns metrics and the TD errors."""
        slate = self.online(*self.featurize(batch.sessions))
        chosen = slate.gather(1, torch.from_numpy(batch.positions)[:, None]).squeeze(1)
        error = chosen - self._targets(batch)
        loss = torch.from_numpy(batch.weights) * nn.functional.huber_loss(
            error, torch.zeros_like(error), reduction="none"
        )
        loss = loss.mean()
        penalty = self._penalty(slate, chosen)
        norm = clip_and_step(self.optimizer, loss + penalty, self.config.max_grad_norm)
        soft_update(self.online, self.target, self.config.target_tau)
        self.updates += 1
        metrics = {
            "loss": loss.item(),
            "q_mean": chosen.mean().item(),
            "td_error": error.abs().mean().item(),
            "grad_norm": norm,
        }
        if isinstance(penalty, Tensor):
            metrics["cql_penalty"] = penalty.item()
        return metrics, error.detach().numpy()

    @torch.no_grad()
    def _targets(self, batch: Batch) -> Tensor:
        features = self.featurize(batch.next_sessions)
        future = self.target(*features)
        # Double DQN: the online network picks, the target network judges.
        pick = (self.online(*features) if self.config.double else future).argmax(1, keepdim=True)
        value = future.gather(1, pick).squeeze(1)
        return torch.from_numpy(batch.returns) + torch.from_numpy(batch.bootstrap) * value

    def _penalty(self, slate: Tensor, chosen: Tensor) -> Tensor | float:
        return 0.0


class CQLAgent(DQNAgent):
    """Conservative Q-learning (Kumar et al., 2020), CQL(H) for discrete choices.

    Trained purely from a fixed log. The penalty pushes down the value of tracks the log never
    played relative to those it did, countering the optimism that breaks plain Q-learning when
    it cannot try things out. ``cql_alpha = 0`` recovers offline DQN.
    """

    name = "cql"

    def _penalty(self, slate: Tensor, chosen: Tensor) -> Tensor | float:
        return self.config.cql_alpha * (torch.logsumexp(slate, dim=1) - chosen).mean()
