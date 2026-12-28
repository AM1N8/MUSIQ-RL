"""What every recommender, learned or not, has in common."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from musiq.agents.features import Featurizer
from musiq.config import AgentConfig
from musiq.data.catalog import Catalog
from musiq.envs.session import SessionBatch


class Agent(ABC):
    """Ranks the candidate slate of each session."""

    name: str

    @abstractmethod
    def score(self, sessions: SessionBatch) -> np.ndarray:
        """Return a ``(B, K)`` score per candidate; higher is better."""

    def act(self, sessions: SessionBatch) -> np.ndarray:
        """Positions ``(B,)`` of the chosen candidates, without exploration."""
        return self.score(sessions).argmax(axis=1)


class NeuralAgent(Agent):
    """An agent with learnable parameters that can be saved and loaded."""

    def __init__(self, catalog: Catalog, config: AgentConfig, seed: int = 0) -> None:
        self.catalog = catalog
        self.config = config
        self.featurize = Featurizer(catalog, config.belief)
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator().manual_seed(seed)
        self.updates = 0

    @property
    @abstractmethod
    def modules(self) -> dict[str, nn.Module]:
        """Networks that make up the policy, by name. These are what a checkpoint holds."""

    def explore(self, sessions: SessionBatch, progress: float) -> np.ndarray:
        """Positions chosen during training; ``progress`` runs from 0 to 1."""
        return self.act(sessions)

    def parameters(self) -> int:
        return sum(p.numel() for m in self.modules.values() for p in m.parameters())

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm": self.name,
                "config": self.config.model_dump(),
                "modules": {name: module.state_dict() for name, module in self.modules.items()},
                "metadata": metadata or {},
            },
            path,
        )

    def load_modules(self, state: dict[str, dict[str, Tensor]]) -> None:
        for name, module in self.modules.items():
            module.load_state_dict(state[name])


def clip_and_step(optimizer: torch.optim.Optimizer, loss: Tensor, max_norm: float) -> float:
    """One optimiser step. Returns the gradient norm before clipping."""
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    params = [p for group in optimizer.param_groups for p in group["params"]]
    norm = nn.utils.clip_grad_norm_(params, max_norm)
    optimizer.step()
    return float(norm)


@torch.no_grad()
def soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    for new, old in zip(source.parameters(), target.parameters(), strict=True):
        old.lerp_(new, tau)
