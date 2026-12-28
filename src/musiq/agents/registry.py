"""Create agents by name, and load trained ones from checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from musiq import paths
from musiq.agents.actor_critic import A2CAgent, PPOAgent
from musiq.agents.base import Agent, NeuralAgent
from musiq.agents.baselines import (
    BayesianBandit,
    ContentAgent,
    OracleAgent,
    PopularityAgent,
    RandomAgent,
)
from musiq.agents.dqn import CQLAgent, DQNAgent
from musiq.agents.sac import SACAgent
from musiq.config import AgentConfig
from musiq.data.catalog import Catalog

LEARNERS: dict[str, type[NeuralAgent]] = {
    agent.name: agent for agent in (DQNAgent, CQLAgent, A2CAgent, PPOAgent, SACAgent)
}
BASELINES = ["random", "popularity", "content", "content_fresh", "bandit", "oracle"]


class CheckpointError(ValueError):
    """A checkpoint is missing, unreadable or does not match the code."""


def create_learner(name: str, catalog: Catalog, config: AgentConfig, seed: int = 0) -> NeuralAgent:
    torch.manual_seed(seed)  # network initialisation
    return LEARNERS[name](catalog, config, seed)


def create_baseline(name: str, catalog: Catalog, seed: int = 0) -> Agent:
    match name:
        case "random":
            return RandomAgent(seed)
        case "popularity":
            return PopularityAgent(catalog)
        case "content":
            return ContentAgent(catalog)
        case "content_fresh":
            return ContentAgent(catalog, freshness=0.5)
        case "bandit":
            return BayesianBandit(catalog)
        case "oracle":
            return OracleAgent()
    raise ValueError(f"Unknown baseline {name!r}; choose from {', '.join(BASELINES)}")


def load_checkpoint(path: str | Path, catalog: Catalog) -> tuple[NeuralAgent, dict[str, Any]]:
    """Load a trained agent and the metadata saved with it."""
    path = Path(path)
    if not path.exists():
        raise CheckpointError(f"No checkpoint at {path}")
    try:
        # weights_only: a checkpoint can hold tensors and plain data, never code.
        saved = torch.load(path, map_location="cpu", weights_only=True)
        agent = create_learner(
            saved["algorithm"], catalog, AgentConfig.model_validate(saved["config"])
        )
        agent.load_modules(saved["modules"])
    except Exception as error:
        raise CheckpointError(f"Cannot load {path}: {error}") from error
    return agent, saved["metadata"]


def resolve(name_or_path: str, catalog: Catalog, seed: int = 0) -> Agent:
    """A baseline name, the name of a model in ``models/``, or a path to a checkpoint."""
    if name_or_path in BASELINES:
        return create_baseline(name_or_path, catalog, seed)
    bundled = paths.MODELS / f"{name_or_path}.pt"
    return load_checkpoint(bundled if bundled.exists() else name_or_path, catalog)[0]
