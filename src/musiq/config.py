"""Validated configuration.

Every section forbids unknown keys, so a misspelt or misplaced YAML option is an error at
start-up instead of being silently ignored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Algorithm = Literal["dqn", "cql", "a2c", "ppo", "sac"]
Fraction = Annotated[float, Field(ge=0, le=1)]
Positive = Annotated[int, Field(ge=1)]


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SimulatorConfig(Section):
    """How simulated listeners behave. See docs/METHODOLOGY.md for the model."""

    max_session: Annotated[int, Field(ge=2, le=200)] = 30
    taste_sharpness: float = Field(3.2, gt=0, description="How picky listeners are")
    base_appeal: float = -0.9
    satiation: float = Field(1.0, ge=0, description="Boredom with similar recent tracks")
    satiation_decay: Fraction = 0.8
    popularity_pull: float = Field(0.5, ge=0)
    context_pull: float = Field(0.5, ge=0, description="Energy preference by time of day")
    idiosyncrasy: float = Field(0.35, ge=0, description="Taste no feature can explain")
    cold_start: Fraction = Field(0.35, description="Share of listeners who state no taste")
    leave_base: Fraction = 0.015
    leave_frustration: float = Field(0.16, ge=0)
    frustration_decay: Fraction = 0.6
    leave_weariness: float = Field(
        0.02, ge=0, description="Risk of leaving from accumulated monotony, however good the tracks"
    )
    weariness_decay: Fraction = 0.8


class RetrievalConfig(Section):
    """Mix of sources in the candidate slate the agent ranks. Shares are normalised."""

    slate_size: Annotated[int, Field(ge=4, le=1000)] = 32
    from_liked: Fraction = 0.35
    from_taste: Fraction = 0.25
    from_popular: Fraction = 0.1
    from_catalog: Fraction = 0.3


class NetworkConfig(Section):
    hidden: Positive = 128
    state_dim: Positive = 64
    history_encoder: Literal["mlp", "transformer"] = "mlp"
    heads: Positive = 4
    layers: Positive = 1


class AgentConfig(Section):
    """Hyper-parameters. Each algorithm reads the ones that apply to it."""

    gamma: float = Field(0.9, ge=0, lt=1)
    learning_rate: float = Field(5e-4, gt=0, le=1)
    batch_size: Positive = 256
    max_grad_norm: float = Field(5.0, gt=0)
    network: NetworkConfig = NetworkConfig()
    belief: bool = Field(True, description="Give the networks a Bayesian estimate of taste")
    # Value-based (dqn, cql)
    double: bool = True
    dueling: bool = True
    n_step: Annotated[int, Field(ge=1, le=20)] = 3
    prioritized: bool = False
    epsilon_start: Fraction = 1.0
    epsilon_end: Fraction = 0.05
    epsilon_fraction: Fraction = Field(0.4, description="Share of training spent annealing")
    target_tau: float = Field(0.01, gt=0, le=1)
    # Conservative offline learning (cql)
    cql_alpha: float = Field(1.0, ge=0)
    # Policy gradient (a2c, ppo)
    rollout: Positive = 16
    gae_lambda: Fraction = 0.9
    entropy: float = Field(0.01, ge=0)
    value_coef: float = Field(0.5, ge=0)
    ppo_clip: float = Field(0.2, gt=0)
    ppo_epochs: Positive = 4
    # Maximum entropy (sac)
    target_entropy_scale: float = Field(1.0, gt=0)
    alpha_learning_rate: float = Field(3e-3, gt=0, le=1)


class TrainingConfig(Section):
    algorithm: Algorithm = "dqn"
    seed: int = Field(0, ge=0)
    steps: Positive = Field(300_000, description="Tracks played to simulated listeners")
    num_envs: Positive = 64
    warmup: int = Field(4_000, ge=0)
    buffer_size: Annotated[int, Field(ge=1_000)] = 80_000
    updates_per_iteration: Positive = 2
    eval_every: Positive = 20_000
    eval_sessions: Positive = 512
    # Offline training (cql) learns from a fixed log and never touches the simulator.
    offline_transitions: Positive = 60_000
    offline_updates: Positive = 8_000
    offline_randomness: Fraction = Field(0.4, description="Share of random plays in the log")


class Config(Section):
    simulator: SimulatorConfig = SimulatorConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    agent: AgentConfig = AgentConfig()
    training: TrainingConfig = TrainingConfig()

    @model_validator(mode="after")
    def _consistent(self) -> Config:
        net = self.agent.network
        if net.history_encoder == "transformer" and net.state_dim % net.heads:
            raise ValueError("network.state_dim must be divisible by network.heads")
        if self.training.buffer_size < self.agent.batch_size:
            raise ValueError("training.buffer_size must be at least agent.batch_size")
        return self

    @classmethod
    def load(cls, path: str | Path) -> Config:
        with open(path) as handle:
            return cls.model_validate(yaml.safe_load(handle) or {})

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.model_dump(), sort_keys=False))

    def override(self, assignments: list[str]) -> Config:
        """Apply ``section.key=value`` strings, as given on the command line."""
        data = self.model_dump()
        for assignment in assignments:
            dotted, separator, value = assignment.partition("=")
            *parents, leaf = dotted.strip().split(".")
            node = data
            for parent in parents:
                node = node.get(parent) if isinstance(node, dict) else None
            if not separator or not isinstance(node, dict) or leaf not in node:
                raise ValueError(f"Cannot apply {assignment!r}; expected section.key=value")
            node[leaf] = yaml.safe_load(value)
        return Config.model_validate(data)
