"""Run a recommender against held-out simulated listeners."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from musiq.agents.base import Agent
from musiq.agents.baselines import OracleAgent
from musiq.config import Config
from musiq.data.catalog import Catalog
from musiq.envs.listeners import expected_reward
from musiq.envs.music_env import SessionEnv
from musiq.envs.session import Feedback
from musiq.evaluation.metrics import coverage, ndcg, session_diversity

# Training seeds listeners from small numbers; these streams are never trained on.
VALIDATION_SEED = 900_001  # model selection and tuning
TEST_SEED = 900_002  # reported results only


@dataclass
class Evaluation:
    returns: np.ndarray  # (N,) total reward of each session
    lengths: np.ndarray  # (N,) tracks heard
    feedback: np.ndarray  # (5,) share of each reaction
    diversity: float
    coverage: float
    ndcg: float
    reward_by_position: np.ndarray  # (T,) mean reward of the t-th track, over sessions alive
    alive_by_position: np.ndarray  # (T,) share of listeners still there

    def summary(self) -> dict[str, float]:
        return {
            "return": float(self.returns.mean()),
            "length": float(self.lengths.mean()),
            "skip_rate": float(self.feedback[[Feedback.DISLIKE, Feedback.SKIP]].sum()),
            "like_rate": float(self.feedback[Feedback.LIKE]),
            "diversity": self.diversity,
            "coverage": self.coverage,
            "ndcg": self.ndcg,
        }


def evaluate(
    agent: Agent,
    catalog: Catalog,
    config: Config | None = None,
    sessions: int = 2000,
    seed: int = VALIDATION_SEED,
) -> Evaluation:
    """Play one session to each of ``sessions`` listeners, greedily.

    The same seed gives every agent the same listeners, so comparisons are paired.
    """
    config = config or Config()
    env = SessionEnv(catalog, config, num_envs=sessions, seed=seed)
    if isinstance(agent, OracleAgent):
        agent.bind(env)
    horizon = config.simulator.max_session
    reward = np.zeros((sessions, horizon), np.float32)
    tracks = np.zeros((sessions, horizon), np.int64)
    reaction = np.zeros((sessions, horizon), np.int64)
    alive = np.zeros((sessions, horizon), bool)
    ranking: list[np.ndarray] = []

    here = np.ones(sessions, bool)
    for t in range(horizon):
        scores = agent.score(env.sessions)
        relevance = expected_reward(env.utilities()) + 1  # shifted to be non-negative
        ranking.append(ndcg(scores[here], relevance[here]))
        step = env.step(scores.argmax(1), autoreset=False)
        alive[:, t] = here
        reward[:, t], tracks[:, t], reaction[:, t] = step.reward, step.tracks, step.feedback
        here = here & ~step.left
        if not here.any():
            break

    heard = alive.sum(0)
    return Evaluation(
        returns=(reward * alive).sum(1),
        lengths=alive.sum(1),
        feedback=np.bincount(reaction[alive], minlength=5) / alive.sum(),
        diversity=float(np.nanmean(session_diversity(tracks, alive, catalog.embeddings))),
        coverage=coverage(tracks[alive], len(catalog)),
        ndcg=float(np.concatenate(ranking).mean()),
        reward_by_position=(reward * alive).sum(0) / np.maximum(heard, 1),
        alive_by_position=heard / sessions,
    )
