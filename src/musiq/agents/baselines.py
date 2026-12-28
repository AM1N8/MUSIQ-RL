"""Recommenders that do not train. RL has to beat these to be worth its complexity."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np

from musiq.agents.base import Agent
from musiq.agents.belief import BeliefModel, spread
from musiq.data.catalog import Catalog, unit
from musiq.envs.listeners import expected_reward
from musiq.envs.music_env import SessionEnv
from musiq.envs.session import EMPTY, HISTORY, REWARDS, Feedback, SessionBatch

TIE_BREAK = 0.01
AGE = np.arange(HISTORY - 1, -1, -1, dtype=np.float32)


class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def score(self, sessions: SessionBatch) -> np.ndarray:
        return self.rng.random(sessions.candidates.shape)


class PopularityAgent(Agent):
    name = "popularity"

    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog

    def score(self, sessions: SessionBatch) -> np.ndarray:
        return self.catalog.popularity[sessions.candidates]


class ContentAgent(Agent):
    """Similarity to the listener's profile: stated taste plus what they finished or liked.

    ``freshness`` subtracts similarity to recent tracks (maximal marginal relevance). At 0 this
    is a textbook content-based recommender; tuned, it is the strongest hand-written rule here.
    """

    def __init__(self, catalog: Catalog, freshness: float = 0.0) -> None:
        self.catalog = catalog
        self.freshness = freshness
        self.name = "content_fresh" if freshness else "content"

    def score(self, sessions: SessionBatch) -> np.ndarray:
        embeddings = self.catalog.embeddings
        played = sessions.tracks != EMPTY
        past = embeddings[np.where(played, sessions.tracks, 0)]
        reward = REWARDS[np.where(played, sessions.feedback, Feedback.PARTIAL)]
        profile = unit(sessions.taste + np.einsum("bh,bhd->bd", reward, past))
        items = embeddings[sessions.candidates]
        score = np.einsum("bkd,bd->bk", items, profile)
        if self.freshness:
            alike = np.einsum("bkd,bhd->bkh", items, past).clip(min=0)
            score -= self.freshness * np.einsum("bkh,bh->bk", alike, 0.8**AGE * played)
        return score + TIE_BREAK * self.catalog.popularity[sessions.candidates]


class BayesianBandit(Agent):
    """The novelty-aware contextual bandit specified in docs/papers/bandit.pdf.

    * reward model ``r = theta_u . x + noise`` with a Gaussian prior on ``theta_u``
    * novelty ``N = 1 - exp(-dt / s)``, extended here from exact repeats to similar tracks
    * choose the ``quantile`` of the posterior of expected reward times novelty (Bayes-UCB)

    It learns online, from scratch, for every session: the posterior *is* the learning. It is
    myopic by construction, which makes it the natural foil for the RL agents.
    """

    name = "bandit"

    def __init__(
        self,
        catalog: Catalog,
        quantile: float = 0.85,
        recovery: float = 8.0,
        belief: BeliefModel | None = None,
    ) -> None:
        self.catalog = catalog
        self.z = NormalDist().inv_cdf(quantile)
        self.recovery = recovery
        self.belief = belief or BeliefModel()

    def novelty(self, sessions: SessionBatch) -> np.ndarray:
        played = sessions.tracks != EMPTY
        past = self.catalog.embeddings[np.where(played, sessions.tracks, 0)]
        items = self.catalog.embeddings[sessions.candidates]
        alike = np.einsum("bkd,bhd->bkh", items, past).clip(0, 1) ** 2
        # Age is 1 for the previous track, so an exact repeat gives the paper's formula.
        decay = np.exp(-(AGE + 1) / self.recovery) * played
        return 1 - (alike * decay[:, None]).max(-1)

    def terms(self, sessions: SessionBatch) -> dict[str, np.ndarray]:
        """The ``(B, K)`` parts of the score, which is exactly their sum."""
        mean, covariance = self.belief.posterior(self.catalog, sessions)
        items = self.catalog.embeddings[sessions.candidates]
        # The posterior mean splits into what was stated up front and what was learned since.
        prior = np.einsum("bkd,bde,be->bk", items, covariance, self.belief.pull(sessions))
        expected = np.einsum("bkd,bd->bk", items, mean)
        curiosity = self.z * spread(items, covariance)
        upper = expected + curiosity
        # Scaling a negative value by novelty would reward staleness, so shift it instead.
        stale = 1 - self.novelty(sessions)
        return {
            "prior": prior,
            "evidence": expected - prior,
            "curiosity": curiosity,
            "novelty": -stale * np.where(upper > 0, upper, 1),
            # A sliver of popularity breaks ties: at a cold start every track scores the same.
            "popularity": TIE_BREAK * self.catalog.popularity[sessions.candidates],
        }

    def score(self, sessions: SessionBatch) -> np.ndarray:
        return sum(self.terms(sessions).values())


class OracleAgent(Agent):
    """Reads the listener's mind and plays the best track *for right now*.

    A reference point, not an upper bound: it is greedy, so a planner could in principle beat it.
    """

    name = "oracle"

    def __init__(self) -> None:
        self._env: SessionEnv | None = None

    def bind(self, env: SessionEnv) -> None:
        self._env = env

    def score(self, sessions: SessionBatch) -> np.ndarray:
        if self._env is None:
            raise RuntimeError("The oracle only works inside a simulator; call bind() first.")
        return expected_reward(self._env.utilities())
