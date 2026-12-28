"""The recommendation problem as an environment.

``SessionEnv`` steps many listeners at once and is what training uses. ``MusicEnv`` wraps one
listener in the standard Gymnasium API for use with third-party libraries.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import gymnasium as gym
import numpy as np

from musiq.config import Config
from musiq.data.catalog import Catalog
from musiq.envs.listeners import ListenerModel, Listeners
from musiq.envs.retrieval import Retriever
from musiq.envs.session import REWARDS, SessionBatch


class Step(NamedTuple):
    """Result of playing one track to every listener."""

    tracks: np.ndarray  # (B,) catalog rows that were played
    feedback: np.ndarray  # (B,)
    reward: np.ndarray  # (B,)
    left: np.ndarray  # (B,) listener walked away: a true terminal state, worth 0
    truncated: np.ndarray  # (B,) cut off at max_session: the future still has value
    outcome: SessionBatch  # state after the step, before finished sessions are replaced


class SessionEnv:
    """``num_envs`` independent sessions that restart with a new listener when they end."""

    def __init__(
        self, catalog: Catalog, config: Config | None = None, num_envs: int = 64, seed: int = 0
    ) -> None:
        self.config = config or Config()
        self.catalog = catalog
        self.num_envs = num_envs
        self.listeners_model = ListenerModel(catalog, self.config.simulator)
        self.retriever = Retriever(catalog, self.config.retrieval)
        # Independent streams, so an agent's choices never shift which listeners arrive.
        people, slates, reactions = np.random.SeedSequence(seed).spawn(3)
        self._people = np.random.default_rng(people)
        self._slates = np.random.default_rng(slates)
        self._reactions = np.random.default_rng(reactions)
        self.listeners: Listeners
        self.sessions: SessionBatch
        self.length: np.ndarray
        self.reset()

    def reset(self) -> SessionBatch:
        self.listeners, self.sessions, self._pool = self._arrivals(self.num_envs)
        self.length = np.zeros(self.num_envs, int)
        self._refresh_slates()
        return self.sessions

    def _arrivals(self, count: int) -> tuple[Listeners, SessionBatch, np.ndarray]:
        listeners, taste, hour = self.listeners_model.sample(count, self._people)
        sessions = SessionBatch.start(taste, hour, self.config.retrieval.slate_size)
        return listeners, sessions, self.retriever.taste_pool(taste)

    def reset_slates(self) -> None:
        """Retrieve again, after a caller has edited the sessions in place."""
        self._pool = self.retriever.taste_pool(self.sessions.taste)
        self._refresh_slates()

    def _refresh_slates(self) -> None:
        self.sessions.candidates = self.retriever.retrieve(self.sessions, self._pool, self._slates)

    def utilities(self) -> np.ndarray:
        """True utility of every candidate. For the oracle and metrics only."""
        return self.listeners_model.utility(self.listeners, self.sessions, self.sessions.candidates)

    def step(self, positions: np.ndarray, autoreset: bool = True) -> Step:
        """Play ``candidates[b, positions[b]]`` to listener ``b``."""
        rows = np.arange(self.num_envs)
        tracks = self.sessions.candidates[rows, positions]
        model, played = self.listeners_model, tracks[:, None]
        boredom = model.boredom(self.sessions, played)[:, 0]
        appeal = model.appeal(self.listeners, self.sessions.hour, played)[:, 0]
        feedback = model.react(appeal - boredom, self._reactions)
        left = model.leaves(self.listeners, feedback, boredom, self._reactions)
        self.length += 1
        truncated = ~left & (self.length >= self.config.simulator.max_session)

        self.sessions = self.sessions.copy()
        self.sessions.push(tracks, feedback)
        self._refresh_slates()
        outcome = self.sessions

        done = left | truncated
        if autoreset and done.any():
            self.sessions = self.sessions.copy()
            listeners, sessions, pool = self._arrivals(int(done.sum()))
            self.listeners.replace_rows(done, listeners)
            self._pool[done] = pool
            self.length[done] = 0
            sessions.candidates = self.retriever.retrieve(sessions, pool, self._slates)
            self.sessions.replace_rows(done, sessions)
        return Step(tracks, feedback, REWARDS[feedback], left, truncated, outcome)


class MusicEnv(gym.Env):
    """Single-listener Gymnasium view: choose one of ``K`` candidates at every step.

    The observation concatenates the session features with each candidate's features.
    """

    metadata: dict[str, Any] = {"render_modes": []}  # noqa: RUF012 (Gymnasium's convention)

    def __init__(self, catalog: Catalog | None = None, config: Config | None = None) -> None:
        from musiq.agents.features import Featurizer

        self.catalog = catalog or Catalog.load()
        self.config = config or Config()
        self._featurize = Featurizer(self.catalog)
        slate = self.config.retrieval.slate_size
        size = self._featurize.state_dim + slate * self._featurize.item_dim
        self.action_space = gym.spaces.Discrete(slate)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)

    def _observe(self) -> np.ndarray:
        state, items = self._featurize(self._env.sessions)
        return np.concatenate([state[0].numpy(), items[0].numpy().ravel()])

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        stream = int(self.np_random.integers(2**31))
        self._env = SessionEnv(self.catalog, self.config, num_envs=1, seed=stream)
        return self._observe(), {"candidates": self._env.sessions.candidates[0].copy()}

    def step(self, action: int):
        result = self._env.step(np.array([int(action)]), autoreset=False)
        info = {
            "track": int(result.tracks[0]),
            "feedback": int(result.feedback[0]),
            "candidates": self._env.sessions.candidates[0].copy(),
        }
        return (
            self._observe(),
            float(result.reward[0]),
            bool(result.left[0]),
            bool(result.truncated[0]),
            info,
        )
