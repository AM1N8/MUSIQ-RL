"""Experience replay with correct n-step returns and optional prioritisation.

Transitions are stored as ``(time, env)`` arrays and n-step returns are assembled when sampling.
That way a return can stop at the end of its own session; the original implementation let returns
run on into the next listener's session.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from musiq.envs.music_env import Step
from musiq.envs.session import SessionBatch


@dataclass
class Batch:
    sessions: SessionBatch
    positions: np.ndarray  # which candidate was played
    returns: np.ndarray  # discounted n-step reward
    bootstrap: np.ndarray  # factor on V(next): gamma^m, or 0 if the listener left
    next_sessions: SessionBatch
    weights: np.ndarray  # importance weights; ones without prioritisation
    index: np.ndarray  # pass back to update_priorities


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        num_envs: int,
        gamma: float,
        n_step: int = 1,
        prioritized: bool = False,
        alpha: float = 0.6,
        beta: float = 0.4,
        seed: int = 0,
    ) -> None:
        self.rows = max(capacity // num_envs, n_step + 1)
        self.num_envs = num_envs
        self.gamma, self.n_step = gamma, n_step
        self.prioritized, self.alpha, self.beta = prioritized, alpha, beta
        self.rng = np.random.default_rng(seed)
        self.at = 0  # next row to write
        self.filled = 0
        self._before: dict[str, np.ndarray] = {}
        self._after: dict[str, np.ndarray] = {}
        shape = (self.rows, num_envs)
        self.positions = np.zeros(shape, np.int64)
        self.reward = np.zeros(shape, np.float32)
        self.left = np.zeros(shape, bool)
        self.ended = np.zeros(shape, bool)
        self.priority = np.zeros(shape, np.float32)
        self._top = 1.0

    def __len__(self) -> int:
        """Number of transitions that can currently start a sample."""
        return max(self.filled - self.n_step + 1, 0) * self.num_envs

    def add(self, before: SessionBatch, positions: np.ndarray, step: Step) -> None:
        for store, sessions in ((self._before, before), (self._after, step.outcome)):
            for f in fields(sessions):
                value = getattr(sessions, f.name)
                if f.name not in store:
                    store[f.name] = np.zeros((self.rows, *value.shape), value.dtype)
                store[f.name][self.at] = value
        self.positions[self.at] = positions
        self.reward[self.at] = step.reward
        self.left[self.at] = step.left
        self.ended[self.at] = step.left | step.truncated
        self.priority[self.at] = self._top
        self.at = (self.at + 1) % self.rows
        self.filled = min(self.filled + 1, self.rows)

    def sample(self, size: int) -> Batch:
        if not len(self):
            raise ValueError("The buffer does not hold enough steps to sample from.")
        starts = self.filled - self.n_step + 1
        oldest = (self.at - self.filled) % self.rows
        if self.prioritized:
            order = (oldest + np.arange(starts)) % self.rows
            mass = self.priority[order].ravel() ** self.alpha
            chance = mass / mass.sum()
            flat = np.searchsorted(np.cumsum(chance), self.rng.random(size)).clip(max=mass.size - 1)
            weights = (mass.size * chance[flat]) ** -self.beta
            weights = (weights / weights.max()).astype(np.float32)
            offset, env = np.divmod(flat, self.num_envs)
        else:
            offset = self.rng.integers(0, starts, size)
            env = self.rng.integers(0, self.num_envs, size)
            weights = np.ones(size, np.float32)
        first = (oldest + offset) % self.rows

        returns = np.zeros(size, np.float32)
        discount = np.ones(size, np.float32)
        running = np.ones(size, bool)
        last = first.copy()
        for k in range(self.n_step):
            row = (first + k) % self.rows
            last = np.where(running, row, last)
            returns += np.where(running, discount * self.reward[row, env], 0)
            discount = np.where(running, discount * self.gamma, discount)
            running &= ~self.ended[row, env]
        return Batch(
            sessions=SessionBatch(**{k: v[first, env] for k, v in self._before.items()}),
            positions=self.positions[first, env],
            returns=returns,
            bootstrap=discount * ~self.left[last, env],
            next_sessions=SessionBatch(**{k: v[last, env] for k, v in self._after.items()}),
            weights=weights,
            index=np.stack([first, env]),
        )

    def update_priorities(self, index: np.ndarray, errors: np.ndarray) -> None:
        if self.prioritized:
            value = np.abs(errors) + 1e-3
            self.priority[index[0], index[1]] = value
            self._top = max(self._top, float(value.max()))
