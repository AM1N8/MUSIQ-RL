"""Everything a recommender may know about a listening session.

``SessionBatch`` is the single definition of the agent's state. The simulator fills it during
training and the web app fills it from real clicks, so a policy sees the same thing in both.
It deliberately has no field for the listener's true taste.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import IntEnum

import numpy as np

HISTORY = 30  # most recent events kept in the state


class Feedback(IntEnum):
    """Listener reactions, as in docs/papers/bandit.pdf section 4."""

    DISLIKE = 0
    SKIP = 1
    PARTIAL = 2
    FULL = 3
    LIKE = 4


# The paper's rewards {-5, -2, 0, +2, +5}, divided by 5 to keep value targets near unit scale.
REWARDS = np.array([-1.0, -0.4, 0.0, 0.4, 1.0], dtype=np.float32)
EMPTY = -1


@dataclass
class SessionBatch:
    """``B`` sessions side by side. Histories are right-aligned: the last column is newest."""

    taste: np.ndarray  # (B, D) taste the listener stated up front; zeros if they did not
    hour: np.ndarray  # (B,) local hour, 0-23
    tracks: np.ndarray  # (B, HISTORY) catalog rows, EMPTY where nothing was played
    feedback: np.ndarray  # (B, HISTORY) Feedback values, EMPTY likewise
    candidates: np.ndarray  # (B, K) the slate to rank

    def __len__(self) -> int:
        return len(self.hour)

    @classmethod
    def start(cls, taste: np.ndarray, hour: np.ndarray, slate_size: int) -> SessionBatch:
        size = len(hour)
        return cls(
            taste=taste.astype(np.float32),
            hour=hour.astype(np.float32),
            tracks=np.full((size, HISTORY), EMPTY, np.int32),
            feedback=np.full((size, HISTORY), EMPTY, np.int8),
            candidates=np.zeros((size, slate_size), np.int32),
        )

    def push(self, tracks: np.ndarray, feedback: np.ndarray) -> None:
        """Append one event to every session."""
        for array, new in ((self.tracks, tracks), (self.feedback, feedback)):
            array[:, :-1] = array[:, 1:].copy()
            array[:, -1] = new

    def copy(self) -> SessionBatch:
        return SessionBatch(**{f.name: getattr(self, f.name).copy() for f in fields(self)})

    def replace_rows(self, rows: np.ndarray, other: SessionBatch) -> None:
        """Overwrite the sessions selected by the boolean mask ``rows``."""
        for f in fields(self):
            getattr(self, f.name)[rows] = getattr(other, f.name)
