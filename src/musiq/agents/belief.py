"""What the session so far says about a listener's taste.

Bayesian linear regression of rewards on track embeddings, as in docs/papers/bandit.pdf. The
bandit acts on this posterior directly; the learning agents receive it as an input. The listener's
taste is hidden, and in a partially observed problem a belief about the hidden part is what a
policy needs to condition on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from musiq.data.catalog import EMBED_DIM, Catalog
from musiq.envs.session import EMPTY, REWARDS, Feedback, SessionBatch


@dataclass(frozen=True)
class BeliefModel:
    """Prior ``theta ~ N(taste_weight * taste, I / prior_precision)``, reward noise ``noise``."""

    prior_precision: float = 8.0
    taste_weight: float = 0.6
    noise: float = 0.5

    def posterior(self, catalog: Catalog, sessions: SessionBatch) -> tuple[np.ndarray, np.ndarray]:
        """Mean ``(B, D)`` and covariance ``(B, D, D)`` of each listener's ``theta``."""
        played = sessions.tracks != EMPTY
        x = catalog.embeddings[np.where(played, sessions.tracks, 0)] * played[..., None]
        reward = REWARDS[np.where(played, sessions.feedback, Feedback.PARTIAL)]
        precision = self.prior_precision * np.eye(EMBED_DIM, dtype=np.float32)
        precision = precision + x.transpose(0, 2, 1) @ x / self.noise**2
        evidence = self.pull(sessions) + np.einsum("bhd,bh->bd", x, reward) / self.noise**2
        covariance = np.linalg.inv(precision).astype(np.float32)
        return np.einsum("bij,bj->bi", covariance, evidence), covariance

    def pull(self, sessions: SessionBatch) -> np.ndarray:
        """The prior's share of the evidence."""
        return self.prior_precision * self.taste_weight * sessions.taste


def spread(items: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Posterior standard deviation ``(B, K)`` of the reward of ``items`` ``(B, K, D)``."""
    return np.sqrt(((items @ covariance) * items).sum(-1))
