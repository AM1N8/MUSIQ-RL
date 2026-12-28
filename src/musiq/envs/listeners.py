"""Simulated listeners.

A listener has hidden taste the agent must infer, gets bored of hearing similar things, reacts
stochastically, and walks away when frustrated or worn out by monotony. That makes this a
sequential problem: this pick changes how the next one lands, and whether there is a next one.

These are hand-written assumptions about people, not a model fitted to them. The full
specification is in docs/METHODOLOGY.md.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from musiq.config import SimulatorConfig
from musiq.data.catalog import EMBED_DIM, Catalog, unit
from musiq.envs.session import EMPTY, Feedback, SessionBatch

ANCHORS = 3
# Cut points of the ordered logit: utility -> dislike | skip | partial | full | like.
CUTS = np.array([-2.6, -0.8, 0.2, 2.0])
FRUSTRATION = np.array([1.6, 1.0, 0.3, 0.0, -0.5])


@dataclass
class Listeners:
    """Hidden per-listener parameters. Never shown to an agent."""

    anchors: np.ndarray  # (B, ANCHORS, D) distinct tastes, e.g. metal *and* piano
    strength: np.ndarray  # (B, ANCHORS) log-weight of each
    mainstream: np.ndarray  # (B,) signed pull toward popular tracks
    rhythm: np.ndarray  # (B,) how strongly energy preference follows the clock
    quirk: np.ndarray  # (B, D) random taste direction over unexplainable track factors
    frustration: np.ndarray  # (B,) from bad tracks; changes during the session
    weariness: np.ndarray  # (B,) from monotony; changes during the session

    def __len__(self) -> int:
        return len(self.mainstream)

    def replace_rows(self, rows: np.ndarray, other: Listeners) -> None:
        for f in fields(self):
            getattr(self, f.name)[rows] = getattr(other, f.name)


class ListenerModel:
    def __init__(self, catalog: Catalog, config: SimulatorConfig | None = None) -> None:
        self.catalog = catalog
        self.config = config or SimulatorConfig()
        # Track factors that are deliberately independent of every feature the agent can see.
        self._quirks = np.random.default_rng(1234).normal(size=(len(catalog), EMBED_DIM))
        self._quirks = (self._quirks / np.sqrt(EMBED_DIM)).astype(np.float32)

    def sample(
        self, count: int, rng: np.random.Generator
    ) -> tuple[Listeners, np.ndarray, np.ndarray]:
        """Draw listeners. Returns them with the (taste, hour) they reveal to the recommender."""
        embeddings = self.catalog.embeddings
        picks = rng.integers(0, len(self.catalog), (count, ANCHORS))
        jitter = rng.normal(0, 0.08, (count, ANCHORS, EMBED_DIM))
        anchors = unit(embeddings[picks] + jitter).astype(np.float32)
        strength = -rng.exponential(0.5, (count, ANCHORS)).astype(np.float32)
        strength -= strength.max(axis=1, keepdims=True)

        # What people say they like is a noisy, partial view of what they do like.
        weight = np.exp(strength) * (rng.random((count, ANCHORS)) < 0.7)
        stated = np.einsum("ba,bad->bd", weight, anchors)
        stated = unit(stated + rng.normal(0, 0.12, stated.shape) * weight.any(1, keepdims=True))
        stated[(rng.random(count) < self.config.cold_start) | ~weight.any(1)] = 0

        listeners = Listeners(
            anchors=anchors,
            strength=strength,
            mainstream=rng.normal(0.4, 0.8, count).astype(np.float32),
            rhythm=rng.gamma(2.0, 0.5, count).astype(np.float32),
            quirk=rng.normal(size=(count, EMBED_DIM)).astype(np.float32),
            frustration=np.zeros(count, np.float32),
            weariness=np.zeros(count, np.float32),
        )
        return listeners, stated.astype(np.float32), rng.integers(0, 24, count)

    # -- the listener's mind ------------------------------------------------------------

    def appeal(self, listeners: Listeners, hour: np.ndarray, tracks: np.ndarray) -> np.ndarray:
        """How much each listener would enjoy each of ``tracks`` (B, K) heard fresh."""
        cfg = self.config
        embedded = self.catalog.embeddings[tracks]
        match = np.einsum("bkd,bad->bka", embedded, listeners.anchors)
        taste = (cfg.taste_sharpness * match + listeners.strength[:, None]).max(-1)
        popular = listeners.mainstream[:, None] * (self.catalog.popularity[tracks] - 0.5)
        clock = listeners.rhythm[:, None] * daylight(hour)[:, None] * self.catalog.energy[tracks]
        quirk = np.einsum("bkd,bd->bk", self._quirks[tracks], listeners.quirk)
        return (
            cfg.base_appeal
            + taste
            + cfg.popularity_pull * popular
            + cfg.context_pull * clock
            + cfg.idiosyncrasy * quirk
        )

    def boredom(self, sessions: SessionBatch, tracks: np.ndarray) -> np.ndarray:
        """Satiation of ``tracks`` (B, K) given what was played recently.

        Generalises the paper's novelty term from exact repeats to anything that sounds alike.
        """
        length = sessions.tracks.shape[1]
        played = sessions.tracks != EMPTY
        past = self.catalog.embeddings[np.where(played, sessions.tracks, 0)]
        similarity = np.einsum("bkd,bhd->bkh", self.catalog.embeddings[tracks], past)
        alike = np.clip((similarity - 0.4) / 0.6, 0, None)
        fade = self.config.satiation_decay ** np.arange(length - 1, -1, -1) * played
        return self.config.satiation * np.einsum("bkh,bh->bk", alike, fade.astype(np.float32))

    def utility(
        self, listeners: Listeners, sessions: SessionBatch, tracks: np.ndarray
    ) -> np.ndarray:
        """True current utility: appeal minus boredom."""
        return self.appeal(listeners, sessions.hour, tracks) - self.boredom(sessions, tracks)

    def react(self, utility: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sample feedback from an ordered logit on utility (B,)."""
        noisy = utility + rng.logistic(0, 0.6, utility.shape)
        return np.searchsorted(CUTS, noisy).astype(np.int8)

    def leaves(
        self,
        listeners: Listeners,
        feedback: np.ndarray,
        boredom: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Update frustration and weariness, and decide who walks away.

        Frustration follows from bad tracks, which the reward already punishes. Weariness follows
        from monotony and never shows up in the reward: a recommender that only watches reactions
        will not notice it is driving people off. Seeing that requires looking ahead.
        """
        cfg = self.config
        mood = cfg.frustration_decay * listeners.frustration + FRUSTRATION[feedback]
        listeners.frustration = np.clip(mood, 0, None).astype(np.float32)
        listeners.weariness = (cfg.weariness_decay * listeners.weariness + boredom).astype(
            np.float32
        )
        hazard = (
            cfg.leave_base
            + cfg.leave_frustration * listeners.frustration
            + cfg.leave_weariness * listeners.weariness
        )
        return rng.random(len(listeners)) < np.clip(hazard, 0, 0.9)


def daylight(hour: np.ndarray) -> np.ndarray:
    """+1 mid-afternoon, -1 in the middle of the night."""
    return np.sin((np.asarray(hour, np.float32) - 9.0) / 24.0 * 2 * np.pi)


def expected_reward(utility: np.ndarray) -> np.ndarray:
    """Mean reward of the ordered logit, used by the oracle and for ranking metrics."""
    from musiq.envs.session import REWARDS

    upper = 1 / (1 + np.exp(-(CUTS - utility[..., None]) / 0.6))
    cdf = np.concatenate([np.zeros_like(upper[..., :1]), upper, np.ones_like(upper[..., :1])], -1)
    return np.diff(cdf, axis=-1) @ REWARDS


__all__ = ["Feedback", "ListenerModel", "Listeners", "daylight", "expected_reward"]
