"""A real listening session: a person instead of a simulator, the same state and policies."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from musiq.agents.base import Agent
from musiq.data.catalog import Catalog, unit
from musiq.envs.retrieval import Retriever
from musiq.envs.session import EMPTY, REWARDS, Feedback, SessionBatch
from musiq.serving.explain import Contribution, Evidence, contributions, nearest

SLATE = 240  # larger than in training; the policies accept any slate size
STEERING = 1.5  # weight of the listener's sliders, in score standard deviations

Dial = Annotated[float, Field(ge=0, le=1)]


class Preferences(BaseModel):
    """What the listener controls. ``None`` on a dial leaves that choice to the agent."""

    model_config = ConfigDict(extra="forbid")

    families: list[str] = Field(default=[], max_length=20, description="Genres they enjoy")
    muted: list[str] = Field(default=[], max_length=20, description="Genres never to play")
    allow_explicit: bool = True
    energy: Dial | None = None
    mood: Dial | None = None
    fame: Dial | None = None
    discovery: Dial = Field(0.15, description="0 always plays the top pick; 1 roams widely")
    hour: int = Field(12, ge=0, le=23)


class NoTracksError(ValueError):
    """The filters exclude too much of the catalog."""


@dataclass
class Candidate:
    track: int
    score: float  # the agent's score, standardised over the slate
    steering: float  # what the listener's sliders added
    chance: float  # probability of being played


@dataclass
class Recommendation:
    track: int
    rank: int  # 1 = the top candidate; higher means discovery picked something else
    slate: list[Candidate]  # best first
    contributions: list[Contribution]
    liked: Evidence | None
    skipped: Evidence | None


@dataclass
class LiveSession:
    id: str
    agent_name: str
    agent: Agent
    catalog: Catalog
    retriever: Retriever
    preferences: Preferences
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    lock: threading.Lock = field(default_factory=threading.Lock)
    current: Recommendation | None = None
    played: int = 0

    def __post_init__(self) -> None:
        self.state = SessionBatch.start(np.zeros((1, 16), np.float32), np.array([12]), SLATE)
        self.apply(self.preferences)

    # -- inputs -------------------------------------------------------------------------

    def apply(self, preferences: Preferences) -> None:
        """Set preferences. The session is unchanged if they leave too little to play."""
        unknown = {*preferences.families, *preferences.muted} - set(self.catalog.families)
        if unknown:
            raise ValueError(f"Unknown genres: {', '.join(sorted(unknown))}")
        frame = self.catalog.frame
        allowed = ~frame["family"].isin(preferences.muted).to_numpy()
        if not preferences.allow_explicit:
            allowed &= frame["explicit"].to_numpy() == 0
        if allowed.sum() < 50:
            raise NoTracksError("These filters leave fewer than 50 tracks to choose from.")
        taste = np.zeros((1, self.catalog.embeddings.shape[1]), np.float32)
        if preferences.families:
            centres = [self.catalog.family_embeddings[name] for name in preferences.families]
            taste = unit(np.sum(centres, axis=0, keepdims=True)).astype(np.float32)
        self.preferences = preferences
        self.allowed = allowed
        self.state.taste = taste
        self.state.hour = np.array([preferences.hour], np.float32)
        self.pool = self._pool(taste)

    def _pool(self, taste: np.ndarray) -> np.ndarray:
        """Taste pool drawn evenly from each chosen genre, so that none crowds out another."""
        families = self.preferences.families
        if not families:
            return self.retriever.taste_pool(taste, self.allowed)
        names = self.catalog.frame["family"].to_numpy()
        fame = self.catalog.popularity
        picks = []
        for family in families:
            members = np.flatnonzero((names == family) & self.allowed)
            picks.append(members[np.argsort(-fame[members])][: max(480 // len(families), 40)])
        pool = np.concatenate(picks)
        # A chosen genre can also be muted; fall back to the nearest allowed tracks.
        return (
            pool[None].astype(np.int32)
            if len(pool)
            else self.retriever.taste_pool(taste, self.allowed)
        )

    def react(self, feedback: Feedback) -> float:
        """Record the listener's reaction to the current track and return its reward."""
        if self.current is None:
            raise RuntimeError("Nothing is playing.")
        self.record(self.current.track, feedback)
        self.current = None
        return float(REWARDS[feedback])

    def record(self, track: int, feedback: Feedback) -> None:
        self.state.push(np.array([track]), np.array([feedback]))
        self.played += 1

    # -- outputs ------------------------------------------------------------------------

    def recommend(self) -> Recommendation:
        slate = self.retriever.retrieve(self.state, self.pool, self.rng, SLATE, self.allowed)
        # Under very tight filters the retriever pads the slate with repeats.
        slate = np.unique(slate[0])[None]
        self.state.candidates = slate
        raw = self.agent.score(self.state)[0]
        score = (raw - raw.mean()) / (raw.std() + 1e-6)
        steering = self._steering(slate[0])
        total = score + steering

        discovery = self.preferences.discovery
        if discovery > 0:
            logits = total / (0.05 + 0.6 * discovery)
            chance = np.exp(logits - logits.max())
            chance /= chance.sum()
        else:
            chance = (np.arange(len(total)) == total.argmax()).astype(float)
        position = int(self.rng.choice(len(total), p=chance))
        order = np.argsort(-total, kind="stable")
        track = int(slate[0, position])
        self.current = Recommendation(
            track=track,
            rank=int(np.flatnonzero(order == position)[0]) + 1,
            slate=[
                Candidate(int(slate[0, i]), float(score[i]), float(steering[i]), float(chance[i]))
                for i in order
            ],
            contributions=contributions(self.agent, self.state, position),
            liked=nearest(self.catalog, self.state, track, liked=True),
            skipped=nearest(self.catalog, self.state, track, liked=False),
        )
        return self.current

    def _steering(self, tracks: np.ndarray) -> np.ndarray:
        """Bonus for matching the sliders: 0 on target, more negative further away."""
        frame, prefs = self.catalog.frame, self.preferences
        total = np.zeros(len(tracks))
        for target, values in (
            (prefs.energy, frame["energy"].to_numpy()[tracks]),
            (prefs.mood, frame["valence"].to_numpy()[tracks]),
            (prefs.fame, self.catalog.popularity[tracks]),
        ):
            if target is not None:
                total -= STEERING * np.abs(values - target) / 0.25
        return total

    def landscape(self) -> np.ndarray:
        """The agent's current score for *every* track, as percentile ranks in [0, 1]."""
        everything = SessionBatch(
            self.state.taste, self.state.hour, self.state.tracks, self.state.feedback,
            np.arange(len(self.catalog), dtype=np.int32)[None],
        )  # fmt: skip
        scores = self.agent.score(everything)[0]
        return scores.argsort().argsort() / (len(scores) - 1)

    def history(self) -> list[tuple[int, int]]:
        """Recent (track, feedback) pairs, oldest first."""
        tracks, feedback = self.state.tracks[0], self.state.feedback[0]
        return [(int(t), int(f)) for t, f in zip(tracks, feedback, strict=True) if t != EMPTY]
