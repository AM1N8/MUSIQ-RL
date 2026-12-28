"""Explain a recommendation from the model that made it, not from a separate story.

* Neural rankers: occlusion. Replace one group of the track's input features with the slate
  average, re-score, and report how much the score drops.
* The bandit: its score is a sum by construction, so the exact terms are returned.

Both are relative to the average candidate, since only differences affect what gets played.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from musiq.agents.base import Agent
from musiq.agents.baselines import BayesianBandit
from musiq.agents.features import FEATURE_GROUPS
from musiq.agents.networks import CandidateScorer
from musiq.data.catalog import Catalog
from musiq.envs.session import EMPTY, Feedback, SessionBatch

LABELS = {
    "sound": "How it sounds",
    "stated_taste": "Genres you chose",
    "likes": "Close to what you liked",
    "dislikes": "Distance from what you skipped",
    "freshness": "A change from recent tracks",
    "popularity": "Popularity",
    "time_of_day": "Energy for this hour",
    "prior": "Genres you chose",
    "evidence": "Your reactions so far",
    "belief": "Your reactions so far",
    "curiosity": "Curiosity (little data here)",
    "novelty": "A change from recent tracks",
}


@dataclass
class Contribution:
    key: str
    label: str
    value: float  # in units of the slate's score standard deviation


def _scorer(agent: Agent) -> CandidateScorer | None:
    for name in ("online", "policy"):
        module = getattr(agent, name, None)
        if isinstance(module, CandidateScorer):
            return module
    return None


@torch.no_grad()
def contributions(agent: Agent, sessions: SessionBatch, position: int) -> list[Contribution]:
    """What moved the score of candidate ``position`` of a single session, largest first."""
    if scorer := _scorer(agent):
        state, items = agent.featurize(sessions)
        # Without dueling's mean term, which every candidate shares.
        base = scorer(state, items)[0]
        spread = float(base.std()) + 1e-6
        average = items[0].mean(0)
        variants = items[0, position].repeat(len(FEATURE_GROUPS), 1)
        for row, columns in enumerate(FEATURE_GROUPS.values()):
            variants[row, columns] = average[columns]
        # Scored next to the original, so any shared offset cancels.
        probe = torch.cat([items[0, position][None], variants])[None]
        scores = scorer(state, probe)[0]
        found = {
            key: float(scores[0] - scores[row + 1]) / spread
            for row, key in enumerate(FEATURE_GROUPS)
        }
    elif isinstance(agent, BayesianBandit):
        found = _bandit_terms(agent, sessions, position)
    else:
        return []
    ranked = sorted(found.items(), key=lambda pair: -abs(pair[1]))
    return [Contribution(key, LABELS[key], round(value, 3)) for key, value in ranked]


def _bandit_terms(agent: BayesianBandit, sessions: SessionBatch, position: int) -> dict[str, float]:
    terms = {key: values[0] for key, values in agent.terms(sessions).items()}
    spread = float(sum(terms.values()).std()) + 1e-6
    return {key: float(v[position] - v.mean()) / spread for key, v in terms.items()}


@dataclass
class Evidence:
    """The past track this one resembles most."""

    track: int
    similarity: float


def nearest(catalog: Catalog, sessions: SessionBatch, track: int, liked: bool) -> Evidence | None:
    feedback, tracks = sessions.feedback[0], sessions.tracks[0]
    mask = feedback >= Feedback.FULL if liked else (feedback != EMPTY) & (feedback <= Feedback.SKIP)
    if not mask.any():
        return None
    past = tracks[mask]
    similarity = catalog.embeddings[past] @ catalog.embeddings[track]
    best = int(similarity.argmax())
    return Evidence(int(past[best]), round(float(similarity[best]), 3))
