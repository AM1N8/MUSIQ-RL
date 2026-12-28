"""Turn a ``SessionBatch`` into tensors.

The state follows docs/papers/DeepRl.pdf section 1.2: an exponentially weighted average of
liked tracks, the recent tracks with their rewards, a novelty signal, and context, plus a belief
about the hidden taste. Candidate
features describe how each track relates to the session, by name, so the explanations in the UI
can refer to exactly what the network saw.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from musiq.agents.belief import BeliefModel, spread
from musiq.data.catalog import EMBED_DIM, Catalog
from musiq.envs.session import HISTORY, REWARDS, Feedback, SessionBatch

RECENT = 8  # events given to the network verbatim
UNCERTAINTY_SCALE = 3.0  # brings it to the size of the other features
EVENT_DIM = EMBED_DIM + 2  # embedding, reward, "something was played" flag

RELATION_FEATURES = [
    "stated_taste",  # similarity to the taste given up front
    "liked_average",  # similarity to the weighted average of liked tracks
    "liked_nearest",  # similarity to the closest liked track
    "disliked_nearest",  # similarity to the closest skipped or disliked track
    "sounds_like_recent",  # decayed similarity to the last few tracks
    "novelty",  # distance to everything played this session
    "popularity",
    "energy",
    "energy_by_hour_sin",
    "energy_by_hour_cos",
    "expected_reward",  # from the belief about the listener's taste
    "uncertainty",  # how little that belief knows about tracks like this one
]

# Groups shown in explanations, as slices over the item feature vector.
FEATURE_GROUPS: dict[str, list[int]] = {
    "sound": list(range(EMBED_DIM)),
    **{
        group: [EMBED_DIM + RELATION_FEATURES.index(name) for name in names]
        for group, names in {
            "stated_taste": ["stated_taste"],
            "belief": ["expected_reward"],
            "curiosity": ["uncertainty"],
            "likes": ["liked_average", "liked_nearest"],
            "dislikes": ["disliked_nearest"],
            "freshness": ["sounds_like_recent", "novelty"],
            "popularity": ["popularity"],
            "time_of_day": ["energy", "energy_by_hour_sin", "energy_by_hour_cos"],
        }.items()
    },
}

SUMMARY_DIM = 3 * EMBED_DIM + 7


class Featurizer:
    """Callable ``SessionBatch -> (state (B, S), items (B, K, F))``."""

    state_dim = SUMMARY_DIM + RECENT * EVENT_DIM
    item_dim = EMBED_DIM + len(RELATION_FEATURES)

    def __init__(self, catalog: Catalog, belief: bool = True) -> None:
        self.catalog = catalog
        self.belief = BeliefModel() if belief else None
        self.embeddings = torch.from_numpy(catalog.embeddings)
        self.popularity = torch.from_numpy(catalog.popularity) - 0.5
        self.energy = torch.from_numpy(catalog.energy)
        self.rewards = torch.from_numpy(REWARDS)
        self.age = torch.arange(HISTORY - 1, -1, -1, dtype=torch.float32)

    @torch.no_grad()
    def __call__(self, sessions: SessionBatch) -> tuple[Tensor, Tensor]:
        feedback = torch.from_numpy(sessions.feedback.astype(np.int64))
        played = feedback >= 0
        tracks = torch.from_numpy(sessions.tracks.astype(np.int64)).clamp(min=0)
        candidates = torch.from_numpy(sessions.candidates.astype(np.int64))
        taste = torch.from_numpy(sessions.taste.astype(np.float32))
        angle = torch.from_numpy(sessions.hour.astype(np.float32)) * (2 * torch.pi / 24)

        past = self.embeddings[tracks] * played[..., None]
        reward = self.rewards[feedback.clamp(min=0)] * played
        liked = feedback >= Feedback.FULL
        disliked = played & (feedback <= Feedback.SKIP)

        # -- session summary
        fade = 0.85**self.age
        liked_average = _weighted_direction(past, liked * fade * (1 + reward))
        disliked_average = _weighted_direction(past, disliked * fade * (1 - reward))
        count = played.sum(1, keepdim=True).float()
        rate = (reward * fade).sum(1, keepdim=True) / (played * fade).sum(1, keepdim=True).clamp(
            min=1e-6
        )
        # Skips since the last track that was heard out.
        streak = torch.cumprod(disliked.flip(1).float(), 1).sum(1, keepdim=True)
        summary = torch.cat(
            [
                taste,
                liked_average,
                disliked_average,
                taste.any(1, keepdim=True).float(),
                torch.sin(angle)[:, None],
                torch.cos(angle)[:, None],
                torch.log1p(count) / 3,
                rate,
                streak.clamp(max=5) / 5,
                liked.sum(1, keepdim=True) / count.clamp(min=1),
            ],
            dim=1,
        )
        events = torch.cat([past, reward[..., None], played[..., None].float()], -1)[:, -RECENT:]
        state = torch.cat([summary, events.flatten(1)], dim=1)

        # -- how each candidate relates to the session
        items = self.embeddings[candidates]
        similarity = torch.einsum("bkd,bhd->bkh", items, past)
        recency = 0.7**self.age * played
        energy = self.energy[candidates]
        expected = uncertainty = torch.zeros(energy.shape)
        if self.belief:
            mean, covariance = self.belief.posterior(self.catalog, sessions)
            expected = torch.einsum("bkd,bd->bk", items, torch.from_numpy(mean))
            uncertainty = torch.from_numpy(spread(items.numpy(), covariance))
        relations = torch.stack(
            [
                torch.einsum("bkd,bd->bk", items, taste),
                torch.einsum("bkd,bd->bk", items, liked_average),
                _masked_max(similarity, liked),
                _masked_max(similarity, disliked),
                torch.einsum("bkh,bh->bk", similarity, recency),
                1 - _masked_max(similarity, played).clamp(min=0),
                self.popularity[candidates],
                energy,
                energy * torch.sin(angle)[:, None],
                energy * torch.cos(angle)[:, None],
                expected,
                uncertainty * UNCERTAINTY_SCALE,
            ],
            dim=-1,
        )
        return state, torch.cat([items, relations], dim=-1)


def _weighted_direction(vectors: Tensor, weights: Tensor) -> Tensor:
    """Unit-length weighted mean, or zeros where all weights are zero."""
    total = torch.einsum("bhd,bh->bd", vectors, weights)
    return total / total.norm(dim=1, keepdim=True).clamp(min=1e-6)


def _masked_max(similarity: Tensor, mask: Tensor) -> Tensor:
    """Max over history entries in ``mask``; 0 where there are none."""
    masked = similarity.masked_fill(~mask[:, None], -torch.inf).amax(-1)
    return torch.where(mask.any(1, keepdim=True), masked, torch.zeros(()))
