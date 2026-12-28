"""Candidate generation: the cheap first stage that turns 4,000 tracks into a short slate.

Scoring the whole catalog with a neural network at every step does not scale, so, as in
production recommenders, a retriever proposes and the agent ranks. Sources are neighbours of
liked tracks, the listener's stated taste, popular tracks, and uniform draws from the catalog.
The last one keeps every track reachable, which exploration depends on.
"""

from __future__ import annotations

import numpy as np

from musiq.config import RetrievalConfig
from musiq.data.catalog import Catalog
from musiq.envs.session import EMPTY, Feedback, SessionBatch

POOL = 240


class Retriever:
    def __init__(self, catalog: Catalog, config: RetrievalConfig | None = None) -> None:
        self.catalog = catalog
        self.config = config or RetrievalConfig()
        if len(catalog) < self.config.slate_size + 40:
            raise ValueError("The catalog is too small for this slate size.")

    def taste_pool(self, taste: np.ndarray, allowed: np.ndarray | None = None) -> np.ndarray:
        """(B, POOL) tracks closest to each stated taste, or popular ones if none was stated."""
        size = min(POOL, len(self.catalog) if allowed is None else int(allowed.sum()))
        similarity = taste @ self.catalog.embeddings.T
        unstated = ~taste.any(axis=1)
        if unstated.any():
            similarity[unstated] = self.catalog.popularity
        if allowed is not None:
            similarity[:, ~allowed] = -np.inf
        return np.argpartition(-similarity, size - 1, axis=1)[:, :size].astype(np.int32)

    def retrieve(
        self,
        sessions: SessionBatch,
        taste_pool: np.ndarray,
        rng: np.random.Generator,
        slate_size: int | None = None,
        allowed: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return ``(B, K)`` distinct candidates, none of which is in the session's history.

        ``allowed`` is an optional catalog-wide mask for hard filters such as "no explicit".
        """
        size = slate_size or self.config.slate_size
        batch = len(sessions)
        cfg = self.config
        shares = np.array([cfg.from_liked, cfg.from_taste, cfg.from_popular, cfg.from_catalog])
        # Oversample, since duplicates and already played tracks are dropped below.
        counts = np.ceil(1.7 * size * shares / shares.sum()).astype(int)
        rows = np.arange(batch)[:, None]

        # Neighbours of liked tracks. Sessions without a like fall back to the taste pool.
        liked = sessions.feedback >= Feedback.FULL
        weight = rng.random((batch, liked.shape[1], counts[0]), dtype=np.float32)
        weight *= liked[:, :, None]
        source = np.take_along_axis(sessions.tracks, weight.argmax(1), 1)
        neighbours = self.catalog.neighbours
        near = neighbours[source, rng.integers(0, neighbours.shape[1], source.shape)]
        fallback = taste_pool[rows, rng.integers(0, taste_pool.shape[1], near.shape)]
        near = np.where(liked.any(1, keepdims=True), near, fallback)

        stated = taste_pool[rows, rng.integers(0, taste_pool.shape[1], (batch, counts[1]))]
        universe = np.arange(len(self.catalog)) if allowed is None else np.flatnonzero(allowed)
        popular = self.catalog.by_popularity
        if allowed is not None:
            popular = popular[allowed[popular]]
        popular = popular[: max(POOL, size)]
        hits = popular[rng.integers(0, len(popular), (batch, counts[2]))]
        extra = counts[3] + size
        anywhere = universe[rng.integers(0, len(universe), (batch, extra))]
        # Uniform draws beyond their share sit at the end: they are only used as filler.
        pool = np.concatenate([near, stated, hits, anywhere], axis=1).astype(np.int32)

        keep = self._valid(pool, sessions.tracks, allowed)
        proposals = pool.shape[1] - size
        priority = rng.random(pool.shape, dtype=np.float32)
        priority[:, proposals:] += 1
        priority[~keep] = np.inf
        slate_at = np.argsort(priority, axis=1)[:, :size]
        slate = np.take_along_axis(pool, slate_at, 1)
        short = ~np.isfinite(np.take_along_axis(priority, slate_at, 1)).all(1)
        for row in np.flatnonzero(short):
            slate[row] = self._exhaustive(sessions.tracks[row], universe, size, rng)
        return slate

    @staticmethod
    def _valid(pool: np.ndarray, played: np.ndarray, allowed: np.ndarray | None) -> np.ndarray:
        """Mask of first occurrences that have not been played and pass the filter."""
        order = np.argsort(pool, axis=1, kind="stable")
        ranked = np.take_along_axis(pool, order, 1)
        first = np.ones_like(ranked, dtype=bool)
        first[:, 1:] = ranked[:, 1:] != ranked[:, :-1]
        keep = np.empty_like(first)
        np.put_along_axis(keep, order, first, 1)
        keep &= ~(pool[:, :, None] == played[:, None, :]).any(-1)
        if allowed is not None:
            keep &= allowed[pool]
        return keep

    @staticmethod
    def _exhaustive(
        played: np.ndarray, universe: np.ndarray, size: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Slow path for tight filters: allow replays only when nothing else is left."""
        fresh = rng.permutation(np.setdiff1d(universe, played[played != EMPTY]))
        if len(fresh) >= size:
            return fresh[:size]
        rest = np.setdiff1d(universe, fresh)
        ordered = np.concatenate([fresh, rng.permutation(rest)])
        return np.resize(ordered, size)
