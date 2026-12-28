"""The track catalog: metadata, audio features, embeddings and nearest neighbours."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from musiq import paths

# The nine features x_k in R^9 from docs/papers/bandit.pdf, section 3.
AUDIO_FEATURES = [
    "danceability", "energy", "valence", "tempo", "loudness",
    "acousticness", "instrumentalness", "speechiness", "liveness",
]  # fmt: skip
GENRE_DIMS = 7
EMBED_DIM = len(AUDIO_FEATURES) + GENRE_DIMS

# How much of an embedding's squared length comes from genre rather than sound.
GENRE_SHARE = 0.6


class CatalogError(ValueError):
    """The catalog file is missing or malformed."""


@dataclass(frozen=True)
class Catalog:
    """An immutable set of ``N`` tracks. Tracks are referred to by row index everywhere."""

    frame: pd.DataFrame
    embeddings: np.ndarray = field(repr=False)  # (N, EMBED_DIM), unit length, float32

    def __len__(self) -> int:
        return len(self.frame)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Catalog:
        path = Path(path) if path else paths.CATALOG
        if not path.exists():
            raise CatalogError(f"No catalog at {path}. Run `musiq data build` to create it.")
        return cls.from_frame(pd.read_csv(path))

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> Catalog:
        """Accepts the bundled schema, or any table with a ``track_id`` and the audio features.

        That includes ``songs.csv`` from the Spotify Sequential Skip Prediction dataset that
        MUSIQ was first built on: its ``acoustic_vector_*`` columns stand in for the genre
        embedding, and it has no titles, so tracks are named by their id.
        """
        missing = {"track_id", *AUDIO_FEATURES} - set(frame.columns)
        if missing:
            raise CatalogError(f"Catalog is missing columns: {', '.join(sorted(missing))}")
        if len(frame) < 50:
            raise CatalogError(f"Catalog has only {len(frame)} tracks; at least 50 are needed.")
        frame = frame.reset_index(drop=True).copy()
        if frame["track_id"].duplicated().any():
            raise CatalogError("Catalog contains duplicate track ids.")
        if frame[AUDIO_FEATURES].isna().any().any():
            raise CatalogError("Catalog has missing audio features.")

        if "popularity" not in frame:
            frame["popularity"] = frame.get("us_popularity_estimate", 50.0)
        if "duration_s" not in frame:
            frame["duration_s"] = frame.get("duration", 200.0)
        for column, default in {
            "title": frame["track_id"], "artists": "Unknown artist", "album": "",
            "genre": "unknown", "family": "Unknown", "explicit": 0, "map_x": 0.5, "map_y": 0.5,
        }.items():  # fmt: skip
            if column not in frame:
                frame[column] = default
        return cls(frame, _embed(frame))

    # -- arrays used by the simulator, the retriever and the networks -----------------

    @cached_property
    def popularity(self) -> np.ndarray:
        """Popularity as a percentile rank in [0, 1]; the raw score is heavily skewed."""
        return self.frame["popularity"].rank(pct=True).to_numpy(np.float32)

    @cached_property
    def energy(self) -> np.ndarray:
        """Standardised energy."""
        values = self.frame["energy"].to_numpy(np.float32)
        return (values - values.mean()) / (values.std() + 1e-6)

    @cached_property
    def neighbours(self) -> np.ndarray:
        """(N, 60) most similar tracks of every track, nearest first, itself excluded."""
        count = min(60, len(self) - 1)
        similarity = self.embeddings @ self.embeddings.T
        np.fill_diagonal(similarity, -np.inf)
        top = np.argpartition(-similarity, count - 1, axis=1)[:, :count]
        order = np.argsort(-np.take_along_axis(similarity, top, 1), axis=1)
        return np.take_along_axis(top, order, 1).astype(np.int32)

    @cached_property
    def by_popularity(self) -> np.ndarray:
        return np.argsort(-self.popularity, kind="stable").astype(np.int32)

    @cached_property
    def families(self) -> list[str]:
        return sorted(self.frame["family"].unique())

    @cached_property
    def family_embeddings(self) -> dict[str, np.ndarray]:
        """Unit-length centre of every genre family; how stated genres enter the state."""
        return {
            family: unit(self.embeddings[(self.frame["family"] == family).to_numpy()].mean(0))
            for family in self.families
        }


def unit(vectors: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norm, 1e-8)


def _embed(frame: pd.DataFrame) -> np.ndarray:
    audio = frame[AUDIO_FEATURES].to_numpy(np.float64)
    audio = np.clip((audio - audio.mean(0)) / (audio.std(0) + 1e-6), -2.5, 2.5)
    genre_columns = [f"genre_{i}" for i in range(GENRE_DIMS)]
    if not set(genre_columns) <= set(frame.columns):
        genre_columns = [f"acoustic_vector_{i}" for i in range(GENRE_DIMS)]
    if set(genre_columns) <= set(frame.columns):
        genre = unit(frame[genre_columns].to_numpy(np.float64))
    else:
        genre = np.zeros((len(frame), GENRE_DIMS))
    parts = [np.sqrt(1 - GENRE_SHARE) * unit(audio), np.sqrt(GENRE_SHARE) * genre]
    return unit(np.hstack(parts)).astype(np.float32)
