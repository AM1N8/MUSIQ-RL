"""Shared fixtures. Tests run on a small synthetic catalog, except where marked otherwise."""

import numpy as np
import pandas as pd
import pytest
import torch

from musiq.config import Config
from musiq.data.catalog import AUDIO_FEATURES, Catalog
from musiq.envs.session import SessionBatch

torch.set_num_threads(1)


def make_frame(count: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    family = rng.integers(0, 4, count)
    centres = rng.normal(size=(4, 7))
    frame = pd.DataFrame(
        {
            "track_id": [f"id{i}" for i in range(count)],
            "title": [f"Track {i}" for i in range(count)],
            "artists": "Someone",
            "genre": [f"genre {k}" for k in family],
            "family": [f"Family {k}" for k in family],
            "popularity": rng.integers(0, 100, count),
            "explicit": rng.integers(0, 2, count),
            **{name: rng.random(count) for name in AUDIO_FEATURES},
        }
    )
    genre = centres[family] + rng.normal(0, 0.3, (count, 7))
    return frame.join(pd.DataFrame(genre, columns=[f"genre_{i}" for i in range(7)]))


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return Catalog.from_frame(make_frame())


@pytest.fixture(scope="session")
def quick() -> Config:
    """A configuration that trains in about a second."""
    return Config().override(
        [
            "training.steps=1600", "training.eval_every=800", "training.eval_sessions=40",
            "training.num_envs=16", "training.warmup=200", "training.buffer_size=1000",
            "training.offline_transitions=1000", "training.offline_updates=30",
            "agent.batch_size=32", "agent.network.hidden=16", "agent.network.state_dim=8",
            "retrieval.slate_size=12",
        ]
    )  # fmt: skip


@pytest.fixture
def sessions(catalog) -> SessionBatch:
    """Three sessions: empty, a like and a skip, and a full history. Slates avoid the history."""
    batch = SessionBatch.start(np.zeros((3, 16)), np.array([3, 12, 20]), 12)
    batch.taste[2] = catalog.embeddings[5]
    batch.tracks[1, -2:], batch.feedback[1, -2:] = [10, 20], [4, 1]
    batch.tracks[2], batch.feedback[2] = np.arange(30), 3
    batch.candidates[:] = np.arange(100, 112)
    return batch
