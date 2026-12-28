import numpy as np
import pytest

from conftest import make_frame
from musiq.data.catalog import AUDIO_FEATURES, Catalog, CatalogError


def test_embeddings_are_unit_length(catalog):
    assert np.allclose(np.linalg.norm(catalog.embeddings, axis=1), 1, atol=1e-5)


def test_neighbours_are_sorted_and_exclude_the_track_itself(catalog):
    similarity = catalog.embeddings @ catalog.embeddings.T
    for track in (0, 57, 399):
        near = catalog.neighbours[track]
        assert track not in near
        assert np.all(np.diff(similarity[track, near]) <= 1e-6)
        rest = np.setdiff1d(np.arange(len(catalog)), [*near, track])
        assert similarity[track, near].min() >= similarity[track, rest].max() - 1e-6


@pytest.mark.parametrize(
    ("damage", "complaint"),
    [
        (lambda f: f.drop(columns="energy"), "missing columns: energy"),
        (lambda f: f.head(10), "at least 50"),
        (lambda f: f.assign(track_id="same"), "duplicate"),
        (lambda f: f.assign(tempo=np.nan), "missing audio"),
    ],
)
def test_bad_catalogs_are_rejected_with_a_reason(damage, complaint):
    with pytest.raises(CatalogError, match=complaint):
        Catalog.from_frame(damage(make_frame(60)))


def test_accepts_the_original_projects_songs_csv():
    """The Spotify Sequential Skip Prediction schema: no titles, eight acoustic vectors."""
    modern = make_frame(80)
    legacy = modern[["track_id", *AUDIO_FEATURES]].copy()
    legacy["duration"], legacy["us_popularity_estimate"] = 180.0, np.linspace(90, 100, 80)
    for i in range(8):
        legacy[f"acoustic_vector_{i}"] = np.random.default_rng(i).normal(size=80)
    catalog = Catalog.from_frame(legacy)
    assert catalog.frame["title"][3] == "id3"
    assert catalog.popularity.argmax() == 79
    assert np.abs(catalog.embeddings[:, 9:]).sum() > 0


def test_bundled_catalog_is_complete():
    catalog = Catalog.load()
    assert len(catalog) > 4000
    assert not catalog.frame[["title", "artists", "genre", "family"]].isna().any().any()
    assert catalog.frame[["map_x", "map_y"]].to_numpy().min() >= 0


def test_missing_file_says_how_to_fix_it(tmp_path):
    with pytest.raises(CatalogError, match="musiq data build"):
        Catalog.load(tmp_path / "nope.csv")
