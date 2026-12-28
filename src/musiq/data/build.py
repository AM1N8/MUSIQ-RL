"""Build ``data/catalog.csv.gz`` from the public Spotify Tracks dataset.

The result is committed, so you only need this to change the curation. It wants the ``build``
dependency group (scikit-learn)::

    uv run --group build musiq data build
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from musiq.data.catalog import AUDIO_FEATURES, GENRE_DIMS, Catalog

SOURCE_URL = (
    "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
)

# 114 raw genre tags are too many to choose from in a UI. Tags that are not about music
# (comedy, sleep, study, ...) are dropped.
FAMILIES: dict[str, list[str]] = {
    "Pop": ["pop", "dance", "synth-pop", "power-pop", "indie-pop", "party"],
    "Rock": [
        "rock",
        "alt-rock",
        "alternative",
        "hard-rock",
        "grunge",
        "psych-rock",
        "british",
        "rock-n-roll",
        "rockabilly",
        "garage",
    ],
    "Metal": ["metal", "heavy-metal", "black-metal", "death-metal", "metalcore", "industrial"],
    "Punk & Emo": ["punk", "punk-rock", "emo", "hardcore", "ska", "goth"],
    "Hip-hop": ["hip-hop", "trip-hop"],
    "Soul & R&B": ["r-n-b", "soul", "gospel", "funk", "groove", "disco"],
    "House & Techno": [
        "house",
        "deep-house",
        "chicago-house",
        "progressive-house",
        "techno",
        "detroit-techno",
        "minimal-techno",
        "trance",
        "club",
    ],
    "Bass & Electronic": [
        "electronic",
        "electro",
        "edm",
        "dubstep",
        "drum-and-bass",
        "breakbeat",
        "hardstyle",
        "idm",
        "dub",
    ],
    "Jazz & Blues": ["jazz", "blues"],
    "Classical & Ambient": ["classical", "piano", "ambient", "new-age", "opera", "chill"],
    "Folk & Country": [
        "folk",
        "country",
        "bluegrass",
        "honky-tonk",
        "singer-songwriter",
        "songwriter",
        "acoustic",
        "indie",
        "guitar",
    ],
    "Latin": [
        "latin",
        "latino",
        "reggaeton",
        "salsa",
        "tango",
        "spanish",
        "brazil",
        "mpb",
        "samba",
        "pagode",
        "sertanejo",
        "forro",
    ],
    "Reggae & Afro": ["reggae", "dancehall", "afrobeat"],
    "Asian Pop": [
        "k-pop",
        "j-pop",
        "j-rock",
        "j-dance",
        "j-idol",
        "cantopop",
        "mandopop",
        "malay",
        "anime",
    ],
    "World": ["world-music", "indian", "iranian", "turkish", "french", "german", "swedish"],
}


def download(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(SOURCE_URL, partial)
        partial.rename(target)
    return target


def genre_embeddings(raw: pd.DataFrame, dims: int = GENRE_DIMS) -> pd.DataFrame:
    """Embed genres by the artists they share (tf-idf + truncated SVD), so that e.g.
    ``punk`` lands next to ``punk-rock`` without anyone saying so."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    pairs = raw.assign(artist=raw["artists"].str.split(";")).explode("artist")
    table = pd.crosstab(pairs["track_genre"], pairs["artist"]).clip(upper=1)
    idf = np.log(len(table) / table.sum(axis=0))
    tfidf = normalize(table * idf)
    # Audio profile of the genre fills in for genres that share few artists.
    profile = raw.groupby("track_genre")[AUDIO_FEATURES].mean()
    profile = normalize((profile - profile.mean()) / profile.std())
    svd = TruncatedSVD(dims, random_state=0, n_iter=20)
    embedded = normalize(svd.fit_transform(np.hstack([tfidf, 0.6 * profile])))
    return pd.DataFrame(embedded, index=table.index, columns=[f"genre_{i}" for i in range(dims)])


def curate(raw: pd.DataFrame, per_genre: int = 40) -> pd.DataFrame:
    """The most popular ``per_genre`` distinct tracks of every musical genre."""
    family_of = {genre: family for family, genres in FAMILIES.items() for genre in genres}
    embedded = genre_embeddings(raw)

    tracks = raw.dropna(subset=["track_name", "artists", "album_name"])
    tracks = tracks[tracks["track_genre"].isin(family_of) & (tracks["tempo"] > 0)]
    tracks = tracks[tracks["duration_ms"].between(60_000, 900_000)]
    tracks = tracks.sort_values(["popularity", "track_id"], ascending=[False, True])
    # A song appears once per release and once per genre tag. Keep its most specific genre by
    # filling the smallest genres first.
    tracks["lead"] = tracks["artists"].str.split(";").str[0].str.lower()
    tracks["song"] = (
        tracks["track_name"].str.lower().str.split(r" - | \(", regex=True).str[0].str.strip()
    )
    taken: set[tuple[str, str]] = set()
    chosen: list[int] = []
    order = tracks.groupby("track_genre")["popularity"].apply(lambda s: s.head(per_genre).mean())
    for genre in order.sort_values().index:
        kept, artists = 0, {}
        for index, row in tracks[tracks["track_genre"] == genre].iterrows():
            key = (row["song"], row["lead"])
            if key in taken or artists.get(row["lead"], 0) >= 4:
                continue
            taken.add(key)
            artists[row["lead"]] = artists.get(row["lead"], 0) + 1
            chosen.append(index)
            kept += 1
            if kept == per_genre:
                break

    out = tracks.loc[chosen]
    out = pd.DataFrame(
        {
            "track_id": out["track_id"],
            "title": out["track_name"],
            "artists": out["artists"].str.replace(";", ", "),
            "album": out["album_name"],
            "genre": out["track_genre"],
            "family": out["track_genre"].map(family_of),
            "popularity": out["popularity"],
            "duration_s": (out["duration_ms"] / 1000).round().astype(int),
            "explicit": out["explicit"].astype(int),
            **{name: out[name].round(4) for name in AUDIO_FEATURES},
        }
    ).drop_duplicates("track_id")
    out = out.join(embedded.round(4), on="genre")
    return out.sort_values(["family", "genre", "popularity"], ascending=[True, True, False])


def project_2d(embeddings: np.ndarray) -> np.ndarray:
    """t-SNE map for the UI, scaled to [0, 1]."""
    from sklearn.manifold import TSNE

    points = TSNE(2, perplexity=35, metric="cosine", init="random", random_state=3).fit_transform(
        embeddings
    )
    low, high = points.min(0), points.max(0)
    return (points - low) / (high - low)


def build_catalog(target: Path, raw_dir: Path) -> pd.DataFrame:
    raw = pd.read_csv(download(raw_dir / "spotify_tracks.csv"), index_col=0)
    table = curate(raw).reset_index(drop=True)
    table[["map_x", "map_y"]] = project_2d(Catalog.from_frame(table).embeddings).round(4)
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False, compression={"method": "gzip", "mtime": 0})
    return table
