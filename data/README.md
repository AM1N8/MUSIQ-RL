# Catalog

`catalog.csv.gz` holds 4,080 tracks in 15 genre families, curated from the
[Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset)
by Maharshi Pandya, whose page lists the BSD licence. It contains metadata and audio features, no audio.

`src/musiq/data/build.py` makes it: drop tags that are not music genres, keep the 40 most popular
distinct tracks per genre, embed genres by the artists they share, and project everything to 2-D for the map.
To rebuild it:

```bash
uv run --group build musiq data build
```

**Your own catalog.** `musiq train`, `evaluate`, `listen` and `data info` accept `--catalog file.csv`. Files in the format
of the *Spotify Sequential Skip Prediction Challenge*, which this project first used, work as they are;
that dataset has no titles, so tracks appear under their ids.

**Known limits.** The popularity figures are a snapshot, and choosing the most popular tracks per genre
favours hits. The genre tags come from the source and are sometimes odd.
