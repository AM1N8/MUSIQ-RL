"""``musiq``: train, evaluate and serve from the command line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from musiq import paths

app = typer.Typer(help="A reinforcement-learning music recommender.", no_args_is_help=True)
data_app = typer.Typer(help="Manage the track catalog.", no_args_is_help=True)
app.add_typer(data_app, name="data")
console = Console()

CatalogOption = Annotated[
    Path | None, typer.Option("--catalog", help="CSV catalog; defaults to the bundled one.")
]


def _catalog(path: Path | None):
    from musiq.data.catalog import Catalog

    return Catalog.load(path)


def _fail(error: Exception) -> typer.Exit:
    console.print(f"[red]Error:[/red] {error}", highlight=False)
    return typer.Exit(1)


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
) -> None:
    """Run the web app."""
    import uvicorn

    from musiq.serving.api import create_app

    if not paths.CATALOG.exists():
        raise _fail(FileNotFoundError(f"No catalog at {paths.CATALOG}"))
    if not (paths.WEB_DIST / "index.html").exists():
        console.print(
            "[yellow]The web interface has not been built; only the API will be served.[/yellow]\n"
            "Build it with: npm --prefix web ci && npm --prefix web run build"
        )
    console.print(f"MUSIQ is at [bold]http://{host}:{port}[/bold]")
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")


@app.command()
def train(
    config: Annotated[Path, typer.Argument(help="A YAML file, e.g. configs/ppo.yaml")],
    override: Annotated[
        list[str] | None, typer.Option("--set", "-s", help="Override, e.g. agent.gamma=0.95")
    ] = None,
    output: Annotated[Path | None, typer.Option(help="Folder for the results")] = None,
    catalog: CatalogOption = None,
) -> None:
    """Train an agent and save its best checkpoint, config and learning curve."""
    from musiq.config import Config
    from musiq.training.trainer import train as run_training

    try:
        settings = Config.load(config).override(override or [])
        tracks = _catalog(catalog)
    except (OSError, ValueError) as error:
        raise _fail(error) from error
    cfg = settings.training
    output = output or paths.RUNS / f"{cfg.algorithm}-seed{cfg.seed}"
    output.mkdir(parents=True, exist_ok=True)
    settings.dump(output / "config.yaml")

    def report(entry: dict) -> None:
        console.print(
            f"{entry['step']:>8,}/{entry['total']:,}  return {entry['return']:6.2f}  "
            f"length {entry['length']:5.1f}  skips {entry['skip_rate']:4.0%}  "
            f"[dim]{entry['seconds']:.0f}s[/dim]"
        )

    run = run_training(tracks, settings, report)
    meta = {"steps": cfg.steps, "seed": cfg.seed, "validation_return": round(run.best_return, 4)}
    run.agent.save(output / "model.pt", meta)
    (output / "history.json").write_text(json.dumps(run.history, indent=1))
    console.print(f"Best return {run.best_return:.2f} after {run.seconds:.0f}s, saved to {output}")


@app.command()
def evaluate(
    agents: Annotated[list[str], typer.Argument(help="Baselines, bundled models or checkpoints")],
    sessions: Annotated[int, typer.Option(min=50, max=20_000)] = 2000,
    catalog: CatalogOption = None,
) -> None:
    """Compare agents on held-out simulated listeners."""
    from musiq.agents.registry import resolve
    from musiq.evaluation.evaluate import TEST_SEED
    from musiq.evaluation.evaluate import evaluate as run
    from musiq.evaluation.metrics import bootstrap_interval

    table = Table(title=f"{sessions:,} held-out listeners")
    for column in ("Agent", "Return", "95% CI", "Tracks heard", "Skips", "Likes", "Diversity"):
        table.add_column(column, justify="left" if column == "Agent" else "right")
    try:
        tracks = _catalog(catalog)
        for name in agents:
            result = run(resolve(name, tracks), tracks, sessions=sessions, seed=TEST_SEED)
            low, high = bootstrap_interval(result.returns)
            found = result.summary()
            table.add_row(
                name, f"{found['return']:.2f}", f"{low:.2f} to {high:.2f}",
                f"{found['length']:.1f}", f"{found['skip_rate']:.0%}", f"{found['like_rate']:.0%}",
                f"{found['diversity']:.2f}",
            )  # fmt: skip
    except ValueError as error:
        raise _fail(error) from error
    console.print(table)


@app.command()
def benchmark(
    seeds: Annotated[int, typer.Option(min=1, max=20)] = 5,
    jobs: Annotated[int, typer.Option(min=1, help="Training runs in parallel")] = 4,
    only: Annotated[
        list[str] | None, typer.Option(help="Restrict to these experiments; results are merged")
    ] = None,
) -> None:
    """Retrain everything from scratch and regenerate results/ and models/."""
    from musiq.evaluation.benchmark import run_benchmark

    run_benchmark(seeds, jobs, only, console)


@app.command()
def listen(
    agent: Annotated[str, typer.Option(help="Agent to use")] = "ppo",
    genre: Annotated[list[str] | None, typer.Option(help="Genres you enjoy")] = None,
    catalog: CatalogOption = None,
) -> None:
    """Have a session in the terminal. Your reactions drive what comes next."""
    from datetime import datetime

    from musiq.agents.registry import resolve
    from musiq.config import RetrievalConfig
    from musiq.envs.retrieval import Retriever
    from musiq.envs.session import Feedback
    from musiq.serving.live import LiveSession, Preferences

    keys = {"l": Feedback.LIKE, "f": Feedback.FULL, "p": Feedback.PARTIAL, "s": Feedback.SKIP,
            "d": Feedback.DISLIKE}  # fmt: skip
    try:
        tracks = _catalog(catalog)
        preferences = Preferences(families=genre or [], hour=datetime.now().hour)
        session = LiveSession(
            "terminal", agent, resolve(agent, tracks),
            tracks, Retriever(tracks, RetrievalConfig()), preferences,
        )  # fmt: skip
    except ValueError as error:
        raise _fail(error) from error
    console.print("[dim]l like · f finished · p partly · s skip · d dislike · q quit[/dim]")
    total = 0.0
    while True:
        pick = session.recommend()
        row = tracks.frame.iloc[pick.track]
        console.print(f"\n[bold]{row['title']}[/bold] by {row['artists']} [dim]{row['genre']}[/]")
        if pick.contributions:
            console.print(f"[dim]  mostly: {pick.contributions[0].label.lower()}[/dim]")
        answer = typer.prompt("  ", default="f", show_default=False).strip().lower()[:1]
        if answer == "q":
            break
        if answer not in keys:
            console.print("[yellow]Use one of l, f, p, s, d or q.[/yellow]")
            continue
        total += session.react(keys[answer])
    console.print(f"\n{session.played} tracks, total reward {total:+.1f}")


@data_app.command("build")
def data_build(
    target: Annotated[Path, typer.Option(help="Where to write the catalog")] = paths.CATALOG,
) -> None:
    """Download the public dataset and rebuild the curated catalog."""
    try:
        from musiq.data.build import build_catalog

        table = build_catalog(target, paths.HOME / "data" / "raw")
    except ImportError as error:
        raise _fail(RuntimeError("Needs the build group: uv sync --group build")) from error
    console.print(f"Wrote {len(table):,} tracks to {target}")


@data_app.command("info")
def data_info(catalog: CatalogOption = None) -> None:
    """Summarise the catalog."""
    try:
        tracks = _catalog(catalog)
    except ValueError as error:
        raise _fail(error) from error
    table = Table(title=f"{len(tracks):,} tracks")
    table.add_column("Family")
    table.add_column("Tracks", justify="right")
    table.add_column("Most popular")
    for family, rows in tracks.frame.groupby("family"):
        top = rows.sort_values("popularity", ascending=False).iloc[0]
        table.add_row(str(family), str(len(rows)), f"{top['title']}, {top['artists']}")
    console.print(table)


if __name__ == "__main__":
    app()
