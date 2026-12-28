"""Reproduce every number, curve and bundled model: ``musiq benchmark``.

Protocol: agents are trained on one stream of simulated listeners, selected on a second
(validation) and reported on a third (test). Every agent meets the same test listeners.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console

from musiq import paths
from musiq.agents.base import Agent
from musiq.agents.baselines import ContentAgent
from musiq.agents.registry import BASELINES, create_baseline
from musiq.config import Config
from musiq.data.catalog import Catalog
from musiq.envs.session import SessionBatch
from musiq.evaluation.evaluate import TEST_SEED, Evaluation, evaluate
from musiq.evaluation.metrics import bootstrap_interval

TEST_LISTENERS = 5000
ABLATION_SEEDS = 3
ALGORITHMS = ["ppo", "a2c", "dqn", "sac", "cql"]
NO_WEARINESS = "simulator.leave_weariness=0"

# 97.5% quantiles of Student's t for 1-19 degrees of freedom.
T_QUANTILE = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
              2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093]  # fmt: skip


@dataclass(frozen=True)
class Experiment:
    key: str
    algorithm: str
    overrides: tuple[str, ...] = ()

    def config(self, seed: int = 0) -> Config:
        base = Config.load(paths.CONFIGS / f"{self.algorithm}.yaml")
        return base.override([*self.overrides, f"training.seed={seed}"])


MAIN = [Experiment(name, name) for name in ALGORITHMS]
ABLATIONS = [
    Experiment("ppo_myopic", "ppo", ("agent.gamma=0",)),
    Experiment("ppo_calm", "ppo", (NO_WEARINESS,)),
    Experiment("ppo_calm_myopic", "ppo", (NO_WEARINESS, "agent.gamma=0")),
    Experiment("ppo_no_belief", "ppo", ("agent.belief=false",)),
    Experiment("ppo_transformer", "ppo", ("agent.network.history_encoder=transformer",)),
    Experiment("offline_dqn", "cql", ("agent.cql_alpha=0",)),
    Experiment("cql_strong", "cql", ("agent.cql_alpha=0.3",)),
]


class LoggedPolicy(Agent):
    """The policy that produced the offline log, evaluated like any other."""

    name = "logged"

    def __init__(self, catalog: Catalog, randomness: float) -> None:
        self.content = ContentAgent(catalog)
        self.randomness = randomness
        self.rng = np.random.default_rng(0)

    def score(self, sessions: SessionBatch) -> np.ndarray:
        scores = self.content.score(sessions)
        random = self.rng.random(len(sessions)) < self.randomness
        return np.where(random[:, None], self.rng.random(scores.shape), scores)


def _train_one(experiment: Experiment, seed: int, folder: str) -> dict[str, Any]:
    """Runs in a worker process."""
    import torch

    from musiq.training.trainer import train

    torch.set_num_threads(1)
    catalog, config = Catalog.load(), experiment.config(seed)
    run = train(catalog, config)
    path = Path(folder) / f"{experiment.key}-{seed}.pt"
    run.agent.save(path, {"seed": seed, "steps": config.training.steps,
                          "validation_return": round(run.best_return, 4)})  # fmt: skip
    test = evaluate(run.agent, catalog, config, TEST_LISTENERS, TEST_SEED)
    return {
        "seed": seed,
        "path": str(path),
        "validation": run.best_return,
        "seconds": run.seconds,
        "test": _row([test]),
        "listener_error": float(test.returns.std() / np.sqrt(len(test.returns))),
        "curve": [[h["step"], h["return"]] for h in run.history],
    }


def _row(results: list[Evaluation]) -> dict[str, Any]:
    summaries = [r.summary() for r in results]
    return {
        **{key: round(float(np.mean([s[key] for s in summaries])), 4) for key in summaries[0]},
        "reward_by_position": np.round(
            np.mean([r.reward_by_position for r in results], axis=0), 3
        ).tolist(),
        "alive_by_position": np.round(
            np.mean([r.alive_by_position for r in results], axis=0), 3
        ).tolist(),
    }


def _combine(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Average over training seeds. The interval covers both seed and listener variation."""
    tests = [run["test"] for run in runs]
    row = {key: np.round(np.mean([t[key] for t in tests], axis=0), 4).tolist() for key in tests[0]}
    per_seed = [t["return"] for t in tests]
    count = len(per_seed)
    seed_part = 0.0
    if count > 1:
        seed_part = T_QUANTILE[count - 2] * np.std(per_seed, ddof=1) / np.sqrt(count)
    listener_part = 1.96 * np.mean([run["listener_error"] for run in runs])
    half = float(np.hypot(seed_part, listener_part))
    return {
        **row,
        "low": round(row["return"] - half, 3),
        "high": round(row["return"] + half, 3),
        "per_seed": [round(v, 3) for v in per_seed],
    }


def _baseline(agent: Agent, catalog: Catalog, config: Config) -> dict[str, Any]:
    result = evaluate(agent, catalog, config, TEST_LISTENERS, TEST_SEED)
    low, high = bootstrap_interval(result.returns)
    return {**_row([result]), "low": round(low, 3), "high": round(high, 3), "per_seed": []}


def run_benchmark(seeds: int, jobs: int, only: list[str] | None, console: Console) -> None:
    from musiq.serving.service import INFO  # titles are shared with the web app

    paths.RESULTS.mkdir(exist_ok=True)
    paths.MODELS.mkdir(exist_ok=True)
    archive = paths.RESULTS / "runs.json"
    runs: dict[str, list[dict[str, Any]]] = (
        json.loads(archive.read_text()) if archive.exists() else {}
    )
    plan = [(e, seeds) for e in MAIN] + [(e, min(seeds, ABLATION_SEEDS)) for e in ABLATIONS]
    if only:
        unknown = set(only) - {e.key for e, _ in plan}
        if unknown:
            raise SystemExit(f"Unknown experiments: {', '.join(sorted(unknown))}")
        plan = [(e, n) for e, n in plan if e.key in only]

    with tempfile.TemporaryDirectory() as folder:
        with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
            futures = {
                pool.submit(_train_one, e, seed, folder): e for e, n in plan for seed in range(n)
            }
            fresh: dict[str, list[dict[str, Any]]] = {}
            for done, future in enumerate(as_completed(futures), 1):
                experiment, run = futures[future], future.result()
                fresh.setdefault(experiment.key, []).append(run)
                console.print(
                    f"[{done}/{len(futures)}] {experiment.key} seed {run['seed']}: "
                    f"{run['test']['return']:.2f} ({run['seconds']:.0f}s)", markup=False
                )  # fmt: skip
        for key, found in fresh.items():
            found.sort(key=lambda run: run["seed"])
            if key in ALGORITHMS:  # ship the seed that did best on validation, not on test
                best = max(found, key=lambda run: run["validation"])
                shutil.copy(best["path"], paths.MODELS / f"{key}.pt")
            for run in found:
                del run["path"]
            runs[key] = found
    archive.write_text(json.dumps(runs))
    write_reports(runs, INFO)


def write_reports(runs: dict[str, list[dict[str, Any]]], info: dict[str, Any]) -> None:
    """Turn raw runs into the files the web app and README read."""
    catalog, config = Catalog.load(), Config()

    def describe(name: str, row: dict[str, Any], count: int) -> dict[str, Any]:
        return {
            "agent": name, "title": info[name].title, "kind": info[name].kind, "seeds": count, **row
        }  # fmt: skip

    rows = [
        describe(name, _baseline(create_baseline(name, catalog), catalog, config), 1)
        for name in BASELINES
    ]
    rows += [describe(n, _combine(runs[n]), len(runs[n])) for n in ALGORITHMS if n in runs]
    trained = [len(runs[n]) for n in ALGORITHMS if n in runs]
    _write("benchmark", {"listeners": TEST_LISTENERS, "seeds": max(trained, default=0),
                         "rows": sorted(rows, key=lambda r: -r["return"])})  # fmt: skip

    curves = {}
    for name in ("ppo", "a2c", "dqn", "sac"):  # cql's x axis is updates, not tracks played
        if name in runs:
            values = np.array([[v for _, v in run["curve"]] for run in runs[name]])
            curves[name] = {
                "step": [step for step, _ in runs[name][0]["curve"]],
                "mean": np.round(values.mean(0), 3).tolist(),
                "low": np.round(values.min(0), 3).tolist(),
                "high": np.round(values.max(0), 3).tolist(),
            }
    _write("curves", curves)

    def entry(label: str, row: dict[str, Any]) -> dict[str, Any]:
        keep = ("return", "low", "high", "length", "skip_rate", "per_seed")
        return {"label": label, **{key: row[key] for key in keep}}

    def trained_row(label: str, key: str, limit: int | None = None) -> list[dict[str, Any]]:
        return [entry(label, _combine(runs[key][:limit]))] if key in runs else []

    logged = _baseline(LoggedPolicy(catalog, config.training.offline_randomness), catalog, config)
    n = ABLATION_SEEDS
    ahead = f"Plans ahead (γ = {MAIN[0].config().agent.gamma:g})"
    groups = [
        ("planning", "Foresight when monotony drives listeners away",
         trained_row(ahead, "ppo", n) + trained_row("Myopic (γ = 0)", "ppo_myopic")),
        ("planning_calm", "Foresight when it does not",
         trained_row(ahead, "ppo_calm") + trained_row("Myopic (γ = 0)", "ppo_calm_myopic")),
        ("offline", "Learning from logs alone",
         trained_row("CQL, light penalty (0.02)", "cql", n)
         + trained_row("CQL, strong penalty (0.3)", "cql_strong")
         + trained_row("DQN on the same log", "offline_dqn")
         + [entry("The logged system", logged)]),
        ("belief", "A Bayesian estimate of taste as input",
         trained_row("With", "ppo", n) + trained_row("Without", "ppo_no_belief")),
        ("encoder", "Reading the listening history",
         trained_row("Flattened (MLP)", "ppo", n) + trained_row("Transformer", "ppo_transformer")),
    ]  # fmt: skip
    _write("ablations", [{"key": k, "title": t, "rows": found} for k, t, found in groups])


def _write(name: str, data: Any) -> None:
    (paths.RESULTS / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
