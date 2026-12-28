"""Training loops. One entry point, ``train``, for online, on-policy and offline learning."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from musiq.agents.actor_critic import A2CAgent, Rollout
from musiq.agents.base import Agent, NeuralAgent
from musiq.agents.baselines import ContentAgent
from musiq.agents.dqn import CQLAgent, DQNAgent
from musiq.agents.registry import create_learner
from musiq.agents.sac import SACAgent
from musiq.config import Config
from musiq.data.catalog import Catalog
from musiq.envs.music_env import SessionEnv
from musiq.evaluation.evaluate import VALIDATION_SEED, evaluate
from musiq.training.replay import ReplayBuffer

Callback = Callable[[dict[str, Any]], None]


@dataclass
class TrainingRun:
    agent: NeuralAgent  # weights from the best evaluation; offline, the last one
    history: list[dict[str, Any]] = field(default_factory=list)
    best_return: float = -np.inf  # validation return of those weights
    seconds: float = 0.0
    stopped: bool = False


class _Recorder:
    """Evaluates on schedule, keeps the best weights and reports progress.

    Offline runs keep the last weights: choosing among checkpoints takes live listeners, which is
    the very thing an offline learner does not have.
    """

    def __init__(
        self,
        agent: NeuralAgent,
        catalog: Catalog,
        config: Config,
        callback: Callback | None,
        should_stop: Callable[[], bool] | None,
    ) -> None:
        self.agent, self.catalog, self.config = agent, catalog, config
        self.callback, self.should_stop = callback, should_stop
        self.keep_last = isinstance(agent, CQLAgent)
        self.run = TrainingRun(agent)
        self.best: dict[str, dict[str, torch.Tensor]] = {}
        self.recent: deque[dict[str, float]] = deque(maxlen=50)
        self.started = time.perf_counter()

    def stop_requested(self) -> bool:
        self.run.stopped = self.run.stopped or bool(self.should_stop and self.should_stop())
        return self.run.stopped

    def checkpoint(self, step: int, total: int, **extra: float) -> None:
        cfg = self.config
        result = evaluate(
            self.agent, self.catalog, cfg, cfg.training.eval_sessions, VALIDATION_SEED
        )
        entry: dict[str, Any] = {"step": step, "total": total, **result.summary(), **extra}
        for key in self.recent[-1] if self.recent else ():
            entry[key] = float(np.mean([m[key] for m in self.recent]))
        entry["seconds"] = round(time.perf_counter() - self.started, 2)
        self.run.history.append(entry)
        if self.keep_last or entry["return"] > self.run.best_return:
            self.run.best_return = entry["return"]
            self.best = {
                name: {k: v.clone() for k, v in module.state_dict().items()}
                for name, module in self.agent.modules.items()
            }
        if self.callback:
            self.callback(entry)

    def finish(self) -> TrainingRun:
        self.agent.load_modules(self.best)
        self.run.seconds = time.perf_counter() - self.started
        return self.run


def train(
    catalog: Catalog,
    config: Config,
    callback: Callback | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> TrainingRun:
    """Train the configured algorithm; ``callback`` receives every evaluation as a dict."""
    cfg = config.training
    agent = create_learner(cfg.algorithm, catalog, config.agent, cfg.seed)
    recorder = _Recorder(agent, catalog, config, callback, should_stop)
    if isinstance(agent, CQLAgent):
        _train_offline(agent, catalog, config, recorder)
    elif isinstance(agent, A2CAgent):
        _train_on_policy(agent, catalog, config, recorder)
    elif isinstance(agent, DQNAgent | SACAgent):
        _train_off_policy(agent, catalog, config, recorder)
    return recorder.finish()


def _train_off_policy(
    agent: DQNAgent | SACAgent, catalog: Catalog, config: Config, recorder: _Recorder
) -> None:
    cfg = config.training
    env = SessionEnv(catalog, config, cfg.num_envs, cfg.seed)
    buffer = _buffer(config, cfg.buffer_size)
    recorder.checkpoint(0, cfg.steps)
    next_eval = cfg.eval_every
    for step in range(cfg.num_envs, cfg.steps + cfg.num_envs, cfg.num_envs):
        before = env.sessions
        progress = step / cfg.steps
        if step <= cfg.warmup:
            positions = agent.rng.integers(0, before.candidates.shape[1], cfg.num_envs)
        else:
            positions = agent.explore(before, progress)
        buffer.add(before, positions, env.step(positions))
        if step > cfg.warmup and len(buffer) >= config.agent.batch_size:
            for _ in range(cfg.updates_per_iteration):
                batch = buffer.sample(config.agent.batch_size)
                metrics, errors = agent.learn(batch)
                buffer.update_priorities(batch.index, errors)
                recorder.recent.append(metrics)
        if step >= next_eval or step >= cfg.steps:
            next_eval += cfg.eval_every
            extra = {"epsilon": agent.epsilon(progress)} if isinstance(agent, DQNAgent) else {}
            recorder.checkpoint(min(step, cfg.steps), cfg.steps, **extra)
        if recorder.stop_requested():
            break


def _train_on_policy(
    agent: A2CAgent, catalog: Catalog, config: Config, recorder: _Recorder
) -> None:
    cfg = config.training
    env = SessionEnv(catalog, config, cfg.num_envs, cfg.seed)
    recorder.checkpoint(0, cfg.steps)
    next_eval = cfg.eval_every
    step = 0
    while step < cfg.steps:
        rollout = collect_rollout(agent, env, config.agent.rollout)
        recorder.recent.append(agent.learn(rollout))
        step += cfg.num_envs * config.agent.rollout
        if step >= next_eval or step >= cfg.steps:
            next_eval += cfg.eval_every
            recorder.checkpoint(min(step, cfg.steps), cfg.steps)
        if recorder.stop_requested():
            break


@torch.no_grad()
def collect_rollout(agent: A2CAgent, env: SessionEnv, length: int) -> Rollout:
    columns: dict[str, list[torch.Tensor]] = {name: [] for name in Rollout.__annotations__}
    for _ in range(length):
        positions, log_probs, state, items = agent.sample(env.sessions)
        step = env.step(positions.numpy())
        outcome, _ = agent.featurize(step.outcome)
        row = (
            state, items, positions, log_probs, torch.from_numpy(step.reward),
            torch.from_numpy(step.left), torch.from_numpy(step.left | step.truncated),
            agent.value(state), agent.value(outcome),
        )  # fmt: skip
        for column, value in zip(columns.values(), row, strict=True):
            column.append(value)
    return Rollout(**{name: torch.stack(values) for name, values in columns.items()})


def collect_log(catalog: Catalog, config: Config, transitions: int, seed: int) -> ReplayBuffer:
    """Log what a simple recommender did, as a stand-in for a production system's history.

    The behaviour policy is the content-based baseline, playing a random candidate
    ``offline_randomness`` of the time.
    """
    randomness = config.training.offline_randomness
    num_envs = config.training.num_envs
    env = SessionEnv(catalog, config, num_envs, seed)
    policy: Agent = ContentAgent(catalog)
    rng = np.random.default_rng(seed)
    buffer = _buffer(config, transitions)
    for _ in range(buffer.rows):
        before = env.sessions
        anything = rng.integers(0, before.candidates.shape[1], num_envs)
        positions = np.where(rng.random(num_envs) < randomness, anything, policy.act(before))
        buffer.add(before, positions, env.step(positions))
    return buffer


def _train_offline(agent: CQLAgent, catalog: Catalog, config: Config, recorder: _Recorder) -> None:
    cfg = config.training
    log = collect_log(catalog, config, cfg.offline_transitions, cfg.seed)
    total = cfg.offline_updates
    interval = max(total // max(cfg.steps // cfg.eval_every, 1), 1)
    recorder.checkpoint(0, total)
    for update in range(1, total + 1):
        batch = log.sample(config.agent.batch_size)
        metrics, errors = agent.learn(batch)
        log.update_priorities(batch.index, errors)
        recorder.recent.append(metrics)
        if update % interval == 0 or update == total:
            recorder.checkpoint(update, total)
        if recorder.stop_requested():
            break


def _buffer(config: Config, capacity: int) -> ReplayBuffer:
    agent = config.agent
    return ReplayBuffer(
        capacity, config.training.num_envs, agent.gamma, agent.n_step, agent.prioritized,
        seed=config.training.seed,
    )  # fmt: skip
