"""Put recommenders in front of the same simulated listener and look inside its head."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from musiq.agents.base import Agent
from musiq.agents.baselines import OracleAgent
from musiq.config import Config
from musiq.data.catalog import Catalog
from musiq.envs.listeners import ANCHORS
from musiq.envs.music_env import SessionEnv


@dataclass
class Play:
    track: int
    feedback: int
    reward: float
    appeal: float  # hidden: how much they would enjoy it fresh
    boredom: float  # hidden: how much of that is lost to repetition


@dataclass
class SimulatedSession:
    agent: str
    plays: list[Play]
    left_early: bool
    total: float


@dataclass
class ListenerSketch:
    """The hidden taste, shown to the viewer but never to the agents."""

    anchors: list[int]  # a real track near each of their tastes
    strength: list[float]
    hour: int
    stated: bool  # whether they told the recommender anything


def simulate(
    catalog: Catalog, agents: dict[str, Agent], seed: int, families: list[str] | None = None
) -> tuple[ListenerSketch, list[SimulatedSession]]:
    """One session per agent with an identical listener.

    ``families`` replaces the listener's random tastes with tracks from those genres, unknown to
    the agents.
    """
    sessions = []
    sketch = None
    for name, agent in agents.items():
        env = SessionEnv(catalog, Config(), num_envs=1, seed=seed)
        if families:
            _give_taste(env, catalog, families, seed)
        if isinstance(agent, OracleAgent):
            agent.bind(env)
        if sketch is None:
            listener = env.listeners
            near = (listener.anchors[0] @ catalog.embeddings.T).argmax(1)
            sketch = ListenerSketch(
                anchors=[int(t) for t in near],
                strength=[round(float(np.exp(s)), 3) for s in listener.strength[0]],
                hour=int(env.sessions.hour[0]),
                stated=bool(env.sessions.taste.any()),
            )
        sessions.append(_play(env, name, agent))
    assert sketch is not None, "simulate() needs at least one agent"
    return sketch, sessions


def _give_taste(env: SessionEnv, catalog: Catalog, families: list[str], seed: int) -> None:
    rng = np.random.default_rng(seed)
    names = catalog.frame["family"].to_numpy()
    chosen = [families[i % len(families)] for i in range(ANCHORS)]
    picks = [rng.choice(np.flatnonzero(names == family)) for family in chosen]
    env.listeners.anchors[0] = catalog.embeddings[picks]
    env.listeners.strength[0] = 0
    env.sessions.taste[0] = 0
    env.reset_slates()


def _play(env: SessionEnv, name: str, agent: Agent) -> SimulatedSession:
    plays: list[Play] = []
    while True:
        before = env.sessions
        position = agent.act(before)
        track = before.candidates[[0], position][:, None]
        appeal = env.listeners_model.appeal(env.listeners, before.hour, track)[0, 0]
        boredom = env.listeners_model.boredom(before, track)[0, 0]
        step = env.step(position, autoreset=False)
        plays.append(
            Play(
                int(step.tracks[0]), int(step.feedback[0]), round(float(step.reward[0]), 2),
                round(float(appeal), 3), round(float(boredom), 3),
            )
        )  # fmt: skip
        if step.left[0] or step.truncated[0]:
            total = round(sum(p.reward for p in plays), 2)
            return SimulatedSession(name, plays, bool(step.left[0]), total)
