"""Application state behind the API: which agents exist and which sessions are open."""

from __future__ import annotations

import json
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from musiq import paths
from musiq.agents.base import Agent
from musiq.agents.baselines import BayesianBandit
from musiq.agents.dqn import DQNAgent
from musiq.agents.registry import create_baseline, load_checkpoint
from musiq.config import RetrievalConfig
from musiq.data.catalog import Catalog
from musiq.envs.retrieval import Retriever
from musiq.envs.session import Feedback
from musiq.serving.lab import TrainingLab
from musiq.serving.live import LiveSession, Preferences
from musiq.serving.store import Store

LAB_AGENT = "lab"
OPEN_SESSIONS = 200


class NotFoundError(KeyError):
    """The requested agent, session or result does not exist."""


@dataclass(frozen=True)
class AgentInfo:
    name: str
    title: str
    kind: str  # learned | bandit | rule | reference
    summary: str


DESCRIPTIONS = [
    AgentInfo("ppo", "PPO", "learned", "Policy gradient, trained on simulated listeners."),
    AgentInfo("dqn", "DQN", "learned", "Q-learning. Values the rest of the session."),
    AgentInfo("a2c", "A2C", "learned", "Advantage actor-critic, PPO's simpler ancestor."),
    AgentInfo("sac", "SAC", "learned", "Picks a point in sound space, then the nearest track."),
    AgentInfo("cql", "CQL", "learned", "Trained offline from logs. Never tried anything itself."),
    AgentInfo("bandit", "Bayes-UCB bandit", "bandit", "Starts from zero, learns you live."),
    AgentInfo("content_fresh", "Similarity + freshness", "rule",
              "Like your likes, not like the last few."),
    AgentInfo("content", "Similarity", "rule", "More of what you liked."),
    AgentInfo("popularity", "Popularity", "rule", "The hits, whoever is listening."),
    AgentInfo("random", "Random", "rule", "Shuffle."),
    AgentInfo("oracle", "Oracle", "reference", "Cheats: reads the simulated listener's mind."),
]  # fmt: skip
INFO = {info.name: info for info in DESCRIPTIONS}


class Service:
    def __init__(self, catalog: Catalog, database: str | Path, models: Path = paths.MODELS) -> None:
        self.catalog = catalog
        self.store = Store(database)
        self.lab = TrainingLab(catalog)
        self.retriever = Retriever(catalog, RetrievalConfig())
        self.index_of = {t: i for i, t in enumerate(catalog.frame["track_id"])}
        self._open: OrderedDict[str, LiveSession] = OrderedDict()
        self._lock = threading.Lock()
        self.metadata: dict[str, dict[str, Any]] = {}
        self._agents: dict[str, Agent] = {}
        for info in DESCRIPTIONS:
            if info.kind != "learned":
                self._agents[info.name] = create_baseline(info.name, catalog)
            elif (path := models / f"{info.name}.pt").exists():
                self._agents[info.name], self.metadata[info.name] = load_checkpoint(path, catalog)

    # -- agents -------------------------------------------------------------------------

    def agent(self, name: str) -> Agent:
        if name == LAB_AGENT and self.lab.job and self.lab.job.agent:
            return self.lab.job.agent
        if name not in self._agents:
            raise NotFoundError(f"No agent named {name!r}")
        return self._agents[name]

    def agents(self) -> list[dict[str, Any]]:
        found = [
            {**vars(INFO[name]), **self._facts(name, agent)} for name, agent in self._agents.items()
        ]
        if self.lab.job and self.lab.job.agent:
            algorithm = self.lab.job.config.training.algorithm.upper()
            agent = self.lab.job.agent
            found.insert(0, {
                "name": LAB_AGENT, "title": f"Your {algorithm}", "kind": "learned",
                "summary": "The agent you just trained in the lab.",
                **self._facts(LAB_AGENT, agent),
            })  # fmt: skip
        return found

    def _facts(self, name: str, agent: Agent) -> dict[str, Any]:
        parameters = getattr(agent, "parameters", None)
        return {
            "parameters": parameters() if parameters else 0,
            "explains": isinstance(agent, DQNAgent | BayesianBandit) or hasattr(agent, "value"),
            "plans": INFO[name].kind == "learned" if name in INFO else True,
        }

    # -- live sessions ------------------------------------------------------------------

    def open_session(self, agent_name: str, preferences: Preferences) -> LiveSession:
        if agent_name == "oracle":
            raise ValueError("The oracle can only read the minds of simulated listeners.")
        session = LiveSession(
            uuid.uuid4().hex, agent_name, self.agent(agent_name), self.catalog, self.retriever,
            preferences,
        )  # fmt: skip
        session.recommend()
        self.store.create_session(session.id, agent_name, preferences.model_dump())
        self._remember(session)
        return session

    def session(self, session_id: str) -> LiveSession:
        """An open session, or one rebuilt from its history after a restart."""
        with self._lock:
            if session_id in self._open:
                self._open.move_to_end(session_id)
                return self._open[session_id]
        saved = self.store.session(session_id)
        if saved is None:
            raise NotFoundError(f"No session {session_id!r}")
        name = saved["agent"]
        if name == LAB_AGENT and not (self.lab.job and self.lab.job.agent):
            name = "bandit"  # lab agents do not survive a restart
        session = LiveSession(
            session_id, name, self.agent(name), self.catalog, self.retriever,
            Preferences.model_validate(saved["preferences"]),
        )  # fmt: skip
        for event in saved["events"]:
            if event["track_id"] in self.index_of:
                session.record(self.index_of[event["track_id"]], Feedback(event["feedback"]))
        session.played = len(saved["events"])
        session.recommend()
        self._remember(session)
        return session

    def _remember(self, session: LiveSession) -> None:
        with self._lock:
            self._open[session.id] = session
            while len(self._open) > OPEN_SESSIONS:
                self._open.popitem(last=False)

    def react(self, session: LiveSession, feedback: Feedback) -> float:
        current = session.current
        if current is None:
            raise RuntimeError("Nothing is playing.")
        reason = current.contributions[0].label if current.contributions else None
        reward = session.react(feedback)
        self.store.add_event(
            session.id, session.played, self.catalog.frame["track_id"][current.track],
            int(feedback), reward, reason,
        )  # fmt: skip
        session.recommend()
        return reward

    def update(
        self, session: LiveSession, preferences: Preferences | None, agent_name: str | None
    ) -> None:
        if agent_name == "oracle":
            raise ValueError("The oracle can only read the minds of simulated listeners.")
        agent = self.agent(agent_name) if agent_name else session.agent
        if preferences:
            session.apply(preferences)
        session.agent, session.agent_name = agent, agent_name or session.agent_name
        self.store.update_session(session.id, session.agent_name, session.preferences.model_dump())
        session.recommend()

    # -- history ------------------------------------------------------------------------

    def forget_all(self) -> int:
        with self._lock:
            self._open.clear()
        return self.store.clear()

    def history(self) -> dict[str, Any]:
        frame = self.catalog.frame
        sessions = self.store.sessions()
        by_family: dict[str, list[float]] = {}
        counts = np.zeros(5, int)
        for session in sessions:
            for event in session["events"]:
                event["track"] = self.index_of.get(event.pop("track_id"))
                event.pop("session_id")
                counts[event["feedback"]] += 1
                if event["track"] is not None:
                    family = frame["family"][event["track"]]
                    by_family.setdefault(family, []).append(event["reward"])
        taste = [
            {"family": family, "plays": len(rewards), "reward": round(float(np.mean(rewards)), 3)}
            for family, rewards in by_family.items()
        ]
        return {
            "sessions": sessions,
            "feedback": counts.tolist(),
            "taste": sorted(taste, key=lambda t: (-t["reward"], -t["plays"])),
        }


def read_results(name: str, folder: Path = paths.RESULTS) -> Any:
    path = folder / f"{name}.json"
    if not path.exists():
        raise NotFoundError(f"No results called {name!r}. Run `musiq benchmark` to create them.")
    return json.loads(path.read_text())
