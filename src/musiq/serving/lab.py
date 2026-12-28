"""Background training runs started from the web app."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from musiq.agents.base import NeuralAgent
from musiq.config import Config
from musiq.data.catalog import Catalog
from musiq.training.trainer import train


class LabBusyError(RuntimeError):
    """Another run is in progress."""


@dataclass
class Job:
    id: str
    config: Config
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "running"  # running | done | stopped | failed
    error: str | None = None
    agent: NeuralAgent | None = None
    changed: threading.Condition = field(default_factory=threading.Condition)
    cancel: threading.Event = field(default_factory=threading.Event)

    def publish(self, event: dict[str, Any]) -> None:
        with self.changed:
            self.events.append(event)
            self.changed.notify_all()

    def finish(self, status: str, error: str | None = None) -> None:
        with self.changed:
            self.status, self.error = status, error
            self.changed.notify_all()

    def follow(self, timeout: float = 10.0) -> Iterator[dict[str, Any] | None]:
        """Yield every event from the start, ``None`` as a heartbeat, until the run ends."""
        seen = 0
        while True:
            with self.changed:
                if seen == len(self.events) and self.status == "running":
                    self.changed.wait(timeout)
                fresh, running = self.events[seen:], self.status == "running"
            seen += len(fresh)
            yield from fresh
            if not fresh:
                if not running:
                    return
                yield None


class TrainingLab:
    """Runs one job at a time and keeps the most recent one."""

    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        self.job: Job | None = None
        self._lock = threading.Lock()

    def start(self, config: Config) -> Job:
        with self._lock:
            if self.job and self.job.status == "running":
                raise LabBusyError("A training run is already in progress.")
            self.job = Job(uuid.uuid4().hex, config)
            threading.Thread(target=self._run, args=(self.job,), daemon=True).start()
            return self.job

    def _run(self, job: Job) -> None:
        try:
            run = train(self.catalog, job.config, job.publish, job.cancel.is_set)
            job.agent = run.agent
            job.finish("stopped" if run.stopped else "done")
        except Exception as error:
            job.finish("failed", f"{type(error).__name__}: {error}")

    def stop(self) -> None:
        if self.job:
            self.job.cancel.set()
