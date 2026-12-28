"""HTTP API. Interactive documentation is served at ``/api/docs``."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from musiq import __version__, paths
from musiq.config import Config
from musiq.data.catalog import AUDIO_FEATURES, Catalog
from musiq.envs.session import Feedback
from musiq.evaluation.evaluate import evaluate
from musiq.serving.lab import LabBusyError
from musiq.serving.live import LiveSession, Preferences
from musiq.serving.service import NotFoundError, Service, read_results
from musiq.serving.simulate import simulate

SPECTRUM = 48  # candidates sent to the UI per recommendation


def _service(request: Request) -> Service:
    return request.app.state.service


App = Annotated[Service, Depends(_service)]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NewSession(Body):
    agent: str = "ppo"
    preferences: Preferences = Preferences()


class Reaction(Body):
    feedback: Literal["dislike", "skip", "partial", "full", "like"]
    track: int = Field(description="The track being reacted to; guards against double clicks")


class SessionPatch(Body):
    agent: str | None = None
    preferences: Preferences | None = None


class SimulationRequest(Body):
    agents: list[str] = Field(min_length=1, max_length=4)
    seed: int = Field(0, ge=0, le=2**31)
    families: list[str] = Field(default=[], max_length=3)


class ComparisonRequest(Body):
    agents: list[str] = Field(min_length=1, max_length=4)
    seed: int = Field(0, ge=0, le=2**31)
    listeners: int = Field(400, ge=50, le=1000)


class TrainingRequest(Body):
    """The hyper-parameters worth playing with, within limits that keep a run near a minute."""

    algorithm: Literal["ppo", "a2c", "dqn"] = "ppo"
    steps: int = Field(40_000, ge=5_000, le=150_000)
    gamma: float = Field(0.9, ge=0, le=0.99)
    learning_rate: float = Field(1e-3, ge=1e-5, le=1e-2)
    entropy: float = Field(0.01, ge=0, le=0.2)
    epsilon_end: float = Field(0.05, ge=0, le=1)
    satiation: float = Field(1.0, ge=0, le=4)
    seed: int = Field(0, ge=0, le=10_000)

    def to_config(self) -> Config:
        return Config.model_validate(
            {
                "simulator": {"satiation": self.satiation},
                "agent": {
                    "gamma": self.gamma,
                    "learning_rate": self.learning_rate,
                    "entropy": self.entropy,
                    "epsilon_end": self.epsilon_end,
                    "network": {"hidden": 96, "state_dim": 48},
                },
                "training": {
                    "algorithm": self.algorithm,
                    "steps": self.steps,
                    "seed": self.seed,
                    "warmup": 1000,
                    "updates_per_iteration": 1,
                    "eval_every": max(self.steps // 20, 1000),
                    "eval_sessions": 300,
                },
            }
        )


def _tracks(catalog: Catalog) -> dict[str, Any]:
    """Column-oriented to keep the payload small: about 4,000 tracks."""
    frame = catalog.frame
    columns = ["track_id", "title", "artists", "album", "genre", "family", "duration_s",
               "explicit", "popularity", "map_x", "map_y", *AUDIO_FEATURES]  # fmt: skip
    return {
        "families": catalog.families,
        "columns": {name: frame[name].tolist() for name in columns},
    }


def _view(session: LiveSession) -> dict[str, Any]:
    pick = session.current
    assert pick is not None, "sessions always have a recommendation ready"
    return {
        "id": session.id,
        "agent": session.agent_name,
        "preferences": session.preferences.model_dump(),
        "played": session.played,
        "history": [{"track": t, "feedback": f} for t, f in session.history()],
        "recommendation": {
            "track": pick.track,
            "rank": pick.rank,
            "slate_size": len(pick.slate),
            "contributions": [asdict(c) for c in pick.contributions],
            "liked": asdict(pick.liked) if pick.liked else None,
            "skipped": asdict(pick.skipped) if pick.skipped else None,
            "slate": [
                {
                    "track": c.track,
                    "score": round(c.score, 3),
                    "steering": round(c.steering, 3),
                    "chance": round(c.chance, 4),
                }
                for c in pick.slate[:SPECTRUM]
            ],
        },
        "landscape": np.round(session.landscape() * 255).astype(int).tolist(),
    }


def create_app(
    database: str | Path | None = None, catalog: Catalog | None = None,
    web: Path | None = None, results: Path | None = None,
) -> FastAPI:  # fmt: skip
    web = web or paths.WEB_DIST
    results = results or paths.RESULTS

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = Service(catalog or Catalog.load(), database or paths.DATABASE)
        yield
        app.state.service.lab.stop()
        app.state.service.store.close()

    app = FastAPI(
        title="MUSIQ", version=__version__, lifespan=lifespan,
        docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None,
    )  # fmt: skip

    @app.exception_handler(NotFoundError)
    async def not_found(_: Request, error: NotFoundError) -> JSONResponse:
        return JSONResponse({"detail": error.args[0]}, 404)

    @app.exception_handler(ValueError)
    async def invalid(_: Request, error: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 422)

    @app.exception_handler(LabBusyError)
    async def busy(_: Request, error: LabBusyError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 409)

    @app.get("/api/health")
    def health(app_: App) -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "tracks": len(app_.catalog)}

    @app.get("/api/catalog")
    def tracks(app_: App) -> dict[str, Any]:
        return _tracks(app_.catalog)

    @app.get("/api/agents")
    def agents(app_: App) -> list[dict[str, Any]]:
        return app_.agents()

    # -- listening ----------------------------------------------------------------------

    @app.post("/api/sessions", status_code=201)
    def start(body: NewSession, app_: App) -> dict[str, Any]:
        return _view(app_.open_session(body.agent, body.preferences))

    @app.get("/api/sessions/{session_id}")
    def resume(session_id: str, app_: App) -> dict[str, Any]:
        session = app_.session(session_id)
        with session.lock:
            return _view(session)

    @app.post("/api/sessions/{session_id}/reactions")
    def react(session_id: str, body: Reaction, app_: App) -> dict[str, Any]:
        session = app_.session(session_id)
        with session.lock:
            if session.current is None or session.current.track != body.track:
                raise HTTPException(409, "That track is no longer playing.")
            reward = app_.react(session, Feedback[body.feedback.upper()])
            return {"reward": reward, **_view(session)}

    @app.patch("/api/sessions/{session_id}")
    def steer(session_id: str, body: SessionPatch, app_: App) -> dict[str, Any]:
        session = app_.session(session_id)
        with session.lock:
            app_.update(session, body.preferences, body.agent)
            return _view(session)

    @app.get("/api/history")
    def history(app_: App) -> dict[str, Any]:
        return app_.history()

    @app.delete("/api/history")
    def forget(app_: App) -> dict[str, int]:
        return {"deleted": app_.forget_all()}

    # -- simulation ---------------------------------------------------------------------

    @app.post("/api/simulations")
    def run_simulation(body: SimulationRequest, app_: App) -> dict[str, Any]:
        if unknown := set(body.families) - set(app_.catalog.families):
            raise ValueError(f"Unknown genres: {', '.join(sorted(unknown))}")
        chosen = {name: app_.agent(name) for name in dict.fromkeys(body.agents)}
        sketch, sessions = simulate(app_.catalog, chosen, body.seed, body.families)
        return {"listener": asdict(sketch), "sessions": [asdict(s) for s in sessions]}

    @app.post("/api/comparisons")
    def compare(body: ComparisonRequest, app_: App) -> list[dict[str, Any]]:
        """Average results over many listeners, since any single session is mostly luck."""
        found = []
        for name in dict.fromkeys(body.agents):
            result = evaluate(
                app_.agent(name), app_.catalog, sessions=body.listeners, seed=1_000_000 + body.seed
            )
            found.append(
                {
                    "agent": name,
                    **{key: round(value, 4) for key, value in result.summary().items()},
                    "returns": np.round(result.returns, 2).tolist(),
                }
            )
        return found

    # -- training -----------------------------------------------------------------------

    @app.post("/api/training", status_code=201)
    def begin_training(body: TrainingRequest, app_: App) -> dict[str, str]:
        return {"id": app_.lab.start(body.to_config()).id}

    @app.get("/api/training/{job_id}/events")
    def training_events(job_id: str, app_: App) -> StreamingResponse:
        job = app_.lab.job
        if job is None or job.id != job_id:
            raise NotFoundError(f"No training run {job_id!r}")

        def stream() -> Iterator[str]:
            for event in job.follow():
                yield ": waiting\n\n" if event is None else f"data: {json.dumps(event)}\n\n"
            yield f"event: end\ndata: {json.dumps({'status': job.status, 'error': job.error})}\n\n"

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.delete("/api/training", status_code=204)
    def stop_training(app_: App) -> None:
        app_.lab.stop()

    # -- results ------------------------------------------------------------------------

    @app.get("/api/results/{name}")
    def result(name: Literal["benchmark", "ablations", "curves"]) -> Any:
        return read_results(name, results)

    @app.get("/api/{path:path}", include_in_schema=False)
    def unknown_endpoint(path: str) -> None:
        raise HTTPException(404, f"No endpoint /api/{path}")

    if (web / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=web / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def page(path: str) -> FileResponse:
            file = (web / path).resolve()
            inside = file.is_relative_to(web.resolve()) and file.is_file()
            return FileResponse(file if inside else web / "index.html")

    return app
