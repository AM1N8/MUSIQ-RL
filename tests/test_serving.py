import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from musiq.agents.baselines import BayesianBandit
from musiq.agents.registry import create_learner
from musiq.config import AgentConfig, NetworkConfig, RetrievalConfig
from musiq.envs.retrieval import Retriever
from musiq.envs.session import Feedback
from musiq.serving.api import create_app
from musiq.serving.explain import contributions
from musiq.serving.live import LiveSession, NoTracksError, Preferences


@pytest.fixture
def client(catalog, tmp_path):
    app = create_app(tmp_path / "test.db", catalog, web=tmp_path / "web", results=tmp_path)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def live(catalog):
    def make(agent=None, **preferences):
        agent = agent or BayesianBandit(catalog)
        retriever = Retriever(catalog, RetrievalConfig())
        return LiveSession("s", "bandit", agent, catalog, retriever, Preferences(**preferences),
                           np.random.default_rng(0))  # fmt: skip

    return make


def start(client, **body):
    response = client.post("/api/sessions", json={"agent": "bandit", **body})
    assert response.status_code == 201, response.text
    return response.json()


def react(client, view, feedback):
    body = {"feedback": feedback, "track": view["recommendation"]["track"]}
    return client.post(f"/api/sessions/{view['id']}/reactions", json=body)


# -- live sessions


def test_reactions_change_what_is_recommended(live, catalog):
    """Liking one family and disliking the rest should shift the agent's opinion of it."""
    session = live(discovery=0)
    families = catalog.frame["family"].to_numpy()
    for _ in range(12):
        track = session.recommend().track
        liked = families[track] == "Family 2"
        session.react(Feedback.LIKE if liked else Feedback.DISLIKE)
    opinion = session.landscape()
    assert opinion[families == "Family 2"].mean() > opinion[families != "Family 2"].mean() + 0.1


def test_filters_hold_for_every_recommendation(live, catalog):
    session = live(muted=["Family 0", "Family 1"], allow_explicit=False, discovery=1)
    for _ in range(25):
        pick = session.recommend()
        for candidate in pick.slate:
            row = catalog.frame.iloc[candidate.track]
            assert row["family"] not in ("Family 0", "Family 1") and not row["explicit"]
        session.react(Feedback.FULL)


def test_impossible_filters_are_refused_and_leave_the_session_alone(live, catalog):
    session = live()
    with pytest.raises(NoTracksError):
        session.apply(Preferences(muted=catalog.families))
    assert session.preferences.muted == [] and session.allowed.all()


def test_knobs_move_the_music(live, catalog):
    energy = catalog.frame["energy"].to_numpy()
    average = {}
    for target in (0.0, 1.0):
        session = live(energy=target, discovery=0)
        tracks = []
        for _ in range(10):
            tracks.append(session.recommend().track)
            session.react(Feedback.PARTIAL)
        average[target] = energy[tracks].mean()
    assert average[1.0] > average[0.0] + 0.4


def test_zero_discovery_plays_the_top_pick(live):
    session = live(discovery=0)
    for _ in range(5):
        assert session.recommend().rank == 1
        session.react(Feedback.FULL)


def test_bandit_explanation_adds_up_to_its_score(live):
    session = live(families=["Family 1"])
    for feedback in (Feedback.LIKE, Feedback.SKIP, Feedback.FULL):
        session.recommend()
        session.react(feedback)
    pick = session.recommend()
    played = next(c for c in pick.slate if c.track == pick.track)
    assert sum(c.value for c in pick.contributions) == pytest.approx(played.score, abs=0.01)


def test_neural_explanation_ignores_features_the_network_ignores(catalog, sessions):
    config = AgentConfig(network=NetworkConfig(hidden=16, state_dim=8))
    agent = create_learner("dqn", catalog, config)
    single = type(sessions)(*(getattr(sessions, f)[[1]] for f in vars(sessions)))
    agent.online.from_item.weight.data[:, 16 + 6] = 0  # disconnect popularity
    found = {c.key: c.value for c in contributions(agent, single, 3)}
    assert found["popularity"] == pytest.approx(0, abs=1e-3)
    assert abs(found["sound"]) > 1e-3


# -- API


def test_a_session_from_start_to_history(client):
    view = start(client, preferences={"families": ["Family 1"]})
    assert len(view["landscape"]) == 400
    for feedback in ("like", "skip", "dislike"):
        response = react(client, view, feedback)
        assert response.status_code == 200
        view = response.json()
    assert view["played"] == 3 and [h["feedback"] for h in view["history"]] == [4, 1, 0]
    history = client.get("/api/history").json()
    assert history["feedback"] == [1, 1, 0, 0, 1]
    assert sum(t["plays"] for t in history["taste"]) == 3
    assert client.delete("/api/history").json() == {"deleted": 1}
    assert client.get("/api/history").json()["sessions"] == []
    assert client.get(f"/api/sessions/{view['id']}").status_code == 404


def test_double_clicks_do_not_count_twice(client):
    view = start(client)
    assert react(client, view, "like").status_code == 200
    assert react(client, view, "like").status_code == 409


def test_sessions_survive_a_restart(catalog, tmp_path):
    def app():
        return TestClient(create_app(tmp_path / "keep.db", catalog, tmp_path, tmp_path))

    with app() as client:
        view = react(client, start(client, preferences={"muted": ["Family 3"]}), "like").json()
    with app() as client:
        again = client.get(f"/api/sessions/{view['id']}").json()
    assert again["history"] == view["history"]
    assert again["preferences"] == view["preferences"]


def test_switching_agent_keeps_the_history(client):
    view = react(client, start(client), "like").json()
    changed = client.patch(f"/api/sessions/{view['id']}", json={"agent": "content"}).json()
    assert changed["agent"] == "content" and changed["history"] == view["history"]


@pytest.mark.parametrize(
    ("method", "path", "body", "status"),
    [
        ("GET", "/api/nothing", None, 404),
        ("GET", "/api/sessions/nope", None, 404),
        ("GET", "/api/results/benchmark", None, 404),
        ("GET", "/api/training/nope/events", None, 404),
        ("POST", "/api/sessions", {"agent": "nope"}, 404),
        ("POST", "/api/sessions", {"agent": "oracle"}, 422),
        ("POST", "/api/sessions", {"agent": "bandit", "preferences": {"energy": 3}}, 422),
        ("POST", "/api/sessions", {"agent": "bandit", "preferences": {"families": ["x"]}}, 422),
        ("POST", "/api/simulations", {"agents": ["random"], "families": ["x"]}, 422),
        ("POST", "/api/training", {"steps": 10**9}, 422),
    ],
)
def test_errors_have_the_right_status_and_a_message(client, method, path, body, status):
    response = client.request(method, path, json=body)
    assert response.status_code == status and response.json()["detail"]


def test_simulation_reveals_the_hidden_taste_it_was_given(client, catalog):
    body = {"agents": ["bandit", "oracle"], "seed": 1, "families": ["Family 0"]}
    result = client.post("/api/simulations", json=body).json()
    family = catalog.frame["family"]
    assert {family[t] for t in result["listener"]["anchors"]} == {"Family 0"}
    assert not result["listener"]["stated"]
    for session in result["sessions"]:
        assert session["total"] == pytest.approx(sum(p["reward"] for p in session["plays"]))
    assert client.post("/api/simulations", json=body).json() == result


def test_comparison_covers_the_requested_listeners(client):
    body = {"agents": ["random", "oracle"], "listeners": 60}
    random, oracle = client.post("/api/comparisons", json=body).json()
    assert len(random["returns"]) == 60 and oracle["return"] > random["return"]


def test_training_streams_progress_and_yields_a_usable_agent(client):
    job = client.post("/api/training", json={"algorithm": "a2c", "steps": 5000}).json()["id"]
    assert client.post("/api/training", json={"steps": 5000}).status_code == 409
    with client.stream("GET", f"/api/training/{job}/events") as response:
        lines = [line for line in response.iter_lines() if line.startswith(("data:", "event:"))]
    steps = [json.loads(line[6:])["step"] for line in lines[:-2]]
    assert steps == sorted(steps) and steps[0] == 0 and steps[-1] == 5000
    assert lines[-2] == "event: end" and json.loads(lines[-1][6:])["status"] == "done"
    assert client.get("/api/agents").json()[0]["name"] == "lab"
    assert start(client, agent="lab")["agent"] == "lab"


def test_training_can_be_stopped(client):
    client.post("/api/training", json={"steps": 150_000})
    assert client.delete("/api/training").status_code == 204
    lab = client.app.state.service.lab
    deadline = time.time() + 20
    while lab.job.status == "running" and time.time() < deadline:
        time.sleep(0.05)
    assert lab.job.status == "stopped"


def test_web_app_is_served_without_escaping_its_folder(catalog, tmp_path):
    web = tmp_path / "dist"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<p>app</p>")
    (tmp_path / "secret.txt").write_text("secret")
    with TestClient(create_app(tmp_path / "t.db", catalog, web, tmp_path)) as client:
        assert client.get("/").text == client.get("/lab").text == "<p>app</p>"
        assert "secret" not in client.get("/..%2Fsecret.txt").text
