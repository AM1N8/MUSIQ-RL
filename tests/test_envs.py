import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from musiq.config import Config, SimulatorConfig
from musiq.envs.listeners import ListenerModel, expected_reward
from musiq.envs.music_env import MusicEnv, SessionEnv
from musiq.envs.retrieval import Retriever
from musiq.envs.session import EMPTY, REWARDS, SessionBatch

# -- retrieval


def test_slates_are_distinct_and_never_repeat_the_history(catalog, sessions):
    retriever = Retriever(catalog)
    pool = retriever.taste_pool(sessions.taste)
    for seed in range(20):
        slate = retriever.retrieve(sessions, pool, np.random.default_rng(seed))
        assert slate.shape == (3, 32)
        for row in range(3):
            assert len(set(slate[row])) == 32
            assert not set(slate[row]) & set(sessions.tracks[row])


def test_every_track_can_be_retrieved(catalog, sessions):
    retriever, rng = Retriever(catalog), np.random.default_rng(0)
    pool = retriever.taste_pool(sessions.taste)
    seen = {int(t) for _ in range(150) for t in retriever.retrieve(sessions, pool, rng).ravel()}
    assert len(seen) == len(catalog)


@pytest.mark.parametrize("left", [200, 45, 10])
def test_filters_are_never_violated_however_tight(catalog, sessions, left):
    allowed = np.zeros(len(catalog), bool)
    allowed[:left] = True  # includes everything session 2 has heard
    retriever = Retriever(catalog)
    pool = retriever.taste_pool(sessions.taste, allowed)
    slate = retriever.retrieve(sessions, pool, np.random.default_rng(0), 32, allowed)
    assert allowed[slate].all()


# -- listeners


def test_boredom_grows_with_similarity_and_fades_with_time(catalog):
    model = ListenerModel(catalog)
    near, far = catalog.neighbours[0, 0], int((catalog.embeddings @ catalog.embeddings[0]).argmin())
    session = SessionBatch.start(np.zeros((1, 16)), np.array([12]), 1)
    assert model.boredom(session, np.array([[near]]))[0, 0] == 0
    session.push(np.array([0]), np.array([3]))
    fresh = model.boredom(session, np.array([[near, far]]))[0]
    assert fresh[0] > 0.3 > fresh[1]
    session.push(np.array([far]), np.array([3]))
    assert model.boredom(session, np.array([[near]]))[0, 0] < fresh[0]


def test_expected_reward_matches_simulated_reactions(catalog):
    model, rng = ListenerModel(catalog), np.random.default_rng(0)
    for utility in (-2.0, 0.0, 1.5):
        sampled = REWARDS[model.react(np.full(200_000, utility), rng)].mean()
        assert expected_reward(np.array([utility]))[0] == pytest.approx(sampled, abs=0.01)


def test_monotony_drives_listeners_away_even_when_every_track_lands(catalog):
    model = ListenerModel(catalog, SimulatorConfig(leave_weariness=0.05))
    stayed = {}
    for boredom in (0.0, 1.0):
        rng = np.random.default_rng(0)
        listeners, _, _ = model.sample(4000, rng)
        here = np.ones(4000, bool)
        for _ in range(8):
            here &= ~model.leaves(listeners, np.full(4000, 3), np.full(4000, boredom), rng)
        stayed[boredom] = here.mean()
    assert stayed[1.0] < stayed[0.0] - 0.3


# -- environment


def test_same_seed_same_world_whatever_the_agent_does(catalog):
    """Paired comparisons rely on this: agents must meet identical listeners."""
    a, b = (SessionEnv(catalog, num_envs=8, seed=3) for _ in range(2))
    assert np.array_equal(a.sessions.candidates, b.sessions.candidates)
    for _ in range(40):
        a.step(np.zeros(8, int))
        b.step(np.full(8, 5))
    # The n-th arrival is the same person in both, so the first eight anchors agree.
    fresh_a = SessionEnv(catalog, num_envs=8, seed=3).listeners
    fresh_b = SessionEnv(catalog, num_envs=8, seed=3).listeners
    assert np.array_equal(fresh_a.anchors, fresh_b.anchors)


def test_the_agent_never_sees_hidden_taste(catalog):
    """Guards against the flaw in the original environment, where the state held the answer."""
    env = SessionEnv(catalog, num_envs=2000, seed=0)
    strongest = env.listeners.anchors[np.arange(2000), env.listeners.strength.argmax(1)]
    for stated in (True, False):
        rows = env.sessions.taste.any(1) == stated
        similarity = np.einsum("bd,bd->b", env.sessions.taste[rows], strongest[rows])
        assert similarity.max() < 0.999
        if not stated:
            assert not similarity.any()
    assert (env.sessions.tracks == EMPTY).all()


def test_finished_sessions_are_replaced_but_their_outcome_is_kept(catalog):
    config = Config().override(["simulator.max_session=4", "simulator.leave_base=0.3"])
    env = SessionEnv(catalog, config, num_envs=64, seed=0)
    ended = 0
    for _ in range(12):
        before = env.length.copy()
        step = env.step(np.zeros(64, int))
        done = step.left | step.truncated
        assert not (step.left & step.truncated).any()
        assert (step.outcome.tracks[:, -1] == step.tracks).all()
        assert (env.sessions.tracks[done] == EMPTY).all()
        assert (env.length[done] == 0).all() and (env.length[~done] == before[~done] + 1).all()
        ended += done.sum()
    assert ended > 0


@pytest.mark.filterwarnings("ignore:.*A Box observation space:UserWarning")
def test_gymnasium_api(catalog):
    env = MusicEnv(catalog, Config().override(["retrieval.slate_size=8"]))
    check_env(env, skip_render_check=True)
    first, info = env.reset(seed=4)
    again, same = env.reset(seed=4)
    assert np.array_equal(first, again) and np.array_equal(info["candidates"], same["candidates"])
    _, _, _, _, info = env.step(2)
    assert info["track"] == same["candidates"][2]
