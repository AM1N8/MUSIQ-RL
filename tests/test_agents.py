import copy

import numpy as np
import pytest
import torch

from musiq.agents.base import NeuralAgent
from musiq.agents.baselines import BayesianBandit, ContentAgent
from musiq.agents.belief import BeliefModel
from musiq.agents.dqn import CQLAgent, DQNAgent
from musiq.agents.features import FEATURE_GROUPS, Featurizer
from musiq.agents.networks import CandidateScorer
from musiq.agents.registry import (
    BASELINES,
    LEARNERS,
    CheckpointError,
    create_baseline,
    create_learner,
    load_checkpoint,
)
from musiq.config import AgentConfig, NetworkConfig
from musiq.envs.music_env import SessionEnv
from musiq.envs.session import Feedback, SessionBatch
from musiq.training.replay import ReplayBuffer

SMALL = NetworkConfig(hidden=16, state_dim=8)


# -- features


def test_feature_shapes_and_finiteness(catalog, sessions):
    featurize = Featurizer(catalog)
    state, items = featurize(sessions)
    assert state.shape == (3, featurize.state_dim) and items.shape == (3, 12, featurize.item_dim)
    assert torch.isfinite(state).all() and torch.isfinite(items).all()


def test_feature_groups_cover_every_feature_once():
    covered = sorted(i for columns in FEATURE_GROUPS.values() for i in columns)
    assert covered == list(range(Featurizer.item_dim))


def test_features_do_not_depend_on_the_rest_of_the_batch(catalog, sessions):
    featurize = Featurizer(catalog)
    together = featurize(sessions)
    alone = featurize(SessionBatch(*(getattr(sessions, f)[[1]] for f in vars(sessions))))
    for batched, single in zip(together, alone, strict=True):
        assert torch.allclose(batched[[1]], single, atol=1e-6)


# -- networks


@pytest.mark.parametrize("encoder", ["mlp", "transformer"])
def test_scores_follow_candidates_when_the_slate_is_shuffled(catalog, sessions, encoder):
    net = CandidateScorer(NetworkConfig(hidden=16, state_dim=8, history_encoder=encoder), True)
    state, items = Featurizer(catalog)(sessions)
    order = torch.randperm(12)
    assert torch.allclose(net(state, items)[:, order], net(state, items[:, order]), atol=1e-5)


def test_transformer_actually_attends_to_the_order_of_events(catalog, sessions):
    """The original "attention" ran over a sequence of length one, so it could not."""
    config = NetworkConfig(hidden=16, state_dim=8, history_encoder="transformer")
    net = CandidateScorer(config)
    state, items = Featurizer(catalog)(sessions)
    swapped = copy.deepcopy(sessions)
    swapped.tracks[1, -2:] = sessions.tracks[1, [-1, -2]]
    swapped.feedback[1, -2:] = sessions.feedback[1, [-1, -2]]
    events = Featurizer(catalog)(swapped)[0][:, -8 * 18 :]
    reordered = torch.cat([state[:, : -8 * 18], events], 1)  # change only the event sequence
    assert not torch.allclose(net(state, items)[1], net(reordered, items)[1], atol=1e-4)


# -- agents


@pytest.mark.parametrize("name", [n for n in BASELINES if n != "oracle"])
def test_baselines_score_every_candidate(name, catalog, sessions):
    scores = create_baseline(name, catalog).score(sessions)
    assert scores.shape == (3, 12) and np.isfinite(scores).all()


@pytest.mark.parametrize("name", LEARNERS)
def test_checkpoints_round_trip(name, catalog, sessions, tmp_path):
    agent = create_learner(name, catalog, AgentConfig(network=SMALL), seed=1)
    agent.save(tmp_path / "a.pt", {"seed": 1})
    loaded, metadata = load_checkpoint(tmp_path / "a.pt", catalog)
    assert isinstance(loaded, NeuralAgent) and metadata == {"seed": 1}
    assert np.allclose(agent.score(sessions), loaded.score(sessions))


def test_bad_checkpoints_raise_a_clear_error(catalog, tmp_path):
    with pytest.raises(CheckpointError, match="No checkpoint"):
        load_checkpoint(tmp_path / "missing.pt", catalog)
    (tmp_path / "junk.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointError, match="Cannot load"):
        load_checkpoint(tmp_path / "junk.pt", catalog)


def test_bandit_predicts_a_linear_preference_on_unheard_tracks(catalog):
    """Thirty plays cannot pin down theta in 16 dimensions, but its predictions should be good."""
    rng = np.random.default_rng(0)
    batch = SessionBatch.start(np.zeros((1, 16)), np.array([12]), 1)
    tracks = rng.integers(0, 400, 30)
    affinity = catalog.embeddings @ catalog.embeddings[7]
    batch.tracks[0] = tracks
    batch.feedback[0] = np.where(affinity[tracks] > 0.2, Feedback.LIKE, Feedback.DISLIKE)
    mean, covariance = BeliefModel(prior_precision=0.1).posterior(catalog, batch)
    unheard = np.setdiff1d(np.arange(400), tracks)
    predicted = catalog.embeddings[unheard] @ mean[0]
    assert np.corrcoef(predicted, affinity[unheard])[0, 1] > 0.6
    assert np.linalg.eigvalsh(covariance[0]).min() > 0


def test_bandit_novelty_is_the_papers_formula_for_an_exact_repeat(catalog):
    bandit = BayesianBandit(catalog, recovery=4.0)
    batch = SessionBatch.start(np.zeros((1, 16)), np.array([12]), 1)
    batch.candidates[0, 0] = 9
    batch.push(np.array([9]), np.array([3]))
    assert bandit.novelty(batch)[0, 0] == pytest.approx(1 - np.exp(-1 / 4), abs=1e-5)


def test_bandit_does_not_tie_at_a_cold_start(catalog, sessions):
    scores = BayesianBandit(catalog).score(sessions)[0]
    assert scores.std() > 1e-3


def test_freshness_penalises_more_of_the_same(catalog):
    batch = SessionBatch.start(np.zeros((1, 16)), np.array([12]), 2)
    batch.push(np.array([0]), np.array([4]))
    batch.candidates[0] = [catalog.neighbours[0, 0], catalog.neighbours[0, 55]]
    assert ContentAgent(catalog).act(batch)[0] == 0
    assert ContentAgent(catalog, freshness=2.0).act(batch)[0] == 1


def _batch(catalog, quick, gamma=0.9):
    env = SessionEnv(catalog, quick, num_envs=16, seed=0)
    buffer = ReplayBuffer(1000, 16, gamma=gamma)
    for _ in range(20):
        before = env.sessions
        positions = np.random.default_rng(0).integers(0, 12, 16)
        buffer.add(before, positions, env.step(positions))
    return buffer.sample(128)


@pytest.mark.parametrize("name", ["dqn", "cql"])
def test_value_learning_fits_a_fixed_batch(name, catalog, quick):
    config = AgentConfig(network=SMALL, learning_rate=3e-3, gamma=0.0, cql_alpha=0.01)
    agent = create_learner(name, catalog, config)
    batch = _batch(catalog, quick, gamma=0.0)
    losses = [agent.learn(batch)[0]["loss"] for _ in range(150)]
    assert losses[-1] < 0.5 * losses[0]


def test_terminal_states_are_not_bootstrapped(catalog, quick):
    agent = DQNAgent(catalog, AgentConfig(network=SMALL))
    batch = _batch(catalog, quick)
    batch.bootstrap[:] = 0
    assert np.allclose(agent._targets(batch).numpy(), batch.returns)


def test_cql_values_unseen_actions_below_logged_ones(catalog, quick):
    batch = _batch(catalog, quick, gamma=0.0)
    gap = {}
    for alpha in (0.0, 1.0):
        config = AgentConfig(network=SMALL, learning_rate=3e-3, cql_alpha=alpha)
        torch.manual_seed(0)
        agent = CQLAgent(catalog, config)
        for _ in range(100):
            agent.learn(batch)
        scores = agent.score(batch.sessions)
        chosen = np.take_along_axis(scores, batch.positions[:, None], 1)[:, 0]
        gap[alpha] = (chosen - scores.mean(1)).mean()
    assert gap[1.0] > gap[0.0] + 0.2


def test_belief_can_be_switched_off(catalog, sessions):
    _, with_belief = Featurizer(catalog)(sessions)
    _, without = Featurizer(catalog, belief=False)(sessions)
    assert with_belief[1, :, -2:].any() and not without[..., -2:].any()
    assert torch.equal(with_belief[..., :-2], without[..., :-2])
