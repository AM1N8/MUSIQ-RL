import numpy as np
import pytest
import torch

from musiq.agents.actor_critic import A2CAgent, Rollout
from musiq.agents.baselines import ContentAgent, OracleAgent, RandomAgent
from musiq.agents.registry import LEARNERS
from musiq.config import AgentConfig, NetworkConfig
from musiq.envs.music_env import Step
from musiq.envs.session import SessionBatch
from musiq.evaluation.evaluate import evaluate
from musiq.evaluation.metrics import bootstrap_interval, coverage, ndcg, session_diversity
from musiq.training.replay import ReplayBuffer
from musiq.training.trainer import train


def _fill(buffer: ReplayBuffer, rewards, left=(), truncated=()):
    """One environment whose state at time t is marked by hour = t."""
    for t, reward in enumerate(rewards):
        state = SessionBatch.start(np.zeros((1, 16)), np.array([t]), 4)
        outcome = SessionBatch.start(np.zeros((1, 16)), np.array([t + 100]), 4)
        buffer.add(state, np.array([0]), Step(
            np.array([0]), np.array([3]), np.array([reward], np.float32),
            np.array([t in left]), np.array([t in truncated]), outcome))  # fmt: skip


def _by_start(batch):
    return {
        int(s): (float(r), float(b), int(n))
        for s, r, b, n in zip(
            batch.sessions.hour, batch.returns, batch.bootstrap, batch.next_sessions.hour,
            strict=True,
        )
    }  # fmt: skip


def test_n_step_returns_stop_at_the_end_of_a_session():
    """The original buffer let returns run on into the next session."""
    buffer = ReplayBuffer(100, 1, gamma=0.5, n_step=3)
    _fill(buffer, [1, 1, 1, 10, 10, 10, 10], left={2}, truncated={5})
    found = _by_start(buffer.sample(500))
    assert found[0] == (1.75, 0.0, 102)  # listener left at t=2: no future
    assert found[1] == (1.5, 0.0, 102)
    assert found[2] == (1.0, 0.0, 102)
    assert found[3] == (17.5, 0.125, 105)  # cut off at t=5: the future still counts
    assert found[4] == (15.0, 0.25, 105)
    assert set(found) == {0, 1, 2, 3, 4}  # later starts lack a complete return


def test_buffer_overwrites_the_oldest_and_never_mixes_ends():
    buffer = ReplayBuffer(10, 1, gamma=1.0, n_step=2)
    _fill(buffer, range(25))
    found = _by_start(buffer.sample(500))
    assert set(found) == set(range(15, 24))
    assert all(total == 2 * start + 1 for start, (total, _, _) in found.items())


def test_prioritised_replay_prefers_surprises_and_corrects_for_it():
    buffer = ReplayBuffer(100, 1, gamma=0.9, prioritized=True)
    _fill(buffer, [0.0] * 50)
    everything = np.stack([np.arange(50), np.zeros(50, int)])
    errors = np.full(50, 0.01)
    errors[7] = 5.0
    buffer.update_priorities(everything, errors)
    batch = buffer.sample(2000)
    picked = batch.sessions.hour == 7
    assert picked.mean() > 0.2
    assert batch.weights[picked].max() < batch.weights[~picked].min()


def test_sampling_an_empty_buffer_is_an_error():
    with pytest.raises(ValueError, match="enough steps"):
        ReplayBuffer(100, 1, gamma=0.9, n_step=3).sample(4)


def test_advantages_respect_session_ends(catalog):
    config = AgentConfig(gamma=0.5, gae_lambda=1.0, network=NetworkConfig(hidden=8, state_dim=8))
    zeros = torch.zeros(4, 1)
    rollout = Rollout(
        states=zeros, items=zeros, positions=zeros, log_probs=zeros,
        rewards=torch.tensor([[1.0], [1.0], [1.0], [1.0]]),
        left=torch.tensor([[False], [True], [False], [False]]),
        ended=torch.tensor([[False], [True], [True], [False]]),  # third session was cut off
        values=zeros, next_values=torch.full((4, 1), 10.0),
    )  # fmt: skip
    advantage = A2CAgent(catalog, config).advantages(rollout)[:, 0].tolist()
    # Values are zero but next_values are not, so bootstrapping is visible: 1 + 0.5 * 10 = 6.
    assert advantage == [6.0 + 0.5 * 1.0, 1.0, 6.0, 6.0]


@pytest.mark.parametrize("algorithm", LEARNERS)
def test_every_algorithm_trains_end_to_end(algorithm, catalog, quick):
    config = quick.override([f"training.algorithm={algorithm}"])
    seen = []
    run = train(catalog, config, seen.append)
    assert run.agent.updates > 0
    assert seen == run.history and seen[0]["step"] == 0
    returns = [entry["return"] for entry in seen]
    # Offline, picking the best checkpoint would mean peeking at live listeners.
    assert run.best_return == (returns[-1] if algorithm == "cql" else max(returns))
    check = evaluate(run.agent, catalog, config, config.training.eval_sessions)
    assert check.summary()["return"] == pytest.approx(run.best_return)


def test_training_is_reproducible(catalog, quick):
    returns = [[h["return"] for h in train(catalog, quick).history] for _ in range(2)]
    assert returns[0] == returns[1]


def test_training_can_be_stopped(catalog, quick):
    run = train(catalog, quick, should_stop=lambda: True)
    assert run.stopped and run.history[-1]["step"] == 0


def test_ppo_learns_to_beat_simple_rules(catalog, quick):
    config = quick.override(
        ["training.algorithm=ppo", "training.steps=16000", "training.eval_every=8000",
         "training.num_envs=32", "training.eval_sessions=400", "agent.learning_rate=0.003",
         "agent.network.hidden=32", "agent.network.state_dim=16"]
    )  # fmt: skip
    learned = train(catalog, config).agent
    scores = {
        agent.name: evaluate(agent, catalog, config, 1500).returns.mean()
        for agent in (learned, RandomAgent(), ContentAgent(catalog), OracleAgent())
    }
    assert scores["ppo"] > scores["random"] + 0.3
    assert scores["ppo"] > scores["content"]
    assert scores["oracle"] > scores["ppo"]


# -- metrics


def test_ndcg_rewards_the_right_order():
    relevance = np.array([[3.0, 2.0, 1.0, 0.0]])
    assert ndcg(relevance, relevance)[0] == pytest.approx(1)
    assert ndcg(-relevance, relevance)[0] < 0.8


def test_diversity_ignores_padding():
    embeddings = np.eye(3)
    tracks = np.array([[0, 1, 2], [0, 0, 1], [0, 1, 1]])
    valid = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0]], bool)
    found = session_diversity(tracks, valid, embeddings)
    assert found[:2].tolist() == [1.0, 0.0] and np.isnan(found[2])


def test_coverage_and_interval():
    assert coverage(np.array([1, 1, 2]), 10) == 0.2
    low, high = bootstrap_interval(np.random.default_rng(0).normal(5, 1, 400))
    assert low < 5 < high and high - low < 0.3
