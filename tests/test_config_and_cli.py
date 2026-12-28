import json

import pytest
from typer.testing import CliRunner

from musiq import paths
from musiq.cli import app
from musiq.config import Config

runner = CliRunner()


@pytest.mark.parametrize("path", sorted(paths.CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_shipped_configs_are_valid_and_match_their_name(path):
    assert Config.load(path).training.algorithm == path.stem


def test_unknown_options_are_an_error(tmp_path):
    """The original config silently dropped a whole misplaced section."""
    path = tmp_path / "typo.yaml"
    path.write_text("agent:\n  gama: 0.5\n")
    with pytest.raises(ValueError, match="gama"):
        Config.load(path)


def test_overrides():
    config = Config().override(["agent.gamma=0.5", "agent.network.hidden=64"])
    assert config.agent.gamma == 0.5 and config.agent.network.hidden == 64
    for bad in ("agent.nope=1", "agent.gamma", "nope.gamma=1"):
        with pytest.raises(ValueError, match="Cannot apply"):
            Config().override([bad])


def test_config_round_trips(tmp_path):
    config = Config().override(["training.seed=9"])
    config.dump(tmp_path / "c.yaml")
    assert Config.load(tmp_path / "c.yaml") == config


def test_train_then_evaluate_from_the_command_line(tmp_path):
    small = ["training.steps=640", "training.eval_every=640", "training.eval_sessions=20",
             "agent.network.hidden=8", "agent.network.state_dim=8"]  # fmt: skip
    flags = [part for option in small for part in ("--set", option)]
    result = runner.invoke(
        app, ["train", str(paths.CONFIGS / "ppo.yaml"), *flags, "--output", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    assert json.loads((tmp_path / "history.json").read_text())[0]["step"] == 0
    result = runner.invoke(
        app, ["evaluate", "random", str(tmp_path / "model.pt"), "--sessions", "60"]
    )
    assert result.exit_code == 0 and "random" in result.output


def test_mistakes_get_a_message_not_a_traceback():
    for command in (["evaluate", "no-such-agent"], ["train", "no-such-file.yaml"],
                    ["data", "info", "--catalog", "no-such.csv"]):  # fmt: skip
        result = runner.invoke(app, command)
        assert result.exit_code == 1 and "Error:" in result.output


def test_terminal_session_uses_the_listeners_answers():
    """The original interactive mode asked for a reaction and then ignored it."""
    result = runner.invoke(app, ["listen", "--agent", "bandit"], input="l\nx\ns\nq\n")
    assert result.exit_code == 0, result.output
    assert "Use one of" in result.output
    assert "2 tracks, total reward +0.6" in result.output
