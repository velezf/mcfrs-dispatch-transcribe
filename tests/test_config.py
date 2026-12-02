"""Matching settings come from the environment; `config/match.env.example` documents them."""

from pathlib import Path

import pytest

from mcfrs_transcribe.config import DEFAULT_MODEL, ConfigError, MatchConfig

EXAMPLE = Path(__file__).parent.parent / "config" / "match.env.example"


def read_env_file(path):
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    return values


def test_the_default_model_is_claude_haiku_5_5():
    # ADR 0005: Haiku extracts. A change of model is deliberate, so this pins it.
    assert DEFAULT_MODEL == "claude-haiku-5-5"


def test_model_and_talkgroups_path_come_from_the_environment():
    config = MatchConfig.from_env({"MATCH_MODEL": "claude-sonnet-5-5", "MATCH_TALKGROUPS": "/srv/tg.tsv"})

    assert config.model == "claude-sonnet-5-5"
    assert config.talkgroups_path == Path("/srv/tg.tsv")


def test_an_unset_or_blank_model_falls_back_to_the_default():
    assert MatchConfig.from_env({"MATCH_TALKGROUPS": "/srv/tg.tsv"}).model == DEFAULT_MODEL
    assert MatchConfig.from_env({"MATCH_MODEL": "  ", "MATCH_TALKGROUPS": "/srv/tg.tsv"}).model == DEFAULT_MODEL


def test_the_talkgroups_path_is_required():
    with pytest.raises(ConfigError, match="MATCH_TALKGROUPS"):
        MatchConfig.from_env({"MATCH_MODEL": "claude-haiku-5-5"})


def test_the_example_env_file_states_the_code_default_and_carries_no_key():
    # The model ID is written in two places (code default, example file); this keeps them equal.
    values = read_env_file(EXAMPLE)

    assert values["MATCH_MODEL"] == DEFAULT_MODEL
    assert values["MATCH_TALKGROUPS"]
    assert values["ANTHROPIC_API_KEY"] == ""
