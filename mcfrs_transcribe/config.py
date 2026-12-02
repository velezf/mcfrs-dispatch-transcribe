"""Matching settings, read from the environment. `config/match.env.example` documents them.

- `MATCH_MODEL`: the Claude model that extracts the fields (ADR 0005). Unset or blank
  means `DEFAULT_MODEL`; the example file states the same value (a test keeps them equal).
- `MATCH_TALKGROUPS`: path to the talkgroup table (`mcfrs-scanner/config/mcfrs.tsv` as
  installed on the Pi). Required; there is no default path in code.
- `ANTHROPIC_API_KEY` is read by the Anthropic SDK itself, not here (key custody:
  ADR 0005 decision 4).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "claude-haiku-5-5"


class ConfigError(Exception):
    """A required setting is missing or invalid."""


@dataclass(frozen=True)
class MatchConfig:
    model: str
    talkgroups_path: Path

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> MatchConfig:
        talkgroups = environ.get("MATCH_TALKGROUPS", "").strip()
        if not talkgroups:
            raise ConfigError("MATCH_TALKGROUPS is not set (path to the talkgroup table)")
        model = environ.get("MATCH_MODEL", "").strip() or DEFAULT_MODEL
        return cls(model=model, talkgroups_path=Path(talkgroups))
