"""Merging engine transcripts into one best guess (ADR 0009 decision 4)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mcfrs_transcribe.match import Outcome, Usage

DEFAULT_MERGE_MODEL = "claude-opus-5-5"
STYLE_GUIDE = Path(__file__).resolve().parent.parent / "docs" / "transcript-style.md"
SYSTEM_PROMPT = ""


@dataclass(frozen=True)
class MergeResult:
    outcome: Outcome
    model: str
    text: str = ""
    usage: Usage = Usage()
    error: str = ""


def merge_transcripts(transcripts, *, client, talkgroup_name=None, model=DEFAULT_MERGE_MODEL):
    raise NotImplementedError
