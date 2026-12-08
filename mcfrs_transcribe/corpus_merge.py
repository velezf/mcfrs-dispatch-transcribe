"""Corpus glue for merging: each clip's engine transcripts and their merged best guess
become label records (`bakeoff/labels.py`), the guess as a silver label.

For every clip in the manifest without a label yet, this reads `runs/<engine>/<clip>.txt`
for the engines named, stores each transcript unchanged, asks Claude for one best guess
(`mcfrs_transcribe/merge.py`, which is also told the local hour and minute the transmission
ended, so a time of day can be told from a box area) and stores it with `checks: false`: nothing has vouched for it,
so the dataset build never trains on it; it is the draft the correction page opens with.

- A clip no named engine has transcribed waits for a later run.
- Transient API trouble writes no label, so a re-run retries; a key or request error stops
  the run at once.
- It prints counts and token totals, never a transcript.

    uv run python -m mcfrs_transcribe.corpus_merge --corpus corpus/label --engine <name> [--engine ...]

with `ANTHROPIC_API_KEY` and optionally `MERGE_MODEL` in the environment
(`config/match.env.example`).
"""

from __future__ import annotations

import argparse
import collections
import datetime
import os
import sys
import zoneinfo
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from bakeoff import corpus as bakeoff_corpus
from bakeoff import dataset
from bakeoff import labels
from mcfrs_transcribe.match import Outcome
from mcfrs_transcribe.merge import DEFAULT_MERGE_MODEL, MergeResult

STOPPING = (Outcome.AUTH_FAILED, Outcome.REJECTED)     # retrying the next clip cannot help


@dataclass
class Summary:
    written: int = 0
    skipped: int = 0                                   # already labeled
    waiting: int = 0                                   # no engine transcript yet
    outcomes: collections.Counter = field(default_factory=collections.Counter)
    tokens: collections.Counter = field(default_factory=collections.Counter)
    stopped: Outcome | None = None
    error: str = ""


def _engine_transcripts(corpus_dir: Path, clip_id: str, engines: Sequence[str]) -> dict[str, str]:
    found = {}
    for engine in engines:
        try:
            found[engine] = (corpus_dir / "runs" / engine / (clip_id + ".txt")).read_text().strip()
        except FileNotFoundError:
            continue
    return found


def ended_at(clip: Mapping) -> str | None:
    """The local hour and minute the transmission ended, "HH:MM", from the manifest's `end`
    (or `start` plus `duration_s`); None when the manifest does not say."""
    def utc(value):
        return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    try:
        if clip.get("end"):
            end = utc(clip["end"])
        else:
            end = utc(clip["start"]) + datetime.timedelta(seconds=float(clip["duration_s"]))
        return end.astimezone(zoneinfo.ZoneInfo(dataset.TIMEZONE)).strftime("%H:%M")
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def merge_corpus(corpus_dir: Path, engines: Sequence[str],
                 merge: Callable[[Mapping[str, str], str | None, str | None], MergeResult],
                 force: bool = False, limit: int | None = None) -> Summary:
    """Merge every unlabeled clip; `merge(transcripts, talkgroup tag, ended_at)` is the
    merging step."""
    corpus_dir = Path(corpus_dir)
    summary = Summary()
    calls = 0
    for clip in bakeoff_corpus.load_manifest(corpus_dir):
        cid = clip["id"]
        if labels.current(corpus_dir, cid) is not None and not force:
            summary.skipped += 1
            continue
        transcripts = _engine_transcripts(corpus_dir, cid, engines)
        if not transcripts:
            summary.waiting += 1
            continue
        if limit is not None and calls >= limit:
            break
        calls += 1
        result = merge(transcripts, clip.get("tag"), ended_at(clip))
        summary.outcomes[result.outcome] += 1
        for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
            summary.tokens[key] += getattr(result.usage, key)
        if result.outcome is Outcome.OK:
            stored = labels.transcripts(corpus_dir, cid)
            for engine, text in transcripts.items():
                if stored.get(engine) != text:
                    labels.add_transcript(corpus_dir, cid, engine, text)
            labels.add_label(corpus_dir, cid, result.text, tier="silver", model=result.model, checks=False,
                             fields={} if result.text else {"no_speech": True})
            summary.written += 1
        elif result.outcome in STOPPING:
            summary.stopped, summary.error = result.outcome, result.error
            break
    return summary


def _merger(model: str) -> Callable[[Mapping[str, str], str | None, str | None], MergeResult]:
    from mcfrs_transcribe.match import make_client
    from mcfrs_transcribe.merge import merge_transcripts

    client = make_client()
    return lambda transcripts, tag, clock: merge_transcripts(
        transcripts, client=client, talkgroup_name=tag, ended_at=clock, model=model)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", required=True, type=Path, help="the labeling corpus, e.g. corpus/label")
    ap.add_argument("--engine", action="append", required=True, help="an engine whose runs/<engine>/ to read (repeatable)")
    ap.add_argument("--force", action="store_true", help="merge again even where a clip has a label")
    ap.add_argument("--limit", type=int, help="stop after this many API calls")
    a = ap.parse_args(argv)
    try:
        bakeoff_corpus.check_private(a.corpus)
    except bakeoff_corpus.PrivacyError as e:
        print(f"corpus_merge: {e}", file=sys.stderr)
        return 2
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("corpus_merge: ANTHROPIC_API_KEY is not set (config/match.env.example)", file=sys.stderr)
        return 2
    model = os.environ.get("MERGE_MODEL", "").strip() or DEFAULT_MERGE_MODEL
    old_umask = os.umask(0o027)
    try:
        s = merge_corpus(a.corpus, a.engine, _merger(model), force=a.force, limit=a.limit)
    except (bakeoff_corpus.SelectionError, labels.LabelError) as e:
        print(f"corpus_merge: {e}", file=sys.stderr)
        return 2
    finally:
        os.umask(old_umask)
    outcomes = dict(sorted((str(k), v) for k, v in s.outcomes.items()))
    stopped = f"; stopped: {s.stopped} ({s.error})" if s.stopped else ""
    print(f"corpus_merge: model {model}; written {s.written}, skipped {s.skipped}, waiting {s.waiting}, "
          f"outcomes {outcomes}, tokens {dict(s.tokens)}{stopped}")
    if s.stopped:
        return 2
    return 1 if any(k is not Outcome.OK for k in s.outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
