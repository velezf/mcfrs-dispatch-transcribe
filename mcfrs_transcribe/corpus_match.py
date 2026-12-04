"""Bake-off glue: match every transcript in a corpus and write `<clip>.fields.json` beside it.

ADR 0001 scores fields after matching, on the reference transcript and on each engine's
(ADR 0005, Consequences). This walks a corpus that `python3 -m bakeoff select` and `run`
left (`bakeoff/README.md`), and writes each result in the shape `bakeoff/fields.py` reads:

    units      the parser's normalised designator; unknown types stay unmatched
    call type  the county's incident type (mcfrs-api's incident_type), so two wordings of one
               incident type compare equal; unmatched keeps the normalised words
    address    never matched: nothing geocodes yet (ADR 0001 needs the address point), so
               the scorer leaves it unscored instead of comparing free text

Only the transcript text and the manifest's talkgroup reach the matcher. An empty engine
transcript is written as "nothing said" without an API call; an empty reference is one
Frank left out and is skipped. Transient API trouble writes nothing, so a re-run retries;
a key or request error stops the run at once. Run from a checkout (it imports `bakeoff`):

    uv run python -m mcfrs_transcribe.corpus_match [--corpus corpus] [--force]

with the matching settings in the environment (`config/match.env.example`).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from bakeoff import corpus as bakeoff_corpus
from mcfrs_transcribe.match import Check, MatchResult, Outcome, Transcript

TEMPLATE_FIELDS = ("cross_street", "level", "assigned_talkgroup", "box_area", "time")
NOTHING_SAID = {"units": [], "call_type": None, "address": None, **dict.fromkeys(TEMPLATE_FIELDS)}
STOPPING = (Outcome.AUTH_FAILED, Outcome.REJECTED)     # retrying the next transcript cannot help


@dataclass
class Summary:
    written: int = 0
    skipped: int = 0                                   # empty references, or already matched
    outcomes: collections.Counter = field(default_factory=collections.Counter)
    stopped: Outcome | None = None                     # the outcome that ended the run early
    error: str = ""


def fields_document(result: MatchResult) -> dict:
    """One OK match result as the bake-off's matched-fields document."""
    units = [{"matched": u.check is Check.MATCHED,
              "value": u.parsed.unit if u.check is Check.MATCHED else u.designator}
             for u in result.units]
    call_type = None
    if result.call_type is not None:
        ct = result.call_type
        call_type = {"matched": ct.check is Check.MATCHED, "value": ct.normalized}   # the county's wording when matched
    address = None if result.address is None else {"matched": False, "value": result.address.normalized}
    doc = {"units": units, "call_type": call_type, "address": address}
    for name in TEMPLATE_FIELDS:      # ignored by the scorer; kept for the plausibility checks
        f = getattr(result, name)
        doc[name] = None if f is None else {"matched": f.check is Check.MATCHED, "value": f.normalized}
    return doc


def _write(path: Path, doc: dict) -> None:
    """Atomically, created 0640 (the fields come from real calls; a stricter umask still wins)."""
    tmp = path.with_name("." + path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o640)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, path)


def _transcripts(corpus_dir: Path, clip_id: str):
    """(path, is_reference) for the clip's reference and every engine's transcript."""
    yield corpus_dir / "refs" / (clip_id + ".txt"), True
    runs = corpus_dir / "runs"
    if runs.is_dir():
        for engine in sorted(p for p in runs.iterdir() if p.is_dir()):
            yield engine / (clip_id + ".txt"), False


def match_corpus(corpus_dir: Path, match: Callable[[str, int], MatchResult], force: bool = False) -> Summary:
    """Match every transcript in the corpus; `match(text, tgid)` is the matching step."""
    corpus_dir = Path(corpus_dir)
    summary = Summary()
    for clip in bakeoff_corpus.load_manifest(corpus_dir):
        for path, is_reference in _transcripts(corpus_dir, clip["id"]):
            if not path.exists():
                continue
            out = path.with_name(clip["id"] + ".fields.json")
            text = path.read_text().strip()
            if (is_reference and not text) or (out.exists() and not force):
                summary.skipped += 1
                continue
            if not text:
                _write(out, NOTHING_SAID)
                summary.written += 1
                continue
            result = match(text, clip["tgid"])
            summary.outcomes[result.outcome] += 1
            if result.outcome is Outcome.OK:
                _write(out, fields_document(result))
                summary.written += 1
            elif result.outcome in STOPPING:
                summary.stopped, summary.error = result.outcome, result.error
                return summary
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", default="corpus", type=Path, help="corpus directory (default: corpus)")
    ap.add_argument("--force", action="store_true", help="match again even where a fields file exists")
    a = ap.parse_args(argv)

    from mcfrs_transcribe.config import ConfigError, MatchConfig
    from mcfrs_transcribe.match import make_client, match_transcript
    from mcfrs_transcribe.talkgroups import read_talkgroups

    try:
        cfg = MatchConfig.from_env(os.environ)
        talkgroups = read_talkgroups(cfg.talkgroups_path)
        bakeoff_corpus.check_private(a.corpus)
    except (ConfigError, OSError, bakeoff_corpus.SelectionError, bakeoff_corpus.PrivacyError) as e:
        print(f"corpus_match: {e}", file=sys.stderr)
        return 2
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("corpus_match: ANTHROPIC_API_KEY is not set (config/match.env.example)", file=sys.stderr)
        return 2
    client = make_client()

    def match(text: str, tgid: int) -> MatchResult:
        return match_transcript(Transcript(text=text, tgid=tgid), client=client, talkgroups=talkgroups,
                                model=cfg.model)

    s = match_corpus(a.corpus, match, force=a.force)
    outcomes = dict(sorted((str(k), v) for k, v in s.outcomes.items()))
    stopped = f"; stopped: {s.stopped} ({s.error})" if s.stopped else ""
    print(f"corpus_match: written {s.written}, skipped {s.skipped}, outcomes {outcomes}{stopped}")
    if s.stopped:
        return 2
    return 1 if any(k is not Outcome.OK for k in s.outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
