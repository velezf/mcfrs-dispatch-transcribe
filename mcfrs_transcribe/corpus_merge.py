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

`--batch submit` sends the same requests as one Message Batch instead: half the price, and
the answers come within a day, most within an hour. It records the batch under
`<corpus>/merge-batches/` (private, like the labels). `--batch collect` fetches every
finished batch and writes the drafts; a request that failed or expired gets no label, so
the next submit sends it again. Anthropic keeps a batch's results for 29 days.

`--only FILE` merges the clips the file names and no other, one ID per line; with `--force`
they are merged again though they have a label, and the new draft is the silver in force
(a gold label still stands above it). This is how chosen calls get a plain merge back, for
example held-out calls whose draft was made another way (ADR 0015 action 15). Names the
manifest lacks are counted, not an error.

`--fine-tuned NAME --splits FILE` is the second merge (the roadmap's section 4, "Machine
help before a person's"). It takes no new call: it merges again, once, each draft on a
training day that has not passed its checks, giving the merge the transcript of the
fine-tuned model in `runs/NAME/` (`bakeoff/shadow.py`) beside the engines' and saying which
one it is. The new draft is a silver with `checks: false` and `route: fine-tuned:NAME`
(`bakeoff/labels.py`), because it is partly the output of the model that is later trained
on it; the model's transcript is stored with the others. Never a held-out day: a call on a
test or dev day of the splits file, or whose day cannot be read, is counted and left alone.
A call with no draft waits for the plain merge, and a draft the model has not transcribed
waits for it. The plain merge of new calls never reads the model's transcript (Frank,
2026-12-23). Measure a new model's second merge on gold before its drafts are trusted
(`mcfrs_transcribe/merge_trial.py`).
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import sys
import zoneinfo
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from bakeoff import corpus as bakeoff_corpus
from bakeoff import dataset
from bakeoff import labels
from mcfrs_transcribe import merge as merge_mod
from mcfrs_transcribe.match import Outcome, attempt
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
    pending_batches: int = 0                           # collect: batches still running
    failed: int = 0                                    # collect: requests that errored, expired or were canceled
    unknown: int = 0                                   # collect: results the batch record does not list
    not_in_corpus: int = 0                             # names in the --only list that the manifest lacks
    held_out: int = 0                                  # second merge: calls on a held-out day, left alone
    no_draft: int = 0                                  # second merge: calls the plain merge has not drafted


@dataclass
class BatchSubmit:
    submitted: int = 0
    written: int = 0                                   # no-speech labels, written without a request
    skipped: int = 0                                   # already labeled
    waiting: int = 0                                   # no engine transcript yet
    in_batch: int = 0                                  # already in a batch not yet collected
    not_in_corpus: int = 0                             # names in the --only list that the manifest lacks
    held_out: int = 0                                  # second merge: calls on a held-out day, left alone
    no_draft: int = 0                                  # second merge: calls the plain merge has not drafted
    batch_id: str | None = None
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


def _not_in(clips: Sequence[Mapping], only: Collection[str] | None) -> int:
    """How many of the names in `only` are no clip of the manifest."""
    return 0 if only is None else len(set(only) - {c["id"] for c in clips})


def names_in(path: Path) -> set[str]:
    """The clip IDs a `--only` file names, one per line; empty lines and lines starting with #
    are passed over."""
    return {line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")}


def route_of(fine_tuned: str) -> str:
    """The route a second merge with this engine's transcript records (`bakeoff/labels.py`)."""
    return "fine-tuned:" + fine_tuned


def _held_out_days(fine_tuned: str | None, splits: Mapping | None) -> frozenset[str]:
    if fine_tuned is None:
        return frozenset()
    if splits is None:
        raise ValueError("the second merge needs the splits: it never touches a held-out day")
    checked = dataset.load_splits_value(dict(splits))
    return frozenset(checked["test"]) | frozenset(checked["dev"])


def _second(corpus_dir: Path, clip: Mapping, engines: Sequence[str], fine_tuned: str,
            held_out: Collection[str]) -> tuple[str, dict[str, str]]:
    """Whether a clip gets the second merge: ("merge", its transcripts, the model's among
    them), or the counter that says why not: held_out, no_draft, skipped (a gold, a draft
    that passed, or one already merged this way) or waiting (no transcript from the model)."""
    try:
        day = dataset.shift_day(clip["start"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return "held_out", {}                          # a day that cannot be read is not known to be a training day
    if day in held_out:
        return "held_out", {}
    cur = labels.current(corpus_dir, clip["id"])
    if cur is None:
        return "no_draft", {}
    if cur.get("tier") != "silver" or cur.get("checks") is not False \
            or route_of(fine_tuned) in labels.routes(corpus_dir, clip["id"]):
        return "skipped", {}
    transcripts = _engine_transcripts(corpus_dir, clip["id"], [*engines, fine_tuned])
    if not transcripts.get(fine_tuned, "").strip():
        return "waiting", {}
    return "merge", transcripts


def merge_corpus(corpus_dir: Path, engines: Sequence[str],
                 merge: Callable[[Mapping[str, str], str | None, str | None], MergeResult],
                 force: bool = False, limit: int | None = None, only: Collection[str] | None = None,
                 fine_tuned: str | None = None, splits: Mapping | None = None) -> Summary:
    """Merge every unlabeled clip; `merge(transcripts, talkgroup tag, ended_at)` is the
    merging step. With `only`, the clips it names and no other. With `fine_tuned` (and
    `splits`), the second merge instead: the module's docstring states it."""
    corpus_dir = Path(corpus_dir)
    summary = Summary()
    calls = 0
    held_out = _held_out_days(fine_tuned, splits)
    route = None if fine_tuned is None else route_of(fine_tuned)
    clips = bakeoff_corpus.load_manifest(corpus_dir)
    summary.not_in_corpus = _not_in(clips, only)
    for clip in clips:
        cid = clip["id"]
        if only is not None and cid not in only:
            continue
        if fine_tuned is not None:
            what, transcripts = _second(corpus_dir, clip, engines, fine_tuned, held_out)
            if what != "merge":
                setattr(summary, what, getattr(summary, what) + 1)
                continue
        else:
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
        for key in TOKEN_KEYS:
            summary.tokens[key] += getattr(result.usage, key)
        if result.outcome is Outcome.OK:
            _store(corpus_dir, cid, transcripts, result.text, result.model, route=route)
            summary.written += 1
        elif result.outcome in STOPPING:
            summary.stopped, summary.error = result.outcome, result.error
            break
    return summary


# --- the batch interface -------------------------------------------------------------------

BATCHES = "merge-batches"       # <corpus>/merge-batches/<batch id>.json, one record per batch sent
TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _batch_records(corpus_dir: Path) -> list[tuple[Path, dict]]:
    return [(path, json.loads(path.read_text())) for path in sorted((corpus_dir / BATCHES).glob("*.json"))]


def _write_private(path: Path, record: dict) -> None:
    """Whole or not at all, 0640 in a 0750 folder: the record holds real transcripts."""
    path.parent.mkdir(mode=0o750, parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o640), "w") as f:
        json.dump(record, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _label_count(corpus_dir: Path, clip_id: str) -> int:
    """How many label revisions a clip has. Labels are only ever appended, so a count taken
    at submit that still holds at collect means nobody labeled the clip in between."""
    return sum(1 for revision in labels.history(corpus_dir, clip_id) if revision.get("kind") == "label")


def _store(corpus_dir: Path, clip_id: str, transcripts: Mapping[str, str], text: str, model: str,
           route: str | None = None) -> None:
    stored = labels.transcripts(corpus_dir, clip_id)
    for engine, transcript in transcripts.items():
        if stored.get(engine) != transcript:
            labels.add_transcript(corpus_dir, clip_id, engine, transcript)
    labels.add_label(corpus_dir, clip_id, text, tier="silver", model=model, checks=False,
                     fields={} if text else {"no_speech": True}, route=route)


def submit_batch(corpus_dir: Path, engines: Sequence[str], client, model: str = DEFAULT_MERGE_MODEL,
                 force: bool = False, limit: int | None = None, only: Collection[str] | None = None,
                 fine_tuned: str | None = None, splits: Mapping | None = None) -> BatchSubmit:
    """Send every clip `merge_corpus` would merge as one Message Batch and record it. A clip
    already in a batch that has not been collected is left alone; a clip where every engine
    wrote nothing is labeled no speech here, as the live merge does, and not sent. Each
    request is recorded with the number of labels its clip had, so collect can tell a clip
    that was labeled while the batch ran (left alone) from one merged again with `force`.
    With `fine_tuned` (and `splits`) the batch is the second merge, and each request is
    recorded with its route so that collect writes it with the draft."""
    corpus_dir = Path(corpus_dir)
    out = BatchSubmit()
    held_out = _held_out_days(fine_tuned, splits)
    route = None if fine_tuned is None else route_of(fine_tuned)
    busy = {entry["clip"] for _, record in _batch_records(corpus_dir) if record["collected"] is None
            for entry in record["requests"].values()}
    requests, entries = [], {}
    clips = bakeoff_corpus.load_manifest(corpus_dir)
    out.not_in_corpus = _not_in(clips, only)
    for clip in clips:
        cid = clip["id"]
        if only is not None and cid not in only:
            continue
        if fine_tuned is not None:
            if cid in busy:
                out.in_batch += 1
                continue
            what, transcripts = _second(corpus_dir, clip, engines, fine_tuned, held_out)
            if what != "merge":
                setattr(out, what, getattr(out, what) + 1)
                continue
        else:
            if labels.current(corpus_dir, cid) is not None and not force:
                out.skipped += 1
                continue
            if cid in busy:
                out.in_batch += 1
                continue
            transcripts = _engine_transcripts(corpus_dir, cid, engines)
            if not transcripts:
                out.waiting += 1
                continue
        params = merge_mod.batch_params(transcripts, talkgroup_name=clip.get("tag"), ended_at=ended_at(clip), model=model,
                                        fine_tuned=fine_tuned)
        if params is None:
            _store(corpus_dir, cid, transcripts, "", model)
            out.written += 1
            continue
        if limit is not None and len(requests) >= limit:
            break
        custom_id = f"c{len(requests):06d}"            # clip IDs may hold characters the API's IDs may not
        requests.append({"custom_id": custom_id, "params": params})
        entries[custom_id] = {"clip": cid, "transcripts": transcripts, "labels": _label_count(corpus_dir, cid),
                              **({} if route is None else {"route": route})}
    if not requests:
        return out
    batch, outcome, error = attempt(lambda: client.messages.batches.create(requests=requests))
    if batch is None:
        out.stopped, out.error = outcome, error
        return out
    _write_private(corpus_dir / BATCHES / f"{batch.id}.json",
                   {"format": 1, "batch": batch.id, "model": model, "submitted": _now(), "collected": None,
                    "requests": entries})
    out.submitted, out.batch_id = len(requests), batch.id
    return out


def collect_batches(corpus_dir: Path, client) -> Summary:
    """Fetch every recorded batch that has finished and write its drafts. A batch still
    running, or one the API could not be asked about, stays for the next collect."""
    corpus_dir = Path(corpus_dir)
    summary = Summary()
    for path, record in _batch_records(corpus_dir):
        if record["collected"] is not None:
            continue
        batch, outcome, error = attempt(lambda: client.messages.batches.retrieve(record["batch"]))
        if batch is not None and batch.processing_status != "ended":
            summary.pending_batches += 1
            continue
        results = None
        if batch is not None:
            results, outcome, error = attempt(lambda: list(client.messages.batches.results(record["batch"])))
        if results is None:
            summary.outcomes[outcome] += 1
            if outcome in STOPPING:
                summary.stopped, summary.error = outcome, error
                break
            continue
        for item in results:
            entry = record["requests"].get(item.custom_id)
            if entry is None:
                summary.unknown += 1
            elif item.result.type != "succeeded":
                summary.failed += 1
            else:
                result = merge_mod.result_of(item.result.message, record["model"])
                summary.outcomes[result.outcome] += 1
                for key in TOKEN_KEYS:
                    summary.tokens[key] += getattr(result.usage, key)
                if result.outcome is not Outcome.OK:
                    continue
                if _label_count(corpus_dir, entry["clip"]) != entry.get("labels", 0):
                    summary.skipped += 1                   # labeled while the batch ran: that label stands
                    continue
                _store(corpus_dir, entry["clip"], entry["transcripts"], result.text, result.model,
                       route=entry.get("route"))
                summary.written += 1
        _write_private(path, {**record, "collected": _now()})
    return summary


def _client():
    from mcfrs_transcribe.match import make_client

    return make_client()


def _merger(model: str, fine_tuned: str | None = None) -> Callable[[Mapping[str, str], str | None, str | None], MergeResult]:
    from mcfrs_transcribe.match import make_client
    from mcfrs_transcribe.merge import merge_transcripts

    client = make_client()
    return lambda transcripts, tag, clock: merge_transcripts(
        transcripts, client=client, talkgroup_name=tag, ended_at=clock, model=model, fine_tuned=fine_tuned)


def _second_said(fine_tuned: str | None, counts) -> str:
    return "" if fine_tuned is None else (f"; second merge with {fine_tuned}: held-out {counts.held_out}, "
                                          f"without a draft {counts.no_draft}")


def _named(only: Collection[str] | None, not_in_corpus: int) -> str:
    return "" if only is None else f"; the list named {len(only)}, not in the corpus {not_in_corpus}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", required=True, type=Path, help="the labeling corpus, e.g. corpus/label")
    ap.add_argument("--engine", action="append", help="an engine whose runs/<engine>/ to read (repeatable)")
    ap.add_argument("--batch", choices=("submit", "collect"),
                    help="use the batch interface: send the waiting clips as one batch, or fetch finished batches")
    ap.add_argument("--force", action="store_true", help="merge again even where a clip has a label")
    ap.add_argument("--limit", type=int, help="stop after this many API calls")
    ap.add_argument("--only", type=Path, metavar="FILE",
                    help="merge the clips this file names and no other, one ID per line; with --force, again")
    ap.add_argument("--fine-tuned", metavar="NAME",
                    help="the second merge: merge again each training-day draft that has not passed its checks, "
                         "with the fine-tuned model's transcript in runs/NAME/ beside the engines'; needs --splits")
    ap.add_argument("--splits", type=Path, metavar="FILE",
                    help="config/splits.json: its test and dev days are never given the second merge")
    a = ap.parse_args(argv)
    if a.batch != "collect" and not a.engine:
        ap.error("--engine is required (except with --batch collect)")
    splits = None
    if a.fine_tuned is not None:
        if a.splits is None:
            ap.error("--fine-tuned needs --splits: the second merge never touches a held-out day")
        if a.force:
            ap.error("--fine-tuned takes no --force: it merges a draft once, and only one that has not passed")
        if a.fine_tuned in (a.engine or ()):
            ap.error("--fine-tuned names the model's run folder; do not give it as an --engine too")
        try:
            splits = dataset.load_splits(a.splits)
        except dataset.DatasetError as e:
            print(f"corpus_merge: {e}", file=sys.stderr)
            return 2
    only = None
    if a.only is not None:
        try:
            only = names_in(a.only)
        except OSError as e:
            print(f"corpus_merge: --only {a.only} cannot be read: {e}", file=sys.stderr)
            return 2
        if not only:
            print(f"corpus_merge: --only {a.only} names no clip", file=sys.stderr)
            return 2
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
        if a.batch == "submit":
            b = submit_batch(a.corpus, a.engine, _client(), model=model, force=a.force, limit=a.limit, only=only,
                             fine_tuned=a.fine_tuned, splits=splits)
            stopped = f"; stopped: {b.stopped} ({b.error})" if b.stopped else ""
            print(f"corpus_merge: model {model}; batch {b.batch_id or 'none'}: submitted {b.submitted}, "
                  f"no speech {b.written}, skipped {b.skipped}, waiting {b.waiting}, in a batch {b.in_batch}"
                  f"{_second_said(a.fine_tuned, b)}{_named(only, b.not_in_corpus)}{stopped}")
            return 2 if b.stopped else 0
        if a.batch == "collect":
            s = collect_batches(a.corpus, _client())
        elif a.fine_tuned is not None:
            s = merge_corpus(a.corpus, a.engine, _merger(model, fine_tuned=a.fine_tuned), limit=a.limit, only=only,
                             fine_tuned=a.fine_tuned, splits=splits)
        else:
            s = merge_corpus(a.corpus, a.engine, _merger(model), force=a.force, limit=a.limit, only=only)
    except (bakeoff_corpus.SelectionError, labels.LabelError) as e:
        print(f"corpus_merge: {e}", file=sys.stderr)
        return 2
    finally:
        os.umask(old_umask)
    outcomes = dict(sorted((str(k), v) for k, v in s.outcomes.items()))
    stopped = f"; stopped: {s.stopped} ({s.error})" if s.stopped else ""
    batches = (f", batches still running {s.pending_batches}, requests failed {s.failed}, unknown {s.unknown}"
               if a.batch else "")
    print(f"corpus_merge: model {model}; written {s.written}, skipped {s.skipped}, waiting {s.waiting}, "
          f"outcomes {outcomes}, tokens {dict(s.tokens)}{batches}"
          f"{_second_said(None if a.batch else a.fine_tuned, s)}{_named(only, s.not_in_corpus)}{stopped}")
    if s.stopped:
        return 2
    return 1 if s.failed or any(k is not Outcome.OK for k in s.outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
