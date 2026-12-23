"""Measure the second merge on gold before its drafts are trusted (the roadmap's section 13,
item 4: "measure on gold before trusting it").

The second merge (`corpus_merge --fine-tuned`) gives the merge the fine-tuned model's
transcript beside the engines'. Whether that makes better drafts, and whether a draft that
then passes the free checks is right, is a question about one model and is asked again for
each new one. This module asks it without writing a label:

- **On dev gold only.** Each call on a dev day of the splits file whose label in force is a
  person's, with words, and which the model has transcribed. Never a test day. Never a
  training day: the model was trained on that gold, so its transcript there proves nothing.
- **Two arms, the same calls:** the plain merge of the engines' transcripts, and the merge
  with the model's transcript named. Each arm is asked `--passes` times, because the
  merge's answers vary from one asking to the next and one pass against one pass cannot
  tell a difference from that variation.
- **Through the Message Batches interface,** at half the price: `submit` sends the
  requests and records the batch; `collect`, once it has ended, scores the drafts.

    uv run python -m mcfrs_transcribe.merge_trial submit --corpus corpus/label --splits config/splits.json \
        --engine <name> [--engine ...] --fine-tuned-run <folder of the model's transcripts> \
        --out corpus/label/merge-trials/<name>.json [--passes 2] [--limit N]
    uv run python -m mcfrs_transcribe.merge_trial collect --corpus corpus/label --out <the same file>

What `collect` prints, for each arm and pass: word errors against the gold
(`bakeoff/wer.py`), drafts equal to the gold, drafts that pass the free checks
(`mcfrs_transcribe/silver_checks.py`) and the word errors among those. Then the calls the
second merge is for, those whose plain draft fails its checks: how many pass with the
model's transcript and how wrong those are; and the other way round. Counts only, never a
transcript. The file holds the drafts, so it is private like the labels (0640, under the
gitignored corpus).

Two limits to say with any number from it: the dev gold was corrected from plain-merge
drafts, which favors the plain arm; and the calls are the ones a person chose to correct.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from bakeoff import corpus as bakeoff_corpus
from bakeoff import dataset, labels, wer
from mcfrs_transcribe import merge as merge_mod
from mcfrs_transcribe import silver_checks
from mcfrs_transcribe.corpus_merge import _engine_transcripts, _write_private, ended_at
from mcfrs_transcribe.match import Outcome, attempt
from mcfrs_transcribe.merge import DEFAULT_MERGE_MODEL

ARMS = ("plain", "with")
SAID = {"plain": "plain", "with": "with the model"}
NOT_DEV, NO_GOLD, NO_MODEL, NO_ENGINE = ("not a dev day", "no gold with words", "no transcript from the model",
                                         "no engine transcript")


class TrialError(Exception):
    """The trial cannot be made or read as asked."""


def _model_transcript(run: Path, clip_id: str) -> str:
    try:
        return (Path(run) / (clip_id + ".txt")).read_text().strip()
    except FileNotFoundError:
        return ""


def eligible(corpus_dir: Path, splits: Mapping, engines: Sequence[str], run: Path) -> tuple[list[dict], dict[str, int]]:
    """(the calls to measure, in the manifest's order; how many were left out, by reason)."""
    dev = set(dataset.load_splits_value(dict(splits))["dev"])
    calls, left = [], collections.Counter()
    for clip in bakeoff_corpus.load_manifest(corpus_dir):
        try:
            day = dataset.shift_day(clip["start"])
        except (KeyError, TypeError, ValueError, AttributeError):
            day = None
        if day not in dev:
            left[NOT_DEV] += 1
            continue
        cur = labels.current(corpus_dir, clip["id"])
        if not cur or cur.get("tier") != "gold" or not cur.get("text"):
            left[NO_GOLD] += 1
        elif not _model_transcript(run, clip["id"]):
            left[NO_MODEL] += 1
        elif not _engine_transcripts(Path(corpus_dir), clip["id"], engines):
            left[NO_ENGINE] += 1
        else:
            calls.append(clip)
    return calls, dict(left)


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def submit(corpus_dir: Path, splits: Mapping, engines: Sequence[str], run: Path, client, out: Path,
           model: str = DEFAULT_MERGE_MODEL, passes: int = 2, limit: int | None = None, name: str | None = None) -> int:
    """Send the trial as one batch and record it in `out`; the number of requests. Writes no
    label. TrialError when `out` is already there, no call can be measured, or the batch
    could not be made."""
    corpus_dir, out = Path(corpus_dir), Path(out)
    if out.exists():
        raise TrialError(f"{out} is already there: collect it, or give the new trial another file")
    if passes < 1:
        raise TrialError("--passes is 1 or more")
    name = name or Path(run).name
    calls, left = eligible(corpus_dir, splits, engines, run)
    if limit is not None:
        calls = calls[:limit]
    if not calls:
        raise TrialError(f"no call to measure (left out: {left})")
    requests, entries = [], {}
    for clip in calls:
        cid = clip["id"]
        plain = _engine_transcripts(corpus_dir, cid, engines)
        given = {"plain": (plain, None), "with": ({**plain, name: _model_transcript(run, cid)}, name)}
        for arm in ARMS:
            transcripts, fine_tuned = given[arm]
            params = merge_mod.batch_params(transcripts, talkgroup_name=clip.get("tag"), ended_at=ended_at(clip),
                                            model=model, fine_tuned=fine_tuned)
            if params is None:                          # every engine wrote nothing: the merge would not be asked
                continue
            for p in range(passes):
                custom_id = f"t{len(requests):06d}"
                requests.append({"custom_id": custom_id, "params": params})
                entries[custom_id] = {"clip": cid, "arm": arm, "pass": p}
    batch, outcome, error = attempt(lambda: client.messages.batches.create(requests=requests))
    if batch is None:
        raise TrialError(f"the batch could not be made: {outcome} ({error})")
    _write_private(out, {"format": 1, "batch": batch.id, "model": model, "submitted": _now(), "collected": None,
                         "engines": list(engines), "fine_tuned": name, "fine_tuned_run": str(run), "passes": passes,
                         "left_out": left, "requests": entries})
    return len(requests)


def _rate(errors: int, words: int) -> str:
    return "%d errors in %d words (%s)" % (errors, words, "%.1f %%" % (100 * errors / words) if words else "no words")


def summarize(drafts: Mapping[str, Mapping[str, Sequence[str | None]]], gold: Mapping[str, str],
              clips: Mapping[str, Mapping], passes: int) -> dict:
    """The counts `collect` prints. A call with any draft missing is left out of all of
    them and counted as incomplete."""
    on_roster = silver_checks.roster()
    whole = [c for c in drafts if c in gold and c in clips
             and all(len(drafts[c].get(arm, ())) == passes and all(t is not None for t in drafts[c][arm]) for arm in ARMS)]
    edits = {(c, arm, p): wer.score_text(gold[c], drafts[c][arm][p]) for c in whole for arm in ARMS for p in range(passes)}
    passing = {(c, arm, p): not silver_checks.failures(drafts[c][arm][p], clips[c], on_roster)
               for c in whole for arm in ARMS for p in range(passes)}
    summary: dict = {"calls": len(whole), "incomplete": len(drafts) - len(whole),
                     "gold_words": sum(edits[(c, "plain", 0)].ref_words for c in whole)}
    for arm in ARMS:
        summary[arm] = []
        for p in range(passes):
            ok = [c for c in whole if passing[(c, arm, p)]]
            summary[arm].append({
                "errors": sum(edits[(c, arm, p)].errors for c in whole),
                "words": sum(edits[(c, arm, p)].ref_words for c in whole),
                "exact": sum(1 for c in whole if not edits[(c, arm, p)].errors),
                "passing": len(ok),
                "errors_in_passing": sum(edits[(c, arm, p)].errors for c in ok),
                "words_in_passing": sum(edits[(c, arm, p)].ref_words for c in ok)})
    summary["rescued"], summary["broken"] = [], []
    for p in range(passes):
        failing = [c for c in whole if not passing[(c, "plain", p)]]
        saved = [c for c in failing if passing[(c, "with", p)]]
        summary["rescued"].append({"plain_failing": len(failing), "pass_with": len(saved),
                                   "errors": sum(edits[(c, "with", p)].errors for c in saved),
                                   "words": sum(edits[(c, "with", p)].ref_words for c in saved)})
        fine = [c for c in whole if passing[(c, "plain", p)]]
        summary["broken"].append({"plain_passing": len(fine),
                                  "fail_with": sum(1 for c in fine if not passing[(c, "with", p)])})
    return summary


def collect(out: Path, corpus_dir: Path, client) -> dict | None:
    """Fetch the batch, score it, save drafts and summary in `out` and return the summary;
    None while the batch is still running. A trial collected before is summarized again from
    its saved drafts against the gold as it stands now."""
    out, corpus_dir = Path(out), Path(corpus_dir)
    try:
        state = json.loads(out.read_text())
    except (OSError, ValueError) as e:
        raise TrialError(f"{out} cannot be read: {e}") from None
    passes = state["passes"]
    if state.get("collected") is None:
        batch, outcome, error = attempt(lambda: client.messages.batches.retrieve(state["batch"]))
        if batch is None:
            raise TrialError(f"the batch could not be asked about: {outcome} ({error})")
        if batch.processing_status != "ended":
            return None
        results, outcome, error = attempt(lambda: list(client.messages.batches.results(state["batch"])))
        if results is None:
            raise TrialError(f"the results could not be fetched: {outcome} ({error})")
        drafts: dict = {}
        for entry in state["requests"].values():
            drafts.setdefault(entry["clip"], {arm: [None] * passes for arm in ARMS})
        for item in results:
            entry = state["requests"].get(item.custom_id)
            if entry is None or item.result.type != "succeeded":
                continue
            result = merge_mod.result_of(item.result.message, state["model"])
            if result.outcome is Outcome.OK:
                drafts[entry["clip"]][entry["arm"]][entry["pass"]] = result.text
        state = {**state, "collected": _now(), "drafts": drafts}
    gold, clips = {}, {c["id"]: c for c in bakeoff_corpus.load_manifest(corpus_dir)}
    for cid in state["drafts"]:
        cur = labels.current(corpus_dir, cid)
        if cur and cur.get("tier") == "gold" and cur.get("text"):
            gold[cid] = cur["text"]
    state["summary"] = summarize(state["drafts"], gold, clips, passes)
    _write_private(out, state)
    return state["summary"]


def _client():
    from mcfrs_transcribe.match import make_client

    return make_client()


def _print(summary: Mapping) -> None:
    print("merge_trial: %d calls, %d gold words; incomplete and left out %d"
          % (summary["calls"], summary["gold_words"], summary["incomplete"]))
    for arm in ARMS:
        for p, s in enumerate(summary[arm], 1):
            print("  %s, pass %d: %s; equal to the gold %d; passing the checks %d, with %s"
                  % (SAID[arm], p, _rate(s["errors"], s["words"]), s["exact"], s["passing"],
                     _rate(s["errors_in_passing"], s["words_in_passing"])))
    for p, (r, b) in enumerate(zip(summary["rescued"], summary["broken"]), 1):
        print("  pass %d: plain draft fails its checks %d, of which %d pass %s, with %s; "
              "plain draft passes %d, of which %d fail %s"
              % (p, r["plain_failing"], r["pass_with"], SAID["with"], _rate(r["errors"], r["words"]),
                 b["plain_passing"], b["fail_with"], SAID["with"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("submit", help="send the trial as one batch")
    c = sub.add_parser("collect", help="score the batch once it has ended")
    for p in (s, c):
        p.add_argument("--corpus", required=True, type=Path, help="the labeling corpus, e.g. corpus/label")
        p.add_argument("--out", required=True, type=Path, help="the trial's file, under the corpus")
    s.add_argument("--splits", required=True, type=Path, help="config/splits.json")
    s.add_argument("--engine", action="append", required=True, help="an engine whose runs/<engine>/ to read (repeatable)")
    s.add_argument("--fine-tuned-run", required=True, type=Path, help="the folder of the model's transcripts, <clip>.txt")
    s.add_argument("--name", help="what the request calls the model's engine (default: that folder's name)")
    s.add_argument("--passes", type=int, default=2, help="how many times each arm is asked (default 2)")
    s.add_argument("--limit", type=int, help="the first N calls only")
    a = ap.parse_args(argv)
    try:
        bakeoff_corpus.check_private(a.corpus)
        bakeoff_corpus.check_private(a.out.parent if a.out.parent.exists() else a.corpus)
    except bakeoff_corpus.PrivacyError as e:
        print(f"merge_trial: {e}", file=sys.stderr)
        return 2
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("merge_trial: ANTHROPIC_API_KEY is not set (config/match.env.example)", file=sys.stderr)
        return 2
    old_umask = os.umask(0o027)
    try:
        if a.command == "submit":
            model = os.environ.get("MERGE_MODEL", "").strip() or DEFAULT_MERGE_MODEL
            n = submit(a.corpus, dataset.load_splits(a.splits), a.engine, a.fine_tuned_run, _client(), a.out,
                       model=model, passes=a.passes, limit=a.limit, name=a.name)
            state = json.loads(a.out.read_text())
            print(f"merge_trial: model {model}; batch {state['batch']}: {n} requests "
                  f"({len({e['clip'] for e in state['requests'].values()})} calls, {len(ARMS)} arms, {a.passes} passes); "
                  f"left out {state['left_out']}")
            return 0
        summary = collect(a.out, a.corpus, _client())
        if summary is None:
            print("merge_trial: the batch is still running")
            return 1
        _print(summary)
        return 0
    except (TrialError, bakeoff_corpus.SelectionError, dataset.DatasetError, labels.LabelError) as e:
        print(f"merge_trial: {e}", file=sys.stderr)
        return 2
    finally:
        os.umask(old_umask)


if __name__ == "__main__":
    sys.exit(main())
