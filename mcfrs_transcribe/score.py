"""Score transcripts against the gold label records (ADR 0013 decisions 1, 3 and 4).

    uv run python -m mcfrs_transcribe.score --corpus corpus/label --splits config/splits.json \\
        --system NAME[=FOLDER[,FOLDER...]] [--system ...] [--days not-test|dev|test|arms] \\
        [--calls FILE] [--json FILE] [--since REPORT.json] [--boot N] [--seed N]

A system is an engine named in the label records (`NAME`), or folders (`NAME=FOLDER,...`).
A folder is either plain, `<clip>.txt` files for every scored call, or an *arm folder* as
`infra/aws/train-job.sh` leaves it: `transcripts/`, the `splits.json` of the build it
trained on, and `arm.txt` with its seed. Every system needs a transcript for every scored
call: a missing one is refused, an empty one is scored as nothing reported.

**Seeds.** Several folders under one name are seeds of one arm. Its value is the mean over
seeds, each seed is listed, and the interval resamples the seeds as well as the calls. With
two or three seeds that interval understates what another seed could do; the per-seed lines
are the honest picture of the spread.

**Folds.** With `--days arms` the days come from the arm folders: each is scored on the dev
days of its own build, so no model is scored on a day it trained on, and folds that held
out different days are pooled before anything is compared (ADR 0013 decision 1). Refused:
arms that cover different days, a fold with other seeds than the next, a build that did not
hold out every test day of the splits file that has calls (it would have trained on them).

**Which calls.** Every call whose label in force is gold, on the days `--days` names:

- `not-test` (the default): every shift day that is not a test day. Right for a system
  that trained on none of them, such as an untrained engine.
- `dev`: the splits file's dev days. Right for a trained model, with the splits file of
  the build it trained on: gold it trained on says nothing about it.
- `test`: the test days, which ADR 0013 allows once per round.
- `arms`: the arm folders' own dev days ("Folds" above).

**Only some of them.** `--calls FILE` scores only the gold calls on those days that the file
names: one clip ID per line; empty lines and lines that start with `#` are passed over. It is
for a system that transcribed the gold calls of an earlier date, such as the rehearsals' arms,
which are re-scored on today's gold of the calls they transcribed (ADR 0015 action 13). The
report says, as text and in its JSON (`only`), how many gold calls on those days were left
out because the file does not name them, and how many of the file's IDs are not gold calls on
those days (`not_gold_ids` lists them). The gold hash and the revisions cover the scored calls
only. A day with no named call is not among the days scored. Refused: a file that names no
gold call on those days, and a line that is not a clip ID (it is named by its number and
never shown: a wrong file may hold a transcript).

**The primary measure** is unit precision at the coverage reached: of the units a system
names, how many the gold names (precision), and of the units the gold names, how many the
system names (coverage). Units, box areas and times are read the same way for every
system, whether written in the guide's style ("Medic 708"), in dispatch form ("PE708") or
said as words ("medic seven oh eight"), and a unit counts once per call. A transcript with no punctuation can still
lose a number that runs into the next one ("708 7 alpha 1"): that costs raw engines some
coverage and costs a model that writes the guide's commas nothing. Word error rate (`bakeoff/wer.py`), box
area right and time right are reported beside it. All of it is before matching.

The word error rate cuts numbers at punctuation in the same way (ADR 0015 F7), so a wrong
unit number and a wrong number after it are two errors, and so are a wrong box area and a
wrong time. Rates from before that cut are not comparable with rates after it.

**Calls a person could not fully hear** are still scored (decision 4):

- a gold with the guide's marker, or marked unsure: its units count as right or missed, but
  a unit the system names and the gold lacks is *unjudged*, not wrong, because it may be
  what the person could not hear. Its words are not a reference for the word error rate.
- a no-speech gold: any text the system writes is a false report, and any unit in it is
  wrong.

**Precision is given twice** (ADR 0015 F8): with unjudged units left out, and with them
counted wrong. The second is a lower bound: partly heard calls are where a model is most
tempted to guess, and the first figure cannot see a guess there.

**A box area or a time the gold does not have** (ADR 0015 R6). Where the gold has one, the
system's is right or not, as before. Where a fully heard gold has none, or the gold is no
speech, one the system writes is counted as false, out of the calls that could have had
one. On a gold not fully heard it is unjudged. A four-digit box area that ends a transcript
is not also counted as a false time. Two written forms of one box area ("812", "0812") are
not made equal here: the guide decides the form.

**The gold in force.** Every report carries a SHA-256 hash of the gold it scored: each
scored call's ID, text and fields, in ID order (`gold_hash`). Its JSON also keeps the
revision number of each call's gold. `--since REPORT.json` compares an earlier report's
JSON with the gold now in force on the days that report scored, and lists the calls whose
gold has a newer revision (and whether its text or fields differ from the revision scored
then, which the label records still hold), the calls that are gold now and were not, and
the calls no longer there. Only IDs and revision numbers are listed. With `--json` the list
is kept in the new report (`gold_changes`), which is the log of what changed (ADR 0015
action 13). `--since` with no `--system` lists the changes and scores nothing; `--days` is
not used then, and `--json` gets the list alone. A day that was not scored then is not
compared: new days show in the report's own list of days.

When the earlier report was made with `--calls`, the comparison is of the calls its list
named, which its JSON keeps: `added` is then a call the list named that was not gold and is
now, the hash is the one the same list would give now, and a gold call the list left out is
neither new nor compared (the count is given, `only.left_out`). Today's `--calls` plays no
part in the comparison. When a report scored other calls than the ones compared (other days,
or another list), it says so, because its own gold hash is then not the comparison's.

**Intervals** are 95 % percentile intervals from a bootstrap over calls, resampled within
each shift day. Every system is scored on the same resamples, so the difference between a
system and the first one named is paired call by call. With few days, an interval over
calls says nothing about how much days differ: the per-day rows are there for that.

It prints counts and rates only, never a transcript. With `--since` it also prints call IDs
and revision numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from bakeoff import corpus as bakeoff_corpus
from bakeoff import dataset, labels, wer
from mcfrs_transcribe import silver_checks

BOOT = 2000
SEED = 13
STAGE = "before matching"
DAYS = {"not-test": "outside the test days", "dev": "on the dev days", "test": "on the test days",
        "arms": "on the arms' own held-out days"}
RATES = ("precision", "precision_lower", "coverage", "wer")
_RATE_NAMES = {"precision": "unit precision", "precision_lower": "unit precision, lower bound",
               "coverage": "unit coverage", "wer": "word errors"}

_NAMES = {tuple(wer.normalize(name)): prefix for name, prefix in silver_checks._BY_NAME.items()}
_LONGEST = max(len(name) for name in _NAMES)
_DISPATCH_FORM = re.compile(      # "PE708", "A708B", "M 708": capitals only, small letters are words
    r"\b(" + "|".join(sorted(silver_checks._PREFIXES, key=len, reverse=True)) + r") ?(\d{3})([A-Z]?)\b")
_LETTERS = {name.casefold(): name[0] for name in silver_checks._PHONETIC}
_SEED = re.compile(r"\bseed (\d+)\b")


class ScoreError(Exception):
    """The transcripts cannot be scored as asked."""


def read_calls(path) -> list[str]:
    """The clip IDs a `--calls` file names: one per line; empty lines and lines that start
    with `#` are passed over. A line that is not a clip ID is refused by its number and never
    shown: a wrong file may hold a transcript."""
    try:
        lines = Path(path).read_text().splitlines()
    except (OSError, ValueError) as e:
        raise ScoreError("--calls %s cannot be read: %s" % (path, e)) from e
    ids = []
    for n, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not labels._CLIP_ID.fullmatch(line):
            raise ScoreError("--calls %s: line %d is not a clip ID (one clip ID per line)" % (path, n))
        ids.append(line)
    return ids


@dataclass(frozen=True)
class CallScore:
    right: int = 0               # units the system names that the gold names
    wrong: int = 0               # units the system names that the gold rules out
    missed: int = 0              # units the gold names that the system does not
    unjudged: int = 0            # extra units on a call the gold could not fully hear
    errors: int = 0              # word errors, on fully heard calls only
    words: int = 0               # reference words, on fully heard calls only
    box: bool | None = None      # None: the gold has no box area
    time: bool | None = None     # None: the gold does not end with a time
    no_speech: bool = False
    false_report: bool = False   # text written for a no-speech call
    false_box: bool | None = None    # a box area written where the gold has none; None: not such a call
    false_time: bool | None = None   # a time written where the gold has none; None: not such a call
    unjudged_box: bool = False   # a box area written where a gold not fully heard has none
    unjudged_time: bool = False  # the same for a time


def _phrases(text: str) -> list[list[str]]:
    """The text cut at its punctuation, each piece as `wer.normalize` tokens. Cutting first
    keeps "Medic 708, 7 Alpha 1" from becoming the number 7087."""
    return [toks for piece in wer.PAUSE.split(text) if (toks := wer.normalize(piece))]


def _flat(text: str) -> tuple[list[str], list[int]]:
    """Every token of the text in order, and for each the number of the phrase it is in."""
    toks, phrase = [], []
    for n, piece in enumerate(_phrases(text)):
        toks += piece
        phrase += [n] * len(piece)
    return toks, phrase


def units(text: str) -> set[str]:
    """The units a transcript names, in dispatch form, written in the guide's style
    (`silver_checks.units`), in dispatch form ("PE708") or said as words ("medic seven oh
    eight")."""
    found = set(silver_checks.units(text)) | {"".join(m.groups()) for m in _DISPATCH_FORM.finditer(text)}
    toks, phrase = _flat(text)
    for i, tok in enumerate(toks):
        if not (tok.isdigit() and len(tok) == 3):
            continue
        for n in range(min(_LONGEST, i), 0, -1):
            prefix = _NAMES.get(tuple(toks[i - n:i]))      # the type may end the phrase before: "Engine, 708"
            if prefix:
                same = i + 1 < len(toks) and phrase[i + 1] == phrase[i]
                found.add(prefix + tok + (_LETTERS.get(toks[i + 1], "") if same else ""))
                break
    return found


def _box(text: str) -> str | None:
    toks, _ = _flat(text)
    for i in range(len(toks) - 2):
        if toks[i:i + 2] == ["box", "area"] and toks[i + 2].isdigit():
            dash = toks[i + 3:i + 5]
            return toks[i + 2] + ("-" + dash[1] if len(dash) == 2 and dash[0] == "dash" and dash[1].isdigit() else "")
    return None


def _time(text: str) -> str | None:
    phrases = _phrases(text)
    last = phrases[-1][-1] if phrases else ""
    return last if last.isdigit() and len(last) == 4 else None


def _writes_time(text: str) -> bool:
    """The text ends with a time that is not the number of its own box area: a transcript
    that stops at "box area 0812" wrote a box area, not a time."""
    return _time(text) is not None and _flat(text)[0][-3:-1] != ["box", "area"]


def score_call(gold: str, fields: Mapping, hyp: str) -> CallScore:
    """Score one system's transcript of one call against its gold label."""
    named = units(hyp)
    writes_box, writes_time = _box(hyp) is not None, _writes_time(hyp)
    if fields.get("no_speech"):
        return CallScore(wrong=len(named), no_speech=True, false_report=bool(hyp.strip()),
                         false_box=writes_box, false_time=writes_time)
    truth = units(gold)
    partial = labels.MARKER in gold or bool(fields.get("unsure"))
    extra = len(named - truth)
    edits = None if partial else wer.score_text(gold, hyp)
    no_box, no_time = _box(gold) is None, _time(gold) is None
    return CallScore(
        right=len(named & truth), missed=len(truth - named),
        wrong=0 if partial else extra, unjudged=extra if partial else 0,
        errors=edits.errors if edits else 0, words=edits.ref_words if edits else 0,
        box=None if no_box else _box(hyp) == _box(gold),
        time=None if no_time else _time(hyp) == _time(gold),
        false_box=writes_box if no_box and not partial else None,
        false_time=writes_time if no_time and not partial else None,
        unjudged_box=no_box and partial and writes_box,
        unjudged_time=no_time and partial and writes_time)


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _rates(scores: Sequence[CallScore]) -> dict[str, float | None]:
    right = sum(s.right for s in scores)
    reported = right + sum(s.wrong for s in scores)
    return {"precision": _ratio(right, reported),
            # unjudged units counted wrong: a lower bound (ADR 0015 F8)
            "precision_lower": _ratio(right, reported + sum(s.unjudged for s in scores)),
            "coverage": _ratio(right, right + sum(s.missed for s in scores)),
            "wer": _ratio(sum(s.errors for s in scores), sum(s.words for s in scores))}


def totals(scores: Sequence[CallScore]) -> dict:
    """Counts and rates over calls. `reported` is how many decisions precision rests on."""
    right, wrong = sum(s.right for s in scores), sum(s.wrong for s in scores)
    boxes = [s.box for s in scores if s.box is not None]
    times = [s.time for s in scores if s.time is not None]
    no_box = [s.false_box for s in scores if s.false_box is not None]
    no_time = [s.false_time for s in scores if s.false_time is not None]
    return {"calls": len(scores), **_rates(scores),
            "right": right, "reported": right + wrong,
            "gold_units": right + sum(s.missed for s in scores),
            "unjudged": sum(s.unjudged for s in scores),
            "word_errors": sum(s.errors for s in scores), "words": sum(s.words for s in scores),
            "wer_calls": sum(1 for s in scores if s.words),
            "box_right": sum(boxes), "box_of": len(boxes),
            "time_right": sum(times), "time_of": len(times),
            "false_boxes": sum(no_box), "no_box_calls": len(no_box),
            "unjudged_boxes": sum(1 for s in scores if s.unjudged_box),
            "false_times": sum(no_time), "no_time_calls": len(no_time),
            "unjudged_times": sum(1 for s in scores if s.unjudged_time),
            "no_speech_calls": sum(1 for s in scores if s.no_speech),
            "false_reports": sum(1 for s in scores if s.false_report)}


def resamples(days: Sequence[str], boot: int, seed: int) -> list[list[int]]:
    """`boot` resamples of the calls' indexes, drawn with replacement within each day."""
    by_day: dict[str, list[int]] = {}
    for i, day in enumerate(days):
        by_day.setdefault(day, []).append(i)
    rng = random.Random(seed)
    return [[i for day in sorted(by_day) for i in rng.choices(by_day[day], k=len(by_day[day]))]
            for _ in range(boot)]


def _interval(values: list[float | None]) -> list[float] | None:
    kept = sorted(v for v in values if v is not None)
    if not kept:
        return None
    return [kept[int(0.025 * len(kept))], kept[min(len(kept) - 1, int(0.975 * len(kept)))]]


def _read(name: str, folder: Path, clip_ids: Sequence[str]) -> dict[str, str]:
    """`<clip>.txt` for each of `clip_ids` in `folder`; a missing one is refused."""
    if not folder.is_dir():
        raise ScoreError("system %s: %s is not a folder" % (name, folder))
    texts = {}
    for c in clip_ids:
        try:
            texts[c] = (folder / (c + ".txt")).read_text()
        except FileNotFoundError:
            pass
    _whole(name, texts, clip_ids)
    return texts


def _whole(name: str, texts: Mapping, clip_ids: Sequence[str]) -> None:
    lacking = [c for c in clip_ids if c not in texts]
    if lacking:
        raise ScoreError("system %s has no transcript for %d of %d scored calls (first: %s)"
                         % (name, len(lacking), len(clip_ids), lacking[0]))


def _arm(name: str, folder: Path, test_days: Sequence[str]) -> tuple[tuple[str, ...], int]:
    """An arm folder's dev days and seed; refused when its build did not hold out every test
    day `test_days` names: those of the splits file that have calls (ADR 0015 action 19
    names test days before they are recorded, and a day without calls cannot have trained)."""
    built = dataset.load_splits(folder / "splits.json")
    if not set(test_days) <= set(built["test"]):
        raise ScoreError("system %s: %s was built with test days %s, not the splits file's %s: it may have "
                         "trained on the test days" % (name, folder, built["test"], sorted(set(test_days))))
    try:
        seed = _SEED.search((folder / "arm.txt").read_text())
    except OSError:
        seed = None
    if seed is None:
        raise ScoreError("system %s: %s has no arm.txt naming its seed" % (name, folder))
    return tuple(built["dev"]), int(seed.group(1))


def _systems(specs: Sequence[str], test_days: Sequence[str], days: str) -> dict:
    """{name: None for an engine | [plain folders] | {dev days: {seed: transcripts folder}}}."""
    if not specs:
        raise ScoreError("name at least one system to score")
    out: dict = {}
    for spec in specs:
        name, _, rest = spec.partition("=")
        if not name:
            raise ScoreError("a system needs a name: NAME or NAME=FOLDER, not %r" % spec)
        if name in out:
            raise ScoreError("system %s is named twice" % name)
        folders = [Path(f) for f in rest.split(",") if f]
        arms = [f for f in folders if (f / "splits.json").is_file()]
        if not folders:
            out[name] = None
        elif not arms:
            out[name] = folders
        elif len(arms) != len(folders):
            raise ScoreError("system %s mixes arm folders with plain ones" % name)
        elif days != "arms":
            raise ScoreError("system %s is given as arm folders: score them with --days arms" % name)
        else:
            folds: dict = {}
            for f in arms:
                dev, seed = _arm(name, f, test_days)
                if seed in folds.setdefault(dev, {}):
                    raise ScoreError("system %s has seed %d twice for the days %s" % (name, seed, ", ".join(dev)))
                folds[dev][seed] = f / "transcripts"
            if len({tuple(sorted(by_seed)) for by_seed in folds.values()}) != 1:
                raise ScoreError("system %s: every fold needs the same seeds, got %s" % (
                    name, "; ".join("%s: %s" % (", ".join(dev), sorted(by)) for dev, by in sorted(folds.items()))))
            out[name] = folds
    return out


def _gold(corpus_dir: Path, wanted) -> list[tuple[str, str, dict]]:
    """(clip ID, shift day, label) of every call on a day `wanted` accepts whose label in
    force is gold, in ID order."""
    calls = []
    for clip in sorted(bakeoff_corpus.load_manifest(corpus_dir), key=lambda c: c["id"]):
        day = dataset.shift_day(clip["start"])
        if not wanted(day):
            continue
        label = labels.current(corpus_dir, clip["id"])
        if label is not None and label["tier"] == "gold":
            calls.append((clip["id"], day, label))
    return calls


def _content(label: Mapping) -> list:
    """What of a gold label a score depends on: its text and its fields."""
    return [label["text"], label.get("fields") or {}]


def gold_hash(calls: Sequence[tuple[str, str, Mapping]]) -> str:
    """SHA-256 of the gold of these calls: [ID, text, fields] of each, in ID order, as compact
    JSON with sorted keys, in UTF-8. Who wrote a gold and when are not part of it."""
    rows = [[c, *_content(label)] for c, _, label in sorted(calls, key=lambda call: call[0])]
    packed = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def gold_changes(corpus_dir, previous: Mapping) -> dict:
    """What changed in the gold since an earlier report (its JSON), on the days it scored.

    `changed`: calls whose gold in force has another revision number than the one scored
    then; `differs` says whether its text or fields are other than that revision's, which
    the label records still hold (true also when that revision cannot be found). `added`:
    calls that are gold now and were not scored then. `removed`: calls scored then that are
    not gold calls of the corpus now. IDs and revision numbers only, never text.

    An earlier report made with a list of calls (`only` in its JSON) is compared on the calls
    that list named: the ones it scored and the ones that were not gold then. `added` is then
    a named call that is gold now and was not, `hash` is what the same list scores now, and
    `only` says how many IDs the list named and how many gold calls on those days it does not
    name now (`left_out`), which are not compared.
    """
    corpus_dir = Path(corpus_dir)
    was = previous.get("gold") if isinstance(previous, Mapping) else None
    if not (isinstance(was, Mapping) and isinstance(was.get("hash"), str)
            and isinstance(was.get("revisions"), Mapping)
            and all(isinstance(rev, int) for rev in was["revisions"].values())
            and isinstance(previous.get("days"), list) and all(isinstance(day, str) for day in previous["days"])):
        raise ScoreError("the earlier report has no gold hash and revisions: it is not a report's JSON, "
                         "or it was written before reports carried them (ADR 0015 action 13)")
    then, days = was["revisions"], set(previous["days"])
    calls = _gold(corpus_dir, lambda day: day in days)
    only = None
    if "only" in previous:
        listed = previous["only"].get("not_gold_ids") if isinstance(previous["only"], Mapping) else None
        if not (isinstance(listed, list) and all(isinstance(c, str) for c in listed)):
            raise ScoreError("the earlier report was made with a list of calls (--calls) and does not say "
                             "which IDs of the list were not gold calls: it cannot be compared")
        named = set(then) | set(listed)
        only = {"named": len(named), "left_out": sum(1 for c, _, _ in calls if c not in named)}
        calls = [call for call in calls if call[0] in named]
    now = {c: label for c, _, label in calls}
    changed = []
    for c in sorted(set(then) & set(now)):
        if now[c]["rev"] == then[c]:
            continue
        scored = next((h for h in labels.history(corpus_dir, c)
                       if h["kind"] == "label" and h["rev"] == then[c]), None)
        changed.append({"id": c, "was": then[c], "now": now[c]["rev"],
                        "differs": scored is None or _content(scored) != _content(now[c])})
    return {"since": was["hash"], "hash": gold_hash(calls), "days": sorted(days), "changed": changed,
            "added": [{"id": c, "now": now[c]["rev"]} for c in sorted(set(now) - set(then))],
            "removed": sorted(set(then) - set(now)), **({} if only is None else {"only": only})}


def _mean(values: Sequence[float | None]) -> float | None:
    return None if any(v is None for v in values) else sum(values) / len(values)


def score(corpus_dir, splits: Mapping, systems: Sequence[str], days: str = "not-test",
          boot: int = BOOT, seed: int = SEED, only: Iterable[str] | None = None) -> dict:
    """The report for `systems` on the gold calls of the chosen days; with `only`, on those of
    them whose clip IDs it names (`--calls`), and the report's `only` says what that left out."""
    corpus_dir = Path(corpus_dir)
    if days not in DAYS:
        raise ScoreError("days is one of %s, not %r" % (", ".join(DAYS), days))
    which = days
    recorded = {dataset.shift_day(c["start"]) for c in bakeoff_corpus.load_manifest(corpus_dir)}
    given = _systems(systems, sorted(set(splits["test"]) & recorded), which)
    if which == "arms":
        covered = {name: sorted(d for dev in folds for d in dev) for name, folds in given.items() if isinstance(folds, dict)}
        if not covered:
            raise ScoreError("--days arms needs at least one arm folder (a folder with splits.json) to say which days")
        if len({tuple(c) for c in covered.values()}) != 1:
            raise ScoreError("the arms do not cover the same days: %s"
                             % "; ".join("%s: %s" % (n, ", ".join(c)) for n, c in covered.items()))
        named = set(next(iter(covered.values())))
    else:
        named = set(splits["dev" if which == "dev" else "test"])
    calls = _gold(corpus_dir, lambda day: (day in named) != (which == "not-test"))
    if not calls:
        raise ScoreError("no gold calls %s" % DAYS[which])
    listed = None
    if only is not None:
        named, gold = set(only), {c[0] for c in calls}
        if not named & gold:
            raise ScoreError("the list of calls names none of the %s %s"
                             % (_count(len(gold), "gold call"), DAYS[which]))
        listed = {"named": len(named), "left_out": len(gold - named), "not_gold": len(named - gold),
                  "not_gold_ids": sorted(named - gold)}
        calls = [call for call in calls if call[0] in named]
    ids, days = [c[0] for c in calls], [c[1] for c in calls]
    draws = resamples(days, boot, seed)

    report = {"stage": STAGE, "days": sorted(set(days)), "calls": len(calls), "boot": boot, "seed": seed,
              "scored": which,
              "gold": {"hash": gold_hash(calls), "revisions": {c: label["rev"] for c, _, label in calls}},
              "systems": {}, "against": {}}
    if listed is not None:
        report["only"] = listed
    sampled: dict[str, list[dict]] = {}
    for name, source in given.items():
        if source is None:                                   # an engine in the label records
            texts = {c: t[name] for c in ids if name in (t := labels.transcripts(corpus_dir, c))}
            _whole(name, texts, ids)
            runs = [texts]
        elif isinstance(source, list):                       # plain folders: one seed each
            runs = [_read(name, folder, ids) for folder in source]
        else:                                                # arm folders: per seed, each fold's own days
            runs = []
            for s in sorted(next(iter(source.values()))):
                texts = {}
                for dev, by_seed in source.items():
                    texts.update(_read(name, by_seed[s], [c for c, d in zip(ids, days) if d in dev]))
                runs.append(texts)
        scores = [[score_call(label["text"], label.get("fields") or {}, texts[c]) for c, _, label in calls]
                  for texts in runs]
        n = len(scores)
        if n == 1:
            sampled[name] = [_rates([scores[0][i] for i in idx]) for idx in draws]
            pooled = totals(scores[0])
            by_day = {day: totals([s for s, d in zip(scores[0], days) if d == day]) for day in report["days"]}
        else:
            rng = random.Random("%d:%s" % (seed, name))      # which seeds each resample draws
            sampled[name] = []
            for idx in draws:
                picked = [_rates([scores[k][i] for i in idx]) for k in (rng.randrange(n) for _ in range(n))]
                sampled[name].append({rate: _mean([r[rate] for r in picked]) for rate in RATES})
            per_seed = [totals(one) for one in scores]
            pooled = {"calls": len(calls), "seeds": n, "per_seed": per_seed,
                      **{rate: _mean([t[rate] for t in per_seed]) for rate in RATES}}
            by_day = {}
            for day in report["days"]:
                each = [_rates([s for s, d in zip(one, days) if d == day]) for one in scores]
                by_day[day] = {"calls": days.count(day), **{rate: _mean([r[rate] for r in each]) for rate in RATES}}
        for rate in RATES:
            pooled[rate + "_ci"] = _interval([r[rate] for r in sampled[name]])
        report["systems"][name] = {"pooled": pooled, "days": by_day}

    names = list(report["systems"])
    report["against"]["baseline"] = base = names[0]
    for name in names[1:]:
        ours, theirs = report["systems"][name]["pooled"], report["systems"][base]["pooled"]
        report["against"][name] = {
            rate: {"diff": None if ours[rate] is None or theirs[rate] is None else ours[rate] - theirs[rate],
                   "ci": _interval([None if a[rate] is None or b[rate] is None else a[rate] - b[rate]
                                    for a, b in zip(sampled[name], sampled[base])])}
            for rate in RATES}
    return report


def _pct(x: float | None, signed: bool = False) -> str:
    return "n/a" if x is None else ("%+.1f" if signed else "%.1f") % (100 * x)


def _span(ci: list[float] | None, signed: bool = False) -> str:
    return "n/a" if ci is None else "%s to %s" % (_pct(ci[0], signed), _pct(ci[1], signed))


def _count(n: int, what: str) -> str:
    return "%d %s%s" % (n, what, "" if n == 1 else "s")


def render_changes(changes: Mapping) -> str:
    """`gold_changes` as text: call IDs and revision numbers, never a transcript."""
    lines = ["gold on %s, since the report with gold hash %s:" % (", ".join(changes["days"]), changes["since"])]
    if "only" in changes:
        left_out, verb = changes["only"]["left_out"], "is" if changes["only"]["left_out"] == 1 else "are"
        lines.append("  of the %s that report's list named; %s on those days %s not on that list and %s not compared"
                     % (_count(changes["only"]["named"], "call"), _count(left_out, "gold call"), verb, verb))
    changed, added, removed = changes["changed"], changes["added"], changes["removed"]
    if not (changed or added or removed):
        return "\n".join(lines + ["  no gold changed"]) + "\n"
    lines.append("  %s with a newer gold (%d with other text or fields), %s, %d no longer scored"
                 % (_count(len(changed), "call"), sum(1 for c in changed if c["differs"]),
                    _count(len(added), "new gold call"), len(removed)))
    lines += ["    %s: revision %d -> %d, %s" % (c["id"], c["was"], c["now"],
                                               "other text or fields" if c["differs"] else "the same text and fields")
              for c in changed]
    lines += ["    %s: new gold, revision %d" % (c["id"], c["now"]) for c in added]
    lines += ["    %s: no longer scored" % c for c in removed]
    lines.append("  gold hash now: %s" % changes["hash"])
    return "\n".join(lines) + "\n"


def render(report: Mapping) -> str:
    """The report as text: rates in percent, intervals at 95 %."""
    lines = ["%s; gold calls %s: %d calls on %d shift days (%s); %d resamples, seed %d"
             % (report["stage"], DAYS[report["scored"]], report["calls"],
                len(report["days"]), ", ".join(report["days"]), report["boot"], report["seed"]),
             "gold in force: sha256 %s" % report["gold"]["hash"]]
    if "only" in report:
        only = report["only"]
        where = DAYS[report["scored"]]
        lines.append("only the calls a list names: %d of the %s %s are scored, %d left out; "
                     "%d of the list's %s %s %s"
                     % (report["calls"], _count(report["calls"] + only["left_out"], "gold call"), where,
                        only["left_out"], only["not_gold"], _count(only["named"], "ID"),
                        "is not a gold call" if only["not_gold"] == 1 else "are not gold calls", where))
    lines.append("")
    for name, system in report["systems"].items():
        p = system["pooled"]
        if "seeds" in p:
            lines += ["%s, mean of %d seeds" % (name, p["seeds"]),
                      "  word errors    %s (%s)" % (_pct(p["wer"]), _span(p["wer_ci"])),
                      "  unit precision %s (%s)" % (_pct(p["precision"]), _span(p["precision_ci"])),
                      "    with unjudged units counted wrong: %s (%s), a lower bound"
                      % (_pct(p["precision_lower"]), _span(p["precision_lower_ci"])),
                      "  unit coverage  %s (%s)" % (_pct(p["coverage"]), _span(p["coverage_ci"]))]
            for k, t in enumerate(p["per_seed"], 1):
                lines.append("    seed %d: word errors %s, precision %s of %d reported (%s with %d unjudged counted "
                             "wrong), coverage %s of %d; text on %d of %d no-speech calls; "
                             "box area where the gold has none %d of %d, time %d of %d"
                             % (k, _pct(t["wer"]), _pct(t["precision"]), t["reported"], _pct(t["precision_lower"]),
                                t["unjudged"], _pct(t["coverage"]), t["gold_units"], t["false_reports"],
                                t["no_speech_calls"], t["false_boxes"], t["no_box_calls"],
                                t["false_times"], t["no_time_calls"]))
            for day, t in system["days"].items():
                lines.append("    %s: %d calls, word errors %s, precision %s, coverage %s"
                             % (day, t["calls"], _pct(t["wer"]), _pct(t["precision"]), _pct(t["coverage"])))
            lines.append("")
            continue
        lines += [name,
                  "  unit precision %s (%s), %d of %d reported units right"
                  % (_pct(p["precision"]), _span(p["precision_ci"]), p["right"], p["reported"]),
                  "    with the %s counted wrong: %s (%s), a lower bound"
                  % (_count(p["unjudged"], "unjudged unit"), _pct(p["precision_lower"]),
                     _span(p["precision_lower_ci"])),
                  "  unit coverage  %s (%s), %d of %d gold units; %d extra units unjudged"
                  % (_pct(p["coverage"]), _span(p["coverage_ci"]), p["right"], p["gold_units"], p["unjudged"]),
                  "  word errors    %s (%s), %d of %d words on %d fully heard calls"
                  % (_pct(p["wer"]), _span(p["wer_ci"]), p["word_errors"], p["words"], p["wer_calls"]),
                  "  box area right %d of %d; time right %d of %d; text on %d of %d no-speech calls"
                  % (p["box_right"], p["box_of"], p["time_right"], p["time_of"],
                     p["false_reports"], p["no_speech_calls"]),
                  "  box area where the gold has none: %d of %s (%d more unjudged); "
                  "time where the gold has none: %d of %s (%d more unjudged)"
                  % (p["false_boxes"], _count(p["no_box_calls"], "call"), p["unjudged_boxes"],
                     p["false_times"], _count(p["no_time_calls"], "call"), p["unjudged_times"])]
        for day, t in system["days"].items():
            lines.append("    %s: %d calls, precision %s of %d reported, coverage %s of %d, word errors %s"
                         % (day, t["calls"], _pct(t["precision"]), t["reported"], _pct(t["coverage"]),
                            t["gold_units"], _pct(t["wer"])))
        lines.append("")
    base = report["against"]["baseline"]
    for name, diffs in report["against"].items():
        if name == "baseline":
            continue
        lines.append("%s - %s, in points, paired by call: " % (name, base) + "; ".join(
            "%s %s (%s)" % (_RATE_NAMES[r], _pct(diffs[r]["diff"], True), _span(diffs[r]["ci"], True))
            for r in RATES))
    if any("seeds" in system["pooled"] for system in report["systems"].values()):
        lines += ["", "With few seeds an interval understates what another seed could do; read the per-seed lines."]
    text = "\n".join(lines).rstrip() + "\n"
    if "gold_changes" in report:
        text += "\n" + render_changes(report["gold_changes"])
        if report["gold_changes"]["hash"] != report["gold"]["hash"]:
            text += ("  this report scored other calls than the ones compared (other days, or another list of "
                     "calls): its gold hash, at the top, is not the hash of the calls compared\n")
    return text


def _earlier(path: Path) -> Mapping:
    """An earlier report's JSON, for `--since`."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise ScoreError("--since %s cannot be read as a report's JSON: %s" % (path, e)) from e


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score transcripts against the gold label records.")
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--system", action="append", default=[], metavar="NAME[=FOLDER,...]",
                        help="an engine in the label records, or folders (plain, or arm folders; several are "
                             "seeds); the first system is the baseline")
    parser.add_argument("--days", choices=sorted(DAYS), default="not-test",
                        help="which gold to score (default: %(default)s); dev for a trained model")
    parser.add_argument("--calls", type=Path, metavar="FILE",
                        help="score only the gold calls this file names, one clip ID per line; the report says "
                             "how many it left out")
    parser.add_argument("--json", type=Path, help="also write the report here as JSON")
    parser.add_argument("--since", type=Path, metavar="REPORT.json",
                        help="an earlier report's JSON: also list the calls whose gold changed since it, by ID "
                             "and revision number; with no --system, list them and score nothing")
    parser.add_argument("--boot", type=int, default=BOOT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    try:
        changes = gold_changes(args.corpus, _earlier(args.since)) if args.since else None
        if changes is not None and not args.system:
            report, text = changes, render_changes(changes)
        else:
            report = score(args.corpus, dataset.load_splits(args.splits), args.system,
                           days=args.days, boot=args.boot, seed=args.seed,
                           only=read_calls(args.calls) if args.calls else None)
            if changes is not None:
                report["gold_changes"] = changes
            text = render(report)
    except (ScoreError, dataset.DatasetError, labels.LabelError, bakeoff_corpus.SelectionError) as e:
        print("score: %s" % e, file=sys.stderr)
        return 1
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + "\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
