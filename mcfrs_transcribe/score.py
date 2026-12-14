"""Score transcripts against the gold label records (ADR 0013 decisions 1, 3 and 4).

    uv run python -m mcfrs_transcribe.score --corpus corpus/label --splits config/splits.json \\
        --system NAME[=FOLDER] [--system ...] [--days not-test|dev|test] [--json FILE] [--boot N] [--seed N]

A system is an engine named in the label records (`NAME`), or a folder of `<clip>.txt`
files (`NAME=FOLDER`), which is how a trained model's output arrives. Every system needs a
transcript for every scored call: a missing one is refused, an empty one is scored as
nothing reported.

**Which calls.** Every call whose label in force is gold, on the days `--days` names:

- `not-test` (the default): every shift day that is not a test day. Right for a system
  that trained on none of them, such as an untrained engine.
- `dev`: the splits file's dev days. Right for a trained model, with the splits file of
  the build it trained on: gold it trained on says nothing about it.
- `test`: the test days, which ADR 0013 allows once per round.

**The primary measure** is unit precision at the coverage reached: of the units a system
names, how many the gold names (precision), and of the units the gold names, how many the
system names (coverage). Units, box areas and times are read the same way for every
system, whether written in the guide's style ("Medic 708"), in dispatch form ("PE708") or
said as words ("medic seven oh eight"), and a unit counts once per call. A transcript with no punctuation can still
lose a number that runs into the next one ("708 7 alpha 1"): that costs raw engines some
coverage and costs a model that writes the guide's commas nothing. Word error rate (`bakeoff/wer.py`), box
area right and time right are reported beside it. All of it is before matching.

**Calls a person could not fully hear** are still scored (decision 4):

- a gold with the guide's marker, or marked unsure: its units count as right or missed, but
  a unit the system names and the gold lacks is *unjudged*, not wrong, because it may be
  what the person could not hear. Its words are not a reference for the word error rate.
- a no-speech gold: any text the system writes is a false report, and any unit in it is
  wrong.

**Intervals** are 95 % percentile intervals from a bootstrap over calls, resampled within
each shift day. Every system is scored on the same resamples, so the difference between a
system and the first one named is paired call by call. With few days, an interval over
calls says nothing about how much days differ: the per-day rows are there for that.

It prints counts and rates only, never a transcript.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from bakeoff import corpus as bakeoff_corpus
from bakeoff import dataset, labels, wer
from mcfrs_transcribe import silver_checks

BOOT = 2000
SEED = 13
STAGE = "before matching"
DAYS = {"not-test": "outside the test days", "dev": "on the dev days", "test": "on the test days"}
RATES = ("precision", "coverage", "wer")

_PAUSE = re.compile(r"[,.;:!?]+")
_NAMES = {tuple(wer.normalize(name)): prefix for name, prefix in silver_checks._BY_NAME.items()}
_LONGEST = max(len(name) for name in _NAMES)
_DISPATCH_FORM = re.compile(      # "PE708", "A708B", "M 708": capitals only, small letters are words
    r"\b(" + "|".join(sorted(silver_checks._PREFIXES, key=len, reverse=True)) + r") ?(\d{3})([A-Z]?)\b")
_LETTERS = {name.casefold(): name[0] for name in silver_checks._PHONETIC}


class ScoreError(Exception):
    """The transcripts cannot be scored as asked."""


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


def _phrases(text: str) -> list[list[str]]:
    """The text cut at its punctuation, each piece as `wer.normalize` tokens. Cutting first
    keeps "Medic 708, 7 Alpha 1" from becoming the number 7087."""
    return [toks for piece in _PAUSE.split(text) if (toks := wer.normalize(piece))]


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


def score_call(gold: str, fields: Mapping, hyp: str) -> CallScore:
    """Score one system's transcript of one call against its gold label."""
    named = units(hyp)
    if fields.get("no_speech"):
        return CallScore(wrong=len(named), no_speech=True, false_report=bool(hyp.strip()))
    truth = units(gold)
    partial = labels.MARKER in gold or bool(fields.get("unsure"))
    extra = len(named - truth)
    edits = None if partial else wer.score_text(gold, hyp)
    return CallScore(
        right=len(named & truth), missed=len(truth - named),
        wrong=0 if partial else extra, unjudged=extra if partial else 0,
        errors=edits.errors if edits else 0, words=edits.ref_words if edits else 0,
        box=None if _box(gold) is None else _box(hyp) == _box(gold),
        time=None if _time(gold) is None else _time(hyp) == _time(gold))


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _rates(scores: Sequence[CallScore]) -> dict[str, float | None]:
    right = sum(s.right for s in scores)
    return {"precision": _ratio(right, right + sum(s.wrong for s in scores)),
            "coverage": _ratio(right, right + sum(s.missed for s in scores)),
            "wer": _ratio(sum(s.errors for s in scores), sum(s.words for s in scores))}


def totals(scores: Sequence[CallScore]) -> dict:
    """Counts and rates over calls. `reported` is how many decisions precision rests on."""
    right, wrong = sum(s.right for s in scores), sum(s.wrong for s in scores)
    boxes = [s.box for s in scores if s.box is not None]
    times = [s.time for s in scores if s.time is not None]
    return {"calls": len(scores), **_rates(scores),
            "right": right, "reported": right + wrong,
            "gold_units": right + sum(s.missed for s in scores),
            "unjudged": sum(s.unjudged for s in scores),
            "word_errors": sum(s.errors for s in scores), "words": sum(s.words for s in scores),
            "wer_calls": sum(1 for s in scores if s.words),
            "box_right": sum(boxes), "box_of": len(boxes),
            "time_right": sum(times), "time_of": len(times),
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


def _load(corpus_dir: Path, spec: str, clip_ids: Sequence[str]) -> tuple[str, dict[str, str]]:
    name, _, folder = spec.partition("=")
    if not name:
        raise ScoreError("a system needs a name: NAME or NAME=FOLDER, not %r" % spec)
    if folder:
        if not Path(folder).is_dir():
            raise ScoreError("system %s: %s is not a folder" % (name, folder))
        texts = {}
        for c in clip_ids:
            try:
                texts[c] = (Path(folder) / (c + ".txt")).read_text()
            except FileNotFoundError:
                pass
    else:
        texts = {c: t[name] for c in clip_ids if name in (t := labels.transcripts(corpus_dir, c))}
    lacking = [c for c in clip_ids if c not in texts]
    if lacking:
        raise ScoreError("system %s has no transcript for %d of %d scored calls (first: %s)"
                         % (name, len(lacking), len(clip_ids), lacking[0]))
    return name, texts


def score(corpus_dir, splits: Mapping, systems: Sequence[str], days: str = "not-test",
          boot: int = BOOT, seed: int = SEED) -> dict:
    """The report for `systems` on the gold calls of the chosen days."""
    corpus_dir = Path(corpus_dir)
    if not systems:
        raise ScoreError("name at least one system to score")
    if days not in DAYS:
        raise ScoreError("days is one of %s, not %r" % (", ".join(DAYS), days))
    which = days
    named = set(splits["dev" if which == "dev" else "test"])
    calls = []
    for clip in sorted(bakeoff_corpus.load_manifest(corpus_dir), key=lambda c: c["id"]):
        day = dataset.shift_day(clip["start"])
        if (day in named) == (which == "not-test"):
            continue
        label = labels.current(corpus_dir, clip["id"])
        if label is not None and label["tier"] == "gold":
            calls.append((clip["id"], day, label))
    if not calls:
        raise ScoreError("no gold calls %s" % DAYS[which])
    ids, days = [c[0] for c in calls], [c[1] for c in calls]
    draws = resamples(days, boot, seed)

    report = {"stage": STAGE, "days": sorted(set(days)), "calls": len(calls), "boot": boot, "seed": seed,
              "scored": which, "systems": {}, "against": {}}
    sampled: dict[str, list[dict]] = {}
    for spec in systems:
        name, texts = _load(corpus_dir, spec, ids)
        if name in report["systems"]:
            raise ScoreError("system %s is named twice" % name)
        scores = [score_call(label["text"], label.get("fields") or {}, texts[c]) for c, _, label in calls]
        sampled[name] = [_rates([scores[i] for i in idx]) for idx in draws]
        pooled = totals(scores)
        for rate in RATES:
            pooled[rate + "_ci"] = _interval([r[rate] for r in sampled[name]])
        report["systems"][name] = {
            "pooled": pooled,
            "days": {day: totals([s for s, d in zip(scores, days) if d == day]) for day in report["days"]}}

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


def render(report: Mapping) -> str:
    """The report as text: rates in percent, intervals at 95 %."""
    lines = ["%s; gold calls %s: %d calls on %d shift days (%s); %d resamples, seed %d"
             % (report["stage"], DAYS[report["scored"]], report["calls"],
                len(report["days"]), ", ".join(report["days"]), report["boot"], report["seed"]), ""]
    for name, system in report["systems"].items():
        p = system["pooled"]
        lines += [name,
                  "  unit precision %s (%s), %d of %d reported units right"
                  % (_pct(p["precision"]), _span(p["precision_ci"]), p["right"], p["reported"]),
                  "  unit coverage  %s (%s), %d of %d gold units; %d extra units unjudged"
                  % (_pct(p["coverage"]), _span(p["coverage_ci"]), p["right"], p["gold_units"], p["unjudged"]),
                  "  word errors    %s (%s), %d of %d words on %d fully heard calls"
                  % (_pct(p["wer"]), _span(p["wer_ci"]), p["word_errors"], p["words"], p["wer_calls"]),
                  "  box area right %d of %d; time right %d of %d; text on %d of %d no-speech calls"
                  % (p["box_right"], p["box_of"], p["time_right"], p["time_of"],
                     p["false_reports"], p["no_speech_calls"])]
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
            "%s %s (%s)" % ("unit " + r if r != "wer" else "word errors", _pct(diffs[r]["diff"], True),
                            _span(diffs[r]["ci"], True)) for r in RATES))
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score transcripts against the gold label records.")
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--system", action="append", default=[], metavar="NAME[=FOLDER]",
                        help="an engine in the label records, or a folder of <clip>.txt; the first is the baseline")
    parser.add_argument("--days", choices=sorted(DAYS), default="not-test",
                        help="which gold to score (default: %(default)s); dev for a trained model")
    parser.add_argument("--json", type=Path, help="also write the report here as JSON")
    parser.add_argument("--boot", type=int, default=BOOT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    try:
        report = score(args.corpus, dataset.load_splits(args.splits), args.system,
                       days=args.days, boot=args.boot, seed=args.seed)
    except (ScoreError, dataset.DatasetError, labels.LabelError, bakeoff_corpus.SelectionError) as e:
        print("score: %s" % e, file=sys.stderr)
        return 1
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + "\n")
    print(render(report), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
