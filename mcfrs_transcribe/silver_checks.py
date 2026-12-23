"""The free checks a merged transcript passes before it trains (ADR 0009 decision 4).

A silver label is a model's merge of the engines' transcripts. It trains only when
`checks` is true on its label record. This module decides that from the label alone, with
no request to any service:

- **marker:** the text has no `[?]`. The merge writes one where the engines left it
  unsure, and those drafts are the worst.
- **unit:** the text names at least one unit, and every unit it names is on the apparatus
  roster. A unit from another county fails; that costs good calls, on purpose. A text with
  no unit fails too: nothing to check is not a pass, and a garbled unit is no unit at all.
- **time:** the text ends with the four-digit time, and it is within `TIME_SLACK_MIN`
  minutes of the clock when the transmission ended; or it ends with the box area, two to
  four digits, because dispatchers sometimes leave the time out. A dispatch heard to its
  end ends one of those ways, so this also drops clipped and partial dispatches, and
  everything that is not a dispatch.

What the checks are worth, measured against gold, is in ADR 0009, "As built".

    uv run python -m mcfrs_transcribe.silver_checks --corpus corpus/label [--write] [--recheck] [--skip-file FILE] [--route NAME]

Without `--write` it only counts. With it, each passing silver is appended again with
`checks: true`; nothing else is touched. `--recheck` also looks at silvers already marked,
and with `--write` appends one that no longer passes again with `checks: false`: for when a
check has been tightened. `--skip-file` names clips to leave alone, one ID per line. It
prints counts only, never a transcript.

**A silver made by a route is not judged unless the route is named.** A draft from the second
merge (`corpus_merge --fine-tuned`, `route: fine-tuned:<engine>`) is partly the output of a
fine-tuned model, and whether such a draft may train once it passes these checks is decided
for each model, from a measurement on gold (`mcfrs_transcribe/merge_trial.py`). Until
`--route fine-tuned:<engine>` says so, those drafts are counted and left with `checks: false`.
"""

from __future__ import annotations

import argparse
import datetime
import re
import sys
import zoneinfo
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from mcfrs_api import reference
from mcfrs_api.parsers.unit import DEFAULT_NOMENCLATURE

from bakeoff import corpus as bakeoff_corpus
from bakeoff import dataset, labels

TIME_SLACK_MIN = 2
ORDER = ("marker", "unit", "time")

# "Alpha" .. "Zulu" after a unit's number is its letter ("Ambulance 708 Bravo" is A708B).
_PHONETIC = ("Alpha Bravo Charlie Delta Echo Foxtrot Golf Hotel India Juliett Kilo Lima Mike November "
             "Oscar Papa Quebec Romeo Sierra Tango Uniform Victor Whiskey Xray Yankee Zulu").split()
_PREFIXES = {entry.prefix for entry in DEFAULT_NOMENCLATURE}


def _by_name() -> dict[str, str]:
    """Each unit type's words to its prefix. The nomenclature gives some types two prefixes
    (Brush is B and BR, Utility is UT and U): the one the pinned roster's units carry is the
    one a type's words mean, else the first listed. Taking whichever came last read "Brush
    705" as BR705, a unit no roster holds, so such a draft failed its unit check."""
    carried = {m.group(0) for s in reference.stations() for a in s.apparatus_parsed
               if (m := re.match(r"[A-Z]+", a.unit))}
    out: dict[str, str] = {}
    for entry in DEFAULT_NOMENCLATURE:
        name = entry.type.casefold()
        if name not in out or (entry.prefix in carried and out[name] not in carried):
            out[name] = entry.prefix
    return out


_BY_NAME = _by_name()
_UNIT = re.compile(
    r"\b(?:(?P<name>" + "|".join(re.escape(n) for n in sorted(_BY_NAME, key=len, reverse=True)) + r")"
    r"|(?P<prefix>" + "|".join(sorted(_PREFIXES, key=len, reverse=True)) + r"))"
    r"\s+(?P<number>\d{3})\b(?:\s+(?P<letter>" + "|".join(_PHONETIC) + r")\b)?",
    re.IGNORECASE)
_TIME_AT_END = re.compile(r"(?<![\d])(\d{4})\W*$")
_BOX_AREA_AT_END = re.compile(r"\bbox area \d{2,4}\W*$", re.IGNORECASE)


def roster() -> frozenset[str]:
    """Every unit on the pinned roster, in dispatch form ("PE708", "A708B")."""
    return frozenset(a.unit for s in reference.stations() for a in s.apparatus_parsed)


def units(text: str) -> list[str]:
    """The units a transcript names, in dispatch form. A unit type said as letters counts
    only when written in capitals, as the style guide writes it."""
    found = []
    for m in _UNIT.finditer(text):
        if m.group("prefix") and m.group("prefix") not in _PREFIXES:
            continue                                   # "a 100 block", "e 300": not a unit said as letters
        prefix = m.group("prefix") or _BY_NAME[m.group("name").casefold()]
        letter = m.group("letter")[0].upper() if m.group("letter") else ""
        found.append(prefix + m.group("number") + letter)
    return found


def _ended(clip: Mapping) -> datetime.datetime | None:
    def utc(value):
        return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    try:
        end = utc(clip["end"]) if clip.get("end") else utc(clip["start"]) + datetime.timedelta(
            seconds=float(clip["duration_s"]))
        return end.astimezone(zoneinfo.ZoneInfo(dataset.TIMEZONE))
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def _time_ok(text: str, clip: Mapping) -> bool:
    said, end = _TIME_AT_END.search(text.strip()), _ended(clip)
    if not said or end is None:
        return False
    near = {(end + datetime.timedelta(minutes=d)).strftime("%H%M")
            for d in range(-TIME_SLACK_MIN, TIME_SLACK_MIN + 1)}
    return said.group(1) in near


def failures(text: str, clip: Mapping, on_roster: Collection[str] | None = None) -> list[str]:
    """The checks `text` fails for `clip` (a manifest entry), in `ORDER`; empty means it passes."""
    on_roster = roster() if on_roster is None else on_roster
    failed = set()
    if labels.MARKER in text:
        failed.add("marker")
    named = units(text)
    if not named or any(u not in on_roster for u in named):
        failed.add("unit")
    if not (_time_ok(text, clip) or _BOX_AREA_AT_END.search(text)):
        failed.add("time")
    return [name for name in ORDER if name in failed]


@dataclass
class Summary:
    passed: int = 0
    failed: int = 0
    written: int = 0
    skipped: int = 0
    would_unmark: int = 0
    unmarked: int = 0
    untrusted: int = 0                 # silvers made by a route that was not named: not looked at
    reasons: dict[str, int] = field(default_factory=dict)


def check_corpus(corpus_dir: Path, write: bool = False, skip: Collection[str] = (), recheck: bool = False,
                 routes: Collection[str] = ()) -> Summary:
    """Check every clip whose label in force is a silver not yet checked. With `write`, a
    passing one is appended again, same text, fields and route, with checks true. With `recheck`,
    silvers already marked are checked as well, and with `write` one that fails is appended
    again with checks false. A silver that names a `route` (`bakeoff/labels.py`) is counted
    and left alone unless `routes` names that route."""
    on_roster, summary, reasons = roster(), Summary(), Counter()
    for clip in bakeoff_corpus.load_manifest(corpus_dir):
        cur = labels.current(corpus_dir, clip["id"])
        if not cur or cur.get("tier") != "silver" or (cur.get("checks") and not recheck):
            continue
        if clip["id"] in skip:
            summary.skipped += 1
            continue
        if cur.get("route") and cur["route"] not in routes:
            summary.untrusted += 1
            continue
        failed = failures(cur["text"], clip, on_roster)
        if cur.get("checks"):
            if failed:
                summary.would_unmark += 1
                if write:
                    labels.add_label(corpus_dir, clip["id"], cur["text"], "silver", fields=cur.get("fields"),
                                     model=cur["model"], checks=False, route=cur.get("route"))
                    summary.unmarked += 1
            continue
        if failed:
            summary.failed += 1
            reasons.update(failed)
            continue
        summary.passed += 1
        if write:
            labels.add_label(corpus_dir, clip["id"], cur["text"], "silver", fields=cur.get("fields"),
                             model=cur["model"], checks=True, route=cur.get("route"))
            summary.written += 1
    summary.reasons = dict(reasons)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m mcfrs_transcribe.silver_checks")
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--write", action="store_true", help="mark the passing silvers as checked")
    p.add_argument("--recheck", action="store_true", help="also check silvers already marked; with --write, "
                                                           "take the mark off those that fail")
    p.add_argument("--skip-file", type=Path, help="clip IDs to leave alone, one per line")
    p.add_argument("--route", action="append", default=[], metavar="NAME",
                   help="also judge the silvers made by this route, e.g. fine-tuned:<engine> (repeatable)")
    a = p.parse_args(argv)
    skip = set(a.skip_file.read_text().split()) if a.skip_file else set()
    s = check_corpus(a.corpus, write=a.write, skip=skip, recheck=a.recheck, routes=set(a.route))
    print("unchecked silvers: %d pass, %d fail %s, %d skipped; %d marked checked"
          % (s.passed, s.failed, s.reasons, s.skipped, s.written))
    if s.untrusted:
        print("silvers made by a route not named with --route, left alone: %d" % s.untrusted)
    if a.recheck:
        print("marked silvers that no longer pass: %d; %d unmarked" % (s.would_unmark, s.unmarked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
