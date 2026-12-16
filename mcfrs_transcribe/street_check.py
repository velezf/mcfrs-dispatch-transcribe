"""The streets a transcript names, checked against the county's list (ADR 0010 decision 3).

A flag is a reason to listen again, never a correction and never proof of a mistake: some
real streets are missing from the list. A street is flagged when the list does not have it
(with the names most like it) or has it without the house number said. Calls into another
county are left alone, since the list ends at the county line.

Measured 2026-12-16 on the drafts of 203 gold calls off the test days: 272 of 276 streets the
list has were the gold's; of 41 it lacks, 24 were not. A missing number said nothing (the
street was right 16 times of 16: the list's ranges have gaps), so it is counted and no more.

    uv run python -m mcfrs_transcribe.street_check --corpus corpus/label --streets FILE [--out HINTS]

FILE is what `bin/import-streets` in mcfrs-incidents writes. It looks at every draft (silver
label in force), prints counts only, and changes no label. `--out` writes one JSON line per
flagged draft for the correction page (`bakeoff label --hints`): the clip, the revision
looked at, and a note. Exit 2 when there is no list to check against.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from mcfrs_api.services.streets import StreetIndex, load_snapshot

from bakeoff import corpus as bakeoff_corpus
from bakeoff import labels

# Street types that say "street" by themselves. Others on the list ("run", "center", "end",
# "close") are everyday words in a dispatch and would raise false alarms.
TYPES = ("Road|Street|Avenue|Drive|Lane|Court|Way|Place|Circle|Boulevard|Terrace|Pike|Parkway|Highway")
_STREET = re.compile(
    r"(?:(?<![\w.-])(?P<number>\d{1,5})\s+)?"
    r"(?P<street>(?:(?:[A-Z][\w'’.-]*|\d+(?:st|nd|rd|th))\s+){1,5}(?:" + TYPES + r")\b(?:\s+(?:North|South|East|West)\b)?)")
_CROSS = re.compile(r"\b[Cc]ross [Ss]treets?\b")
_TRAFFIC_LANE = re.compile(r"(?:Center|Left|Right|Middle|Express|Local|Turn|Fast|Slow|Travel) Lane", re.IGNORECASE)
_ELSEWHERE = re.compile(r"\bmutual aid\b", re.IGNORECASE)


def named(text: str) -> list[tuple[int | None, str]]:
    """(house number or None, street) for each street `text` names, in order."""
    found = []
    for part in _CROSS.sub(",", text).split(","):
        for m in _STREET.finditer(part):
            if not _TRAFFIC_LANE.fullmatch(m["street"]):
                found.append((int(m["number"]) if m["number"] else None, m["street"]))
    return found


def flags(text: str, index: StreetIndex) -> list[dict]:
    """What the list does not support, one entry per street, in order."""
    if _ELSEWHERE.search(text):
        return []
    out = []
    for number, street in named(text):
        words = street.split()
        # "Outside Example Road": the street may start later than the capitals do
        tries = [index.check(" ".join(words[i:]), number) for i in range(len(words) - 1)]
        known = next((t for t in tries if t.status != "not_found"), None)
        if known is None:
            best = next((t for t in tries if t.suggestions), tries[0])
            out.append({"street": street, "number": number, "status": "not_found", "suggestions": list(best.suggestions)})
        elif known.status == "number_not_on_street":
            out.append({"street": street, "number": number, "status": known.status, "suggestions": []})
    return out


def note(found: list[dict]) -> str:
    """The flags as the correction page shows them."""
    said = []
    for f in found:
        if f["suggestions"]:
            said.append("%s is not on the county's list; alike there: %s."
                        % (f["street"], ", ".join(s.title() for s in f["suggestions"])))
        else:
            said.append("%s is not on the county's list." % f["street"])
    return " ".join(said)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m mcfrs_transcribe.street_check")
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--streets", type=Path, required=True, help="the county list, from mcfrs-incidents bin/import-streets")
    p.add_argument("--out", type=Path, help="write the correction page's hints here")
    a = p.parse_args(argv)
    index = load_snapshot(a.streets)
    if not len(index):
        print("street_check: no streets in %s: nothing was checked" % a.streets, file=sys.stderr)
        return 2
    drafts, count, hints = Counter(), Counter(), []
    for clip in bakeoff_corpus.load_manifest(a.corpus):
        cur = labels.current(a.corpus, clip["id"])
        if not cur or cur["tier"] != "silver":
            continue
        kind = "may train" if cur["checks"] else "do not train"
        drafts[kind] += 1
        found = flags(cur["text"], index)
        count.update({f["status"] if f["status"] != "not_found" or f["suggestions"] else "not_found, nothing alike" for f in found})
        found = [f for f in found if f["status"] == "not_found"]
        if found:
            count[kind] += 1
            hints.append({"id": clip["id"], "rev": cur["rev"], "note": note(found)})
    print("street check: %d of %d drafts flagged (%s); %s" % (
        len(hints), sum(drafts.values()), ", ".join("%s: %d of %d" % (k, count[k], n) for k, n in sorted(drafts.items())),
        ", ".join("%s %d" % (k, count[k]) for k in sorted(count) if k not in drafts) or "no flags"))
    if a.out:
        tmp = a.out.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o640)
        with open(fd, "w") as f:
            f.writelines(json.dumps(h) + "\n" for h in hints)
        tmp.replace(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
