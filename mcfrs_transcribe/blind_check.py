"""The blind check of the gold (ADR 0013 decision 2; ADR 0015 action 4 and section 4, P1).

Gold is corrected from a merged draft, so where the audio leaves a choice open it may follow
the draft. This sizes that: a person transcribes some dev gold calls again from the audio
alone, and the result is compared with the corrected gold.

    uv run python -m mcfrs_transcribe.blind_check draw --corpus corpus/label \\
        --splits config/splits.json --out corpus/blind-1
    python3 -m bakeoff label --corpus corpus/blind-1 --port <a free one>     # type each call
    uv run python -m mcfrs_transcribe.blind_check score --corpus corpus/label --blind corpus/blind-1

**The draw** writes a side corpus: a manifest of the drawn calls and a copy of their audio,
and no label record, so the correction page opens every call with an empty box, no guess
and no engine's transcript. What is typed there is saved in the side corpus and never
touches the gold. The calls come from the dev days' gold with speech:

- `HARD` calls where the gold names a unit that no engine's transcript names (ADR 0015 H3:
  can a person hearing the audio alone tell what every engine missed?), then
- `RANDOM` of the rest, taking turns across shift days and day and night.

Both are drawn by a hash of the seed and the call's ID, so the same seed draws the same
calls on any machine. `draw.json` in the side corpus records the seed, the two groups and
the gold revision in force for each call; the manifest is in the draw's order, which does
not tell the groups apart. Fewer hard calls than asked for are all taken and counted. The
test days are never drawn: their gold is heard blind only if this check says so.

**The comparison** is with the gold revision recorded at the draw, so a correction made
after hearing a call again does not move the result; how many calls have newer gold is
reported. Word errors are counted by `bakeoff/wer.py` with the corrected gold as the
reference, units by `mcfrs_transcribe/score.py`, each unit one side has and the other lacks
counting once. A gold the person could not fully hear (the guide's marker, or unsure) gives
no words to compare and its extra units are unjudged, as in the scorer.

**The rule** (ADR 0013 decision 2) is read on the random calls only, once all of them are
typed: more than `WORDS_APART` of the words apart, or any unit, and held-out gold is done
blind from then on. The hard calls are reported beside it and decide nothing.

It prints counts and rates, and with `--ids` the IDs of the calls that differ on a unit;
never a transcript.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

from bakeoff import corpus as bakeoff_corpus
from bakeoff import dataset, labels
from mcfrs_transcribe import score as scoring

RANDOM = 30               # ADR 0015 section 4, P1
HARD = 10
WORDS_APART = 0.015       # ADR 0013 decision 2: "more than about 1.5 % of words"
SEED = 15
DRAW = "draw.json"
GROUPS = ("random", "hard")


class BlindError(Exception):
    """The blind check cannot be drawn or scored as asked."""


def _place(seed: int, clip_id: str) -> str:
    return hashlib.sha256(("blind-check:%d:%s" % (seed, clip_id)).encode()).hexdigest()


def _missed_by_every_engine(corpus_dir: Path, clip_id: str, gold: str) -> bool:
    said = labels.transcripts(corpus_dir, clip_id)
    if not said:
        return False
    written = set().union(*(scoring.units(text) for text in said.values()))
    return bool(scoring.units(gold) - written)


def draw(corpus_dir, splits: Mapping, out, random_n: int = RANDOM, hard_n: int = HARD, seed: int = SEED) -> dict:
    """Write the side corpus at `out` and return the counts."""
    corpus_dir, out = Path(corpus_dir), Path(out)
    if out.exists():
        raise BlindError("%s exists: a draw is made once, into a new folder" % out)
    bakeoff_corpus.check_private(out)
    dev = set(splits["dev"])
    pool, hard_pool = {}, []
    for clip in bakeoff_corpus.load_manifest(corpus_dir):
        if dataset.shift_day(clip["start"]) not in dev:
            continue
        label = labels.current(corpus_dir, clip["id"])
        if label is None or label["tier"] != "gold" or (label.get("fields") or {}).get("no_speech"):
            continue
        pool[clip["id"]] = (clip, label)
        if _missed_by_every_engine(corpus_dir, clip["id"], label["text"]):
            hard_pool.append(clip["id"])
    if not pool:
        raise BlindError("no gold with speech on the dev days %s" % ", ".join(sorted(dev)))

    def by_draw(ids):
        return sorted(ids, key=lambda c: _place(seed, c))

    hard = by_draw(hard_pool)[:hard_n]
    groups: dict[tuple, list[str]] = {}
    for c in by_draw(set(pool) - set(hard)):
        start = pool[c][0]["start"]
        groups.setdefault((dataset.shift_day(start), dataset.band(start)), []).append(c)
    turns = [groups[k] for k in sorted(groups)]
    rest = [g[n] for n in range(max((len(g) for g in turns), default=0)) for g in turns if n < len(g)]
    chosen = rest[:random_n]

    out.mkdir(parents=True, mode=0o750)
    clips = [pool[c][0] for c in by_draw(chosen + hard)]
    for clip in clips:
        target = out / clip["wav"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(corpus_dir / clip["wav"], target)
    _write(out / bakeoff_corpus.MANIFEST, {"format": bakeoff_corpus.MANIFEST_FORMAT,
                                          "selection": {"blind_check": True}, "clips": clips})
    _write(out / DRAW, {"seed": seed, "dev_days": sorted(dev), "random": chosen, "hard": hard,
                        "gold_rev": {c: pool[c][1]["rev"] for c in chosen + hard}})
    return {"dev_gold_with_speech": len(pool), "hard_available": len(hard_pool),
            "random": len(chosen), "hard": len(hard)}


def _write(path: Path, value) -> None:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o640), "w") as f:
        f.write(json.dumps(value, indent=1) + "\n")


def _gold_at(corpus_dir: Path, clip_id: str, rev: int) -> dict:
    for entry in labels.history(corpus_dir, clip_id):
        if entry["kind"] == "label" and entry.get("tier") == "gold" and entry["rev"] == rev:
            return entry
    raise BlindError("%s has no gold revision %d: is this the corpus the draw was made from?" % (clip_id, rev))


def score(corpus_dir, blind_dir) -> dict:
    """Compare what was typed blind with the gold in force at the draw."""
    corpus_dir, blind_dir = Path(corpus_dir), Path(blind_dir)
    try:
        record = json.loads((blind_dir / DRAW).read_text())
    except FileNotFoundError:
        raise BlindError("no %s in %s: not a blind check's folder" % (DRAW, blind_dir)) from None
    report: dict = {"seed": record["seed"], "dev_days": record["dev_days"], "gold_changed_since_the_draw": 0}
    for group in GROUPS:
        t = {"drawn": len(record[group]), "done": 0, "words": 0, "errors": 0, "word_calls": 0,
             "unit_differences": 0, "unjudged_units": 0, "calls_with_a_unit_apart": 0,
             "box_apart": 0, "time_apart": 0, "heard_as_no_speech": 0, "apart": []}
        for clip_id in record[group]:
            rev = record["gold_rev"][clip_id]
            gold = _gold_at(corpus_dir, clip_id, rev)
            now = labels.current(corpus_dir, clip_id)
            report["gold_changed_since_the_draw"] += now is None or now["rev"] != rev
            typed = labels.current(blind_dir, clip_id)
            if typed is None or typed["tier"] != "gold":
                continue
            s = scoring.score_call(gold["text"], gold.get("fields") or {}, typed["text"])
            t["done"] += 1
            t["words"] += s.words
            t["errors"] += s.errors
            t["word_calls"] += s.words > 0
            t["unit_differences"] += s.wrong + s.missed
            t["unjudged_units"] += s.unjudged
            t["box_apart"] += s.box is False
            t["time_apart"] += s.time is False
            t["heard_as_no_speech"] += not typed["text"].strip()
            if s.wrong + s.missed:
                t["calls_with_a_unit_apart"] += 1
                t["apart"].append(clip_id)
        t["words_apart"] = t["errors"] / t["words"] if t["words"] else None
        report[group] = t
    first = report["random"]
    finished = first["drawn"] > 0 and first["done"] == first["drawn"]
    report["blind_from_here_on"] = (
        bool(first["unit_differences"]) or (first["words_apart"] or 0) > WORDS_APART) if finished else None
    return report


def render(report: Mapping, ids: bool = False) -> str:
    lines = ["Blind check of the gold on the dev days %s (seed %d)." % (", ".join(report["dev_days"]), report["seed"]),
             "Compared with the gold in force at the draw; %d call(s) have newer gold since." % report["gold_changed_since_the_draw"],
             ""]
    for group, title in (("random", "Random calls, by day and band"), ("hard", "Calls with a unit no engine wrote")):
        t = report[group]
        share = "no words to compare" if t["words_apart"] is None else "%.1f %% of words apart (%d of %d, on %d calls)" % (
            100 * t["words_apart"], t["errors"], t["words"], t["word_calls"])
        lines += ["%s: %d of %d typed" % (title, t["done"], t["drawn"]),
                  "  " + share,
                  "  units apart: %d, on %d call(s); unjudged: %d" % (t["unit_differences"], t["calls_with_a_unit_apart"], t["unjudged_units"]),
                  "  box area apart: %d; time apart: %d; heard as no speech: %d" % (t["box_apart"], t["time_apart"], t["heard_as_no_speech"])]
        if ids and t["apart"]:
            lines += ["  differ on a unit: " + " ".join(t["apart"])]
        lines.append("")
    verdict = report["blind_from_here_on"]
    rule = "more than %.1f %% of words apart, or any unit, on the random calls" % (100 * WORDS_APART)
    if verdict is None:
        lines.append("No verdict yet: every random call has to be typed first. The rule: %s." % rule)
    else:
        lines.append("Held-out gold is done blind from here on: %s. The rule: %s." % ("YES" if verdict else "no", rule))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The blind check of the gold: draw the calls, then compare.")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draw", help="write a side corpus of dev gold calls with no label, to type from the audio alone")
    d.add_argument("--corpus", required=True, type=Path)
    d.add_argument("--splits", required=True, type=Path)
    d.add_argument("--out", required=True, type=Path, help="a new folder under the gitignored corpus")
    d.add_argument("--random", type=int, default=RANDOM, help="calls drawn by day and band (default: %(default)s)")
    d.add_argument("--hard", type=int, default=HARD, help="calls with a unit no engine wrote (default: %(default)s)")
    d.add_argument("--seed", type=int, default=SEED)
    s = sub.add_parser("score", help="compare what was typed blind with the gold in force at the draw")
    s.add_argument("--corpus", required=True, type=Path)
    s.add_argument("--blind", required=True, type=Path, help="the folder `draw` wrote")
    s.add_argument("--json", type=Path, help="also write the report here as JSON")
    s.add_argument("--ids", action="store_true", help="list the calls that differ on a unit")
    args = parser.parse_args(argv)
    try:
        if args.command == "draw":
            counts = draw(args.corpus, dataset.load_splits(args.splits), args.out,
                          random_n=args.random, hard_n=args.hard, seed=args.seed)
            print("drew %(random)d random and %(hard)d hard call(s) from %(dev_gold_with_speech)d dev gold calls with "
                  "speech; %(hard_available)d have a unit no engine wrote" % counts)
            return 0
        report = score(args.corpus, args.blind)
    except (BlindError, dataset.DatasetError, labels.LabelError, bakeoff_corpus.SelectionError,
            bakeoff_corpus.PrivacyError) as e:
        print("blind_check: %s" % e, file=sys.stderr)
        return 1
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + "\n")
    print(render(report, ids=args.ids), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
