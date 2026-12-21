"""python3 -m bakeoff.top_up: the top-up of the earlier held-out days (ADR 0015 actions 2 and 3).

Before DRAWN_FROM (`bakeoff/label_page.py`) the correction page served a held-out shift day
oldest call first within its day and night band, so those days' gold comes from the first
hours of each band and says little about the rest of the day (ADR 0015 R1). The top-up gives
each such day PER_BIN more calls from each of its THIN_BINS three-hour bins with the least
gold, chosen the way the page draws a held-out day now: within a bin, in the order of
`label_page._draw`, which a call's ID fixes and nothing else.

    python3 -m bakeoff.top_up draw --corpus corpus/label --splits config/splits.json --split dev --out LIST
    python3 -m bakeoff.top_up bring --corpus corpus/label --list LIST --first FILE
    python3 -m bakeoff.top_up count --corpus corpus/label --list LIST

- **draw** writes the list once and never replaces it: the list is the record of which gold
  is top-up, so that it can be reported apart from the gold that was there (action 3;
  `mcfrs_transcribe/score.py --calls` takes such a file). `--split` may be given twice; one
  list per split keeps the test days' top-up apart from the dev days'.
  - Only the split's shift days before DRAWN_FROM are drawn: later ones are drawn by the page.
  - A day's thin bins are those with the least gold when the draw is made, the earlier bin
    where two have as much; a bin without a call is no bin.
  - A call that is gold already is never drawn, and a bin gives what it has when fewer than
    PER_BIN of its calls are left. No draft and no engine has a say.
  - The list's order: the days take turns, and within a day its thin bins, so the calls
    heard so far are spread over days and hours wherever the listening stops.
- **bring** puts the listed calls that are not gold yet at the top of a list of the page's
  (`bakeoff label --first`), in the draw's order, above what that list held.
- **count** says how many of the listed calls are gold, in all and by shift day.

Every command prints counts and shift days only: never a call's ID or a word of it.
"""
import argparse
import os
import pathlib
import sys

from bakeoff import corpus, dataset, label_page, labels

PER_BIN = 4          # "four calls a bin is 24 a day" (ADR 0015 R1)
THIN_BINS = 6        # of the eight three-hour bins of a shift day


class TopUpError(Exception):
    """The draw cannot be made, or a list cannot be read."""


def _bin(clip):
    return dataset.shift_hour(clip["start"]) // label_page.BIN_HOURS


def draw(clips, split_of, done, splits=("dev",), per_bin=PER_BIN, thin=THIN_BINS):
    """The IDs of the top-up, in its order. `split_of`: shift day to split; `done`: the IDs
    of the calls that are gold; `splits`: whose days to draw."""
    done = set(done)
    days = {}
    for clip in clips:
        day = dataset.shift_day(clip["start"])
        if split_of.get(day) in splits and day < label_page.DRAWN_FROM:
            days.setdefault(day, {}).setdefault(_bin(clip), []).append(clip["id"])
    if not days:
        raise TopUpError("no held-out day of %s before %s among the %d clips"
                         % (" or ".join(splits), label_page.DRAWN_FROM, len(clips)))
    queues = []                                  # one per thin bin: (bin's place in its day, day, calls)
    for day, bins in sorted(days.items()):
        by_gold = sorted(bins, key=lambda b: (sum(1 for i in bins[b] if i in done), b))
        for place, b in enumerate(sorted(by_gold[:thin])):
            waiting = sorted((i for i in bins[b] if i not in done), key=label_page._draw)
            queues.append((place, day, waiting[:per_bin]))
    out = []
    for n in range(per_bin):                     # a round takes one call from every thin bin of every day
        out += [calls[n] for _, _, calls in sorted(queues) if n < len(calls)]
    return out


def _gold(corpus_dir, clip_id):
    current = labels.current(corpus_dir, clip_id)
    return current is not None and current["tier"] == "gold"


def state(ids, corpus_dir):
    """How far the top-up is: listed and gold calls, in all and by shift day, and how many
    listed calls the corpus's manifest does not hold (`missing`)."""
    start = {c["id"]: c["start"] for c in corpus.load_manifest(corpus_dir)}
    out = {"listed": len(ids), "gold": 0, "missing": 0, "days": {}}
    for clip_id in ids:
        if clip_id not in start:
            out["missing"] += 1
            continue
        day = out["days"].setdefault(dataset.shift_day(start[clip_id]), {"listed": 0, "gold": 0})
        day["listed"] += 1
        if _gold(corpus_dir, clip_id):
            day["gold"] += 1
            out["gold"] += 1
    out["days"] = dict(sorted(out["days"].items()))
    return out


def bring(ids, corpus_dir, first):
    """Put the listed calls that are not gold yet at the top of `first`, a list of the
    page's, in the draw's order and each once. Returns `state`'s counts and `waiting`."""
    first, listed = pathlib.Path(first), set(ids)
    out = state(ids, corpus_dir)
    waiting = [i for i in dict.fromkeys(ids) if not _gold(corpus_dir, i)]
    rest = [i for i in (first.read_text().split() if first.exists() else []) if i not in listed]
    new = first.with_name(first.name + ".new")
    new.write_text("".join(i + "\n" for i in waiting + rest))
    os.replace(new, first)
    return dict(out, waiting=len(waiting))


def _count_lines(s):
    lines = ["top-up: %d of %d listed calls are gold" % (s["gold"], s["listed"])]
    lines += ["  %s: %d of %d" % (day, d["gold"], d["listed"]) for day, d in s["days"].items()]
    if s["missing"]:
        lines.append("  not in the manifest: %d" % s["missing"])
    return lines


def _run(a):
    if a.cmd == "draw":
        out = pathlib.Path(a.out)
        if out.exists():
            raise TopUpError("%s is already there: the draw is made once" % out)
        clips = corpus.load_manifest(a.corpus)
        split_of = {day: name for name, days in dataset.load_splits(a.splits).items() for day in days}
        ids = draw(clips, split_of, {c["id"] for c in clips if _gold(a.corpus, c["id"])}, tuple(a.split))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(i + "\n" for i in ids))
        s = state(ids, a.corpus)
        return (["drew %d calls into %s: %d from each of a day's %d three-hour bins with the least gold"
                 % (len(ids), out, PER_BIN, THIN_BINS)]
                + ["  %s: %d" % (day, d["listed"]) for day, d in s["days"].items()])
    try:
        ids = pathlib.Path(a.list).read_text().split()
    except OSError as e:
        raise TopUpError("cannot read the list %s: %s" % (a.list, e.strerror or e)) from None
    if a.cmd == "bring":
        r = bring(ids, a.corpus, a.first)
        return _count_lines(r) + ["  waiting on the page: %d, at the top of %s" % (r["waiting"], a.first)]
    return _count_lines(state(ids, a.corpus))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m bakeoff.top_up", description=(__doc__ or "").split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw", help="the calls of the top-up, written once")
    d.add_argument("--splits", required=True, help="the splits file that names the held-out days")
    d.add_argument("--split", action="append", required=True, choices=("dev", "test"),
                   help="whose days to draw; repeatable")
    d.add_argument("--out", required=True, help="the list to write; one that is there is not replaced")
    b = sub.add_parser("bring", help="put the listed calls not gold yet at the top of a list of the page's")
    b.add_argument("--first", required=True, help="the page's list (bakeoff label --first)")
    c = sub.add_parser("count", help="how far the top-up is")
    for q in (b, c):
        q.add_argument("--list", required=True, help="the draw")
    for q in (d, b, c):
        q.add_argument("--corpus", required=True, help="the label corpus")
    a = p.parse_args(argv)
    old_umask = os.umask(0o027)          # the lists name real calls: 0640, like the corpus
    try:
        print("\n".join(_run(a)))
        return 0
    except (TopUpError, corpus.SelectionError, dataset.DatasetError, labels.LabelError) as e:
        print("top_up: %s" % e, file=sys.stderr)
        return 2
    finally:
        os.umask(old_umask)


if __name__ == "__main__":
    sys.exit(main())
