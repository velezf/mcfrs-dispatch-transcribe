"""python3 -m bakeoff status: where the label corpus stands, read from the files when asked.

    python3 -m bakeoff status --corpus corpus/label --splits config/splits.json [--archive corpus/archive/7A2]

Other people and other sessions change this corpus (corrections on the label page, a GPU
labeling run, a backup), so a count remembered from an hour ago is not a fact. This prints,
for each shift day, its role and its calls by kind of label, how much gold was saved in the
last 24 hours, which archive days a labeling run would add to, the dataset builds and
training runs present, and how many label files changed since the last backup. Counts and
times only, never a transcript.

The last backup is the time of `BACKUP_STAMP` beside the corpus folders, which
infra/pi/backup.sh touches only after its comparison with the buckets held.
"""
import datetime
import os
import pathlib

from bakeoff import corpus, dataset, labels

BACKUP_STAMP = ".last-backup"          # in the folder that holds the corpora (corpus/)
SPLITS = ("train", "dev", "test")


def _utc(stamp):
    return datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def report(corpus_dir, splits, archive_dir=None, now=None):
    corpus_dir = pathlib.Path(corpus_dir)
    now = now or datetime.datetime.now(datetime.timezone.utc)
    role = {d: s for s in ("test", "dev") for d in splits[s]}
    days, gold, newest_gold, newest_call = {}, dict.fromkeys(SPLITS, 0), None, None
    for clip in corpus.load_manifest(corpus_dir):
        day = dataset.shift_day(clip["start"])
        row = days.setdefault(day, {"day": day, "role": role.get(day, "train"), "calls": 0, "gold": 0,
                                    "gold_last_24h": 0, "silver_checked": 0, "silver_unchecked": 0, "none": 0})
        row["calls"] += 1
        newest_call = max(newest_call or clip["start"], clip["start"])
        label = labels.current(corpus_dir, clip["id"])
        if label is None:
            row["none"] += 1
        elif label["tier"] == "gold":
            row["gold"] += 1
            gold[row["role"]] += 1
            newest_gold = max(newest_gold or label["at"], label["at"])
            if (now - _utc(label["at"])).total_seconds() < 86400:
                row["gold_last_24h"] += 1
        else:
            row["silver_checked" if label.get("checks") else "silver_unchecked"] += 1
    out = {"measured": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "days": [days[d] for d in sorted(days)], "gold": gold,
           "newest_gold": newest_gold, "newest_call": newest_call}

    if archive_dir is not None:
        folders = sorted(p.name for p in pathlib.Path(archive_dir).iterdir() if p.is_dir())
        last_in_corpus = _utc(newest_call).date().isoformat() if newest_call else ""
        out["archive"] = {"newest_day": folders[-1] if folders else None,
                          "files_newest_day": len(list((pathlib.Path(archive_dir) / folders[-1]).iterdir())) if folders else 0,
                          "days_from_the_newest_call": [d for d in folders if d >= last_in_corpus]}

    stamp = corpus_dir.parent / BACKUP_STAMP
    last = stamp.stat().st_mtime if stamp.is_file() else None
    files = [p for p in (corpus_dir / labels.LABELS).glob("*.jsonl")] if (corpus_dir / labels.LABELS).is_dir() else []
    out["backup"] = {"last": None if last is None else datetime.datetime.fromtimestamp(
                         last, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "label_files_changed_since": sum(1 for p in files if last is None or p.stat().st_mtime > last)}

    listing = lambda folder: sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []
    out["builds"] = listing(corpus_dir / "datasets")
    out["training_runs"] = {run: listing(corpus_dir / "train-runs" / run) for run in listing(corpus_dir / "train-runs")}
    return out


def _local(stamp):
    if not stamp:
        return "none"
    import zoneinfo
    return _utc(stamp).astimezone(zoneinfo.ZoneInfo(dataset.TIMEZONE)).strftime("%b %d %H:%M %Z")


def render(rep):
    lines = ["measured %s" % _local(rep["measured"]), "",
             "shift day   role   calls  gold  (24 h)  silver ok  silver no  none"]
    for d in rep["days"]:
        lines.append("%s  %-5s  %5d  %4d  %6d  %9d  %9d  %4d" % (
            d["day"], d["role"], d["calls"], d["gold"], d["gold_last_24h"], d["silver_checked"],
            d["silver_unchecked"], d["none"]))
    lines += ["", "gold: " + ", ".join("%s %d" % (s, rep["gold"][s]) for s in SPLITS),
              "newest gold saved %s; newest call in the corpus %s" % (_local(rep["newest_gold"]), _local(rep["newest_call"]))]
    if "archive" in rep:
        a = rep["archive"]
        lines.append("archive: newest day %s (%d files); UTC days from the newest call on, which a labeling run "
                     "would add to (the first may be partly in the corpus): %s"
                     % (a["newest_day"], a["files_newest_day"], ", ".join(a["days_from_the_newest_call"]) or "none"))
    b = rep["backup"]
    lines.append("backup: no stamp yet (the next backup that holds writes one)" if b["last"] is None else
                 "backup: last %s; %d label files changed since" % (_local(b["last"]), b["label_files_changed_since"]))
    lines.append("dataset builds: %s" % (", ".join(rep["builds"]) or "none"))
    lines.append("training runs: %s" % ("; ".join("%s: %s" % (r, ", ".join(a) or "empty")
                                                  for r, a in rep["training_runs"].items()) or "none"))
    return "\n".join(lines) + "\n"
