"""The dataset build for qwen3-asr-p25-0.6B-mcfrs (ADR 0009 decisions 4 and 7).

Reads the corpus manifest and the label records (bakeoff/labels.py) and writes, into a
new folder:

    train.jsonl  dev.jsonl  test.jsonl                 Qwen's fine-tuning format: audio path
                                                       and "language English<asr_text>" + label
    train.nemo.jsonl  dev.nemo.jsonl  test.nemo.jsonl  NeMo manifests: path, duration, text
    stats.json                                         counts, exclusions, sha256 of each file

**Split unit: the shift day,** SHIFT_START_HOUR to the same hour next day in TIMEZONE,
named by the date it starts (Frank, 2026-12-05: dispatchers work 24-hour shifts from 7 am).
The splits name the test and dev shift days; every other day trains.

- Gold on a test day is test, on a dev day dev, elsewhere train.
- Silver trains only if the matcher's checks passed, and never from a held-out day.
- Left out and counted: clips with no label, labels with the guide's marker, no speech,
  unsure, and audio already in the set (the held-out copy is the one kept).
- Refused: a label in another style version (convert it first), a split day with no clips
  (a mistyped date would give an empty test set), a day in both splits, a labeled clip
  without its audio, an output folder that exists.

The same inputs give the same bytes: lines sorted by clip ID, no clock or host in any file.
Audio paths are the manifest's, relative to the corpus, after `audio_prefix`.
"""
import collections
import datetime
import hashlib
import json
import os
import pathlib
import zoneinfo

from bakeoff import corpus, labels

SHIFT_START_HOUR = 7                  # the one setting for where a shift day starts
DAY_BAND_HOURS = 12                   # day band: the first 12 hours of the shift day
TIMEZONE = "America/New_York"
QWEN_PREFIX = "language English<asr_text>"     # QwenLM/Qwen3-ASR finetuning/README.md
SPLITS = ("train", "dev", "test")

UNLABELED = "unlabeled"
MARKER = "marker " + labels.MARKER
NO_SPEECH = "no speech"
UNSURE = "unsure"
CHECKS_FAILED = "silver, checks failed"
SILVER_HELD_OUT = "silver on a held-out day"
DUPLICATE = "duplicate audio"


class DatasetError(Exception):
    """The dataset cannot be built as asked."""


def _shift_time(start):
    """The clip's local time, moved back so that a shift day starts at midnight."""
    t = datetime.datetime.fromisoformat(start.replace("Z", "+00:00"))
    return t.astimezone(zoneinfo.ZoneInfo(TIMEZONE)).replace(tzinfo=None) \
        - datetime.timedelta(hours=SHIFT_START_HOUR)


def shift_day(start):
    """The shift day (YYYY-MM-DD) of a clip's start time (ISO, UTC)."""
    return _shift_time(start).date().isoformat()


def band(start):
    """"day" for the first DAY_BAND_HOURS of the shift day, else "night"."""
    return "day" if _shift_time(start).hour < DAY_BAND_HOURS else "night"


def _check_splits(splits):
    ok = isinstance(splits, dict) and set(splits) == {"test", "dev"}
    if ok:
        for days in splits.values():
            ok = ok and isinstance(days, list)
            for d in days if ok else ():
                try:
                    ok = ok and isinstance(d, str) and datetime.date.fromisoformat(d).isoformat() == d
                except ValueError:
                    ok = False
    if not ok:
        raise DatasetError('splits must be {"test": [shift days], "dev": [shift days]}, days as YYYY-MM-DD')
    both = sorted(set(splits["test"]) & set(splits["dev"]))
    if both:
        raise DatasetError("splits: %s in both test and dev" % ", ".join(both))
    return {"test": sorted(set(splits["test"])), "dev": sorted(set(splits["dev"]))}


def load_splits(path):
    """The splits file: {"test": [shift days], "dev": [shift days]}."""
    try:
        return _check_splits(json.loads(pathlib.Path(path).read_text()))
    except FileNotFoundError:
        raise DatasetError("no splits file at %s" % path) from None
    except ValueError as e:
        raise DatasetError("splits file %s is not valid JSON: %s" % (path, e)) from None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o640)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def _dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def build(corpus_dir, splits, out_dir, audio_prefix=""):
    """Write the dataset into the new folder `out_dir`; returns the stats (also stats.json)."""
    corpus_dir, out_dir = pathlib.Path(corpus_dir), pathlib.Path(out_dir)
    days = _check_splits(splits)
    corpus.check_private(out_dir)
    if out_dir.exists():
        raise DatasetError("%s exists; a dataset is built once into a new folder" % out_dir)
    held_out = {d: split for split in ("test", "dev") for d in days[split]}
    clips = sorted(corpus.load_manifest(corpus_dir), key=lambda c: c["id"])

    seen_days = {shift_day(c["start"]) for c in clips}
    empty = sorted(set(held_out) - seen_days)
    if empty:
        raise DatasetError("splits: no clips on %s" % ", ".join(empty))

    excluded = collections.Counter()
    chosen = {s: [] for s in SPLITS}
    for clip in clips:
        label = labels.current(corpus_dir, clip["id"])
        if label is None:
            excluded[UNLABELED] += 1
            continue
        if label.get("style") != labels.STYLE_VERSION:
            raise DatasetError("%s: label in style %r, the guide is at %d; convert it first"
                               % (clip["id"], label.get("style"), labels.STYLE_VERSION))
        day = shift_day(clip["start"])
        split = held_out.get(day, "train")
        fields = label.get("fields") or {}
        if label["tier"] == "silver" and split != "train":
            excluded[SILVER_HELD_OUT] += 1
        elif label["tier"] == "silver" and not label["checks"]:
            excluded[CHECKS_FAILED] += 1
        elif fields.get("no_speech"):
            excluded[NO_SPEECH] += 1
        elif labels.MARKER in label["text"]:
            excluded[MARKER] += 1
        elif fields.get("unsure"):
            excluded[UNSURE] += 1
        else:
            wav = corpus_dir / clip["wav"]
            if not wav.is_file():
                raise DatasetError("%s: labeled, but its audio %s is missing" % (clip["id"], clip["wav"]))
            chosen[split].append({"clip": clip, "label": label, "day": day, "sha": _sha256(wav)})

    seen = set()
    for split in ("test", "dev", "train"):          # the held-out copy of repeated audio is kept
        kept = []
        for item in chosen[split]:
            if item["sha"] in seen:
                excluded[DUPLICATE] += 1
            else:
                seen.add(item["sha"])
                kept.append(item)
        chosen[split] = kept

    files, stats_splits = {}, {}
    for split in SPLITS:
        qwen, nemo = [], []
        tiers, shift_days, bands = collections.Counter(), collections.Counter(), collections.Counter()
        seconds = 0.0
        for item in chosen[split]:
            clip, text = item["clip"], item["label"]["text"]
            audio = audio_prefix + clip["wav"]
            qwen.append(_dump({"audio": audio, "text": QWEN_PREFIX + text}))
            nemo.append(_dump({"audio_filepath": audio, "duration": clip["duration_s"], "text": text}))
            tiers[item["label"]["tier"]] += 1
            shift_days[item["day"]] += 1
            bands[band(clip["start"])] += 1
            seconds += clip["duration_s"]
        files[split + ".jsonl"] = "".join(x + "\n" for x in qwen)
        files[split + ".nemo.jsonl"] = "".join(x + "\n" for x in nemo)
        stats_splits[split] = {"clips": len(chosen[split]), "seconds": round(seconds, 3),
                               "tiers": dict(tiers), "shift_days": dict(shift_days), "bands": dict(bands)}

    test_texts = {i["label"]["text"] for i in chosen["test"]}
    stats = {
        "style": labels.STYLE_VERSION,
        "shift_start_hour": SHIFT_START_HOUR,
        "timezone": TIMEZONE,
        "days": days,
        "splits": stats_splits,
        "excluded": dict(excluded),
        "train_texts_also_in_test": sum(1 for i in chosen["train"] if i["label"]["text"] in test_texts),
        "sha256": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()},
    }
    out_dir.mkdir(mode=0o750, parents=True)
    for name, text in files.items():
        _write(out_dir / name, text)
    _write(out_dir / "stats.json", json.dumps(stats, ensure_ascii=False, sort_keys=True, indent=1) + "\n")
    return stats
