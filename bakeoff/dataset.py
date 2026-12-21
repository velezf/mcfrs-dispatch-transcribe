"""The dataset build for qwen3-asr-p25-0.6B-mcfrs (ADR 0009 decisions 4 and 7).

Reads the corpus manifest and the label records (bakeoff/labels.py) and writes, into a
new folder:

    train.jsonl  dev.jsonl  test.jsonl                 Qwen's fine-tuning format: audio path
                                                       and "language English<asr_text>" + label
    train.nemo.jsonl  dev.nemo.jsonl  test.nemo.jsonl  NeMo manifests: path, duration, text
    dev.manifest.json  test.manifest.json              every gold call on the held-out days, as
                                                       a corpus manifest: no text
    splits.json                                        the splits this build was made with
    stats.json                                         counts, exclusions, sha256 of each file

**Split unit: the shift day,** SHIFT_START_HOUR to the same hour next day in TIMEZONE,
named by the date it starts (Frank, 2026-12-05: dispatchers work 24-hour shifts from 7 am).
The splits name the test and dev shift days; every other day trains.

- Gold on a test day is test, on a dev day dev, elsewhere train.
- Silver trains only if the matcher's checks passed (unless `failed_drafts`, below), and never
  from a held-out day.
- **A call without speech trains on writing nothing** (Frank, 2026-12-17; ADR 0013 decision
  11), gold, or silver whose checks passed like any other: the language prefix and an empty
  text, an open mic or a dispatcher's tone included. The engines are
  run with English forced, so the model is always asked for English text and has to learn to
  end there; Qwen's own "language None" is a prefix it never gets to write.
- **But not a short one, for now** (ADR 0015 action 6, finding R2): a training call under
  SHORT_SECONDS without speech is left out and counted, unless `short_empties` is set. Every
  training call that short had an empty label, so length alone said "write nothing", and
  short calls with words are what the tactical talkgroups mostly are. This holds until the
  short-speech probe of ADR 0015 action 5 is read; it amends ADR 0014 decision 4 for as long.
- Left out and counted: clips with no label, labels with the guide's marker, unsure, no speech
  on a held-out day, and audio already in the set (the held-out copy is the one kept).
- **Held-out calls a person could not fully hear are still scored** (ADR 0013 decision 4).
  `dev.jsonl` and `test.jsonl` hold clean labels only, because the fine-tuning script reads
  them as text to learn nothing from but measure loss on. `dev.manifest.json` and
  `test.manifest.json` list every gold call on those days, marked, unsure and no speech
  included, with the corpus manifest's own entries: put beside the clips as
  `manifest.json`, one is a corpus the engine harness transcribes, and
  `mcfrs_transcribe/score.py` scores the result against the label records.
- **Training options** (ADR 0013 decision 11), each recorded in `stats.json`: calls longer
  than `max_train_seconds` are left out of training only; each gold training line is
  written `gold_repeat` times, which is how gold is drawn more often than silver; `silver`
  false leaves every silver out. `gold` false leaves the gold out of training and nowhere
  else (ADR 0017: a silver-only arm): the held-out calls, which are gold, stay as they are.
- **`failed_drafts`** (ADR 0015 section 4, arm L2: "every draft without a marker, plus gold")
  also trains on silver whose checks failed, on training days only. Every other rule still
  holds for such a draft: the guide's marker, unsure, too long, short without speech. Each
  split's `checks_failed` in `stats.json` counts the ones that train. Refused with `silver`
  false.
- **`train_share`** keeps that share of the training calls, gold and silver cut alike, to see
  whether more calls help. `share_draw` numbers the draw: in one draw a smaller share is part
  of a larger one, and another draw takes other calls. Dev and test are never cut.
- **The leak counts** compare training texts with the test and dev texts after dropping
  the time a dispatch ends with and its capitals, which otherwise make every text unique.
- Refused: a label in another style version (convert it first), a split day with no clips
  (a mistyped date would give an empty test set), a day in both splits, a labeled clip
  without its audio, an output folder that exists.
- **A day held out before it is recorded** (ADR 0015 action 19) is the one split day that
  may have no clips: a day later than the newest call. `stats.json` lists such days as
  `days_not_recorded_yet`. A split whose only days are still ahead is refused all the same.
- **A sealed day** (`load_sealed`; the same action) has no clips either, because `select`
  keeps its calls out of every corpus until a frozen model is to be scored on it. The build
  is told the sealed days and lists those it holds out as `days_sealed`; a sealed day that
  does have clips is refused.

The same inputs give the same bytes: lines sorted by clip ID, no clock or host in any file.
Audio paths are the manifest's, relative to the corpus, after `audio_prefix`.
"""
import collections
import datetime
import hashlib
import json
import os
import pathlib
import re
import zoneinfo

from bakeoff import corpus, labels

SHIFT_START_HOUR = 7                  # the one setting for where a shift day starts
DAY_BAND_HOURS = 12                   # day band: the first 12 hours of the shift day
TIMEZONE = "America/New_York"
QWEN_PREFIX = "language English<asr_text>"     # QwenLM/Qwen3-ASR finetuning/README.md
SPLITS = ("train", "dev", "test")
MAX_TRAIN_SECONDS = 60                # ADR 0013 decision 11: longer calls do not train, for memory
SHORT_SECONDS = 8                     # ADR 0015 action 6: a call without speech under this does not train

UNLABELED = "unlabeled"
MARKER = "marker " + labels.MARKER
NO_SPEECH = "no speech"
UNSURE = "unsure"
CHECKS_FAILED = "silver, checks failed"
SILVER_HELD_OUT = "silver on a held-out day"
DUPLICATE = "duplicate audio"
TOO_LONG = "too long to train"
SHORT_EMPTY = "short, without speech"
SILVER_OFF = "silver, left out of this build"
GOLD_OFF = "gold, left out of this build"
NOT_SHARED = "outside the training share"

_TIME_AT_END = re.compile(r"\W*\d{4}\W*$")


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


def shift_hour(start):
    """The hour of the shift day a clip starts in: 0 for its first hour, 23 for its last."""
    return _shift_time(start).hour


def band(start):
    """"day" for the first DAY_BAND_HOURS of the shift day, else "night"."""
    return "day" if shift_hour(start) < DAY_BAND_HOURS else "night"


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


def load_splits_value(splits):
    """Splits given as a value, checked like a file's."""
    return _check_splits(splits)


def load_sealed(path):
    """The sealed shift days: `{"sealed": [YYYY-MM-DD, ...]}`, sorted. These are held-out days
    that nothing may use yet, so `select` keeps their calls out of every corpus (ADR 0015
    action 19). A day leaves the list when a frozen model is to be scored on it."""
    try:
        value = json.loads(pathlib.Path(path).read_text())
    except FileNotFoundError:
        raise DatasetError("no sealed-days file at %s" % path) from None
    except ValueError as e:
        raise DatasetError("sealed-days file %s is not valid JSON: %s" % (path, e)) from None
    days = value.get("sealed") if isinstance(value, dict) else None
    ok = isinstance(days, list)
    for d in days if ok else ():
        try:
            ok = ok and isinstance(d, str) and datetime.date.fromisoformat(d).isoformat() == d
        except ValueError:
            ok = False
    if not ok:
        raise DatasetError('sealed-days file %s must be {"sealed": [shift days]}, days as YYYY-MM-DD' % path)
    return sorted(set(days))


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


def _without_time(text):
    """A label's text for the leak counts: no time at its end, no capitals."""
    return _TIME_AT_END.sub("", text).casefold()


def share_of(items, share, draw):
    """That share of `items`, of each tier alike, in their order. Which ones depends only on
    the draw's number and the clip IDs, so it is the same on any machine."""
    by_tier = collections.defaultdict(list)
    for item in items:
        by_tier[item["label"]["tier"]].append(item["clip"]["id"])
    keep = set()
    for ids in by_tier.values():
        ids.sort(key=lambda i: hashlib.sha256(("%d %s" % (draw, i)).encode()).hexdigest())
        keep.update(ids[:round(len(ids) * share)])
    return [item for item in items if item["clip"]["id"] in keep]


def build(corpus_dir, splits, out_dir, audio_prefix="", max_train_seconds=MAX_TRAIN_SECONDS,
          gold_repeat=1, silver=True, failed_drafts=False, train_share=1, share_draw=1, short_empties=False,
          sealed=(), gold=True):
    """Write the dataset into the new folder `out_dir`; returns the stats (also stats.json)."""
    corpus_dir, out_dir = pathlib.Path(corpus_dir), pathlib.Path(out_dir)
    if not (isinstance(gold_repeat, int) and not isinstance(gold_repeat, bool) and gold_repeat >= 1):
        raise DatasetError("gold repeat is a whole number, 1 or more, not %r" % (gold_repeat,))
    if not (isinstance(max_train_seconds, (int, float)) and max_train_seconds > 0):
        raise DatasetError("the training limit is a number of seconds above 0, not %r" % (max_train_seconds,))
    if not (isinstance(train_share, (int, float)) and 0 < train_share <= 1):
        raise DatasetError("the training share is above 0 and at most 1, not %r" % (train_share,))
    if not (isinstance(share_draw, int) and share_draw >= 1):
        raise DatasetError("the share's draw is a whole number, 1 or more, not %r" % (share_draw,))
    if failed_drafts and not silver:
        raise DatasetError("drafts that failed their checks are silver: they cannot train in a build without silver")
    if not gold and not silver:
        raise DatasetError("a build without gold and without silver trains on nothing")
    days = _check_splits(splits)
    corpus.check_private(out_dir)
    if out_dir.exists():
        raise DatasetError("%s exists; a dataset is built once into a new folder" % out_dir)
    held_out = {d: split for split in ("test", "dev") for d in days[split]}
    clips = sorted(corpus.load_manifest(corpus_dir), key=lambda c: c["id"])

    seen_days = {shift_day(c["start"]) for c in clips}
    sealed = sorted(set(sealed) & set(held_out))                     # held out and not to be used yet
    opened = sorted(set(sealed) & seen_days)
    if opened:
        raise DatasetError("sealed days have clips in this corpus: %s (select keeps them out; a day is "
                           "unsealed in the sealed-days file, not by building on it)" % ", ".join(opened))
    empty = sorted(set(held_out) - seen_days - set(sealed))
    ahead = [d for d in empty if d > max(seen_days, default="")]     # held out before it is recorded
    without = [s for s in ("test", "dev") if days[s] and not set(days[s]) & seen_days]
    if set(empty) - set(ahead) or without:
        raise DatasetError("splits: no clips on %s" % ", ".join(empty or sealed))

    excluded = collections.Counter()
    chosen = {s: [] for s in SPLITS}
    to_score = {"dev": [], "test": []}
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
        wav = corpus_dir / clip["wav"]
        if label["tier"] == "gold" and split != "train":
            if not wav.is_file():
                raise DatasetError("%s: labeled, but its audio %s is missing" % (clip["id"], clip["wav"]))
            to_score[split].append(clip)
        if label["tier"] == "silver" and split != "train":
            excluded[SILVER_HELD_OUT] += 1
        elif label["tier"] == "silver" and not silver:
            excluded[SILVER_OFF] += 1
        elif label["tier"] == "silver" and not label["checks"] and not failed_drafts:
            excluded[CHECKS_FAILED] += 1
        elif label["tier"] == "gold" and split == "train" and not gold:
            excluded[GOLD_OFF] += 1
        elif fields.get("no_speech") and split != "train":
            excluded[NO_SPEECH] += 1
        elif labels.MARKER in label["text"]:
            excluded[MARKER] += 1
        elif fields.get("unsure"):
            excluded[UNSURE] += 1
        elif split == "train" and clip["duration_s"] > max_train_seconds:
            excluded[TOO_LONG] += 1
        elif (split == "train" and not short_empties and clip["duration_s"] < SHORT_SECONDS
              and (fields.get("no_speech") or not label["text"].strip())):
            excluded[SHORT_EMPTY] += 1
        else:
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
    whole = len(chosen["train"])
    chosen["train"] = share_of(chosen["train"], train_share, share_draw)
    if len(chosen["train"]) < whole:
        excluded[NOT_SHARED] = whole - len(chosen["train"])

    files, stats_splits = {}, {}
    for split in SPLITS:
        qwen, nemo = [], []
        tiers, shift_days, bands = collections.Counter(), collections.Counter(), collections.Counter()
        seconds = 0.0
        for item in chosen[split]:
            clip, text = item["clip"], item["label"]["text"]
            audio = audio_prefix + clip["wav"]
            times = gold_repeat if split == "train" and item["label"]["tier"] == "gold" else 1
            qwen += [_dump({"audio": audio, "text": QWEN_PREFIX + text})] * times
            nemo += [_dump({"audio_filepath": audio, "duration": clip["duration_s"], "text": text})] * times
            tiers[item["label"]["tier"]] += 1
            shift_days[item["day"]] += 1
            bands[band(clip["start"])] += 1
            seconds += clip["duration_s"]
        files[split + ".jsonl"] = "".join(x + "\n" for x in qwen)
        files[split + ".nemo.jsonl"] = "".join(x + "\n" for x in nemo)
        stats_splits[split] = {"clips": len(chosen[split]), "lines": len(qwen), "seconds": round(seconds, 3),
                               "tiers": dict(tiers),
                               "no_speech": sum(1 for i in chosen[split] if not i["label"]["text"]),
                               "checks_failed": sum(1 for i in chosen[split]
                                                    if i["label"]["tier"] == "silver" and not i["label"]["checks"]),
                               "shift_days": dict(shift_days), "bands": dict(bands)}
        if split in to_score:
            files[split + ".manifest.json"] = json.dumps(
                {"format": corpus.MANIFEST_FORMAT, "selection": {"dataset": split, "days": days[split]},
                 "clips": to_score[split]}, ensure_ascii=False, sort_keys=True, indent=1) + "\n"
            stats_splits[split]["calls_to_score"] = len(to_score[split])

    files["splits.json"] = json.dumps(days, sort_keys=True, indent=1) + "\n"
    held_texts = {split: {_without_time(i["label"]["text"]) for i in chosen[split]} for split in ("test", "dev")}
    stats = {
        "style": labels.STYLE_VERSION,
        "shift_start_hour": SHIFT_START_HOUR,
        "timezone": TIMEZONE,
        "days": days,
        "days_not_recorded_yet": ahead,
        "days_sealed": sealed,
        "splits": stats_splits,
        "excluded": dict(excluded),
        "options": {"max_train_seconds": max_train_seconds, "gold_repeat": gold_repeat, "silver": silver, "gold": bool(gold),
                    "failed_drafts": bool(failed_drafts),
                    "train_share": train_share, "share_draw": share_draw, "short_empties": bool(short_empties)},
        "train_texts_also_in_test": sum(1 for i in chosen["train"]
                                        if _without_time(i["label"]["text"]) in held_texts["test"]),
        "train_texts_also_in_dev": sum(1 for i in chosen["train"]
                                       if _without_time(i["label"]["text"]) in held_texts["dev"]),
        "sha256": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()},
    }
    out_dir.mkdir(mode=0o750, parents=True)
    for name, text in files.items():
        _write(out_dir / name, text)
    _write(out_dir / "stats.json", json.dumps(stats, ensure_ascii=False, sort_keys=True, indent=1) + "\n")
    return stats
