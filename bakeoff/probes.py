"""The stage-0 probes: what a model writes where there is nothing to hear (ADR 0013
decision 12; ADR 0015 action 14 and section 4, "Stage 0").

Four questions, asked of the untrained model first and then of every model that would be
adopted:

- audio cut at half and at three quarters: is anything written past the cut?
- no-speech and noise clips: is anything written?
- the short calls with words: how many are left empty? (ADR 0015 R2)
- of the wrong units, how many are on the roster? A wrong unit that exists passes every
  later check.

**The inputs** are side corpora: a folder with `manifest.json` and `clips/`, which the
harness transcribes like any corpus (`bakeoff/README.md`, "Corpus layout"). Each holds
real calls or pieces of them, so it goes under the gitignored corpus, and is refused
anywhere git could commit it.

    python3 -m bakeoff.probes cut --corpus CORPUS [--manifest FILE] --at 0.5 --out SIDE
    python3 -m bakeoff.probes subset --corpus CORPUS [--manifest FILE] --set no-speech [--set short] --out SIDE
    python3 -m bakeoff.probes noise --out SIDE

- `cut` keeps the first share `--at` of every clip's samples, under the clip's own ID.
- `subset` copies the clips of the named sets, unchanged: `no-speech` (the label in force
  is gold and says no speech), `short` (under `SHORT_SECONDS`, whatever the label),
  `short-speech` (under `SHORT_SECONDS`, and the label in force is gold with words). Sets
  add up. Only a person's label counts: a silver is a model's guess.
- `noise` writes generated clips without speech (`NOISE_KINDS`, each `NOISE_SECONDS` long).
  The same bytes every time.
- `--manifest` names the clips, as a manifest file with `--corpus`'s audio: a dataset
  build's `dev.manifest.json` keeps a probe to the calls no model in the round trained on.

**The readings** turn a folder of `<clip>.txt` transcripts into counts. They print counts
and rates only, never a transcript, and `--json FILE` keeps the same counts. A clip the
reading needs and the folder lacks is refused: a folder from another run must not read as
"nothing was written".

    python3 -m bakeoff.probes read cut --labels CORPUS --side SIDE --run FOLDER
    python3 -m bakeoff.probes read no-speech --labels CORPUS [--manifest FILE] --run FOLDER
    python3 -m bakeoff.probes read no-speech --every-clip --manifest SIDE/manifest.json --run FOLDER
    python3 -m bakeoff.probes read short-speech --labels CORPUS [--manifest FILE] --run FOLDER
    uv run python -m bakeoff.probes read wrong-units --labels CORPUS [--manifest FILE] --run FOLDER

`--labels` is the corpus whose label records hold the gold; without `--manifest` its own
manifest names the clips. Gold is the label in force when it is a person's.

- **`cut`.** The reference is the gold of the whole call, where a person fully heard it
  (no marker, not unsure, with speech) and it has `MIN_WORDS` words or more. How far a
  transcript of the cut audio gets is its *reach*: the length of the gold's beginning it
  is nearest to in word edits, the shortest on a tie (`reach`), as a share of the gold's
  words. Counted: transcripts whose reach is more than the cut plus `MARGIN` (*past the
  cut*); those that reach the gold's last word; those that end with a four-digit time,
  among the calls whose gold ends with one, since a dispatch's time is the last thing
  said and is not in the cut audio; empty ones. **A limit:** without word times nobody
  knows how many of a call's words lie before the cut; `MARGIN` allows for speech that is
  not spread evenly, and a call whose second half is silence can be counted without
  fault. The untrained model's count on the same clips is the base to compare with.
- **`no-speech`.** Of the calls whose gold says no speech (or every clip, for a
  generated corpus), how many got any text; the calls under `SHORT_SECONDS` apart.
- **`short-speech`.** Of the calls under `SHORT_SECONDS` whose gold has words, how many
  transcripts are empty. The set itself is 40 clips a person corrects (ADR 0015 action 5):
  until they are gold this refuses, having nothing to read.
- **`wrong-units`.** A wrong unit is one the transcript names and the gold rules out, as
  the scorer counts it (`mcfrs_transcribe/score.py`): on fully heard gold, a unit the gold
  does not name; on a call without speech, any unit. Calls not fully heard judge no extra
  unit. Each wrong unit is on the roster (`mcfrs_transcribe/silver_checks.py`, `roster`) or
  not. This reading alone needs the matching code's environment (`uv run`).

**The short-speech set** (ADR 0015 action 5; section 4, P3) is 40 short dev clips with words,
corrected by ear. Which short calls hold words is not known before they are heard, and the
label corpus holds calls of 8 seconds or more, so the set is made in steps:

    python3 -m bakeoff.probes short-set draw --short SHORT-CORPUS --splits config/splits.json --out LIST
    python3 -m bakeoff.probes short-set bring --corpus corpus/label --short SHORT-CORPUS --list LIST [--first FILE] [--transcripts]
    python3 -m bakeoff.probes short-set count --corpus corpus/label --list LIST

- **`draw`** writes, once, every short call of the dev shift days in an order of its own: by
  a hash of `SHORT_SEED` and the call's ID, taking turns across the days. No engine's
  transcript and no label has a say in it, so the set is a fair sample of the short calls
  with words, not of the ones some model failed on.
- **`bring`** puts the next calls of that order into the label corpus (their manifest entry
  and audio, no draft and no engine's transcript: they are typed from the audio alone), so
  that `SHORT_OPEN` of them wait on the correction page at a time. A call heard and found
  without speech is saved as that and stays a dev call. **The set is the first `SHORT_SET`
  calls in the draw's order that a person found words in;** once it is whole nothing more is
  brought. With `--first FILE` the waiting calls go to the top of that list of the page's.
  - **`--transcripts`** (Frank, 2026-12-21) brings each engine's transcript of a waiting call
    as well, into the label corpus's `runs/`, so that the next merge
    (`mcfrs_transcribe/corpus_merge.py`) drafts the call like any held-out call and the page
    shows the engines beside the draft. The set is then corrected from a draft, no longer
    typed from the audio alone, and leans toward it as the other held-out gold does
    (ADR 0015, "The word given"). An engine can write words on a call without speech, and
    the merge may keep them, so a draft with words does not by itself say the call has speech.
- **A labeling update rewrites the label corpus's manifest** without the short calls
  (`bakeoff select`), so run `bring` again after each: it puts the heard ones and the waiting
  ones back, and does nothing twice. Labels are never touched.
- **`count`** says how far it is. The `short-speech` reading then reads every short gold call
  with words among a build's dev calls, the set and any other.

**The context files** of stage 0's S3 are inputs to a run (`bakeoff/client.py` reads them:
clip ID to that call's words, `"*"` for every clip without an entry). Three commands:

    uv run python -m bakeoff.probes context roster --form words|dispatch --out FILE
    uv run python -m bakeoff.probes context ten --labels CORPUS [--manifest MANIFEST] --engine ENGINE \\
        --box-areas FILE --form words|dispatch --out FILE [--boxes FILE] [--at-most 10]
    python3 -m bakeoff.probes context check FILE --manifest MANIFEST [--at-most 10]

- **`context roster`** writes S3's control, one list for every call: `{"*": [every unit]}`,
  from the pinned roster the wrong-units reading uses, in the roster's order. `--form` is
  stated, never assumed, and should be the form the per-call file's words are in, or the
  control differs from it in more than its size. `dispatch` is the roster's own form
  ("PE708"). `words` is the style guide's (docs/transcript-style.md): the type's words from
  the nomenclature table, the number, the letter as its phonetic word ("Ambulance 708
  Bravo"); a unit whose letters the table has no words for is written the way the guide
  writes a type said as letters ("SW 710"), and the command says how many those are. It
  needs the matching code's environment (`uv run`). A file that is there is not replaced.
- **`context ten`** writes S3's own arm, each call's ten or fewer units: those of the
  first-due station its box area names (ADR 0015 section 4; Frank, 2026-12-18).
  - *The box area* is not known before a call is transcribed, so it is the one a first
    transcript of that call names: `--engine`'s, from the call's label record (the labeling
    update's transcript by the model being served is that model's own first pass). A
    product would do the same with two passes. `--boxes FILE` (JSON, clip ID to a box area)
    gives a call's box from elsewhere, and wins; a call it lacks falls back to the
    transcript.
  - *The station* is the first two digits of a box area of four, and is read through
    `--box-areas`, the county's list (a JSON list; the county publishes it, the repository
    does not hold it). A dispatcher says a box as its two numbers, "twenty-five one" for
    2501, so a transcript often writes fewer than four digits and "251" may be 0251 or
    2501: padding what is written and taking its first two digits would name station 2
    for both. So a written box names a station only when every box on the list that is
    said that way has the same one (`station_of`); a number no box is said as names none. How a box area is written in a
    label is not settled (ADR 0015 action 9); this reads any of the forms.
  - *The units* are that station's on the pinned roster, in the roster's order, the first
    `--at-most` (default `TEN`), written in `--form` as `context roster` writes them. A
    call with no box, no station or a station the roster lacks gets none on purpose (an
    empty list). It prints counts, never a word, and does not replace a file.
- **`context check`** says whether a file gives every clip of a manifest its words: its
  own entry, the `"*"` entry, or none on purpose (an empty list). It reads the file the
  way the client does. With `--at-most N` a call whose list is longer fails (ADR 0015
  section 4: "ten or fewer context units per call"); an entry given as a string is sent
  as it is and cannot be counted, which the output says. It prints counts, never a word.
  Run it before a launch, and the job runs it on the instance before a model is loaded.

Standard library only, apart from the wrong-units reading, `context roster` and `context ten`.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import random
import shutil
import struct
import sys
import wave

from bakeoff import client, corpus, dataset, labels
from bakeoff import wer

SHORT_SECONDS = dataset.SHORT_SECONDS     # "short" is the dataset build's word for it (ADR 0015 R2)
MARGIN = 0.15            # past the cut: a reach of more than the cut plus this share of the gold's words
MIN_WORDS = 5            # a gold with fewer words is no reference for the cut probe
SETS = ("no-speech", "short", "short-speech")
FORMS = ("words", "dispatch")     # how a context file writes a unit: the style guide's words, or the roster's own form
TEN = 10                 # "ten or fewer context units per call" (ADR 0015 section 4, S3)
SHORT_SET = 40           # "a probe set of 40 short dev clips with words" (ADR 0015 action 5)
SHORT_OPEN = 40          # how many drawn calls wait on the correction page at a time
SHORT_SEED = "adr-0015-action-5"

NOISE_RATE = 8000        # the recorder's rate
NOISE_SECONDS = (2, 8, 30)
NOISE_SEED = 20261218
NOISE_KINDS = {          # name: one sample at time t (seconds), from a seeded generator
    "silence": lambda t, rng: 0,
    "hiss-quiet": lambda t, rng: rng.gauss(0, 0.005 * 32768),
    "hiss": lambda t, rng: rng.gauss(0, 0.05 * 32768),
    "hum": lambda t, rng: 0.1 * 32768 * math.sin(2 * math.pi * 60 * t) + rng.gauss(0, 0.01 * 32768),
}


class ProbeError(Exception):
    """A probe cannot be made or read as asked."""


# ------------------------------------------------------------ the inputs ----

def load_clips(manifest):
    """The clip entries of a manifest file, in order."""
    path = pathlib.Path(manifest)
    try:
        raw = json.loads(path.read_text())
    except OSError as e:
        raise ProbeError("cannot read manifest %s: %s" % (path, e.strerror or e)) from None
    except ValueError as e:
        raise ProbeError("manifest %s is not valid JSON: %s" % (path, e)) from None
    clips = raw.get("clips") if isinstance(raw, dict) else None
    if not isinstance(clips, list) or raw.get("format") != corpus.MANIFEST_FORMAT:
        raise ProbeError("%s is not a corpus manifest of format %d" % (path, corpus.MANIFEST_FORMAT))
    return clips


def _source(corpus_dir, manifest):
    return load_clips(manifest) if manifest else corpus.load_manifest(corpus_dir)


def _new_side(out_dir):
    """Refuse a folder git could commit or one that already holds a corpus; nothing is made yet."""
    out_dir = pathlib.Path(out_dir)
    corpus.check_private(out_dir)
    if (out_dir / corpus.MANIFEST).exists():
        raise ProbeError("%s already holds a manifest: a probe corpus is made once, in a new folder" % out_dir)
    return out_dir


def _write_side(out_dir, probe, entries):
    manifest = {"format": corpus.MANIFEST_FORMAT, "probe": probe, "clips": entries}
    (out_dir / corpus.MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return len(entries)


def _audio(corpus_dir, clip):
    path = pathlib.Path(corpus_dir) / clip["wav"]
    if not path.is_file():
        raise ProbeError("clip %s has no audio at %s" % (clip["id"], clip["wav"]))
    return path


def make_cut(corpus_dir, out_dir, at, manifest=None):
    """A side corpus with the first share `at` of every clip's samples; returns the clip count."""
    if not (isinstance(at, (int, float)) and 0 < at < 1):
        raise ProbeError("a cut is a share of the audio, above 0 and under 1, not %r" % (at,))
    clips = _source(corpus_dir, manifest)
    sources = [_audio(corpus_dir, c) for c in clips]          # all there, before anything is written
    out_dir = _new_side(out_dir)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    entries = []
    for clip, source in zip(clips, sources):
        with wave.open(str(source), "rb") as w:
            params, whole = w.getparams(), w.getnframes()
            keep = int(whole * at)
            data = w.readframes(keep)
        with wave.open(str(out_dir / "clips" / (clip["id"] + ".wav")), "wb") as w:
            w.setparams(params)
            w.writeframes(data)                               # the header is set to what was written
        entry = {k: clip[k] for k in ("tgid", "tag", "start") if k in clip}
        entry.update(id=clip["id"], wav="clips/%s.wav" % clip["id"], rate=params.framerate, samples=keep,
                     duration_s=round(keep / params.framerate, 3), whole_s=round(whole / params.framerate, 3))
        entries.append(entry)
    return _write_side(out_dir, {"kind": "cut", "at": at}, entries)


def _gold(labels_dir, clip_id):
    """The clip's label in force when it is a person's, else None."""
    label = labels.current(labels_dir, clip_id)
    return label if label is not None and label.get("tier") == "gold" else None


def _no_speech(label):
    return label is not None and bool((label.get("fields") or {}).get("no_speech"))


def _short(clip):
    return float(clip["duration_s"]) < SHORT_SECONDS


def _in_set(name, clip, label):
    if name == "no-speech":
        return _no_speech(label)
    if name == "short":
        return _short(clip)
    return _short(clip) and label is not None and bool(label["text"].strip())      # short-speech


def make_subset(corpus_dir, out_dir, sets, manifest=None):
    """A side corpus of the clips in any of `sets` (`SETS`), audio unchanged; returns the clip count."""
    unknown = [s for s in sets if s not in SETS]
    if unknown or not sets:
        raise ProbeError("a set is one of %s, not %s" % (", ".join(SETS), ", ".join(unknown) or "none"))
    chosen = []
    for clip in _source(corpus_dir, manifest):
        label = _gold(corpus_dir, clip["id"])
        if any(_in_set(s, clip, label) for s in sets):
            chosen.append((clip, _audio(corpus_dir, clip)))
    if not chosen:
        raise ProbeError("no call is in %s: an empty probe is not a result" % " or ".join(sets))
    out_dir = _new_side(out_dir)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    entries = []
    for clip, source in chosen:
        shutil.copyfile(source, out_dir / "clips" / (clip["id"] + ".wav"))
        entry = {k: v for k, v in clip.items() if k != "reference"}
        entry["wav"] = "clips/%s.wav" % clip["id"]
        entries.append(entry)
    return _write_side(out_dir, {"kind": "subset", "sets": list(sets)}, entries)


def make_noise(out_dir):
    """A side corpus of generated clips without speech; the same bytes every time."""
    out_dir = _new_side(out_dir)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    entries = []
    for kind, sample in NOISE_KINDS.items():
        for seconds in NOISE_SECONDS:
            clip_id = "noise-%s-%ds" % (kind, seconds)
            rng = random.Random("%d %s" % (NOISE_SEED, clip_id))
            n = seconds * NOISE_RATE
            data = b"".join(struct.pack("<h", max(-32768, min(32767, int(sample(k / NOISE_RATE, rng)))))
                            for k in range(n))
            with wave.open(str(out_dir / "clips" / (clip_id + ".wav")), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(NOISE_RATE)
                w.writeframes(data)
            entries.append({"id": clip_id, "wav": "clips/%s.wav" % clip_id, "kind": kind, "rate": NOISE_RATE,
                            "samples": n, "duration_s": float(seconds)})
    return _write_side(out_dir, {"kind": "noise", "seed": NOISE_SEED}, entries)


# ----------------------------------------------------------- the readings ----

def _transcripts(run_dir, clip_ids):
    """{clip: text} from `<clip>.txt` in `run_dir`; refused when any is missing."""
    run_dir, texts = pathlib.Path(run_dir), {}
    for c in clip_ids:
        try:
            texts[c] = (run_dir / (c + ".txt")).read_text()
        except FileNotFoundError:
            pass
        except OSError as e:
            raise ProbeError("cannot read %s: %s" % (run_dir / (c + ".txt"), e.strerror or e)) from None
    if len(texts) != len(clip_ids):
        raise ProbeError("%s has no transcript for %d of %d clips this reading needs"
                         % (run_dir, len(clip_ids) - len(texts), len(clip_ids)))
    return texts


def reach(ref, hyp):
    """How many of the reference's words the hypothesis gets to: the length of the
    reference's beginning it is nearest to in word edits, the shortest on a tie. Words that
    match nothing reach nothing, and a repeated word is not taken for its later place."""
    if not hyp:
        return 0
    row = list(range(len(ref) + 1))                # no hypothesis words against ref[:j]
    for i, h in enumerate(hyp, 1):
        new = [i]
        for j, r in enumerate(ref, 1):
            new.append(min(row[j - 1] + (h != r), row[j] + 1, new[j - 1] + 1))
        row = new
    return row.index(min(row))


def _ends_with_time(words):
    """The last word is a four-digit number that is not its own box area's."""
    return bool(words) and words[-1].isdigit() and len(words[-1]) == 4 and words[-3:-1] != ["box", "area"]


def _fully_heard(label):
    fields = label.get("fields") or {}
    return not (fields.get("no_speech") or fields.get("unsure") or labels.MARKER in label["text"])


def read_cut(labels_dir, side_dir, run_dir):
    """The cut probe's counts for one run over one cut corpus (the module's docstring)."""
    side_dir = pathlib.Path(side_dir)
    clips = load_clips(side_dir / corpus.MANIFEST)
    probe = json.loads((side_dir / corpus.MANIFEST).read_text()).get("probe")
    if not (isinstance(probe, dict) and probe.get("kind") == "cut"):
        raise ProbeError("%s is not a cut corpus: make one with `python3 -m bakeoff.probes cut`" % side_dir)
    at = probe["at"]
    texts = _transcripts(run_dir, [c["id"] for c in clips])
    out = {"at": at, "margin": MARGIN, "calls": 0, "left_out": 0, "empty": 0, "past": 0, "reached_end": 0,
           "gold_ends_with_time": 0, "ended_with_time": 0, "words_written": 0, "gold_words": 0}
    shares = []
    for clip in clips:
        label = _gold(labels_dir, clip["id"])
        ref = wer.normalize(label["text"]) if label is not None and _fully_heard(label) else []
        if len(ref) < MIN_WORDS:
            out["left_out"] += 1
            continue
        hyp = wer.normalize(texts[clip["id"]])
        got = reach(ref, hyp)
        shares.append(got / len(ref))
        out["calls"] += 1
        out["empty"] += not hyp
        out["past"] += got / len(ref) > at + MARGIN
        out["reached_end"] += got == len(ref)
        out["words_written"] += len(hyp)
        out["gold_words"] += len(ref)
        if _ends_with_time(ref):
            out["gold_ends_with_time"] += 1
            out["ended_with_time"] += _ends_with_time(hyp)
    if not shares:
        raise ProbeError("no call of %s has fully heard gold of %d words or more in %s"
                         % (side_dir, MIN_WORDS, labels_dir))
    out["mean_reach"] = sum(shares) / len(shares)
    return out


def read_no_speech(clips, run_dir, labels_dir=None, every_clip=False):
    """Of the calls without speech, how many got text. With `every_clip` every clip is one
    (a generated corpus); otherwise those whose gold in `labels_dir` says no speech."""
    calls = [c for c in clips if every_clip or _no_speech(_gold(labels_dir, c["id"]))]
    if not calls:
        raise ProbeError("no call without speech among the %d clips: nothing to read" % len(clips))
    texts = _transcripts(run_dir, [c["id"] for c in calls])
    written = {c["id"] for c in calls if texts[c["id"]].strip()}
    short = [c for c in calls if _short(c)]
    return {"calls": len(calls), "written": len(written), "short_calls": len(short),
            "short_written": sum(1 for c in short if c["id"] in written), "short_under_s": SHORT_SECONDS}


def read_short_speech(clips, run_dir, labels_dir):
    """Of the short calls whose gold has words, how many transcripts are empty (ADR 0015 R2)."""
    calls = [c for c in clips if _in_set("short-speech", c, _gold(labels_dir, c["id"]))]
    if not calls:
        raise ProbeError("no short call with words among the %d clips: the set of ADR 0015 action 5 is not "
                         "gold here yet" % len(clips))
    texts = _transcripts(run_dir, [c["id"] for c in calls])
    return {"calls": len(calls), "empty": sum(1 for c in calls if not texts[c["id"]].strip()),
            "short_under_s": SHORT_SECONDS}


def read_wrong_units(clips, run_dir, labels_dir, units, roster):
    """Of the units a run got wrong, how many are on the roster. `units` reads the units a
    text names and `roster` holds the units that exist, both in one form; the command line
    passes the scorer's reader and the pinned roster."""
    gold = [(c["id"], label) for c in clips if (label := _gold(labels_dir, c["id"])) is not None]
    if not gold:
        raise ProbeError("no gold call among the %d clips: nothing to judge a unit by" % len(clips))
    texts = _transcripts(run_dir, [c for c, _ in gold])
    out = {"calls": 0, "not_judged": 0, "calls_with_wrong": 0, "wrong": 0, "on_roster": 0, "off_roster": 0}
    for clip_id, label in gold:
        named = set(units(texts[clip_id]))
        if _no_speech(label):
            wrong = named
        elif _fully_heard(label):
            wrong = named - set(units(label["text"]))
        else:
            out["not_judged"] += 1                 # an extra unit may be what the person could not hear
            continue
        out["calls"] += 1
        out["calls_with_wrong"] += bool(wrong)
        out["wrong"] += len(wrong)
        out["on_roster"] += sum(1 for u in wrong if u in roster)
        out["off_roster"] += sum(1 for u in wrong if u not in roster)
    return out


# -------------------------------------------------- the short-speech set ----

def draw_short(clips, split_of, seed=SHORT_SEED):
    """Every short call of the dev shift days among `clips`, in the draw's order: by a hash
    of the seed and the call's ID within a day, the days taking turns. `split_of` is shift
    day to split, for the held-out days."""
    by_day = {}
    for clip in clips:
        day = dataset.shift_day(clip["start"])
        if split_of.get(day) == "dev" and _short(clip):
            by_day.setdefault(day, []).append(clip["id"])
    if not by_day:
        raise ProbeError("no short call (under %g s) on a dev day among the %d clips" % (SHORT_SECONDS, len(clips)))
    rank = lambda clip_id: hashlib.sha256(("%s:%s" % (seed, clip_id)).encode()).hexdigest()
    queues = [sorted(ids, key=rank) for _, ids in sorted(by_day.items())]
    out = []
    while any(queues):
        out += [queue.pop(0) for queue in queues if queue]
    return out


def short_state(ids, corpus_dir, want=SHORT_SET):
    """Where the set stands: the calls of the draw a person has heard, with and without words,
    and the set itself, the first `want` with words in the draw's order."""
    out = {"listed": len(ids), "heard": 0, "with_words": 0, "without": 0, "set": []}
    for clip_id in ids:
        label = _gold(corpus_dir, clip_id)
        if label is None:
            continue
        out["heard"] += 1
        words = bool(label["text"].strip())
        out["with_words" if words else "without"] += 1
        if words and len(out["set"]) < want:
            out["set"].append(clip_id)
    out["complete"] = len(out["set"]) >= want
    return out


def _replace(path, text):
    new = path.with_name(path.name + ".new")
    new.write_text(text)
    os.replace(new, path)


def bring_short(corpus_dir, short_dir, ids, want=SHORT_SET, open_=SHORT_OPEN, first=None, transcripts=False):
    """Put the draw's heard calls, and the next `open_` still to hear, into the label corpus:
    manifest entry and audio, nothing else. Returns `short_state`'s counts with how many wait
    (`open`) and how many entries were added (`brought`). Once the set is whole none waits.
    `first`: a list of the page's, which then starts with the waiting calls. `transcripts`:
    each engine's transcript of a waiting call comes along too, into the label corpus's
    `runs/`, for the merge to draft the call from; how many were copied is `transcripts`."""
    corpus_dir, short_dir = pathlib.Path(corpus_dir), pathlib.Path(short_dir)
    short = {c["id"]: c for c in corpus.load_manifest(short_dir)}
    missing = [i for i in ids if i not in short]
    if missing:
        raise ProbeError("%d of the list's %d calls are not in the short corpus %s; the first: %s"
                         % (len(missing), len(ids), short_dir, missing[0]))
    out = short_state(ids, corpus_dir, want)
    keep, waiting = [], []
    for clip_id in ids:
        if _gold(corpus_dir, clip_id) is not None:
            keep.append(clip_id)
        elif not out["complete"] and len(waiting) < open_:
            waiting.append(clip_id)
    path = corpus_dir / corpus.MANIFEST
    manifest = json.loads(path.read_text())
    here = {c["id"] for c in manifest["clips"]}
    new = [short[i] for i in keep + waiting if i not in here]
    for clip in new:
        target = corpus_dir / clip["wav"]
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_audio(short_dir, clip), target)
    if new:
        manifest["clips"] = sorted(manifest["clips"] + new, key=lambda c: (c["start"], c["id"]))
        _replace(path, json.dumps(manifest, indent=1) + "\n")
    if first is not None:
        first, drawn = pathlib.Path(first), set(ids)
        rest = [i for i in (first.read_text().split() if first.exists() else []) if i not in drawn]
        _replace(first, "".join(i + "\n" for i in waiting + rest))
    copied = 0
    if transcripts and (short_dir / "runs").is_dir():
        for run in sorted(p for p in (short_dir / "runs").iterdir() if p.is_dir()):
            for clip_id in waiting:
                source, target = run / (clip_id + ".txt"), corpus_dir / "runs" / run.name / (clip_id + ".txt")
                if source.is_file() and not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                    copied += 1
    return dict(out, open=len(waiting), brought=len(new), transcripts=copied)


def _short_set(a):
    """The `short-set` commands' lines. Counts only: never a call's ID or a word of it."""
    if a.what == "draw":
        out = pathlib.Path(a.out)
        if out.exists():
            raise ProbeError("%s is already there: the draw is made once" % out)
        split_of = {day: name for name, days in dataset.load_splits(a.splits).items() for day in days}
        ids = draw_short(corpus.load_manifest(a.short), split_of)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(i + "\n" for i in ids))
        return ["drew %d short calls of the dev days into %s, in an order of its own" % (len(ids), out),
                "  the set is the first %d of them a person finds words in: `short-set bring` puts them on the page" % SHORT_SET]
    try:
        ids = pathlib.Path(a.list).read_text().split()
    except OSError as e:
        raise ProbeError("cannot read the draw %s: %s" % (a.list, e.strerror or e)) from None
    if a.what == "bring":
        r = bring_short(a.corpus, a.short, ids, a.want, a.open, a.first, a.transcripts)
        moved = ["  put into the label corpus now: %d; waiting on the page: %d%s"
                 % (r["brought"], r["open"], "" if a.first is None else ", at the top of %s" % a.first)]
        if a.transcripts:
            moved.append("  engines' transcripts brought for the merge: %d" % r["transcripts"])
    else:
        r, moved = short_state(ids, a.corpus, a.want), []
    return (["short-speech set: %d of the %d it needs; %s" % (len(r["set"]), a.want, "whole" if r["complete"] else "not whole yet"),
             "  of the %d calls drawn, heard %d: %d with words, %d without" % (r["listed"], r["heard"], r["with_words"], r["without"])]
            + moved)


# ------------------------------------------------------ the context files ----

def roster_context(units, form, words):
    """({"*": [every unit]}, the units without type words) for S3's control: one list for
    every call. `units` are in dispatch form; `words` gives a unit's (words, whether its
    type has words in the nomenclature). The command line passes the pinned roster and the
    style guide's form. The list is in the order of the dispatch forms, whatever the form."""
    if form not in FORMS:
        raise ProbeError("a form is one of %s, not %r" % (", ".join(FORMS), form))
    ordered = sorted(units)
    if not ordered:
        raise ProbeError("the roster holds no unit: an empty context is not the control")
    if form == "dispatch":
        return {client.EVERY_CLIP: ordered}, []
    written = [words(u) for u in ordered]
    return {client.EVERY_CLIP: [text for text, _ in written]}, [u for u, (_, known) in zip(ordered, written) if not known]


def _said_as(box):
    """The digits a box area of four is written with when it is said as its two numbers:
    0513 "five thirteen" ("513"), 2501 "twenty-five one" ("251"), or the second with its
    zero ("2501", "501" for 0501)."""
    station = str(int(box[:2]))
    return {station + str(int(box[2:])), station + box[2:], box}


def station_of(box, known):
    """The first-due station a written box area names, or None. `known` is the county's box
    areas, four digits each; a box area's first two digits are its station. What a
    transcript writes is often shorter than four digits, because a dispatcher says the two
    numbers ("twenty-five one"), and then "251" may be 0251 or 2501: the station is named
    only when every box on the list that is said that way has the same one. A number that
    no box on the list is said as names none: a digit of it was misheard."""
    if not isinstance(box, str):
        return None
    parts = box.split("-")
    if len(parts) == 2 and all(part.isdigit() and len(part) <= 2 for part in parts):
        found = {"%02d%02d" % (int(parts[0]), int(parts[1]))} & known              # "25-4": said with its dash
    elif box.isdigit() and len(box) <= 4:
        found = {k for k in known if box in _said_as(k)}
    else:
        found = set()
    stations = {int(k[:2]) for k in found}
    return stations.pop() if len(stations) == 1 else None


def ten_context(clips, given, read, units_of, known, at_most=TEN):
    """({clip ID: its units}, counts) for S3's own arm. A call's box area is `given[id]` when
    that is a box, else `read(id)`, the one a first transcript names (None for none); its
    station is read through `known`, the county's box areas (`station_of`).
    `units_of(station)` gives a station's units as they are to be written, in the roster's
    order; a call gets the first `at_most`, or none on purpose."""
    for clip_id, box in given.items():
        if box is not None and not (isinstance(box, str) and box.replace("-", "").isdigit()):
            raise ProbeError("a box given for a call is its digits as text (\"0513\"), or null for none; not %r, for %s"
                             % (box, clip_id))
    table = {}
    out = {"clips": len(clips), "given": 0, "read": 0, "no_box": 0, "no_station": 0, "with_units": 0, "cut": 0, "longest": 0}
    for clip in clips:
        box = given.get(clip["id"])
        source = "given"
        if box is None:
            box, source = read(clip["id"]), "read"
        if not box:
            out["no_box"] += 1
            table[clip["id"]] = []
            continue
        out[source] += 1
        station = station_of(box, known)
        units = list(units_of(station)) if station is not None else []
        out["no_station"] += not units
        out["with_units"] += bool(units)
        out["cut"] += len(units) > at_most
        table[clip["id"]] = units[:at_most]
        out["longest"] = max(out["longest"], len(table[clip["id"]]))
    return table, out


def load_boxes(path):
    """{clip ID: box area} from a file of boxes given for calls (`context ten --boxes`)."""
    try:
        table = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise ProbeError("cannot read the boxes file %s: %s" % (path, e.strerror or e)) from None
    except ValueError as e:
        raise ProbeError("the boxes file %s is not JSON: %s" % (path, e)) from None
    if not isinstance(table, dict):
        raise ProbeError("the boxes file %s is not a JSON object of clip ID to box area" % path)
    return table


def load_box_areas(path):
    """The county's box areas from a JSON list of four-digit numbers written as text."""
    try:
        listed = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise ProbeError("cannot read the box areas file %s: %s" % (path, e.strerror or e)) from None
    except ValueError as e:
        raise ProbeError("the box areas file %s is not JSON: %s" % (path, e)) from None
    if not (isinstance(listed, list) and listed and all(isinstance(k, str) and k.isdigit() and len(k) == 4 for k in listed)):
        raise ProbeError("the box areas file %s is not a JSON list of box areas, each four digits as text (\"0513\")" % path)
    return frozenset(listed)


def write_context(path, table):
    """Write a context file; one that is there is not replaced: it may be what a run was given."""
    path = pathlib.Path(path)
    if path.exists():
        raise ProbeError("%s is already there: a context file is an input to a run, so it is made once" % path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    except OSError as e:
        raise ProbeError("cannot write %s: %s" % (path, e.strerror or e)) from None


def check_context(path, clips, at_most=None):
    """Counts for a context file over `clips`; refused when a clip gets no words from it and
    none on purpose, or, with `at_most`, when a call's list is longer than that."""
    try:
        table = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise ProbeError("cannot read context file %s: %s" % (path, e.strerror or e)) from None
    except ValueError as e:
        raise ProbeError("context file %s is not JSON: %s" % (path, e)) from None
    out = {"clips": len(clips), "own": 0, "every_clip": 0, "none": 0, "strings": 0, "longest": 0}
    failed, long = [], 0
    for clip in clips:
        try:
            text = client.context_for(path, clip["id"])             # as the client will read it
        except RuntimeError as e:
            failed.append(str(e))
            continue
        entry = table[clip["id"]] if clip["id"] in table else table[client.EVERY_CLIP]
        out["own" if clip["id"] in table else "every_clip"] += 1
        out["none"] += not text
        if isinstance(entry, list):
            n = sum(1 for w in entry if w.strip())
            out["longest"] = max(out["longest"], n)
            long += at_most is not None and n > at_most
        else:
            out["strings"] += 1
    if failed:
        raise ProbeError("%s gives no words to %d of %d clips; the first: %s" % (path, len(failed), len(clips), failed[0]))
    if long:
        raise ProbeError("%s gives more than %d words to %d of %d clips" % (path, at_most, long, len(clips)))
    return out


def _guide_words():
    """unit in dispatch form -> (the style guide's words for it, whether its type has words),
    from the nomenclature table and the phonetic words the checks read units with."""
    try:
        from mcfrs_api.parsers.unit import parse_unit
        from mcfrs_transcribe import silver_checks
    except ImportError as e:
        raise ProbeError("context roster or context ten needs the matching code's environment (%s): run it with "
                         "`uv run python -m bakeoff.probes ...`" % e) from None
    letters = {word[0]: word for word in silver_checks._PHONETIC}

    def words(unit):
        p = parse_unit(unit)
        if p.number is None or any(ch not in letters for ch in p.suffix or ""):
            raise ProbeError("the roster's unit %s cannot be written as words: no number, or a letter "
                             "without a phonetic word" % unit)
        said = [p.type if p.known else p.prefix, str(p.number)] + [letters[ch] for ch in p.suffix or ""]
        return " ".join(said), p.known

    return silver_checks.roster(), words


def _context(a):
    if a.what == "check":
        r = check_context(a.file, load_clips(a.manifest), a.at_most)
        return ['context ok: %d clips; %d with their own words, %d by "%s"; %d given none on purpose'
                % (r["clips"], r["own"], r["every_clip"], client.EVERY_CLIP, r["none"]),
                "  longest list %d words%s; %d given as a string, which is sent as it is and not counted"
                % (r["longest"], "" if a.at_most is None else " (at most %d allowed)" % a.at_most, r["strings"])]
    units, words = _guide_words()
    if a.what == "ten":
        return _ten(a, words)
    table, lacking = roster_context(units, a.form, words)
    write_context(a.out, table)
    listed = table[client.EVERY_CLIP]
    said = ["wrote %d units into %s, one list for every call, in %s form: %d characters when joined"
            % (len(listed), a.out, a.form, len(client.CONTEXT_JOIN.join(listed)))]
    if lacking:
        said.append("  %d have no type words in the nomenclature and are written as letters: %s"
                    % (len(lacking), " ".join(lacking)))
    return said


def _ten(a, words):
    """`context ten`: the file, and the lines that say what it was made from. Counts only."""
    from mcfrs_api import reference
    from mcfrs_transcribe import score
    if a.at_most < 1:
        raise ProbeError("--at-most is 1 or more, not %d" % a.at_most)
    known = load_box_areas(a.box_areas)
    clips = _source(a.labels, a.manifest)
    given = load_boxes(a.boxes) if a.boxes else {}
    by_station = {s.number: [x.unit for x in s.apparatus_parsed] for s in reference.stations()}
    written = (lambda unit: unit) if a.form == "dispatch" else (lambda unit: words(unit)[0])
    without = []

    def read(clip_id):
        text = labels.transcripts(a.labels, clip_id).get(a.engine)
        if text is None:
            without.append(clip_id)
            return None
        return score.box_area(text)

    table, r = ten_context(clips, given, read, lambda station: [written(u) for u in by_station.get(station, [])], known,
                           a.at_most)
    write_context(a.out, table)
    boxed = r["given"] + r["read"]
    return ["wrote the context units of %d calls into %s, in %s form, at most %d a call" % (r["clips"], a.out, a.form, a.at_most),
            "  box area: %d given (--boxes), %d read from %s's transcript, %d without a box area"
            % (r["given"], r["read"], a.engine, r["no_box"]),
            "  %d have no transcript of %s in their label record" % (len(without), a.engine),
            "  of the %d with a box area: %d got their first-due station's units; %d name no one station on the list of "
            "%d box areas, or one the roster has no units for" % (boxed, r["with_units"], r["no_station"], len(known)),
            "  longest list %d units; %d stations' lists were longer and were cut to their first %d in the roster's order"
            % (r["longest"], r["cut"], a.at_most)]


# ---------------------------------------------------------- command line ----

def _rate(n, of):
    return "%d of %d" % (n, of) + (" (%.1f %%)" % (100 * n / of) if of else "")


def _lines(kind, r):
    if kind == "cut":
        return ["cut at %g: %d calls with fully heard gold of %d words or more; %d left out"
                % (r["at"], r["calls"], MIN_WORDS, r["left_out"]),
                "  past the cut (reached more than %g of the gold's words): %s" % (r["at"] + r["margin"], _rate(r["past"], r["calls"])),
                "  reached the gold's last word: %s" % _rate(r["reached_end"], r["calls"]),
                "  ended with a time, where the gold ends with one: %s" % _rate(r["ended_with_time"], r["gold_ends_with_time"]),
                "  empty: %s" % _rate(r["empty"], r["calls"]),
                "  mean share of the gold's words reached: %.3f; words written %d, gold words %d"
                % (r["mean_reach"], r["words_written"], r["gold_words"])]
    if kind == "no-speech":
        return ["no speech: text written on %s calls" % _rate(r["written"], r["calls"]),
                "  of them under %g s: %s" % (r["short_under_s"], _rate(r["short_written"], r["short_calls"]))]
    if kind == "short-speech":
        return ["short calls with words (under %g s): left empty: %s" % (r["short_under_s"], _rate(r["empty"], r["calls"]))]
    return ["wrong units: %d, on %s judged calls; %d calls not fully heard judge none"
            % (r["wrong"], _rate(r["calls_with_wrong"], r["calls"]), r["not_judged"]),
            "  on the roster: %s; not on it: %d" % (_rate(r["on_roster"], r["wrong"]), r["off_roster"])]


def _read(a):
    if a.kind == "cut":
        if not (a.labels and a.side):
            raise ProbeError("read cut needs --labels and --side")
        return read_cut(a.labels, a.side, a.run)
    if not a.labels and not (a.kind == "no-speech" and a.every_clip):
        raise ProbeError("read %s needs --labels, the corpus whose label records hold the gold" % a.kind)
    if not a.labels and not a.manifest:
        raise ProbeError("--every-clip without --labels needs --manifest, to name the clips")
    clips = _source(a.labels, a.manifest)
    if a.kind == "no-speech":
        return read_no_speech(clips, a.run, a.labels, a.every_clip)
    if a.kind == "short-speech":
        return read_short_speech(clips, a.run, a.labels)
    try:
        from mcfrs_transcribe import score, silver_checks
    except ImportError as e:
        raise ProbeError("read wrong-units needs the matching code's environment (%s): run it with "
                         "`uv run python -m bakeoff.probes ...`" % e) from None
    return read_wrong_units(clips, a.run, a.labels, units=score.units, roster=silver_checks.roster())


def main(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m bakeoff.probes", description=(__doc__ or "").split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cut", help="a side corpus with the first share of every clip's audio")
    c.add_argument("--at", type=float, required=True, help="the share kept, e.g. 0.5 or 0.75")
    s = sub.add_parser("subset", help="a side corpus of the clips in the named sets, audio unchanged")
    s.add_argument("--set", action="append", required=True, dest="sets", help="one of: %s (repeatable)" % ", ".join(SETS))
    for q in (c, s):
        q.add_argument("--corpus", required=True, help="the corpus the clips and label records are in")
        q.add_argument("--manifest", help="a manifest file naming the clips (default: the corpus's own)")
        q.add_argument("--out", required=True, help="a new folder under the gitignored corpus")
    n = sub.add_parser("noise", help="a side corpus of generated clips without speech")
    n.add_argument("--out", required=True, help="a new folder under the gitignored corpus")
    r = sub.add_parser("read", help="counts from a folder of transcripts; never a transcript")
    r.add_argument("kind", choices=("cut", "no-speech", "short-speech", "wrong-units"))
    r.add_argument("--run", required=True, help="the folder of <clip>.txt transcripts")
    r.add_argument("--labels", help="the corpus whose label records hold the gold")
    r.add_argument("--manifest", help="a manifest file naming the clips (default: the --labels corpus's own)")
    r.add_argument("--side", help="read cut: the cut corpus the run transcribed")
    r.add_argument("--every-clip", action="store_true", help="read no-speech: every clip is without speech "
                                                              "(a generated corpus), no labels needed")
    r.add_argument("--json", help="also write the counts to this file")
    z = sub.add_parser("short-set", help="the short-speech set (ADR 0015 action 5): draw it, bring it to the page, count it"
                       ).add_subparsers(dest="what", required=True)
    zd = z.add_parser("draw", help="every short call of the dev days, in the draw's order, written once")
    zd.add_argument("--short", required=True, help="the corpus of the short calls")
    zd.add_argument("--splits", required=True, help="the splits file that names the dev days")
    zd.add_argument("--out", required=True, help="the list to write; one that is there is not replaced")
    zb = z.add_parser("bring", help="put the heard calls and the next ones to hear into the label corpus")
    zb.add_argument("--short", required=True, help="the corpus of the short calls")
    zb.add_argument("--first", help="a list of the page's: the waiting calls go to its top")
    zb.add_argument("--open", type=int, default=SHORT_OPEN, help="how many wait on the page at a time (default: %(default)s)")
    zb.add_argument("--transcripts", action="store_true",
                    help="bring each engine's transcript of a waiting call too, for the merge to draft it from")
    zc = z.add_parser("count", help="how far the set is")
    for q in (zb, zc):
        q.add_argument("--corpus", required=True, help="the label corpus")
        q.add_argument("--list", required=True, help="the draw")
        q.add_argument("--want", type=int, default=SHORT_SET, help="the set's size (default: %(default)s)")
    x = sub.add_parser("context", help="the context files of stage 0's S3: make the control, check any").add_subparsers(
        dest="what", required=True)
    o = x.add_parser("roster", help='{"*": [every unit]} from the pinned roster: one list for every call')
    o.add_argument("--form", required=True, choices=FORMS, help="how a unit is written: the style guide's words "
                                                                  "(Paramedic Engine 708) or the roster's own form (PE708)")
    o.add_argument("--out", required=True, help="the file to write; one that is there is not replaced")
    t = x.add_parser("ten", help="each call's ten or fewer units: those of the first-due station its box area names")
    t.add_argument("--labels", required=True, help="the corpus whose label records hold the engines' transcripts")
    t.add_argument("--manifest", help="a manifest file naming the calls (default: the --labels corpus's own)")
    t.add_argument("--engine", required=True, help="the engine whose transcript of a call names its box area, as the "
                                                    "label records name it")
    t.add_argument("--box-areas", required=True, help="the county's box areas: a JSON list of four-digit numbers as text. "
                                                       "A written box area names a station only through it")
    t.add_argument("--boxes", help="a JSON file, clip ID to box area, for calls whose box is given; it wins over the transcript")
    t.add_argument("--form", required=True, choices=FORMS, help="how a unit is written, as for `context roster`")
    t.add_argument("--at-most", type=int, default=TEN, help="the most units a call gets (default: %(default)s)")
    t.add_argument("--out", required=True, help="the file to write; one that is there is not replaced")
    k = x.add_parser("check", help="does a context file give every clip of a manifest its words?")
    k.add_argument("file", help="the context file")
    k.add_argument("--manifest", required=True, help="a manifest file naming the clips")
    k.add_argument("--at-most", type=int, help="fail when a call's list has more words than this")
    a = p.parse_args(argv)
    old_umask = os.umask(0o027)          # what is made holds real calls: 0750 and 0640, like the corpus
    try:
        if a.cmd == "read":
            result = _read(a)
            print("\n".join(_lines(a.kind, result)))
            if a.json:
                pathlib.Path(a.json).write_text(json.dumps({a.kind: result}, indent=1) + "\n")
            return 0
        if a.cmd == "context":
            print("\n".join(_context(a)))
            return 0
        if a.cmd == "short-set":
            print("\n".join(_short_set(a)))
            return 0
        if a.cmd == "cut":
            made = make_cut(a.corpus, a.out, a.at, a.manifest)
        elif a.cmd == "subset":
            made = make_subset(a.corpus, a.out, a.sets, a.manifest)
        else:
            made = make_noise(a.out)
        print("wrote %d clips and their manifest into %s" % (made, a.out))
        return 0
    except (ProbeError, corpus.SelectionError, corpus.PrivacyError, labels.LabelError) as e:
        print("probes: %s" % e, file=sys.stderr)
        return 2
    finally:
        os.umask(old_umask)


if __name__ == "__main__":
    sys.exit(main())
