"""Corpus selection from a copy of the recorder's spool.

Input format authority: mcfrs-scanner/docs/adr/0004-per-call-audio-tap.md, decision 3
(per UTC day folder, <stem>.wav plus <stem>.json; the JSON is the ready marker; fields
as written by `sidecar()` in mcfrs-scanner/bin/mcfrs-calltap). Consumers read the
JSON fields, not the file name.

The recorder's stem and sidecar carry radio IDs. Nothing written here may: clips get
new IDs (start time and talkgroup), audio is copied under that ID, and only the
sidecar fields in KEEP_FIELDS reach the manifest (an allowlist, so a field a later
sidecar version adds is left out until someone decides it is safe).
"""
import collections
import datetime
import json
import os
import pathlib
import shutil
import subprocess
import wave
from dataclasses import dataclass, field

MANIFEST = "manifest.json"
MANIFEST_FORMAT = 1
SIDECAR_VERSIONS = {1}
KEEP_FIELDS = ("tgid", "tag", "start", "end", "duration_s", "samples", "end_reason")

# Skip reasons, as counted in SelectResult.skipped and printed by the CLI.
NOT_READY = "not ready (no JSON)"
NO_WAV = "JSON without WAV"
BAD_SIDECAR = "bad sidecar"
BAD_VERSION = "unsupported sidecar version"
BAD_WAV = "WAV unreadable or not as the sidecar says"
TALKGROUP = "talkgroup"
DURATION = "duration"
SEALED = "sealed day"


class SelectionError(Exception):
    """The selection cannot run as asked (bad arguments, no source, no manifest)."""


class PrivacyError(Exception):
    """The corpus directory is somewhere git could commit it."""


@dataclass
class SelectResult:
    selected: list = field(default_factory=list)      # manifest clip entries
    skipped: collections.Counter = field(default_factory=collections.Counter)


# ------------------------------------------------------------ privacy guard ----

def _repo_root(path):
    """The nearest ancestor of `path` (or path itself) holding a .git entry, else None."""
    p = pathlib.Path(os.path.abspath(path))
    for d in (p, *p.parents):
        if (d / ".git").exists():
            return d
    return None


def check_private(path):
    """Refuse a corpus directory inside a git work tree unless git ignores it.

    Real audio and transcripts must never be committed (repo CLAUDE.md). Outside any
    repository the path is allowed. Inside one, `git check-ignore` must confirm the
    directory is ignored; if git cannot answer, the path is refused.
    """
    root = _repo_root(path)
    if root is None:
        return
    rel = os.path.relpath(os.path.abspath(path), root)
    if rel == ".":
        raise PrivacyError("%s is a repository root; use a gitignored directory such as corpus/" % path)
    try:
        rc = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", rel + "/"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False).returncode
    except OSError as e:
        raise PrivacyError("%s is inside the git work tree %s and git cannot be run to check "
                           "it is ignored: %s" % (path, root, e)) from None
    if rc != 0:
        raise PrivacyError("%s is inside the git work tree %s and is not gitignored; real calls "
                           "must never be committable (use corpus/)" % (path, root))


# --------------------------------------------------------------- selection ----

def _clip_base_id(meta):
    start = datetime.datetime.fromisoformat(meta["start"].replace("Z", "+00:00"))
    start = start.astimezone(datetime.timezone.utc)
    return "%s%03dZ_%d" % (start.strftime("%Y%m%dT%H%M%S"), start.microsecond // 1000, meta["tgid"])


def _read_sidecar(json_path):
    """(meta, None) or (None, skip reason)."""
    try:
        meta = json.loads(json_path.read_text())
    except (OSError, ValueError):
        return None, BAD_SIDECAR
    if not isinstance(meta, dict):
        return None, BAD_SIDECAR
    if meta.get("version") not in SIDECAR_VERSIONS:
        return None, BAD_VERSION
    try:
        ok = (isinstance(meta["tgid"], int) and isinstance(meta["samples"], int)
              and isinstance(meta["duration_s"], (int, float)))
        _clip_base_id(meta)
    except (KeyError, TypeError, ValueError, AttributeError):
        ok = False
    return (meta, None) if ok else (None, BAD_SIDECAR)


def _wav_rate(wav_path, samples):
    """The WAV's sample rate if it is mono s16 with the sidecar's sample count, else None."""
    try:
        with wave.open(str(wav_path), "rb") as w:
            if w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getnframes() == samples:
                return w.getframerate()
    except (OSError, EOFError, wave.Error):
        pass
    return None


def _ready(src, skipped):
    """[(wav path, meta, rate)] for every transmission whose WAV has its JSON and checks out."""
    found = []
    for json_path in sorted(src.rglob("*.json")):
        if json_path.name.startswith("."):
            continue
        wav_path = json_path.with_suffix(".wav")
        if not wav_path.is_file():
            skipped[NO_WAV] += 1
            continue
        meta, why = _read_sidecar(json_path)
        if why:
            skipped[why] += 1
            continue
        rate = _wav_rate(wav_path, meta["samples"])
        if rate is None:
            skipped[BAD_WAV] += 1
            continue
        found.append((wav_path, meta, rate))
    for wav_path in src.rglob("*.wav"):
        if not wav_path.name.startswith(".") and not wav_path.with_suffix(".json").is_file():
            skipped[NOT_READY] += 1
    return found


def _atomic_write_text(path, text):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def select(src, corpus_dir, talkgroups, min_s=None, max_s=None, sealed=()):
    """Select clips from `src` (a spool copy or one day folder) into `corpus_dir`.

    Writes clips/<id>.wav (audio copied unchanged), refs/<id>.txt (created empty, never
    touched if it exists) and manifest.json (replaced: it lists this selection only).

    `sealed` names shift days (bakeoff/dataset.py) whose calls are left where they are and
    counted: days held out to be used for nothing until a model is frozen (ADR 0015 action
    19). A corpus is the one way calls reach the engines, the merge and the correction
    page, so a day kept out here is seen by none of them.
    """
    from bakeoff import dataset                # it imports this module, so not at the top
    sealed = set(sealed)
    src, corpus_dir = pathlib.Path(src), pathlib.Path(corpus_dir)
    talkgroups = set(talkgroups)
    if not talkgroups:
        raise SelectionError("no talkgroups given (IDs: mcfrs-scanner/config/mcfrs.tsv)")
    if min_s is not None and max_s is not None and min_s > max_s:
        raise SelectionError("min duration %.3g s is above max %.3g s" % (min_s, max_s))
    if not src.is_dir():
        raise SelectionError("source directory not found: %s" % src)
    check_private(corpus_dir)

    result = SelectResult()
    chosen = []
    for wav_path, meta, rate in _ready(src, result.skipped):
        if meta["tgid"] not in talkgroups:
            result.skipped[TALKGROUP] += 1
        elif (min_s is not None and meta["duration_s"] < min_s) or \
                (max_s is not None and meta["duration_s"] > max_s):
            result.skipped[DURATION] += 1
        elif sealed and dataset.shift_day(meta["start"]) in sealed:
            result.skipped[SEALED] += 1
        else:
            chosen.append((meta["start"], str(wav_path), wav_path, meta, rate))
    chosen.sort(key=lambda c: (c[0], c[1]))     # source path only breaks ties; it is never written

    (corpus_dir / "clips").mkdir(parents=True, exist_ok=True)
    (corpus_dir / "refs").mkdir(parents=True, exist_ok=True)
    used = set()
    for _, _, wav_path, meta, rate in chosen:
        base = _clip_base_id(meta)
        clip_id, n = base, 0
        while clip_id in used:
            n += 1
            clip_id = "%s-%d" % (base, n)
        used.add(clip_id)
        entry = {"id": clip_id,
                 "wav": "clips/%s.wav" % clip_id,
                 "reference": "refs/%s.txt" % clip_id}
        entry.update({k: meta[k] for k in KEEP_FIELDS if k in meta})
        entry["rate"] = rate
        entry["source_version"] = meta["version"]
        shutil.copyfile(wav_path, corpus_dir / entry["wav"])
        ref = corpus_dir / entry["reference"]
        if not ref.exists():
            ref.touch()
        result.selected.append(entry)

    manifest = {
        "format": MANIFEST_FORMAT,
        "selection": {"talkgroups": sorted(talkgroups), "min_s": min_s, "max_s": max_s,
                      **({"sealed": sorted(sealed)} if sealed else {})},
        "clips": result.selected,
    }
    _atomic_write_text(corpus_dir / MANIFEST, json.dumps(manifest, indent=1) + "\n")
    return result


# ------------------------------------------------------------ draft records ----

DRAFT_SUFFIX = ".draft.json"     # refs/<clip>.draft.json, written by the reference page


def draft_record(corpus_dir, clip_id):
    """Which engine's transcript the reference page offered as this reference's draft.

    {"engine": name}, {"engine": None} when it offered none (typed from scratch), or None
    when the page never saved this reference. A correction leans toward the draft's
    wording, so the report does not score an engine on references it drafted.
    """
    path = pathlib.Path(corpus_dir) / "refs" / (clip_id + DRAFT_SUFFIX)
    try:
        record = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except ValueError as e:
        raise SelectionError("draft record %s is not valid JSON: %s" % (path, e)) from None
    if not (isinstance(record, dict) and "engine" in record
            and (record["engine"] is None or isinstance(record["engine"], str))):
        raise SelectionError('draft record %s is not {"engine": name or null}' % path)
    return {"engine": record["engine"]}


def write_draft_record(corpus_dir, clip_id, engine):
    """Write refs/<clip>.draft.json atomically, 0640 (a stricter umask still wins)."""
    path = pathlib.Path(corpus_dir) / "refs" / (clip_id + DRAFT_SUFFIX)
    tmp = path.with_name("." + path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o640)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps({"engine": engine}) + "\n")
    os.replace(tmp, path)


def load_manifest(corpus_dir):
    """The manifest's clip entries, in order."""
    path = pathlib.Path(corpus_dir) / MANIFEST
    try:
        manifest = json.loads(path.read_text())
    except FileNotFoundError:
        raise SelectionError("no manifest at %s: run `select` first" % path) from None
    except ValueError as e:
        raise SelectionError("manifest %s is not valid JSON: %s" % (path, e)) from None
    if manifest.get("format") != MANIFEST_FORMAT:
        raise SelectionError("manifest %s has format %r, expected %d" % (path, manifest.get("format"), MANIFEST_FORMAT))
    return manifest["clips"]
