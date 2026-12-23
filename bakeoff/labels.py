"""Label records for training qwen3-asr-p25-0.6B-mcfrs (ADR 0009 decision 4).

One file per clip, `<corpus>/labels/<clip>.jsonl`, one revision per line, appended and
never rewritten:

- `kind: "transcript"`: an engine's output for the clip, kept exactly as the engine wrote
  it. A rerun appends a new line; the latest per engine is the one in force.
- `kind: "label"`: a transcript in the style of docs/transcript-style.md, with the guide's
  fields beside it and the guide version it followed (`style`). `tier` is `gold` (a
  person's, `by`) or `silver` (a model's merge, `model`, with `checks`: whether the
  matcher's checks passed). A correction is a new label line. A silver made another way
  than the plain merge of the engines' transcripts says so in `route` (for example
  `fine-tuned:<engine>`: a second merge that also read the fine-tuned model's transcript, so
  the label is partly that model's output). Later revisions may not repeat it: `routes()`
  reads the whole history.

The label in force is the latest gold, else the latest silver. The files hold real calls,
so they live under the gitignored corpus (`corpus.check_private`), 0640 in a 0750 folder.
A damaged file (a torn last line after a crash, a line that is not a revision) is reported
with its line number; nothing reads past it or appends to it until a person repairs it.
"""
import datetime
import fcntl
import json
import os
import pathlib
import re

from bakeoff import corpus

# The version docs/transcript-style.md states (its "Version:" line); a test keeps them equal.
STYLE_VERSION = 1

LABELS = "labels"
TIERS = ("gold", "silver")
QUALITY = ("clear", "rough", "poor")
FLAGS = ("clipped", "overlap", "no_speech", "unsure", "incomplete")
# Beside the guide's fields: the dispatch sends units to a tactical talkgroup. Not in the
# guide, which the merge prompt includes: it is about joining calls, not writing them.
TACTICAL = "tactical"
# A radio keyed by accident: background noise and no message (Frank, 2026-12-17). Not in the
# guide for the same reason. It goes with no_speech unless words can be heard and are written.
OPEN_MIC = "open_mic"
# The box alarm tone, three beeps before a fire or rescue dispatch (Frank, 2026-12-17),
# and the attention tone, one steady tone before a dispatch; `bakeoff/tones.py` finds both).
# With no_speech too, unless somebody speaks as well.
ALARM_TONE, ATTENTION_TONE = "alarm_tone", "attention_tone"
BESIDE = (TACTICAL, OPEN_MIC, ALARM_TONE, ATTENTION_TONE)
MARKER = "[?]"      # the only marker the guide allows in the text

_CLIP_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class LabelError(Exception):
    """A label record cannot be written or read as asked."""


def _path(corpus_dir, clip_id):
    if not isinstance(clip_id, str) or not _CLIP_ID.fullmatch(clip_id):
        raise LabelError("not a clip ID: %r" % (clip_id,))
    return pathlib.Path(corpus_dir) / LABELS / (clip_id + ".jsonl")


def _utc(now):
    t = (now or (lambda: datetime.datetime.now(datetime.timezone.utc)))()
    return t.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(path, data):
    """The revisions in a file's bytes; LabelError naming the first bad line."""
    out = []
    lines = data.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    elif lines:
        raise LabelError("%s line %d: torn (no line end), probably a write cut short; "
                         "repair the file by hand" % (path, len(lines)))
    for n, line in enumerate(lines, 1):
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        if not (isinstance(entry, dict) and isinstance(entry.get("rev"), int)
                and entry.get("kind") in ("transcript", "label")):
            raise LabelError("%s line %d: not a label revision" % (path, n))
        out.append(entry)
    return out


def history(corpus_dir, clip_id):
    """Every revision of the clip, oldest first; [] if it has none."""
    path = _path(corpus_dir, clip_id)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return []
    return _parse(path, data)


def _append(corpus_dir, clip_id, entry, now):
    path = _path(corpus_dir, clip_id)
    corpus.check_private(corpus_dir)
    path.parent.mkdir(mode=0o750, parents=True, exist_ok=True)
    # Each call opens its own file description, so the flock orders threads and processes
    # alike (the app and a batch import may write at once).
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o640)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with open(fd, "rb", closefd=False) as f:
            existing = _parse(path, f.read())
        record = {"rev": len(existing) + 1, "at": _utc(now)}
        record.update(entry)
        os.write(fd, (json.dumps(record, ensure_ascii=False) + "\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)     # also releases the flock
    return record


def add_transcript(corpus_dir, clip_id, engine, text, now=None):
    """Append an engine's transcript of the clip, unchanged."""
    if not (isinstance(engine, str) and engine):
        raise LabelError("engine name required")
    if not isinstance(text, str):
        raise LabelError("transcript must be text")
    return _append(corpus_dir, clip_id, {"kind": "transcript", "engine": engine, "text": text}, now)


def _check_fields(fields, text):
    if not isinstance(fields, dict):
        raise LabelError("fields must be a mapping")
    for key, value in fields.items():
        if key == "quality":
            if value not in QUALITY:
                raise LabelError("quality is one of %s, not %r" % (", ".join(QUALITY), value))
        elif key in FLAGS or key in BESIDE:
            if not isinstance(value, bool):
                raise LabelError("%s is true or false, not %r" % (key, value))
        else:
            raise LabelError("unknown field %r (the fields: quality, %s)" % (key, ", ".join((*FLAGS, *BESIDE))))
    if fields.get("no_speech") and text:
        raise LabelError("a no-speech label has empty text")
    if not text and not fields.get("no_speech"):
        raise LabelError("empty text means no speech: mark it no speech, or write what was said")


def _check_text(text):
    if not isinstance(text, str):
        raise LabelError("label text must be text")
    if "\n" in text or "\r" in text:
        raise LabelError("a label is one line")
    if "[" in text.replace(MARKER, "") or "]" in text.replace(MARKER, ""):
        raise LabelError("%s is the only marker allowed in a label (docs/transcript-style.md)" % MARKER)


def add_label(corpus_dir, clip_id, text, tier, fields=None, by=None, model=None, checks=None, now=None, route=None):
    """Append a label revision in the current style. Refused, with nothing written, if it
    breaks the guide's fields or markers or lacks its tier's provenance. `route` is for a
    silver made another way than the plain merge (the module's docstring)."""
    _path(corpus_dir, clip_id)
    _check_text(text)
    text = text.strip()
    fields = dict(fields or {})
    _check_fields(fields, text)
    entry = {"kind": "label", "tier": tier, "style": STYLE_VERSION, "text": text, "fields": fields}
    if tier == "gold":
        if not (isinstance(by, str) and by):
            raise LabelError("a gold label names who wrote it (by)")
        if route is not None:
            raise LabelError("a route says how a silver was made; a gold label names who wrote it")
        entry["by"] = by
    elif tier == "silver":
        if not (isinstance(model, str) and model):
            raise LabelError("a silver label names the model that merged it")
        if not isinstance(checks, bool):
            raise LabelError("a silver label records whether the matcher's checks passed")
        entry.update(model=model, checks=checks)
        if route is not None:
            if not (isinstance(route, str) and route.strip()):
                raise LabelError("a route is a word for how the silver was made, not %r" % (route,))
            entry["route"] = route.strip()
    else:
        raise LabelError("tier is gold or silver, not %r" % (tier,))
    return _append(corpus_dir, clip_id, entry, now)


def transcripts(corpus_dir, clip_id):
    """{engine: transcript}, the latest of each engine."""
    return {h["engine"]: h["text"] for h in history(corpus_dir, clip_id) if h["kind"] == "transcript"}


def routes(corpus_dir, clip_id):
    """Every route a label revision of the clip names, sorted; [] when each of its silvers was
    a plain merge. It reads the whole history, so a label corrected from such a draft, or a
    revision appended without the route, still shows where it has been."""
    return sorted({h["route"] for h in history(corpus_dir, clip_id) if h["kind"] == "label" and h.get("route")})


def current(corpus_dir, clip_id):
    """The label in force: the latest gold, else the latest silver, else None."""
    found = {}
    for h in history(corpus_dir, clip_id):
        if h["kind"] == "label":
            found[h.get("tier")] = h
    return found.get("gold") or found.get("silver")
