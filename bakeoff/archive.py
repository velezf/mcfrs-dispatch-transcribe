"""Keep chosen talkgroups past the recorder's 7-day prune (ADR 0009 decision 3).

Copies every ready transmission of the given talkgroups from the recorder's spool into
`dest/<UTC day>/`, unchanged and under the recorder's own names, so the archive has the
spool's format and `python3 -m bakeoff select` reads it like a spool copy. Spool format
authority: mcfrs-scanner/docs/adr/0004-per-call-audio-tap.md, decision 3 (per UTC day
folder, <stem>.wav plus <stem>.json; the JSON is the ready marker). The talkgroup is read
from the JSON, not the file name.

Unlike a corpus (bakeoff/corpus.py), the archive is the raw record: names and sidecars
carry radio IDs, so it stays on the Pi and is never served or sent anywhere (ADR 0009
decision 3). What goes to a GPU is selected from it into a corpus.

Each run copies only what is not archived yet. The WAV goes first and the JSON last,
each through a temporary name, so the JSON stays the ready marker: a copy cut short
leaves a WAV without JSON, which the next run replaces. Nothing in the spool is changed.
"""
import collections
import json
import os
import pathlib
import shutil
from dataclasses import dataclass, field

from bakeoff.corpus import check_private

# Counts, as kept in ArchiveResult.counts and printed by the CLI.
COPIED = "copied"
ALREADY = "already archived"
TALKGROUP = "other talkgroups"
NOT_READY = "not ready (no JSON)"
NO_WAV = "JSON without WAV"
BAD_SIDECAR = "bad sidecar"


class ArchiveError(Exception):
    """The archive cannot run as asked (no spool, no talkgroups)."""


@dataclass
class ArchiveResult:
    counts: collections.Counter = field(default_factory=collections.Counter)


def _tgid(json_path):
    """The sidecar's talkgroup ID, or None if the JSON is unreadable or has none."""
    try:
        meta = json.loads(json_path.read_text())
    except (OSError, ValueError):
        return None
    tgid = meta.get("tgid") if isinstance(meta, dict) else None
    return tgid if isinstance(tgid, int) and not isinstance(tgid, bool) else None


def _copy(src, dst):
    tmp = dst.with_name("." + dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def archive(spool, dest, talkgroups):
    """Copy the ready transmissions of `talkgroups` from `spool` into `dest`."""
    spool, dest = pathlib.Path(spool), pathlib.Path(dest)
    if not talkgroups:
        raise ArchiveError("no talkgroups to archive")
    if not spool.is_dir():
        raise ArchiveError("spool %s not found" % spool)
    check_private(dest)
    result = ArchiveResult()
    days = sorted(d for d in spool.iterdir() if d.is_dir() and not d.name.startswith("."))
    for day in days:
        for json_path in sorted(day.glob("*.json")):
            if json_path.name.startswith("."):
                continue
            out = dest / day.name
            if (out / json_path.name).is_file():
                result.counts[ALREADY] += 1
                continue
            tgid = _tgid(json_path)
            if tgid is None:
                result.counts[BAD_SIDECAR] += 1
                continue
            if tgid not in talkgroups:
                result.counts[TALKGROUP] += 1
                continue
            wav_path = json_path.with_suffix(".wav")
            if not wav_path.is_file():
                result.counts[NO_WAV] += 1
                continue
            out.mkdir(parents=True, exist_ok=True)
            _copy(wav_path, out / wav_path.name)
            _copy(json_path, out / json_path.name)
            result.counts[COPIED] += 1
        for wav_path in day.glob("*.wav"):
            if not wav_path.name.startswith(".") and not wav_path.with_suffix(".json").is_file():
                result.counts[NOT_READY] += 1
    return result
