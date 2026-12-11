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

With `until` (a date, YYYY-MM-DD), collecting has an end: a transmission is copied only if
its shift day (bakeoff/dataset.py: 07:00 to 07:00 Eastern, named by the date it starts) is
before that date, so the last shift kept ends at 07:00 on it. What is already archived is
never removed. The date in force is the one in systemd/mcfrs-transcribe-archive.service.

Each run copies only what is not archived yet. The WAV goes first and the JSON last,
each through a temporary name, so the JSON stays the ready marker: a copy cut short
leaves a WAV without JSON, which the next run replaces. Nothing in the spool is changed.
"""
import collections
import datetime
import json
import os
import pathlib
import shutil
from dataclasses import dataclass, field

from bakeoff import dataset
from bakeoff.corpus import check_private

# Counts, as kept in ArchiveResult.counts and printed by the CLI.
COPIED = "copied"
ALREADY = "already archived"
TALKGROUP = "other talkgroups"
NOT_READY = "not ready (no JSON)"
NO_WAV = "JSON without WAV"
BAD_SIDECAR = "bad sidecar"
AFTER_STOP = "after the stop date"


class ArchiveError(Exception):
    """The archive cannot run as asked (no spool, no talkgroups)."""


@dataclass
class ArchiveResult:
    counts: collections.Counter = field(default_factory=collections.Counter)


def _sidecar(json_path):
    """(talkgroup ID, shift day) from the sidecar; either is None if the JSON is unreadable
    or does not hold it."""
    try:
        meta = json.loads(json_path.read_text())
    except (OSError, ValueError):
        return None, None
    if not isinstance(meta, dict):
        return None, None
    tgid = meta.get("tgid")
    try:
        day = dataset.shift_day(meta["start"])
    except (KeyError, TypeError, ValueError, AttributeError):
        day = None
    return (tgid if isinstance(tgid, int) and not isinstance(tgid, bool) else None), day


def _stop_date(until):
    try:
        if not (isinstance(until, str) and len(until) == 10):
            raise ValueError(until)
        return datetime.date.fromisoformat(until).isoformat()
    except ValueError:
        raise ArchiveError("the stop date is YYYY-MM-DD, not %r" % (until,)) from None


def _copy(src, dst):
    tmp = dst.with_name("." + dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def archive(spool, dest, talkgroups, until=None):
    """Copy the ready transmissions of `talkgroups` from `spool` into `dest`; with `until`,
    only those of shift days before that date."""
    spool, dest = pathlib.Path(spool), pathlib.Path(dest)
    if not talkgroups:
        raise ArchiveError("no talkgroups to archive")
    stop = None if until is None else _stop_date(until)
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
            tgid, shift = _sidecar(json_path)
            if tgid is None:
                result.counts[BAD_SIDECAR] += 1
                continue
            if tgid not in talkgroups:
                result.counts[TALKGROUP] += 1
                continue
            if stop is not None:
                if shift is None:
                    result.counts[BAD_SIDECAR] += 1
                    continue
                if shift >= stop:
                    result.counts[AFTER_STOP] += 1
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
