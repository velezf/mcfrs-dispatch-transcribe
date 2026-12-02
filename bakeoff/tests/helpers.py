"""Synthetic recorder spools for tests: generated WAVs, never real calls.

The sidecar shape mirrors the recorder's `sidecar()` in mcfrs-scanner/bin/mcfrs-calltap
(format authority: mcfrs-scanner/docs/adr/0004-per-call-audio-tap.md, decision 3).
"""
import datetime
import json
import math
import pathlib
import struct
import wave

RATE = 8000
RADIO_ID = 9876543            # a radio ID no file the harness writes may contain
RADIO_ID_2 = 9123457


def pcm(seconds, rate=RATE, freq=440.0):
    n = int(round(seconds * rate))
    return b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * freq * k / rate))) for k in range(n))


def write_wav(path, seconds, rate=RATE):
    data = pcm(seconds, rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data)
    return len(data) // 2


def _iso(t):
    return t.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def add_transmission(spool, start, tgid, seconds, srcaddr=RADIO_ID, tag="Test TG",
                     sidecar=True, wav=True, version=1, samples=None, suffix=""):
    """Write one recorder transmission into <spool>/<UTC day>/ the way mcfrs-calltap names it.

    start: aware UTC datetime. Returns (wav path, json path).
    """
    day = pathlib.Path(spool) / start.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    stem = "%s_%d_%d%s" % (start.strftime("%Y%m%dT%H%M%SZ"), tgid, srcaddr, suffix)
    wav_path, json_path = day / (stem + ".wav"), day / (stem + ".json")
    n = int(round(seconds * RATE))
    if wav:
        n = write_wav(wav_path, seconds)
    if sidecar:
        meta = {
            "version": version,
            "tgid": tgid,
            "tag": tag,
            "srcaddr": srcaddr,
            "srcaddrs": [srcaddr, RADIO_ID_2],
            "start": _iso(start),
            "end": _iso(start + datetime.timedelta(seconds=n / RATE)),
            "duration_s": round(n / RATE, 3),
            "samples": n if samples is None else samples,
            "end_reason": "drain",
            "label_conflict": [],
        }
        json_path.write_text(json.dumps(meta, indent=1) + "\n")
    return wav_path, json_path


def utc(*args):
    return datetime.datetime(*args, tzinfo=datetime.timezone.utc)


def tree_contains(root, needle):
    """Paths under root whose name or bytes contain needle (str)."""
    hits = []
    b = needle.encode()
    for p in pathlib.Path(root).rglob("*"):
        if needle in p.name:
            hits.append(p)
        elif p.is_file() and b in p.read_bytes():
            hits.append(p)
    return hits
