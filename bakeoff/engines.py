"""Run speech-to-text engines over the corpus, measuring wall time and peak RSS per clip.

An engine is a command template from a JSON config (bakeoff/README.md, "Engine
config"). Each clip runs as its own child process in its own process group; the
harness reaps it with os.wait4, which returns that child's resource usage, so peak
RSS needs no deltas. A failing, missing or hanging engine is recorded for that clip
and the run goes on.
"""
import datetime
import json
import os
import pathlib
import platform as _platform
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

DEFAULT_TIMEOUT_S = 600.0
PLACEHOLDERS = ("wav", "out", "out_dir", "clip", "corpus")
ALLOWED_KEYS = {"name", "command", "transcript", "timeout_s", "verified", "notes"}
_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class ConfigError(Exception):
    """The engine config cannot be used as written."""


@dataclass(frozen=True)
class Engine:
    name: str
    command: tuple                       # argv template; no shell
    transcript: str = "stdout"           # "stdout", or a path template such as "{out}.txt"
    timeout_s: float = DEFAULT_TIMEOUT_S


@dataclass
class Measurement:
    status: str                          # ok | failed | timeout | error
    returncode: object                   # int, or None when the command never started
    wall_s: float
    peak_rss_bytes: object               # int, or None when the command never started
    error: object                        # str, or None when status is ok


# ------------------------------------------------------------------ config ----

def expand(template, values):
    """Replace {wav}, {out}, {out_dir}, {clip}, {corpus}; any other {lowercase_name} is an error.

    Braces that do not look like a placeholder (JSON, say) are left alone.
    """
    def sub(m):
        name = m.group(1)
        if name not in PLACEHOLDERS:
            raise ConfigError("unknown placeholder {%s} in %r (known: %s)"
                              % (name, template, ", ".join("{%s}" % p for p in PLACEHOLDERS)))
        return str(values[name])
    return _PLACEHOLDER.sub(sub, template)


def _check_template(where, template):
    try:
        expand(template, {p: "" for p in PLACEHOLDERS})
    except ConfigError as e:
        raise ConfigError("%s: %s" % (where, e)) from None


def load_config(path):
    """[Engine] from a JSON file {"engines": [{name, command, transcript?, timeout_s?, ...}]}."""
    try:
        raw = json.loads(pathlib.Path(path).read_text())
    except OSError as e:
        raise ConfigError("cannot read engine config %s: %s" % (path, e)) from None
    except ValueError as e:
        raise ConfigError("engine config %s is not valid JSON: %s" % (path, e)) from None
    entries = raw.get("engines") if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        raise ConfigError('engine config %s needs {"engines": [...]}' % path)
    out, names = [], set()
    for n, e in enumerate(entries, 1):
        where = "engine %d in %s" % (n, path)
        if not isinstance(e, dict):
            raise ConfigError("%s is not an object" % where)
        extra = set(e) - ALLOWED_KEYS
        if extra:
            raise ConfigError("%s: unknown keys %s (allowed: %s)"
                              % (where, ", ".join(sorted(extra)), ", ".join(sorted(ALLOWED_KEYS))))
        name = e.get("name")
        if not isinstance(name, str) or not _SAFE_NAME.fullmatch(name):
            raise ConfigError("%s: name must match %s (it names a directory)" % (where, _SAFE_NAME.pattern))
        if name in names:
            raise ConfigError("%s: duplicate name %r" % (where, name))
        names.add(name)
        cmd = e.get("command")
        if not isinstance(cmd, list) or not cmd or not all(isinstance(a, str) for a in cmd):
            raise ConfigError("%s (%s): command must be a non-empty list of strings (argv, no shell)"
                              % (where, name))
        for a in cmd:
            _check_template(where, a)
        transcript = e.get("transcript", "stdout")
        if not isinstance(transcript, str) or not transcript:
            raise ConfigError('%s (%s): transcript must be "stdout" or a path template' % (where, name))
        if transcript != "stdout":
            _check_template(where, transcript)
        timeout = e.get("timeout_s", DEFAULT_TIMEOUT_S)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ConfigError("%s (%s): timeout_s must be a positive number" % (where, name))
        out.append(Engine(name, tuple(cmd), transcript, timeout))
    return out


# ------------------------------------------------------------- measurement ----

def maxrss_bytes(ru_maxrss, platform=None):
    """ru_maxrss in bytes: Linux reports KiB, macOS reports bytes."""
    platform = sys.platform if platform is None else platform
    return int(ru_maxrss) if platform == "darwin" else int(ru_maxrss) * 1024


def run_command(argv, stdout_path, stderr_path, timeout_s):
    """Run argv with stdout/stderr to files; return its Measurement. Never raises for the child.

    Wall time runs from just before the spawn to the moment wait4 reaps the child. On a
    timeout the child's whole process group gets SIGKILL.
    """
    with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
        t0 = time.monotonic()
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                    start_new_session=True)
        except OSError as e:
            return Measurement("error", None, 0.0, None, "cannot start %s: %s" % (argv[0], e.strerror or e))
        reaped = {}

        def reap():
            _, status, usage = os.wait4(proc.pid, 0)
            reaped.update(t=time.monotonic(), status=status, usage=usage)

        waiter = threading.Thread(target=reap, daemon=True)
        waiter.start()
        waiter.join(timeout_s)
        timed_out = waiter.is_alive()
        if timed_out:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            waiter.join()
    code = os.waitstatus_to_exitcode(reaped["status"])
    proc.returncode = code               # reaped here, so Popen must not wait for it again
    wall = reaped["t"] - t0
    rss = maxrss_bytes(reaped["usage"].ru_maxrss)
    if timed_out:
        return Measurement("timeout", code, wall, rss, "timed out after %g s" % timeout_s)
    if code != 0:
        why = "exit %d" % code if code > 0 else "killed by signal %d" % -code
        return Measurement("failed", code, wall, rss, why)
    return Measurement("ok", 0, wall, rss, None)


# --------------------------------------------------------------------- run ----

def _unlink(path):
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _write_json(path, obj):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def _finished(run_dir):
    """{clip ID: its results entry} for the clips an earlier run of this engine finished:
    status ok and the transcript still there."""
    try:
        earlier = json.loads((run_dir / "results.json").read_text())["clips"]
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return {}
    return {c["id"]: c for c in earlier
            if isinstance(c, dict) and c.get("status") == "ok" and (run_dir / (c["id"] + ".txt")).is_file()}


def run_engine(engine, corpus_dir, clips, progress=None, resume=False):
    """Run one engine over the manifest's clips; write runs/<engine>/ and return the results.

    With `resume`, a clip an earlier run finished (status ok, transcript still there) is
    not run again: its transcript, matched fields and measurements are kept. That is how
    a corpus that grew gets only its new clips transcribed.

    Per clip: runs/<engine>/<clip>.txt is the transcript (only for status ok), the
    engine's own files go under runs/<engine>/out/, and results.json is rewritten after
    every clip so an interrupted run keeps what it measured. A clip's old transcript and
    matched fields (<clip>.fields.json) are deleted before it runs: they described an
    earlier transcript.
    """
    corpus_dir = pathlib.Path(corpus_dir).resolve()
    run_dir = corpus_dir / "runs" / engine.name
    out_dir = run_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "engine": engine.name,
        "command": list(engine.command),
        "transcript": engine.transcript,
        "timeout_s": engine.timeout_s,
        "platform": {"system": _platform.system(), "machine": _platform.machine(),
                     "python": _platform.python_version()},
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "clips": [],
    }
    finished = _finished(run_dir) if resume else {}
    for n, clip in enumerate(clips, 1):
        cid = clip["id"]
        if cid in finished:
            results["clips"].append(finished[cid])
            continue
        transcript_path = run_dir / (cid + ".txt")
        _unlink(transcript_path)
        _unlink(run_dir / (cid + ".fields.json"))
        values = {"wav": corpus_dir / clip["wav"], "out": out_dir / cid, "out_dir": out_dir, "clip": cid,
                  "corpus": corpus_dir}
        engine_file = None if engine.transcript == "stdout" else pathlib.Path(expand(engine.transcript, values))
        if engine_file is not None:
            _unlink(engine_file)          # an earlier run's file must not pass for this run's output
        stdout_path, stderr_path = out_dir / (cid + ".stdout"), out_dir / (cid + ".stderr")
        if not values["wav"].is_file():
            m = Measurement("error", None, 0.0, None, "clip audio missing: %s" % clip["wav"])
        else:
            argv = [expand(a, values) for a in engine.command]
            m = run_command(argv, stdout_path, stderr_path, engine.timeout_s)
        if m.status == "ok":
            src = stdout_path if engine_file is None else engine_file
            try:
                text = src.read_bytes().decode("utf-8", errors="replace").strip()
            except FileNotFoundError:
                m.status, m.error = "failed", "no transcript file %s" % src.name
            else:
                transcript_path.write_text(text + "\n")
        results["clips"].append({"id": cid, "status": m.status, "returncode": m.returncode,
                                 "wall_s": round(m.wall_s, 4), "peak_rss_bytes": m.peak_rss_bytes,
                                 "error": m.error})
        _write_json(run_dir / "results.json", results)
        if progress:
            progress("%s %d/%d %s: %s%s" % (engine.name, n, len(clips), cid, m.status,
                                            "" if m.error is None else " (%s)" % m.error))
    _write_json(run_dir / "results.json", results)     # also when every clip was kept
    return results
