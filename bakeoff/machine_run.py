"""Run one machine's engine list over the corpus (ADR 0007, run protocol step 4).

A spec (`infra/aws/engines-gpu.json`, `infra/aws/engines-arm.json`) lists engines of two
kinds. A *server* engine keeps its model loaded in a local server (`bakeoff.serve`, or
whisper.cpp's `whisper-server`); for each one this starts the server, waits until it
answers, runs the harness with `bakeoff.client` as the engine command while sampling GPU
memory, and stops the server by its process group. A *per-call* engine runs one process
per clip, as on the Pi; a 1-second silent clip first measures its model-load time.

A server engine may carry `client`: more arguments for `bakeoff.client`, put after the
clip, with the harness's placeholders kept ({clip}, {out}, {corpus}; `bakeoff/engines.py`).
That is how a call's context words reach the server (ADR 0015 action 14):
`["--context-file", "{corpus}/context/ten.json", "--clip", "{clip}"]`.

Engine names get the machine's prefix (its instance type), so every machine's runs can
sit side by side in the Pi's corpus. Writes `engines.<prefix>.json` (the harness config)
and `machine-run.<prefix>.json` (this summary) into the corpus.

    python3 -m bakeoff.machine_run --spec infra/aws/engines-gpu.json --asr ~/asr \
        --corpus ~/corpus --prefix g6.xlarge [--engine NAME ...]
"""
import argparse
import datetime
import http.client
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import threading
import time
import wave
from dataclasses import dataclass
from typing import Optional

from bakeoff import engines

REPO = pathlib.Path(__file__).resolve().parents[1]
SPEC_KEYS = {"name", "server", "port", "ready_path", "ready_timeout_s", "command", "timeout_s", "notes",
             "client"}
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
GPU_QUERY = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
STOP_GRACE_S = 20


@dataclass(frozen=True)
class SpecEngine:
    name: str
    server: Optional[tuple] = None       # argv with {asr} and {port} filled in, or None
    port: Optional[int] = None
    ready_path: str = "/health"
    ready_timeout_s: float = 600.0
    command: Optional[tuple] = None      # per-call argv, harness placeholders kept
    timeout_s: float = engines.DEFAULT_TIMEOUT_S
    client: tuple = ()                   # more arguments for bakeoff.client, harness placeholders kept


def _fill(arg, asr, port):
    return arg.replace("{asr}", str(asr)).replace("{port}", "" if port is None else str(port))


def load_spec(path, asr):
    """[SpecEngine] from a spec file; engines.ConfigError when an entry cannot be used."""
    try:
        raw = json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError) as e:
        raise engines.ConfigError("cannot read spec %s: %s" % (path, e)) from None
    out = []
    for n, e in enumerate(raw.get("engines", []) if isinstance(raw, dict) else [], 1):
        where = "engine %d in %s" % (n, path)
        if not isinstance(e, dict):
            raise engines.ConfigError("%s is not an object" % where)
        extra = set(e) - SPEC_KEYS
        if extra:
            raise engines.ConfigError("%s: unknown keys %s" % (where, ", ".join(sorted(extra))))
        name = e.get("name")
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise engines.ConfigError("%s: name must match %s" % (where, _NAME.pattern))
        server, command = e.get("server"), e.get("command")
        if (server is None) == (command is None):
            raise engines.ConfigError("%s (%s): give exactly one of server or command" % (where, name))
        argv = server if server is not None else command
        if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
            raise engines.ConfigError("%s (%s): argv must be a non-empty list of strings" % (where, name))
        port = e.get("port")
        if server is not None and not (isinstance(port, int) and 0 < port < 65536):
            raise engines.ConfigError("%s (%s): a server engine needs a port" % (where, name))
        timeout = float(e.get("timeout_s", engines.DEFAULT_TIMEOUT_S))
        client = e.get("client", [])
        if not isinstance(client, list) or not all(isinstance(a, str) for a in client):
            raise engines.ConfigError("%s (%s): client must be a list of strings" % (where, name))
        if client and server is None:
            raise engines.ConfigError("%s (%s): client arguments need a server engine: a per-call engine "
                                      "has no client" % (where, name))
        if server is not None:
            out.append(SpecEngine(name, server=tuple(_fill(a, asr, port) for a in argv), port=port,
                                  ready_path=e.get("ready_path", "/health"),
                                  ready_timeout_s=float(e.get("ready_timeout_s", 600)), timeout_s=timeout,
                                  client=tuple(_fill(a, asr, port) for a in client)))
        else:
            out.append(SpecEngine(name, command=tuple(_fill(a, asr, None) for a in argv), timeout_s=timeout))
    if not out:
        raise engines.ConfigError("spec %s lists no engines" % path)
    return out


def harness_config(spec, prefix):
    """The harness's engine config for this machine: prefixed names; servers reached through the client."""
    out = []
    for s in spec:
        if s.server is not None:
            command = [sys.executable, "-m", "bakeoff.client", "http://127.0.0.1:%d/inference" % s.port, "{wav}",
                       *s.client]
        else:
            command = list(s.command)
        out.append({"name": "%s.%s" % (prefix, s.name), "command": command, "timeout_s": s.timeout_s})
    return {"engines": out}


class GpuSampler:
    """Peak GPU memory (MiB) from nvidia-smi once a second; None where there is no nvidia-smi."""

    def __init__(self, interval_s=1.0):
        self.interval_s, self.peak = interval_s, None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self):
        try:
            out = subprocess.run(GPU_QUERY, capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        values = [int(v) for v in out.split() if v.strip().isdigit()]
        return sum(values) if values else None

    def _loop(self):
        while True:
            v = self._sample()
            if v is not None:
                self.peak = v if self.peak is None else max(self.peak, v)
            if self._stop.wait(self.interval_s):
                return

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def _start_server(argv, log_path):
    log = open(log_path, "ab")
    try:
        return subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, cwd=REPO)
    finally:
        log.close()


def _wait_ready(proc, port, path, timeout_s):
    """Seconds until GET path answers 200; raises RuntimeError if the server exits or the time runs out."""
    t0 = time.monotonic()
    while True:
        code = proc.poll()
        if code is not None:
            raise RuntimeError("server-exited", "server exited with code %s before it was ready" % code)
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", path)
            if conn.getresponse().status == 200:
                conn.close()
                return time.monotonic() - t0
            conn.close()
        except OSError:
            pass
        if time.monotonic() - t0 > timeout_s:
            raise RuntimeError("server-not-ready", "no answer on port %d after %g s" % (port, timeout_s))
        time.sleep(0.2)


def _stop_server(proc):
    """Stop the server's whole process group by its PID; return how it ended."""
    if proc.poll() is not None:
        return "exited"
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(STOP_GRACE_S)
        return "terminated"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return "killed"


def _harness(config_path, corpus_dir, engine_name, resume=False):
    p = subprocess.run([sys.executable, "-m", "bakeoff", "run", "--config", str(config_path), "--engine",
                        engine_name, "--corpus", str(corpus_dir)] + (["--resume"] if resume else []),
                       cwd=REPO, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)[-2000:]


def _silence(path, seconds=1.0, rate=8000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * int(seconds * rate))
    return path


def _load_probe(s, corpus_dir):
    """Wall time of one per-call run on a 1-second silent clip: mostly the model load."""
    probe_dir = corpus_dir / "probe"
    wav = _silence(probe_dir / "silence-1s.wav")
    argv = [engines.expand(a, {"wav": wav, "out": probe_dir / "probe", "out_dir": probe_dir, "clip": "probe"})
            for a in s.command]
    m = engines.run_command(argv, probe_dir / "probe.out", probe_dir / "probe.err", s.timeout_s)
    return m.wall_s if m.status == "ok" else None


def _run_one(s, prefix, config_path, corpus_dir, logs, resume=False):
    full = "%s.%s" % (prefix, s.name)
    rec = {"name": s.name, "engine": full, "status": None, "error": None, "gpu_peak_mib": None}
    if s.server is None:
        rec["load_probe_s"] = _load_probe(s, corpus_dir)
        with GpuSampler() as gpu:
            rc, tail = _harness(config_path, corpus_dir, full, resume)
        rec["gpu_peak_mib"] = gpu.peak
        rec["status"], rec["error"] = ("ok", None) if rc == 0 else ("harness-failed", tail)
        return rec
    proc = _start_server(list(s.server), logs / ("%s.server.log" % s.name))
    rec["server_pid"] = proc.pid
    try:
        rec["ready_s"] = _wait_ready(proc, s.port, s.ready_path, s.ready_timeout_s)
        with GpuSampler() as gpu:
            rc, tail = _harness(config_path, corpus_dir, full, resume)
        rec["gpu_peak_mib"] = gpu.peak
        rec["status"], rec["error"] = ("ok", None) if rc == 0 else ("harness-failed", tail)
    except RuntimeError as e:
        rec["status"], rec["error"] = e.args
    finally:
        rec["server_stop"] = _stop_server(proc)
    return rec


def run_machine(spec_path, asr, corpus_dir, prefix, only=None, resume=False):
    """Run the spec's engines (or only the named ones) one after another; return and write the summary.
    `resume` keeps the clips an earlier run finished (engines.run_engine)."""
    corpus_dir = pathlib.Path(corpus_dir).resolve()
    spec = load_spec(spec_path, pathlib.Path(asr).resolve())
    if only:
        unknown = set(only) - {s.name for s in spec}
        if unknown:
            raise engines.ConfigError("not in the spec: %s" % ", ".join(sorted(unknown)))
        spec = [s for s in spec if s.name in only]
    config_path = corpus_dir / ("engines.%s.json" % prefix)
    config_path.write_text(json.dumps(harness_config(spec, prefix), indent=1) + "\n")
    logs = corpus_dir / "logs" / prefix          # per machine, so copies on the Pi do not collide
    logs.mkdir(parents=True, exist_ok=True)
    summary = {"prefix": prefix, "spec": str(spec_path),
               "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "engines": []}
    for s in spec:
        summary["engines"].append(_run_one(s, prefix, config_path, corpus_dir, logs, resume))
        (corpus_dir / ("machine-run.%s.json" % prefix)).write_text(json.dumps(summary, indent=1) + "\n")
    summary["finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    (corpus_dir / ("machine-run.%s.json" % prefix)).write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m bakeoff.machine_run", description=(__doc__ or "").split("\n")[0])
    p.add_argument("--spec", required=True)
    p.add_argument("--asr", required=True, help="where the setup script put the runtimes and models")
    p.add_argument("--corpus", required=True)
    p.add_argument("--prefix", required=True, help="the machine's instance type, e.g. g6.xlarge")
    p.add_argument("--engine", action="append", help="run only this spec engine (repeatable)")
    p.add_argument("--resume", action="store_true",
                   help="keep the clips an earlier run finished; transcribe only the rest")
    args = p.parse_args(argv)
    if not _NAME.fullmatch(args.prefix):
        p.error("prefix must match %s" % _NAME.pattern)
    try:
        summary = run_machine(args.spec, args.asr, args.corpus, args.prefix, only=args.engine, resume=args.resume)
    except engines.ConfigError as e:
        print("machine_run: %s" % e, file=sys.stderr)
        return 2
    for e in summary["engines"]:
        print("%-28s %-17s gpu %s MiB%s" % (e["name"], e["status"], e["gpu_peak_mib"],
                                            "" if not e["error"] else "  " + e["error"].splitlines()[-1][:120]))
    return 0 if all(e["status"] == "ok" for e in summary["engines"]) else 1


if __name__ == "__main__":
    sys.exit(main())
