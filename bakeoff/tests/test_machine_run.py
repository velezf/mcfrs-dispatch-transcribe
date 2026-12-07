"""Running a machine's engine list (ADR 0007, run protocol step 4).

Real processes throughout: a fake model server (a small HTTP script), a fake
per-call engine, the real harness over a synthetic corpus, and a fake nvidia-smi.
"""
import json
import os
import pathlib
import sys
import tempfile
import unittest

from bakeoff import corpus, engines, machine_run
from bakeoff.tests.helpers import add_transmission, utc

DISPATCH = 4005

FAKE_SERVER = r'''
import argparse, http.server, json, sys, time
p = argparse.ArgumentParser()
p.add_argument("--port", type=int)
p.add_argument("--mode", default="ok")
a = p.parse_args()
if a.mode == "exit":
    sys.exit(3)
if a.mode == "never":
    time.sleep(600)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(b"{}")
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps({"text": "engine seven fourteen"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, format, *args):
        pass
http.server.HTTPServer(("127.0.0.1", a.port), H).serve_forever()
'''

FAKE_NVIDIA_SMI = "#!/bin/sh\necho 2048\n"


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class MachineCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        spool, self.corpus = self.root / "spool", self.root / "corpus"
        add_transmission(spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0, tag="Test Disp")
        add_transmission(spool, utc(2026, 12, 2, 0, 50, 0), DISPATCH, 3.0, tag="Test Disp")
        self.ids = [c["id"] for c in corpus.select(spool, self.corpus, {DISPATCH}).selected]
        self.asr = self.root / "asr"
        self.asr.mkdir()
        (self.asr / "fake_server.py").write_text(FAKE_SERVER)
        (self.asr / "fake_engine.py").write_text("print('medic seven fourteen')\n")
        self.port = self.free_port()

    def tearDown(self):
        self._tmp.cleanup()

    @staticmethod
    def free_port():
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def spec(self, entries):
        path = self.root / "spec.json"
        path.write_text(json.dumps({"about": "test", "engines": entries}))
        return path

    def server_entry(self, name="fake-server", mode="ok", ready_timeout_s=30):
        return {"name": name, "port": self.port, "ready_timeout_s": ready_timeout_s, "timeout_s": 30,
                "server": [sys.executable, "{asr}/fake_server.py", "--port", "{port}", "--mode", mode]}

    def call_entry(self, name="fake-call"):
        return {"name": name, "timeout_s": 30, "command": [sys.executable, "{asr}/fake_engine.py", "{wav}"]}

    def transcripts(self, engine):
        d = self.corpus / "runs" / engine
        return sorted(p.stem for p in d.glob("*.txt")) if d.is_dir() else []


class TestSpec(MachineCase):
    def test_substitutes_asr_and_port_and_keeps_the_harness_placeholders(self):
        [srv, call] = machine_run.load_spec(self.spec([self.server_entry(), self.call_entry()]), self.asr)
        self.assertEqual(srv.server[1], "%s/fake_server.py" % self.asr)
        self.assertIn(str(self.port), srv.server)
        self.assertEqual(call.command[-1], "{wav}")
        self.assertEqual(call.command[1], "%s/fake_engine.py" % self.asr)

    def test_bad_entries_are_config_errors(self):
        both = dict(self.server_entry(), command=["x", "{wav}"])
        no_port = {k: v for k, v in self.server_entry().items() if k != "port"}
        neither = {"name": "x"}
        extra = dict(self.call_entry(), colour="red")
        bad_name = dict(self.call_entry(), name="has space")
        for entry in (both, no_port, neither, extra, bad_name):
            with self.subTest(entry=entry), self.assertRaises(engines.ConfigError):
                machine_run.load_spec(self.spec([entry]), self.asr)

    def test_harness_config_prefixes_names_and_points_servers_at_the_client(self):
        spec = machine_run.load_spec(self.spec([self.server_entry(), self.call_entry()]), self.asr)
        cfg = machine_run.harness_config(spec, "g6.xlarge")
        [srv, call] = cfg["engines"]
        self.assertEqual((srv["name"], call["name"]), ("g6.xlarge.fake-server", "g6.xlarge.fake-call"))
        self.assertEqual(srv["command"][1:], ["-m", "bakeoff.client",
                                              "http://127.0.0.1:%d/inference" % self.port, "{wav}"])
        self.assertEqual(call["command"][-1], "{wav}")
        path = self.root / "cfg.json"
        path.write_text(json.dumps(cfg))
        self.assertEqual(len(engines.load_config(path)), 2)    # the harness accepts it


class TestRunMachine(MachineCase):
    def test_runs_a_server_engine_and_a_per_call_engine_over_every_clip(self):
        summary = machine_run.run_machine(self.spec([self.server_entry(), self.call_entry()]),
                                          self.asr, self.corpus, "m1")
        srv, call = summary["engines"]
        self.assertEqual(srv["status"], "ok", srv)
        self.assertIsInstance(srv["ready_s"], float)
        self.assertFalse(alive(srv["server_pid"]))
        self.assertEqual(call["status"], "ok", call)
        self.assertIsInstance(call["load_probe_s"], float)
        self.assertEqual(self.transcripts("m1.fake-server"), sorted(self.ids))
        self.assertEqual(self.transcripts("m1.fake-call"), sorted(self.ids))
        self.assertTrue((self.corpus / "logs" / "m1" / "fake-server.server.log").is_file())
        written = json.loads((self.corpus / "machine-run.m1.json").read_text())
        self.assertEqual(written["prefix"], "m1")
        self.assertTrue((self.corpus / "engines.m1.json").is_file())

    def test_a_server_that_never_gets_ready_is_killed_and_the_run_goes_on(self):
        summary = machine_run.run_machine(
            self.spec([self.server_entry(mode="never", ready_timeout_s=1), self.call_entry()]),
            self.asr, self.corpus, "m1")
        srv, call = summary["engines"]
        self.assertEqual(srv["status"], "server-not-ready")
        self.assertFalse(alive(srv["server_pid"]))
        self.assertEqual(self.transcripts("m1.fake-server"), [])
        self.assertEqual(call["status"], "ok")

    def test_a_server_that_exits_is_recorded_with_its_code(self):
        summary = machine_run.run_machine(self.spec([self.server_entry(mode="exit")]), self.asr, self.corpus, "m1")
        [srv] = summary["engines"]
        self.assertEqual(srv["status"], "server-exited")
        self.assertIn("3", srv["error"])

    def test_the_server_is_stopped_even_when_the_harness_fails(self):
        (self.corpus / "manifest.json").unlink()
        summary = machine_run.run_machine(self.spec([self.server_entry()]), self.asr, self.corpus, "m1")
        [srv] = summary["engines"]
        self.assertEqual(srv["status"], "harness-failed")
        self.assertFalse(alive(srv["server_pid"]))

    def test_only_runs_the_named_engines(self):
        summary = machine_run.run_machine(self.spec([self.server_entry(), self.call_entry()]),
                                          self.asr, self.corpus, "m1", only=["fake-call"])
        self.assertEqual([e["name"] for e in summary["engines"]], ["fake-call"])
        with self.assertRaises(engines.ConfigError):
            machine_run.run_machine(self.spec([self.call_entry()]), self.asr, self.corpus, "m1", only=["nope"])

    def test_resume_keeps_finished_clips_and_transcribes_the_rest(self):
        spec = self.spec([self.call_entry()])
        machine_run.run_machine(spec, self.asr, self.corpus, "m1")
        run = self.corpus / "runs" / "m1.fake-call"
        kept, lost = sorted(self.ids)[0], sorted(self.ids)[1]
        (run / (kept + ".txt")).write_text("kept transcript\n")
        (run / (lost + ".txt")).unlink()
        summary = machine_run.run_machine(spec, self.asr, self.corpus, "m1", resume=True)
        self.assertEqual(summary["engines"][0]["status"], "ok")
        self.assertEqual((run / (kept + ".txt")).read_text(), "kept transcript\n")
        self.assertEqual(self.transcripts("m1.fake-call"), sorted(self.ids))

    def test_records_peak_gpu_memory_when_nvidia_smi_exists(self):
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        smi = bin_dir / "nvidia-smi"
        smi.write_text(FAKE_NVIDIA_SMI)
        smi.chmod(0o755)
        old = os.environ["PATH"]
        os.environ["PATH"] = "%s:%s" % (bin_dir, old)
        try:
            summary = machine_run.run_machine(self.spec([self.server_entry()]), self.asr, self.corpus, "m1")
        finally:
            os.environ["PATH"] = old
        self.assertEqual(summary["engines"][0]["gpu_peak_mib"], 2048)

    def test_gpu_memory_is_none_without_nvidia_smi(self):
        old = os.environ["PATH"]
        os.environ["PATH"] = "/usr/bin:/bin"                  # no nvidia-smi on a CPU machine
        try:
            summary = machine_run.run_machine(self.spec([self.call_entry()]), self.asr, self.corpus, "m1")
        finally:
            os.environ["PATH"] = old
        self.assertIsNone(summary["engines"][0]["gpu_peak_mib"])


REPO = pathlib.Path(__file__).resolve().parents[2]


class TestRepoSpecs(unittest.TestCase):
    """The engine lists in infra/aws load, satisfy the harness, and use only models their setup script fetches."""

    PAIRS = (("engines-gpu.json", "setup-gpu.sh"), ("engines-arm.json", "setup-arm.sh"))

    def test_each_spec_loads_and_the_harness_accepts_its_config(self):
        for spec_name, _ in self.PAIRS:
            with self.subTest(spec=spec_name):
                spec = machine_run.load_spec(REPO / "infra/aws" / spec_name, "/ASR")
                path = pathlib.Path(tempfile.mkdtemp()) / "cfg.json"
                path.write_text(json.dumps(machine_run.harness_config(spec, "m")))
                self.assertEqual(len(engines.load_config(path)), len(spec))

    def test_every_model_a_spec_uses_is_fetched_by_its_setup_script(self):
        import re
        for spec_name, setup_name in self.PAIRS:
            spec = machine_run.load_spec(REPO / "infra/aws" / spec_name, "/ASR")
            fetched = set()
            for line in (REPO / "infra/aws" / setup_name).read_text().splitlines():
                m = re.match(r'fetch "\$\w+" "\$\w+" "\$ASR/models(/[^"]+)?"(.*)$', line.strip())
                if m:
                    fetched |= {m.group(1).lstrip("/")} if m.group(1) else set(re.findall(r"[\w.-]+", m.group(2)))
            used = {a.split("/ASR/models/", 1)[1] for s in spec for a in (s.server or s.command) if "/ASR/models/" in a}
            with self.subTest(spec=spec_name):
                self.assertTrue(used)
                self.assertEqual(used - fetched, set())

    def test_python_servers_on_the_gpu_run_without_the_images_library_path(self):
        # The DLAMI's LD_LIBRARY_PATH (its CUDA 13.5) breaks PyTorch's own cuDNN:
        # CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED on every clip (g6.xlarge, 2026-12-04).
        # whisper-server is built against that CUDA and keeps it.
        spec = machine_run.load_spec(REPO / "infra/aws/engines-gpu.json", "/ASR")
        python = [s for s in spec if "bakeoff.serve" in s.server]
        self.assertEqual(len(python), 4)
        for s in spec:
            with self.subTest(engine=s.name):
                if s in python:
                    self.assertEqual(s.server[:3], ("env", "-u", "LD_LIBRARY_PATH"))
                else:
                    self.assertNotEqual(s.server[0], "env")

    def test_the_gpu_setup_checks_cudnn_in_the_servers_environment(self):
        # A check that only asked torch.cuda.is_available() passed while cuDNN could not load.
        text = (REPO / "infra/aws/setup-gpu.sh").read_text()
        self.assertIn('env -u LD_LIBRARY_PATH "$ASR/venv-$1/bin/python"', text)
        self.assertIn("conv2d", text)
        for venv in ("nemo", "qwen"):
            self.assertRegex(text, r"(?m)^gpucheck %s " % venv)

    def test_gpu_server_ports_are_distinct(self):
        spec = machine_run.load_spec(REPO / "infra/aws/engines-gpu.json", "/ASR")
        ports = [s.port for s in spec]
        self.assertEqual(len(ports), len(set(ports)))
        self.assertNotIn(8000, ports)
        self.assertNotIn(8080, ports)


if __name__ == "__main__":
    unittest.main()
