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
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        reply = {"text": "engine seven fourteen"}
        if a.mode == "stage0":           # as bakeoff.serve answers with --token-scores and a context field
            reply["tokens"] = {"id": [5], "piece": ["engine"], "logprob": [-0.1], "entropy": [0.3]}
            if b'name="context"' in raw:
                reply["context_chars"] = len(raw.split(b'name="context"\r\n\r\n')[1].split(b"\r\n")[0].decode())
        body = json.dumps(reply).encode()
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


class TestClientOptions(MachineCase):
    """A server engine's `client` list: more arguments for bakeoff.client, such as each call's
    context words (ADR 0015 action 14)."""

    CLIENT = ["--context-file", "{asr}/words.json", "--clip", "{clip}"]

    def test_client_arguments_follow_the_clip_with_asr_filled_in_and_harness_placeholders_kept(self):
        spec = machine_run.load_spec(self.spec([dict(self.server_entry(), client=self.CLIENT)]), self.asr)
        [srv] = machine_run.harness_config(spec, "m1")["engines"]
        self.assertEqual(srv["command"][1:], ["-m", "bakeoff.client", "http://127.0.0.1:%d/inference" % self.port,
                                              "{wav}", "--context-file", "%s/words.json" % self.asr,
                                              "--clip", "{clip}"])

    def test_without_the_key_the_command_is_as_before(self):
        spec = machine_run.load_spec(self.spec([self.server_entry()]), self.asr)
        [srv] = machine_run.harness_config(spec, "m1")["engines"]
        self.assertEqual(srv["command"][1:], ["-m", "bakeoff.client", "http://127.0.0.1:%d/inference" % self.port,
                                              "{wav}"])

    def test_client_arguments_are_refused_where_there_is_no_client_or_they_are_not_strings(self):
        per_call = dict(self.call_entry(), client=self.CLIENT)
        not_a_list = dict(self.server_entry(), client="--clip {clip}")
        not_strings = dict(self.server_entry(), client=["--timeout", 5])
        unknown = dict(self.server_entry(), client=["--clip", "{clipp}"])
        for entry in (per_call, not_a_list, not_strings):
            with self.subTest(entry=entry), self.assertRaises(engines.ConfigError):
                machine_run.load_spec(self.spec([entry]), self.asr)
        spec = machine_run.load_spec(self.spec([unknown]), self.asr)       # the harness names the placeholder
        path = self.root / "cfg.json"
        path.write_text(json.dumps(machine_run.harness_config(spec, "m1")))
        with self.assertRaisesRegex(engines.ConfigError, "clipp"):
            engines.load_config(path)


    def test_a_run_with_context_and_scores_keeps_the_transcripts_and_files_the_scores_beside_them(self):
        (self.corpus / "context").mkdir()
        (self.corpus / "context" / "words.json").write_text(json.dumps({c: ["Medic 799"] for c in self.ids}))
        entry = dict(self.server_entry(mode="stage0"),
                     client=["--context-file", "{corpus}/context/words.json", "--clip", "{clip}",
                             "--scores", "{out}.scores.json"])
        summary = machine_run.run_machine(self.spec([entry]), self.asr, self.corpus, "m1")
        self.assertEqual(summary["engines"][0]["status"], "ok", summary)
        run = self.corpus / "runs" / "m1.fake-server"
        self.assertEqual(self.transcripts("m1.fake-server"), sorted(self.ids))
        for c in self.ids:
            self.assertEqual((run / (c + ".txt")).read_text(), "engine seven fourteen\n")
            saved = json.loads((run / "out" / (c + ".scores.json")).read_text())
            self.assertEqual((saved["tokens"]["piece"], saved["context_chars"]), (["engine"], len("Medic 799")))
        self.assertEqual(sorted(p.name for p in run.iterdir() if p.is_file()),
                         sorted([c + ".txt" for c in self.ids] + ["results.json"]))

    def test_a_context_file_that_lacks_a_clip_fails_that_clip_only(self):
        (self.corpus / "words.json").write_text(json.dumps({self.ids[0]: ["Medic 799"]}))
        entry = dict(self.server_entry(mode="stage0"),
                     client=["--context-file", "{corpus}/words.json", "--clip", "{clip}"])
        machine_run.run_machine(self.spec([entry]), self.asr, self.corpus, "m1")
        self.assertEqual(self.transcripts("m1.fake-server"), [self.ids[0]])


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


class TestStage0Spec(unittest.TestCase):
    """infra/aws/engines-stage0.json: what stage 0 serves (ADR 0015 section 4 and action 14)."""

    PATH = REPO / "infra/aws/engines-stage0.json"
    MODEL = "/ASR/models/qwen3-asr-p25-0.6b"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        filled = pathlib.Path(self._tmp.name) / "spec.json"
        text = self.PATH.read_text()
        self.assertIn("STAGE0_NAME", text)
        self.assertIn("STAGE0_MODEL", text)
        filled.write_text(text.replace("STAGE0_NAME", "b0").replace("STAGE0_MODEL", self.MODEL))
        self.spec = {s.name: s for s in machine_run.load_spec(filled, "/ASR")}
        self.filled = filled

    def options(self, s):
        """What the entry's command line gives the backend, through the server's own parser."""
        import contextlib
        import io
        import types
        from unittest import mock
        from bakeoff import serve
        made = []

        class Recording:
            name = "qwen"

            def __init__(self, model, language=None, **options):
                self.model = model
                made.append({"model": model, "language": language, **options})

        stub = types.SimpleNamespace(server_address=("127.0.0.1", 1), serve_forever=lambda: None,
                                     server_close=lambda: None)
        argv = list(s.server)
        with mock.patch.dict(serve.BACKENDS, {"qwen": Recording}), \
                mock.patch.object(serve, "make_server", lambda *a, **k: stub), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(serve.main(argv[argv.index("bakeoff.serve") + 1:]), 0)
        return made[0]

    def test_it_lists_stage_0_and_the_harness_accepts_it(self):
        self.assertEqual(sorted(self.spec), sorted([
            "b0-run1", "b0-run2", "b0-plain", "b0-context-ten", "b0-context-roster", "b0-language-open",
            "s1-qwen3-asr-0.6b", "s2-qwen3-asr-1.7b", "s5-qwen3-asr-0.6b-windows", "s5-qwen3-asr-1.7b-windows"]))
        path = pathlib.Path(self._tmp.name) / "cfg.json"
        path.write_text(json.dumps(machine_run.harness_config(list(self.spec.values()), "m")))
        self.assertEqual(len(engines.load_config(path)), 10)

    PLAIN = "b0-plain"       # the one entry without token scores: it shows that keeping them changes no transcript

    def test_every_entry_is_served_as_section_4_holds_fixed(self):
        # bfloat16 on the card is the backend's own; greedy decoding is the library's default
        for name, s in self.spec.items():
            if name == self.PLAIN:
                continue
            with self.subTest(engine=name):
                self.assertEqual(s.server[:3], ("env", "-u", "LD_LIBRARY_PATH"))
                got = self.options(s)
                self.assertEqual((got["max_new_tokens"], got["token_scores"]), (512, True))
                self.assertEqual(got["language"], None if name == "b0-language-open" else "English")
                self.assertEqual(got.get("encoder_windows", False), name.startswith("s5-"))
                self.assertEqual(s.client[:2], ("--scores", "{out}.scores.json"))

    def test_the_plain_entry_is_run1_without_token_scores_and_nothing_else_differs(self):
        # ADR 0015 section 4 keeps token scores with every transcript; that they change none is shown, not assumed
        plain, run1 = self.spec[self.PLAIN], self.spec["b0-run1"]
        self.assertEqual(plain.client, ())
        self.assertEqual([a for a in run1.server if a not in ("--token-scores", str(run1.port))],
                         [a for a in plain.server if a != str(plain.port)])
        self.assertNotIn("--token-scores", plain.server)
        got, base = self.options(plain), self.options(run1)
        self.assertFalse(got.get("token_scores", False))
        self.assertEqual({k: v for k, v in got.items() if k != "token_scores"}, {k: v for k, v in base.items() if k != "token_scores"})
        self.assertEqual((plain.timeout_s, plain.ready_timeout_s), (run1.timeout_s, run1.ready_timeout_s))
        self.assertEqual(len({s.port for s in self.spec.values()}), len(self.spec))        # no two entries share a port

    def test_the_models(self):
        models = {name: self.options(s)["model"] for name, s in self.spec.items()}
        for name in ("b0-run1", "b0-run2", "b0-plain", "b0-context-ten", "b0-context-roster", "b0-language-open"):
            self.assertEqual(models[name], self.MODEL)
        self.assertEqual(models["s1-qwen3-asr-0.6b"], models["s5-qwen3-asr-0.6b-windows"])
        self.assertEqual(models["s1-qwen3-asr-0.6b"], "/ASR/models/qwen3-asr-0.6b")
        self.assertEqual(models["s2-qwen3-asr-1.7b"], models["s5-qwen3-asr-1.7b-windows"])
        self.assertEqual(models["s2-qwen3-asr-1.7b"], "/ASR/models/qwen3-asr-1.7b")
        setup = (REPO / "infra/aws/setup-gpu.sh").read_text()
        for folder in ("qwen3-asr-0.6b", "qwen3-asr-1.7b", "qwen3-asr-p25-0.6b"):
            self.assertIn('"$ASR/models/%s"' % folder, setup)

    def test_only_the_context_entries_send_context_each_from_its_own_file_in_the_corpus(self):
        for name, s in self.spec.items():
            with self.subTest(engine=name):
                if "context" in name:
                    which = name.rsplit("-", 1)[1]
                    self.assertEqual(s.client[2:], ("--context-file", "{corpus}/context/%s.json" % which,
                                                    "--clip", "{clip}"))
                else:
                    self.assertEqual(len(s.client), 0 if name == self.PLAIN else 2)

    def test_the_two_runs_of_b0_differ_in_nothing_but_name_and_port(self):
        a, b = self.spec["b0-run1"], self.spec["b0-run2"]
        strip = lambda s: [x for x in s.server if x != str(s.port)]
        self.assertEqual((strip(a), a.client, a.timeout_s), (strip(b), b.client, b.timeout_s))

    def test_ports_are_its_own(self):
        ports = [s.port for s in self.spec.values()]
        self.assertEqual(len(ports), len(set(ports)))
        taken = {s.port for s in machine_run.load_spec(REPO / "infra/aws/engines-gpu.json", "/ASR")}
        taken |= {e["port"] for e in json.loads((REPO / "infra/aws/engine-checkpoint.json").read_text())["engines"]}
        self.assertEqual(set(ports) & (taken | {8000, 8080}), set())


if __name__ == "__main__":
    unittest.main()
