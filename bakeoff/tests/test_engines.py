"""Engine configs and runs: wall time, peak RSS, failures and timeouts per clip.

The "engines" here are small Python scripts written by the tests.
"""
import json
import os
import pathlib
import sys
import tempfile
import textwrap
import time
import unittest

from bakeoff import engines
from bakeoff.engines import ConfigError
from bakeoff.tests.helpers import write_wav

REPO = pathlib.Path(__file__).resolve().parents[2]


def write_config(path, entries):
    path.write_text(json.dumps({"engines": entries}))
    return path


class TempCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def script(self, name, body):
        p = self.root / name
        p.write_text(textwrap.dedent(body))
        return p


class LoadConfig(TempCase):
    def test_valid_config_with_defaults(self):
        cfg = write_config(self.root / "e.json", [
            {"name": "fake-a", "command": ["fake", "{wav}"]},
            {"name": "fake-b", "command": ["fake", "-o", "{out}", "{wav}"],
             "transcript": "{out}.txt", "timeout_s": 30},
        ])
        a, b = engines.load_config(cfg)
        self.assertEqual((a.name, a.command, a.transcript, a.timeout_s),
                         ("fake-a", ("fake", "{wav}"), "stdout", engines.DEFAULT_TIMEOUT_S))
        self.assertEqual((b.transcript, b.timeout_s), ("{out}.txt", 30))

    def test_notes_and_verified_are_allowed(self):
        cfg = write_config(self.root / "e.json", [
            {"name": "x", "command": ["x", "{wav}"], "verified": False, "notes": "template"}])
        self.assertEqual(len(engines.load_config(cfg)), 1)

    def test_unknown_key_rejected(self):
        cfg = write_config(self.root / "e.json", [{"name": "x", "command": ["x"], "timout_s": 5}])
        with self.assertRaisesRegex(ConfigError, "timout_s"):
            engines.load_config(cfg)

    def test_unknown_placeholder_rejected(self):
        cfg = write_config(self.root / "e.json", [{"name": "x", "command": ["x", "{wave}"]}])
        with self.assertRaisesRegex(ConfigError, "wave"):
            engines.load_config(cfg)

    def test_name_must_be_a_safe_directory_name(self):
        cfg = write_config(self.root / "e.json", [{"name": "../x", "command": ["x"]}])
        with self.assertRaises(ConfigError):
            engines.load_config(cfg)

    def test_duplicate_names_rejected(self):
        cfg = write_config(self.root / "e.json", [{"name": "x", "command": ["x"]},
                                                  {"name": "x", "command": ["y"]}])
        with self.assertRaises(ConfigError):
            engines.load_config(cfg)

    def test_command_must_be_a_list_of_strings(self):
        for bad in ("x {wav}", [], ["x", 3]):
            cfg = write_config(self.root / "e.json", [{"name": "x", "command": bad}])
            with self.assertRaises(ConfigError, msg=repr(bad)):
                engines.load_config(cfg)

    def test_timeout_must_be_positive(self):
        cfg = write_config(self.root / "e.json", [{"name": "x", "command": ["x"], "timeout_s": 0}])
        with self.assertRaises(ConfigError):
            engines.load_config(cfg)

    def test_unreadable_config(self):
        (self.root / "e.json").write_text("{")
        with self.assertRaises(ConfigError):
            engines.load_config(self.root / "e.json")
        with self.assertRaises(ConfigError):
            engines.load_config(self.root / "missing.json")


class ExampleConfig(unittest.TestCase):
    def test_example_loads_and_every_entry_is_marked_unverified(self):
        path = REPO / "bakeoff" / "engines.example.json"
        loaded = engines.load_config(path)
        self.assertGreaterEqual(len(loaded), 1)
        raw = json.loads(path.read_text())["engines"]
        self.assertTrue(all(e.get("verified") is False for e in raw))


class Expand(unittest.TestCase):
    def test_known_placeholders(self):
        self.assertEqual(engines.expand("-f={wav}", {"wav": "/c/a.wav"}), "-f=/c/a.wav")

    def test_other_braces_left_alone(self):
        self.assertEqual(engines.expand('{"lang": "en"}', {"wav": "w"}), '{"lang": "en"}')

    def test_unknown_placeholder(self):
        with self.assertRaises(ConfigError):
            engines.expand("{nope}", {"wav": "w"})


class MaxRss(unittest.TestCase):
    def test_linux_reports_kib(self):
        self.assertEqual(engines.maxrss_bytes(1000, "linux"), 1024000)

    def test_macos_reports_bytes(self):
        self.assertEqual(engines.maxrss_bytes(1000, "darwin"), 1000)


class RunCommand(TempCase):
    def run_py(self, body, timeout_s=10.0):
        s = self.script("child.py", body)
        return engines.run_command([sys.executable, str(s)], self.root / "out.txt",
                                   self.root / "err.txt", timeout_s)

    def test_ok_with_wall_time_and_stdout(self):
        m = self.run_py("""
            import time
            time.sleep(0.3)
            print("engine seven oh eight")
        """)
        self.assertEqual((m.status, m.returncode, m.error), ("ok", 0, None))
        self.assertGreaterEqual(m.wall_s, 0.3)
        self.assertLess(m.wall_s, 3.0)
        self.assertEqual((self.root / "out.txt").read_text(), "engine seven oh eight\n")

    def test_peak_rss_in_bytes_on_this_platform(self):
        m = self.run_py("""
            block = b"\\x01" * 64_000_000
            print(len(block))
        """)
        self.assertEqual(m.status, "ok")
        self.assertGreaterEqual(m.peak_rss_bytes, 64_000_000)
        self.assertLess(m.peak_rss_bytes, 4_000_000_000)

    def test_peak_rss_through_a_wrapper_script_is_the_engine_s(self):
        # Characterisation (bakeoff/README.md, "Measurement"): wait4's ru_maxrss covers
        # descendants the child waited for, so a wrapper script does not hide the engine.
        inner = "%s -c 'b = bytes([1]) * 64_000_000'; true" % sys.executable
        m = engines.run_command(["sh", "-c", inner], self.root / "out.txt", self.root / "err.txt", 10.0)
        self.assertEqual(m.status, "ok")
        self.assertGreaterEqual(m.peak_rss_bytes, 64_000_000)

    def test_nonzero_exit_is_a_failure(self):
        m = self.run_py("""
            import sys
            sys.stderr.write("model not found\\n")
            sys.exit(3)
        """)
        self.assertEqual((m.status, m.returncode), ("failed", 3))
        self.assertIn("exit 3", m.error)
        self.assertEqual((self.root / "err.txt").read_text(), "model not found\n")

    def test_timeout_kills_the_whole_process_group(self):
        pidfile = self.root / "grandchild.pid"
        t0 = time.monotonic()
        m = self.run_py("""
            import subprocess, sys, time
            g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            open(%r, "w").write(str(g.pid))
            time.sleep(60)
        """ % str(pidfile), timeout_s=1.0)
        self.assertEqual(m.status, "timeout")
        self.assertLess(time.monotonic() - t0, 10.0)
        self.assertGreaterEqual(m.wall_s, 1.0)
        grandchild = int(pidfile.read_text())
        deadline = time.monotonic() + 5.0
        alive = True
        while alive and time.monotonic() < deadline:
            try:
                os.kill(grandchild, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                alive = False
        self.assertFalse(alive, "grandchild survived the timeout")

    def test_missing_executable_is_recorded_not_raised(self):
        m = engines.run_command([str(self.root / "no-such-engine"), "x"], self.root / "o",
                                self.root / "e", 5.0)
        self.assertEqual(m.status, "error")
        self.assertIsNone(m.returncode)
        self.assertIn("no-such-engine", m.error)


class RunEngine(TempCase):
    """run_engine over two clips in a corpus directory."""

    CLIPS = [{"id": "c1", "wav": "clips/c1.wav", "duration_s": 1.0},
             {"id": "c2", "wav": "clips/c2.wav", "duration_s": 2.0}]

    def setUp(self):
        super().setUp()
        self.corpus = self.root / "corpus"
        (self.corpus / "clips").mkdir(parents=True)
        for c in self.CLIPS:
            write_wav(self.corpus / c["wav"], c["duration_s"])

    def engine(self, body, transcript="stdout", args=("{wav}",), name="fake", timeout_s=10.0):
        s = self.script(name + ".py", body)
        return engines.Engine(name, (sys.executable, str(s), *args), transcript, timeout_s)

    def results(self, name="fake"):
        return json.loads((self.corpus / "runs" / name / "results.json").read_text())

    def test_stdout_transcripts_and_measurements(self):
        e = self.engine("""
            import sys, wave
            with wave.open(sys.argv[1]) as w:
                print("clip of %d samples" % w.getnframes())
        """)
        engines.run_engine(e, self.corpus, self.CLIPS)
        out = self.corpus / "runs" / "fake"
        self.assertEqual((out / "c1.txt").read_text(), "clip of 8000 samples\n")
        self.assertEqual((out / "c2.txt").read_text(), "clip of 16000 samples\n")
        res = self.results()
        self.assertEqual(res["engine"], "fake")
        self.assertEqual([c["id"] for c in res["clips"]], ["c1", "c2"])
        for c in res["clips"]:
            self.assertEqual(c["status"], "ok")
            self.assertGreater(c["wall_s"], 0)
            self.assertGreater(c["peak_rss_bytes"], 0)

    def test_transcript_from_an_output_file(self):
        e = self.engine("""
            import sys
            open(sys.argv[2] + ".txt", "w").write("written to a file\\n")
            print("log noise on stdout")
        """, transcript="{out}.txt", args=("{wav}", "{out}"))
        engines.run_engine(e, self.corpus, self.CLIPS)
        self.assertEqual((self.corpus / "runs" / "fake" / "c1.txt").read_text(), "written to a file\n")

    def test_one_failing_clip_does_not_stop_the_run(self):
        e = self.engine("""
            import sys
            if sys.argv[1].endswith("c1.wav"):
                sys.exit(2)
            print("fine")
        """)
        engines.run_engine(e, self.corpus, self.CLIPS)
        res = {c["id"]: c for c in self.results()["clips"]}
        self.assertEqual(res["c1"]["status"], "failed")
        self.assertEqual(res["c1"]["returncode"], 2)
        self.assertEqual(res["c2"]["status"], "ok")
        self.assertFalse((self.corpus / "runs" / "fake" / "c1.txt").exists())

    def test_a_hanging_clip_times_out_and_the_run_continues(self):
        e = self.engine("""
            import sys, time
            if sys.argv[1].endswith("c1.wav"):
                time.sleep(60)
            print("fine")
        """, timeout_s=1.0)
        engines.run_engine(e, self.corpus, self.CLIPS)
        res = {c["id"]: c for c in self.results()["clips"]}
        self.assertEqual(res["c1"]["status"], "timeout")
        self.assertEqual(res["c2"]["status"], "ok")

    def test_stale_output_file_is_not_read_as_a_new_transcript(self):
        out_dir = self.corpus / "runs" / "fake" / "out"
        out_dir.mkdir(parents=True)
        (out_dir / "c1.txt").write_text("stale from an earlier run\n")
        e = self.engine("pass\n", transcript="{out}.txt", args=("{wav}", "{out}"))
        engines.run_engine(e, self.corpus, self.CLIPS[:1])
        res = self.results()["clips"][0]
        self.assertEqual(res["status"], "failed")
        self.assertIn("no transcript file", res["error"])
        self.assertFalse((self.corpus / "runs" / "fake" / "c1.txt").exists())

    def test_rerun_removes_stale_transcript_and_matched_fields(self):
        run = self.corpus / "runs" / "fake"
        run.mkdir(parents=True)
        (run / "c1.txt").write_text("old transcript\n")
        (run / "c1.fields.json").write_text("{}")
        (run / "c2.fields.json").write_text("{}")
        e = self.engine("""
            import sys
            if sys.argv[1].endswith("c1.wav"):
                sys.exit(1)
            print("new transcript")
        """)
        engines.run_engine(e, self.corpus, self.CLIPS)
        self.assertFalse((run / "c1.txt").exists())
        self.assertFalse((run / "c1.fields.json").exists())
        self.assertFalse((run / "c2.fields.json").exists())
        self.assertEqual((run / "c2.txt").read_text(), "new transcript\n")

    COUNTING = """
            import pathlib, sys
            log = pathlib.Path(sys.argv[1]).parent.parent / "calls.log"
            with open(log, "a") as f:
                f.write(pathlib.Path(sys.argv[1]).stem + "\\n")
            print("fresh transcript")
        """

    def calls(self):
        log = self.corpus / "calls.log"
        return log.read_text().split() if log.exists() else []

    def test_resume_skips_finished_clips_and_keeps_their_measurements(self):
        e = self.engine(self.COUNTING)
        engines.run_engine(e, self.corpus, self.CLIPS[:1])
        first = self.results()["clips"][0]
        run = self.corpus / "runs" / "fake"
        (run / "c1.txt").write_text("kept transcript\n")
        (run / "c1.fields.json").write_text("{}")
        engines.run_engine(e, self.corpus, self.CLIPS, resume=True)
        self.assertEqual(self.calls(), ["c1", "c2"])             # c1 ran once, in the first run
        self.assertEqual((run / "c1.txt").read_text(), "kept transcript\n")
        self.assertTrue((run / "c1.fields.json").exists())
        self.assertEqual((run / "c2.txt").read_text(), "fresh transcript\n")
        res = self.results()["clips"]
        self.assertEqual([c["id"] for c in res], ["c1", "c2"])
        self.assertEqual(res[0], first)

    def test_resume_runs_again_what_failed_or_lost_its_transcript(self):
        failing = self.engine("""
            import sys
            sys.exit(1 if sys.argv[1].endswith("c1.wav") else 0)
        """)
        engines.run_engine(failing, self.corpus, self.CLIPS)       # c1 failed, c2 ok
        (self.corpus / "runs" / "fake" / "c2.txt").unlink()        # c2's transcript is lost
        engines.run_engine(self.engine(self.COUNTING), self.corpus, self.CLIPS, resume=True)
        self.assertEqual(self.calls(), ["c1", "c2"])
        self.assertEqual([c["status"] for c in self.results()["clips"]], ["ok", "ok"])

    def test_resume_runs_again_a_clip_recorded_as_failed_even_with_a_transcript_file(self):
        e = self.engine(self.COUNTING)
        engines.run_engine(e, self.corpus, self.CLIPS[:1])
        path = self.corpus / "runs" / "fake" / "results.json"
        res = json.loads(path.read_text())
        res["clips"][0]["status"] = "timeout"
        path.write_text(json.dumps(res))
        engines.run_engine(e, self.corpus, self.CLIPS[:1], resume=True)
        self.assertEqual(self.calls(), ["c1", "c1"])

    def test_resume_drops_clips_no_longer_in_the_manifest_from_the_results(self):
        e = self.engine(self.COUNTING)
        engines.run_engine(e, self.corpus, self.CLIPS)
        engines.run_engine(e, self.corpus, self.CLIPS[1:], resume=True)
        self.assertEqual([c["id"] for c in self.results()["clips"]], ["c2"])
        self.assertEqual(self.calls(), ["c1", "c2"])

    def test_resume_with_no_earlier_run_runs_everything(self):
        engines.run_engine(self.engine(self.COUNTING), self.corpus, self.CLIPS, resume=True)
        self.assertEqual(self.calls(), ["c1", "c2"])

    def test_without_resume_every_clip_runs_again(self):
        e = self.engine(self.COUNTING)
        engines.run_engine(e, self.corpus, self.CLIPS)
        engines.run_engine(e, self.corpus, self.CLIPS)
        self.assertEqual(self.calls(), ["c1", "c2", "c1", "c2"])

    def test_placeholders_reach_the_engine(self):
        e = self.engine("""
            import json, sys
            print(json.dumps(sys.argv[1:]))
        """, args=("{wav}", "{out}", "{out_dir}", "{clip}"))
        engines.run_engine(e, self.corpus, self.CLIPS[:1])
        argv = json.loads((self.corpus / "runs" / "fake" / "c1.txt").read_text())
        run = (self.corpus / "runs" / "fake").resolve()
        self.assertEqual(argv, [str((self.corpus / "clips" / "c1.wav").resolve()),
                                str(run / "out" / "c1"), str(run / "out"), "c1"])

    def test_the_corpus_placeholder_is_the_corpus_folder(self):
        # for a file that goes with the corpus, such as each call's context words
        e = self.engine("""
            import sys
            print(sys.argv[1])
        """, args=("{corpus}/context/words.json",))
        engines.run_engine(e, self.corpus, self.CLIPS[:1])
        self.assertEqual((self.corpus / "runs" / "fake" / "c1.txt").read_text().strip(),
                         str(self.corpus.resolve() / "context" / "words.json"))

    def test_missing_clip_audio_is_an_error_for_that_clip(self):
        (self.corpus / "clips" / "c1.wav").unlink()
        e = self.engine("print('fine')\n")
        engines.run_engine(e, self.corpus, self.CLIPS)
        res = {c["id"]: c for c in self.results()["clips"]}
        self.assertEqual(res["c1"]["status"], "error")
        self.assertEqual(res["c2"]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
