"""infra/aws/run-job.sh: one command from a launched instance to transcripts verified on the Pi.

A run whose copy-back waited on a person lost its transcripts when the instance reached
its time cap (2026-12-13). The script is run here with a fake `ssh` first on PATH, which
logs each call, drains standard input, and answers the checksum listing.
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
JOB = REPO / "infra/aws/run-job.sh"

FAKE_SSH = r'''#!PYTHON
import json, os, sys
args, host = sys.argv[1:], None
while args:
    a = args.pop(0)
    if a in ("-i", "-o"):
        args.pop(0)
    elif not a.startswith("-"):
        host = a
        break
cmd = " ".join(args)
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"host": host, "cmd": cmd}) + "\n")
if not sys.stdin.isatty():
    sys.stdin.buffer.read()
fail = os.environ.get("FAKE_FAIL", "")
if fail and fail in cmd and os.environ.get("FAKE_FAIL_HOST", host) == host:
    sys.stderr.write("fake ssh: failing %s\n" % fail)
    sys.exit(1)
if "step-state" in cmd:
    print("exit 0")
if "wc -c" in cmd:
    print(os.environ.get("FAKE_BYTES", "0"))
if "md5sum" in cmd:
    print(os.environ["FAKE_SUM_PI" if host == "apogee-gs" else "FAKE_SUM_INSTANCE"])
if "cksum" in cmd:
    name = "FAKE_INPUTS_PI" if host == "apogee-gs" else "FAKE_INPUTS_INSTANCE"
    with open(os.environ["FAKE_LOG"]) as f:
        synced = any("aws s3 sync" in json.loads(line)["cmd"] for line in f)
    if synced and host != "apogee-gs" and "FAKE_INPUTS_AFTER_SYNC" in os.environ:
        name = "FAKE_INPUTS_AFTER_SYNC"
    print(os.environ.get(name, ""))
'''.replace("PYTHON", sys.executable)

SUMS = "g6.xlarge.a 12 abc\ng6.xlarge.b 12 def"
ARGS = ["--ip", "203.0.113.9", "--type", "g6.xlarge", "--label", "label-9", "--commit", "abc1234",
        "--corpus", "label", "--corpus", "label-short", "--engine", "one", "--engine", "two"]


class TestRunJob(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self._tmp.name)
        (root / "bin").mkdir()
        fake = root / "bin/ssh"
        fake.write_text(FAKE_SSH)
        fake.chmod(0o755)
        self.log = root / "log.jsonl"
        self.env = dict(os.environ, PATH="%s:%s" % (root / "bin", os.environ["PATH"]), FAKE_LOG=str(self.log),
                        FAKE_SUM_PI=SUMS, FAKE_SUM_INSTANCE=SUMS, STEP_POLL="0")

    def tearDown(self):
        self._tmp.cleanup()

    def job(self, *args, **env):
        p = subprocess.run(["bash", str(JOB)] + list(args), input="", capture_output=True, text=True,
                           env=dict(self.env, **env), timeout=30)
        calls = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return p.returncode, p.stdout + p.stderr, calls

    def test_sets_up_copies_runs_copies_back_and_verifies_in_that_order(self):
        code, out, calls = self.job(*ARGS)
        self.assertEqual(code, 0, out)
        self.assertIn("JOB OK", out)
        cmds = [c["cmd"] for c in calls]
        first = lambda text: next(i for i, c in enumerate(cmds) if text in c)
        order = [first("setup-gpu.sh"), first("clips"), first("bakeoff.machine_run"),
                 first("versions.g6.xlarge.label-9"), first("md5sum")]
        self.assertEqual(order, sorted(order), cmds)
        self.assertIn("git checkout -q abc1234", cmds[first("setup-gpu.sh")])
        runs = [c for c in cmds if "bakeoff.machine_run" in c]
        self.assertEqual(len(runs), 2, runs)
        for run in runs:
            self.assertIn("--engine one --engine two", run)
            self.assertIn("--resume", run)
            self.assertIn("--prefix g6.xlarge", run)
        back = [c for c in calls if c["host"] == "apogee-gs" and "-xf -" in c["cmd"]]
        self.assertEqual([("corpus/label " in c["cmd"], "corpus/label-short " in c["cmd"]) for c in back],
                         [(True, False), (False, True)], back)

    def test_an_engine_failure_stops_before_the_copy_back_and_exits_1(self):
        code, out, calls = self.job(*ARGS, FAKE_FAIL="bakeoff.machine_run")
        self.assertEqual(code, 1, out)
        self.assertIn("JOB FAILED", out)
        self.assertNotIn("JOB OK", out)
        self.assertEqual([c for c in calls if "-xf -" in c["cmd"] and c["host"] == "apogee-gs"], [])

    def test_transcripts_that_differ_on_the_pi_exit_1(self):
        code, out, _ = self.job(*ARGS, FAKE_SUM_PI="g6.xlarge.a 11 abc\ng6.xlarge.b 12 def")
        self.assertEqual(code, 1, out)
        self.assertIn("differ", out)
        self.assertNotIn("JOB OK", out)

    def test_an_empty_listing_is_not_a_match(self):
        code, out, _ = self.job(*ARGS, FAKE_SUM_PI="", FAKE_SUM_INSTANCE="")
        self.assertEqual(code, 1, out)

    def test_no_setup_skips_the_setup_script(self):
        code, out, calls = self.job(*ARGS, "--no-setup")
        self.assertEqual(code, 0, out)
        self.assertEqual([c for c in calls if "setup-gpu.sh" in c["cmd"]], [])

    def fake_python(self, code=0):
        fake = pathlib.Path(self._tmp.name) / "bin/fake-python"
        fake.write_text('#!/bin/bash\necho "$@" >> "$FAKE_LOG.python"\nexit %d\n' % code)
        fake.chmod(0o755)
        return str(fake)

    def python_calls(self):
        log = pathlib.Path(str(self.log) + ".python")
        return log.read_text().splitlines() if log.exists() else []

    def test_terminate_ends_the_instance_only_after_the_transcripts_are_verified(self):
        code, out, _ = self.job(*ARGS, "--terminate", "i-0abc", PYTHON=self.fake_python())
        self.assertEqual(code, 0, out)
        self.assertEqual(self.python_calls(), ["-m bakeoff.aws terminate i-0abc"])
        self.assertLess(out.index("JOB OK"), out.index("terminate i-0abc"))

    def test_a_failed_job_leaves_the_instance_up_for_its_logs(self):
        for env in ({"FAKE_FAIL": "bakeoff.machine_run"}, {"FAKE_SUM_PI": "other"}):
            code, out, _ = self.job(*ARGS, "--terminate", "i-0abc", PYTHON=self.fake_python(), **env)
            self.assertEqual(code, 1, out)
            self.assertEqual(self.python_calls(), [])

    def test_a_terminate_that_fails_exits_3_and_says_the_transcripts_are_safe(self):
        code, out, _ = self.job(*ARGS, "--terminate", "i-0abc", PYTHON=self.fake_python(1))
        self.assertEqual(code, 3, out)
        self.assertIn("JOB OK", out)
        self.assertIn("STILL ALIVE", out)

    def test_without_terminate_nothing_is_ended(self):
        code, out, _ = self.job(*ARGS, PYTHON=self.fake_python())
        self.assertEqual(code, 0, out)
        self.assertEqual(self.python_calls(), [])

    def test_a_missing_option_is_refused_before_any_call(self):
        code, out, calls = self.job("--ip", "203.0.113.9")
        self.assertEqual(code, 2, out)
        self.assertEqual(calls, [])


class TestSetupScriptsReachTheirLastStep(unittest.TestCase):
    def test_the_metadata_token_read_cannot_end_the_script(self):
        # The token arrives without a newline, so `read` returns 1; under `set -e` with
        # pipefail that ended both setup scripts before their "done" step.
        for name in ("setup-gpu.sh", "setup-arm.sh"):
            self.assertIn("read -r tok || true;", (REPO / "infra/aws" / name).read_text(), name)


if __name__ == "__main__":
    unittest.main()
