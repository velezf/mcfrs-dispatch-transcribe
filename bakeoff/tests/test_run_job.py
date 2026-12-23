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

    # --- a checkpoint from the bucket as one more engine (bakeoff/shadow.py) -----------------

    CK = ["--checkpoint", "mine=s3://bucket/models/m/"]
    WHOLE = {"FAKE_BYTES": "3100", "FAKE_S3_BYTES": "3100"}

    def fake_aws(self):
        """An `aws` that hands out a temporary credential and reports a bucket folder's size."""
        fake = pathlib.Path(self._tmp.name) / "bin/aws"
        fake.write_text('#!/bin/bash\necho "$@" >> "$FAKE_LOG.aws"\n'
                        'case "$1 $2" in\n'
                        '  "sts get-session-token") [ "${FAKE_STS_RC:-0}" = 0 ] || exit 1; printf "AKIAFAKEKEY\\tFAKESECRET\\tFAKETOKEN\\n" ;;\n'
                        '  "s3 ls") echo "Total Objects: 12"; echo "   Total Size: ${FAKE_S3_BYTES:-0}" ;;\n'
                        'esac\n')
        fake.chmod(0o755)

    def aws_calls(self):
        log = pathlib.Path(str(self.log) + ".aws")
        return log.read_text().splitlines() if log.exists() else []

    @staticmethod
    def served(cmds):
        """The steps in which the checkpoint transcribes, one per corpus."""
        return [c for c in cmds if c.startswith("mkdir -p ~/steps/") and "--spec ~/job/" in c]

    @staticmethod
    def homes(calls):
        return [c for c in calls if c["host"] == "apogee-gs" and "-xf -" in c["cmd"]]

    def test_a_checkpoint_transcribes_once_the_engines_transcripts_are_verified_and_goes_home_too(self):
        self.fake_aws()
        code, out, calls = self.job(*ARGS, *self.CK, **self.WHOLE)
        self.assertEqual(code, 0, out)
        self.assertEqual(out.count("JOB OK"), 1, out)
        cmds = [c["cmd"] for c in calls]
        first = lambda text: next(i for i, c in enumerate(cmds) if text in c)
        last = lambda text: max(i for i, c in enumerate(cmds) if text in c)
        order = [first("md5sum"), first("aws s3 sync"), first("--spec ~/job/label.shadow/spec.json"), last("md5sum")]
        self.assertEqual(order, sorted(set(order)), cmds)
        self.assertIn("aws s3 sync --delete --only-show-errors s3://bucket/models/m/ ~/kept/mine/", cmds[first("aws s3 sync")])
        self.assertEqual(len([c for c in self.aws_calls() if c.startswith("sts get-session-token")]), 1)
        self.assertTrue(any(c.startswith("s3 ls s3://bucket/models/m/") for c in self.aws_calls()), self.aws_calls())
        self.assertEqual(len(self.homes(calls)), 4, "the engines' transcripts, then the checkpoint's, for each corpus")

    def test_the_checkpoint_serves_the_list_made_on_the_pi_under_its_own_name_and_is_recorded_first(self):
        self.fake_aws()
        code, out, calls = self.job(*ARGS, *self.CK, **self.WHOLE)
        self.assertEqual(code, 0, out)
        cmds = [c["cmd"] for c in calls]
        served = self.served(cmds)
        self.assertEqual(len(served), 2, served)
        run = next(c for c in served if "~/job/label.shadow" in c)
        for text in ("cp ~/job/label/shadow.manifest.json ~/job/label.shadow/manifest.json",
                     "ln -s ~/job/label/clips ~/job/label.shadow/clips",
                     "ln -s ~/job/label/runs ~/job/label.shadow/runs",
                     "python3 -m bakeoff.shadow record --checkpoint ~/kept/mine --source s3://bucket/models/m/ "
                     "--run ~/job/label.shadow/runs/g6.xlarge.mine",
                     "-e 's|ARM_NAME|mine|'", "infra/aws/engine-checkpoint.json > ~/job/label.shadow/spec.json",
                     "python3 -m bakeoff.machine_run --spec ~/job/label.shadow/spec.json --asr ~/asr "
                     "--corpus ~/job/label.shadow --prefix g6.xlarge --resume"):
            self.assertIn(text, run)
        self.assertLess(run.index("bakeoff.shadow record"), run.index("bakeoff.machine_run"))
        self.assertNotIn("--engine one", run)
        there = [c["cmd"] for c in calls if c["host"] == "apogee-gs" and "tar -cf -" in c["cmd"]]
        self.assertTrue(there and all("shadow.manifest.json" in c for c in there), there)

    def test_the_credential_is_in_no_command_line(self):
        self.fake_aws()
        code, out, calls = self.job(*ARGS, *self.CK, **self.WHOLE)
        self.assertEqual(code, 0, out)
        self.assertNotIn("FAKESECRET", out + json.dumps(calls))

    def test_the_health_check_asks_the_port_the_template_serves_on(self):
        port = json.loads((REPO / "infra/aws/engine-checkpoint.json").read_text())["engines"][0]["port"]
        self.assertIn("CK_PORT=%d " % port, JOB.read_text())

    def test_a_corpus_without_the_list_is_passed_over(self):
        self.fake_aws()
        code, out, calls = self.job(*ARGS, *self.CK, FAKE_FAIL="label-short/shadow.manifest.json ]", **self.WHOLE)
        self.assertEqual(code, 0, out)
        served = self.served([c["cmd"] for c in calls])
        self.assertEqual(len(served), 1, served)
        self.assertIn("~/job/label.shadow", served[0])
        self.assertIn("label-short", out)

    def test_a_checkpoint_that_did_not_arrive_whole_exits_4_with_the_engines_transcripts_safe(self):
        self.fake_aws()
        code, out, calls = self.job(*ARGS, *self.CK, "--terminate", "i-0abc", PYTHON=self.fake_python(),
                                    FAKE_BYTES="3000", FAKE_S3_BYTES="3100")
        self.assertEqual(code, 4, out)
        self.assertIn("SHADOW FAILED", out)
        self.assertIn("verified on the Pi", out)
        self.assertNotIn("JOB OK", out)
        self.assertEqual(self.served([c["cmd"] for c in calls]), [])
        self.assertEqual(len(self.homes(calls)), 2)
        self.assertEqual(self.python_calls(), [], "left up for its logs, as after any failure")

    def test_without_a_credential_nothing_is_fetched_and_it_exits_4(self):
        self.fake_aws()
        code, out, calls = self.job(*ARGS, *self.CK, FAKE_STS_RC="1", **self.WHOLE)
        self.assertEqual(code, 4, out)
        self.assertEqual([c for c in calls if "aws s3 sync" in c["cmd"]], [])
        self.assertEqual(len(self.homes(calls)), 2)

    def test_the_checkpoint_s_engine_failing_exits_4_with_the_engines_transcripts_safe(self):
        self.fake_aws()
        code, out, calls = self.job(*ARGS, *self.CK, FAKE_FAIL="bakeoff.shadow record", **self.WHOLE)
        self.assertEqual(code, 4, out)
        self.assertIn("SHADOW FAILED", out)
        self.assertEqual(len(self.homes(calls)), 2)

    def test_no_corpus_with_the_list_exits_4(self):
        self.fake_aws()
        code, out, calls = self.job(*ARGS, *self.CK, FAKE_FAIL="/shadow.manifest.json ]", **self.WHOLE)
        self.assertEqual(code, 4, out)
        self.assertIn("bakeoff.shadow manifest", out)

    def test_the_instance_is_ended_after_the_checkpoint_s_transcripts_are_home(self):
        self.fake_aws()
        code, out, _ = self.job(*ARGS, *self.CK, "--terminate", "i-0abc", PYTHON=self.fake_python(), **self.WHOLE)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.python_calls(), ["-m bakeoff.aws terminate i-0abc"])
        self.assertLess(out.index("JOB OK"), out.index("terminate i-0abc"))

    def test_a_checkpoint_that_is_not_a_name_and_an_s3_folder_is_refused_before_any_call(self):
        for value in ("mine", "mine=https://example.com/m/", "my name=s3://bucket/m/", "mine=s3://bucket/m", "=s3://bucket/m/"):
            code, out, calls = self.job(*ARGS, "--checkpoint", value)
            self.assertEqual(code, 2, value + "\n" + out)
            self.assertEqual(calls, [], value)

    def test_without_a_checkpoint_no_credential_is_asked_for_and_no_list_is_copied(self):
        self.fake_aws()
        code, out, calls = self.job(*ARGS)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.aws_calls(), [])
        self.assertFalse(any("shadow" in c["cmd"] for c in calls))


class TestSetupScriptsReachTheirLastStep(unittest.TestCase):
    def test_the_metadata_token_read_cannot_end_the_script(self):
        # The token arrives without a newline, so `read` returns 1; under `set -e` with
        # pipefail that ended both setup scripts before their "done" step.
        for name in ("setup-gpu.sh", "setup-arm.sh"):
            self.assertIn("read -r tok || true;", (REPO / "infra/aws" / name).read_text(), name)


if __name__ == "__main__":
    unittest.main()
