"""infra/aws/train-run.sh: a plan of train-job.sh steps as one detached process that tells
someone when it stops.

2026-12-14: the rehearsal's driver was written by hand that morning; an arm failed, the
driver ended, and the instance sat idle 35 minutes because nothing said so. Run here with
a fake `ssh` first on PATH, a fake train-job.sh (TRAIN_JOB), a fake python for the
terminate (PYTHON) and a notifier that writes to a file (TRAIN_RUN_NOTIFY).
"""
import json
import os
import pathlib
import subprocess
import tempfile
import time
import unittest

from bakeoff.tests.test_run_job import FAKE_SSH

REPO = pathlib.Path(__file__).resolve().parents[2]
RUN = REPO / "infra/aws/train-run.sh"

FAKE_JOB = r'''#!/bin/bash
echo "$*" >> "$FAKE_JOBS"
arm=; while [ $# -gt 0 ]; do [ "$1" = --arm ] && arm=$2; shift; done
[ -n "${FAKE_JOB_SLEEP:-}" ] && sleep "$FAKE_JOB_SLEEP"
if [ "$arm" = "${FAKE_JOB_FAILS:-}" ]; then echo "JOB FAILED: training (train.log)"; exit "${FAKE_JOB_CODE:-1}"; fi
echo "=== JOB OK"
'''
PLAN = """# the gates, then two arms
gates-fp32 --gates-only --freeze none --weights fp32
ref-s1 --freeze none --weights fp32 --steps 300 --seed 1 --lr 2e-5

ref-s2 --freeze none --weights fp32 --steps 300 --seed 2 --lr 2e-5
"""


class TestTrainRun(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = root = pathlib.Path(self._tmp.name)
        (root / "bin").mkdir()
        for name, text in (("ssh", FAKE_SSH), ("fake-job", FAKE_JOB),
                           ("fake-python", '#!/bin/bash\necho "$@" >> "$FAKE_PYTHON"\nexit ${FAKE_PYTHON_CODE:-0}\n'),
                           ("notify", '#!/bin/bash\necho "$1" >> "$FAKE_NOTES"\n')):
            (root / "bin" / name).write_text(text)
            (root / "bin" / name).chmod(0o755)
        self.out = root / "out"
        self.plan = root / "plan.txt"
        self.plan.write_text(PLAN)
        self.env = dict(os.environ, PATH="%s:%s" % (root / "bin", os.environ["PATH"]),
                        FAKE_LOG=str(root / "ssh.jsonl"), FAKE_JOBS=str(root / "jobs.txt"),
                        FAKE_PYTHON=str(root / "python.txt"), FAKE_NOTES=str(root / "notes.txt"),
                        TRAIN_JOB=str(root / "bin/fake-job"), PYTHON=str(root / "bin/fake-python"),
                        TRAIN_RUN_NOTIFY=str(root / "bin/notify"), TRAIN_RUN_SSH_PAUSE="0", TRAIN_RUN_PULL_PAUSE="1")

    def tearDown(self):
        self._tmp.cleanup()

    def args(self, cap_min=170):
        return ["--id", "i-0abc", "--ip", "203.0.113.9", "--cap-epoch", str(int(time.time()) + 60 * cap_min),
                "--run", "mcfrs-asr-2", "--commit", "abc1234", "--build", "v3", "--plan", str(self.plan),
                "--out", str(self.out)]

    def run_it(self, args=None, **env):
        p = subprocess.run(["bash", str(RUN)] + (self.args() if args is None else args), input="", capture_output=True,
                           text=True, env=dict(self.env, **env), timeout=60)
        read = lambda name: (self.root / name).read_text().splitlines() if (self.root / name).exists() else []
        return p.returncode, p.stdout + p.stderr, read("jobs.txt"), read("python.txt"), read("notes.txt")

    def test_runs_the_plan_in_order_sets_up_once_ends_the_instance_and_says_so(self):
        code, out, jobs, python, notes = self.run_it()
        self.assertEqual(code, 0, out)
        self.assertEqual([j.split("--arm ")[1].split()[0] for j in jobs], ["gates-fp32", "ref-s1", "ref-s2"])
        for j in jobs:
            for piece in ("--ip 203.0.113.9", "--run mcfrs-asr-2", "--commit abc1234", "--build v3"):
                self.assertIn(piece, j)
        self.assertNotIn("--no-setup", jobs[0])
        self.assertIn("--no-setup", jobs[1])
        self.assertIn("--no-setup", jobs[2])
        self.assertIn("--gates-only --freeze none --weights fp32", jobs[0])
        for j in jobs:                                                         # the audio comes from the bucket
            self.assertIn("--audio-from-s3", j)
        self.assertNotIn("--keep-in-s3", jobs[0])                              # gates keep nothing
        self.assertIn("--keep-in-s3", jobs[1])
        self.assertIn("--steps 300 --seed 2 --lr 2e-5", jobs[2])
        self.assertEqual(python, ["-m bakeoff.aws terminate i-0abc"])
        self.assertEqual(len(notes), 1)
        self.assertIn("FINISHED", notes[0])
        self.assertIn("mcfrs-asr-2", notes[0])
        self.assertEqual((self.out / "DONE").read_text().strip(), notes[0])
        self.assertIn("gates-fp32: exit 0", (self.out / "state.log").read_text())
        self.assertTrue((self.out / "ref-s1.log").read_text().strip().endswith("JOB OK"))

    def test_a_failed_step_stops_the_run_leaves_the_instance_up_and_says_which(self):
        code, out, jobs, python, notes = self.run_it(FAKE_JOB_FAILS="ref-s1")
        self.assertEqual(code, 1, out)
        self.assertEqual(len(jobs), 2)                                         # ref-s2 never started
        self.assertEqual(python, [])                                           # not terminated: its logs are on it
        self.assertEqual(len(notes), 1)
        self.assertIn("FAILED at ref-s1", notes[0])
        self.assertIn("left up", notes[0])

    def test_a_checkpoint_that_was_not_kept_stops_the_run_with_the_instance_up(self):
        # Frank, 2026-12-14: everything is kept. train-job.sh exit 4 leaves the weights on the instance.
        code, out, jobs, python, notes = self.run_it(FAKE_JOB_FAILS="ref-s1", FAKE_JOB_CODE="4")
        self.assertEqual(code, 1, out)
        self.assertEqual((len(jobs), python), (2, []))
        self.assertIn("checkpoint", notes[0])

    def test_steps_the_cap_would_cut_are_skipped_and_the_instance_is_ended(self):
        code, out, jobs, python, notes = self.run_it(self.args(cap_min=10))    # the first step needs 20
        self.assertEqual(code, 0, out)
        self.assertEqual(jobs, [])
        self.assertEqual(python, ["-m bakeoff.aws terminate i-0abc"])
        self.assertIn("skipped for time: gates-fp32 ref-s1 ref-s2", notes[0])

    def test_an_instance_that_could_not_be_ended_is_said_loudly(self):
        code, out, jobs, python, notes = self.run_it(FAKE_PYTHON_CODE="1")
        self.assertEqual(code, 3, out)
        self.assertIn("STILL ALIVE", notes[0])

    def test_ssh_that_never_answers_is_a_failure_that_is_said(self):
        code, out, jobs, python, notes = self.run_it(FAKE_FAIL="true", TRAIN_RUN_SSH_TRIES="3")
        self.assertEqual(code, 1, out)
        self.assertEqual(jobs, [])
        self.assertIn("FAILED", notes[0])
        self.assertIn("SSH", notes[0])

    def test_gpu_and_cpu_use_are_sampled_on_the_instance_and_copied_here(self):
        code, out, jobs, python, notes = self.run_it(FAKE_JOB_SLEEP="1")
        calls = [json.loads(line)["cmd"] for line in (self.root / "ssh.jsonl").read_text().splitlines()]
        start = [c for c in calls if "nvidia-smi" in c and "nohup" in c]
        self.assertEqual(len(start), 1, calls)
        self.assertIn("vmstat", start[0])
        self.assertTrue(any("cat ~/usage/gpu.csv" in c for c in calls), calls)

    def test_a_bad_command_line_or_plan_is_refused_before_anything_runs(self):
        bad_plan = self.root / "bad.txt"
        bad_plan.write_text("Ref S1 --freeze none\n")
        empty = self.root / "empty.txt"
        empty.write_text("# nothing\n")
        a = self.args()
        for args in (a[:-2], a[:2] + a[4:], a[:a.index("--plan") + 1] + [str(bad_plan)] + a[a.index("--plan") + 2:],
                     a[:a.index("--plan") + 1] + [str(empty)] + a[a.index("--plan") + 2:],
                     a[:a.index("--plan") + 1] + [str(self.root / "missing.txt")] + a[a.index("--plan") + 2:]):
            code, out, jobs, python, notes = self.run_it(args)
            self.assertEqual((code, jobs, python, notes), (2, [], [], []), (args, out))

    def test_no_keep_uses_no_bucket_at_all(self):
        code, out, jobs, python, notes = self.run_it(self.args() + ["--no-keep"])
        self.assertEqual(code, 0, out)
        for j in jobs:
            self.assertNotIn("--keep-in-s3", j)
            self.assertNotIn("--audio-from-s3", j)

    def test_a_notifier_that_fails_does_not_change_the_result(self):
        (self.root / "bin/notify").write_text("#!/bin/bash\nexit 7\n")
        code, out, jobs, python, notes = self.run_it()
        self.assertEqual(code, 0, out)
        self.assertIn("FINISHED", (self.out / "DONE").read_text())
