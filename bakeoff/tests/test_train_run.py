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

    SERVED = """gates-ref --gates-only --freeze none --weights fp32
b0-1 --serve-only --engine run1 --model qwen3-asr-p25-0.6b
probe-noise-b0 --optional --serve-only --engine run1 --model qwen3-asr-p25-0.6b --corpus noise
a0-s1 --keep-weights --freeze none --weights fp32 --steps 300 --seed 1 --lr 2e-5
s3-units-a0 --optional --needs a0-s1 --serve-only --engine context-ten --model a0-s1/checkpoint-300 --context context/ten.json
"""

    def test_a_step_that_only_serves_has_no_checkpoint_to_keep_and_its_words_reach_the_job_whole(self):
        # ADR 0015 section 4, stage 0: nothing is trained, so nothing goes to the bucket; train-job.sh refuses the two together
        self.plan.write_text(self.SERVED)
        code, out, jobs, python, notes = self.run_it()
        self.assertEqual(code, 0, out)
        self.assertEqual([j.split("--arm ")[1].split()[0] for j in jobs], ["gates-ref", "b0-1", "probe-noise-b0", "a0-s1", "s3-units-a0"])
        for j in (jobs[1], jobs[2], jobs[4]):
            self.assertNotIn("--keep-in-s3", j)
            self.assertIn("--audio-from-s3", j)                                # the audio still comes from the bucket
            self.assertIn("--no-setup", j)
        self.assertIn("--keep-in-s3", jobs[3])                                 # a trained arm is still kept
        self.assertTrue(jobs[1].endswith("--serve-only --engine run1 --model qwen3-asr-p25-0.6b"), jobs[1])
        self.assertTrue(jobs[2].endswith("--serve-only --engine run1 --model qwen3-asr-p25-0.6b --corpus noise"), jobs[2])
        self.assertTrue(jobs[4].endswith("--serve-only --engine context-ten --model a0-s1/checkpoint-300 --context context/ten.json"),
                        jobs[4])

    def test_a_serving_step_that_fails_stops_the_run_unless_it_is_optional(self):
        self.plan.write_text(self.SERVED)
        code, out, jobs, python, notes = self.run_it(FAKE_JOB_FAILS="probe-noise-b0")
        self.assertEqual((code, len(jobs)), (0, 5), out)
        self.assertIn("failed and passed over: probe-noise-b0", notes[0])
        for name in ("jobs.txt", "notes.txt", "python.txt"):
            (self.root / name).unlink()
        code, out, jobs, python, notes = self.run_it(FAKE_JOB_FAILS="b0-1")
        self.assertEqual((code, len(jobs), python), (1, 2, []), out)
        self.assertIn("FAILED at b0-1", notes[0])

    def test_an_arm_keeps_all_its_checkpoints_only_while_enough_time_is_left_before_the_cap(self):
        # Frank, 2026-12-21 (ADR 0017): retention is secondary. The plan states, for each arm that may keep its
        # checkpoints, the minutes that must be left for it; with fewer the arm runs as any other.
        self.plan.write_text("gates-fp32 --gates-only --freeze none --weights fp32\n"
                             "ref-s1 --retain-if-left 100 --freeze none --weights fp32 --steps 300 --seed 1 --lr 2e-5\n"
                             "ref-s2 --retain-if-left 500 --freeze none --weights fp32 --steps 300 --seed 2 --lr 2e-5\n")
        code, out, jobs, _, _ = self.run_it()
        self.assertEqual(code, 0, out)
        by_arm = {j.split("--arm ")[1].split()[0]: j for j in jobs}
        self.assertIn("--keep-in-s3 --keep-checkpoints", by_arm["ref-s1"])
        self.assertNotIn("--keep-checkpoints", by_arm["ref-s2"])
        self.assertIn("--keep-in-s3", by_arm["ref-s2"])                 # its last checkpoint is kept as ever
        for j in jobs:
            self.assertNotIn("--retain-if-left", j)                     # the driver's word, never the job's
        state = (self.out / "state.log").read_text()
        self.assertRegex(state, r"ref-s1: all its checkpoints are kept: \d+ min left, 100 asked")
        self.assertRegex(state, r"ref-s2: its last checkpoint only: \d+ min left, 500 asked")

    def test_without_a_bucket_no_arm_keeps_its_checkpoints_and_a_bad_number_is_a_bad_plan(self):
        self.plan.write_text("gates-fp32 --gates-only --freeze none --weights fp32\n"
                             "ref-s1 --retain-if-left 100 --freeze none --weights fp32 --steps 300 --seed 1 --lr 2e-5\n")
        code, out, jobs, _, _ = self.run_it(self.args() + ["--no-keep"])
        self.assertEqual(code, 0, out)
        self.assertNotIn("--keep-checkpoints", " ".join(jobs))
        self.plan.write_text("gates-fp32 --gates-only --freeze none --weights fp32\n"
                             "ref-s1 --retain-if-left soon --freeze none --weights fp32 --steps 300 --seed 1 --lr 2e-5\n")
        code, out, jobs, _, _ = self.run_it()
        self.assertEqual(code, 2, out)
        self.assertIn("--retain-if-left", out)


GATED = """gates-ref --gates-only --freeze none --weights fp32
gates-m2 --optional --gates-only --start qwen3-asr-1.7b --freeze none --weights fp32
a0-s1 --freeze none --weights fp32 --steps 300 --seed 1 --lr 2e-5
m2-s1 --needs gates-m2 --takes 30 --start qwen3-asr-1.7b --freeze none --weights fp32 --steps 300 --seed 1 --lr 2e-5
a0-s2 --freeze none --weights fp32 --steps 300 --seed 2 --lr 2e-5
"""


class TestStepsThatDependOnAGate(unittest.TestCase):
    """ADR 0015 section 4: M2 trains only if the 1.7B model's own gate passes, and that gate
    failing does not stop the session. A plan line says so with words meant for this driver,
    which train-job.sh never sees: --optional, --needs STEP, --takes MINUTES."""
    args, run_it, tearDown = TestTrainRun.args, TestTrainRun.run_it, TestTrainRun.tearDown

    def setUp(self):
        TestTrainRun.setUp(self)
        self.plan.write_text(GATED)

    def arms(self, jobs):
        return [j.split("--arm ")[1].split()[0] for j in jobs]

    def test_a_step_runs_when_the_step_it_needs_passed_and_the_drivers_words_stay_here(self):
        code, out, jobs, python, notes = self.run_it()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.arms(jobs), ["gates-ref", "gates-m2", "a0-s1", "m2-s1", "a0-s2"])
        for j in jobs:
            for word in ("--optional", "--needs", "--takes"):
                self.assertNotIn(word, j)
        self.assertIn("--start qwen3-asr-1.7b --freeze none --weights fp32 --steps 300", jobs[3])
        self.assertNotIn(" 30 ", jobs[3])
        self.assertNotIn("gates-m2", jobs[3])
        self.assertIn("FINISHED", notes[0])

    def test_an_optional_step_that_fails_is_said_and_only_the_steps_that_need_it_are_left_out(self):
        code, out, jobs, python, notes = self.run_it(FAKE_JOB_FAILS="gates-m2")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.arms(jobs), ["gates-ref", "gates-m2", "a0-s1", "a0-s2"])       # m2-s1 never started
        self.assertEqual(python, ["-m bakeoff.aws terminate i-0abc"])
        self.assertEqual(len(notes), 1)
        self.assertIn("FINISHED", notes[0])
        self.assertIn("failed and passed over: gates-m2", notes[0])
        self.assertIn("not run: m2-s1 (needs gates-m2)", notes[0])
        self.assertIn("done: gates-ref a0-s1 a0-s2", notes[0])
        state = (self.out / "state.log").read_text()
        self.assertIn("gates-m2: exit 1", state)
        self.assertIn("SKIP m2-s1: it needs gates-m2", state)

    def test_a_step_that_is_not_optional_still_stops_the_run_when_it_fails(self):
        code, out, jobs, python, notes = self.run_it(FAKE_JOB_FAILS="gates-ref")
        self.assertEqual((code, len(jobs), python), (1, 1, []), out)
        self.assertIn("FAILED at gates-ref", notes[0])

    def test_an_optional_step_whose_checkpoint_was_not_kept_still_stops_the_run(self):
        self.plan.write_text(GATED.replace("a0-s1 ", "a0-s1 --optional "))
        code, out, jobs, python, notes = self.run_it(FAKE_JOB_FAILS="a0-s1", FAKE_JOB_CODE="4")
        self.assertEqual((code, python), (1, []), out)                         # its weights are still on the instance
        self.assertIn("checkpoint", notes[0])

    def test_a_step_is_left_out_with_the_rest_unless_the_minutes_it_takes_are_left(self):
        code, out, jobs, python, notes = self.run_it(self.args(cap_min=25))    # m2-s1 takes 30
        self.assertEqual(code, 0, out)
        self.assertEqual(self.arms(jobs), ["gates-ref", "gates-m2", "a0-s1"])
        self.assertIn("skipped for time: m2-s1 a0-s2", notes[0])
        self.assertEqual(python, ["-m bakeoff.aws terminate i-0abc"])

    def test_a_plan_whose_words_for_the_driver_do_not_hold_is_refused_before_anything_runs(self):
        for bad in (GATED.replace("--needs gates-m2", "--needs gates-m3"),                 # no such step
                    GATED.replace("a0-s1 ", "a0-s1 --needs m2-s1 "),                       # a later step
                    GATED.replace("--needs gates-m2 ", "--needs "),                        # no name
                    GATED.replace("--takes 30", "--takes soon"),
                    GATED.replace("--takes 30 --start qwen3-asr-1.7b --freeze none --weights fp32 --steps 300 --seed 1 --lr 2e-5", "--takes"),
                    GATED.replace("gates-ref ", "gates-ref --optional ")):                 # the first step sets the instance up
            self.plan.write_text(bad)
            code, out, jobs, python, notes = self.run_it()
            self.assertEqual((code, jobs, python, notes), (2, [], [], []), (bad, out))
            self.assertIn("plan:", out)
