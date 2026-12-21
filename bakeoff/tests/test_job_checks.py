"""infra/aws/job_checks.py: the checks a training job makes on a dataset build and on a
folder of transcripts. They are what makes "JOB OK" mean more than "two copies are equal"."""
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
CHECKS = REPO / "infra/aws/job_checks.py"
PREFIX = "/home/ubuntu/job/label/"


def run(*args, stdin_script=False):
    if stdin_script:                      # the way the job sends it to the Pi
        return subprocess.run([sys.executable, "-"] + [str(a) for a in args], input=CHECKS.read_text(),
                              capture_output=True, text=True, timeout=30)
    return subprocess.run([sys.executable, str(CHECKS)] + [str(a) for a in args], capture_output=True, text=True, timeout=30)


class BuildCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.b = pathlib.Path(self._tmp.name) / "v3"
        self.b.mkdir()
        files = {
            "train.jsonl": json.dumps({"audio": PREFIX + "clips/a.wav", "text": "x"}) + "\n",
            "dev.jsonl": json.dumps({"audio": PREFIX + "clips/b.wav", "text": "y"}) + "\n",
            "dev.manifest.json": json.dumps({"format": 1, "clips": [{"id": "b", "wav": "clips/b.wav"}]}),
            "test.manifest.json": json.dumps({"format": 1, "clips": []}),
            "splits.json": json.dumps({"dev": ["2026-12-04"], "test": []}),
        }
        for name, text in files.items():
            (self.b / name).write_text(text)
        self.write_stats(files)

    def write_stats(self, files):
        (self.b / "stats.json").write_text(json.dumps(
            {"sha256": {n: hashlib.sha256(t.encode()).hexdigest() for n, t in files.items()}}))


class TestBuildCheck(BuildCase):
    def test_a_whole_build_with_the_instance_prefix_passes_and_names_its_hash(self):
        r = run("build", self.b, "--prefix", PREFIX, "--score", "dev")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertRegex(r.stdout, r"build ok: train 1 lines, dev 1 lines, 1 calls to score, train\.jsonl sha256 [0-9a-f]{12}")

    def test_it_runs_the_same_when_sent_on_standard_input(self):
        r = run("build", self.b, "--prefix", PREFIX, "--score", "dev", stdin_script=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_build_made_without_the_instance_prefix_fails(self):
        r = run("build", self.b, "--prefix", "/elsewhere/", "--score", "dev")
        self.assertEqual(r.returncode, 1)
        self.assertIn("audio-prefix", r.stderr)

    def test_a_file_changed_since_the_build_fails(self):
        (self.b / "train.jsonl").write_text(json.dumps({"audio": PREFIX + "clips/z.wav", "text": "other"}) + "\n")
        r = run("build", self.b, "--prefix", PREFIX, "--score", "dev")
        self.assertEqual(r.returncode, 1)
        self.assertIn("train.jsonl", r.stderr)

    def test_a_missing_file_an_empty_training_file_and_nothing_to_score_fail(self):
        r = run("build", self.b, "--prefix", PREFIX, "--score", "test")
        self.assertEqual(r.returncode, 1)
        self.assertIn("no calls to score", r.stderr)
        (self.b / "dev.jsonl").unlink()
        r = run("build", self.b, "--prefix", PREFIX, "--score", "dev")
        self.assertEqual(r.returncode, 1)
        self.assertIn("dev.jsonl", r.stderr)
        r = run("build", self.b.parent / "nowhere", "--prefix", PREFIX, "--score", "dev")
        self.assertEqual(r.returncode, 1)


class TestTranscriptsCheck(BuildCase):
    def folder(self, *ids):
        d = pathlib.Path(self._tmp.name) / "transcripts"
        d.mkdir(exist_ok=True)
        for i in ids:
            (d / (i + ".txt")).write_text("")
        (d / "results.json").write_text("{}")
        return d

    def test_one_transcript_for_every_call_passes_even_when_one_is_empty(self):
        r = run("transcripts", self.b / "dev.manifest.json", self.folder("b"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("1 of 1", r.stdout)

    def test_a_missing_transcript_fails_and_says_how_many(self):
        r = run("transcripts", self.b / "dev.manifest.json", self.folder())
        self.assertEqual(r.returncode, 1)
        self.assertIn("0 of 1", r.stderr)

    def test_an_empty_manifest_or_a_missing_folder_is_not_a_pass(self):
        r = run("transcripts", self.b / "test.manifest.json", self.folder("b"))
        self.assertEqual(r.returncode, 1)
        r = run("transcripts", self.b / "dev.manifest.json", pathlib.Path(self._tmp.name) / "nowhere")
        self.assertEqual(r.returncode, 1)


class TestTrainLogCheck(unittest.TestCase):
    """The launcher's own lines say which arm a log is of (ADR 0015 F18 to F20 added three)."""
    LOG = ("[train_qwen] padding side right, checked on every batch\n[train_qwen] weights fp32\n"
           "[train_qwen] accepts_loss_kwargs False: the trainer divides the loss over accumulated batches itself (ADR 0015 F19)\n"
           "[train_qwen] attention path: audio_tower reports sdpa; the rest reports sdpa; flash_attn not installed; "
           "the encoder's 8-second windows not applied (ADR 0015 F18: only flash_attention_2 applies them)\n"
           "FROZEN\n"
           "[train_qwen] 300 optimizer steps, seed 1; evaluation batch 1; checkpoints hold the model only\n"
           "[train_qwen] changed from the start: the encoder in audio_tower 0.0 %, its projector 12.0 %, the rest 41.0 %\n"
           "[train_qwen] checkpoint-300 saved whole\n")
    SAYS = {"audio": "[train_qwen] frozen audio (the encoder in audio_tower; its projector proj1, proj2 trains): 7 parameters; training 9",
            "audio+projector": "[train_qwen] frozen audio+projector (all of audio_tower): 11 parameters; training 5",
            "none": "[train_qwen] nothing frozen: training 16"}
    ARM = ("--steps", "300", "--seed", "1", "--weights", "fp32")

    def check(self, text, *args):
        with tempfile.TemporaryDirectory() as d:
            log = pathlib.Path(d) / "train.log"
            log.write_text(text)
            return run("trainlog", log, *args)

    def log(self, freeze="audio"):
        return self.LOG.replace("FROZEN", self.SAYS[freeze])

    def test_a_log_that_shows_the_arm_as_stated_passes_for_each_freeze(self):
        for freeze in self.SAYS:
            r = self.check(self.log(freeze), "--freeze", freeze, *self.ARM)
            self.assertEqual(r.returncode, 0, freeze + r.stdout + r.stderr)

    def test_the_freezes_it_knows_are_the_launchers(self):
        sys.path.insert(0, str(CHECKS.parent))
        try:
            import train_qwen
        finally:
            sys.path.pop(0)
        self.assertEqual(set(self.SAYS), set(train_qwen.FREEZES))
        self.assertEqual(self.check(self.log(), "--freeze", "encoder", *self.ARM).returncode, 2)

    def test_a_log_of_another_arm_fails_on_each_difference(self):
        for args in (("--freeze", "none", "--steps", "300", "--seed", "1", "--weights", "fp32"),
                     ("--freeze", "audio+projector", "--steps", "300", "--seed", "1", "--weights", "fp32"),
                     ("--freeze", "audio", "--steps", "30", "--seed", "1", "--weights", "fp32"),
                     ("--freeze", "audio", "--steps", "300", "--seed", "11", "--weights", "fp32"),
                     ("--freeze", "audio", "--steps", "300", "--seed", "1", "--weights", "bf16")):
            self.assertEqual(self.check(self.log(), *args).returncode, 1, args)
        self.assertEqual(self.check(self.log("audio+projector"), "--freeze", "audio", *self.ARM).returncode, 1)

    def test_a_log_of_a_launcher_from_before_adr_0015_fails_whatever_freeze_is_stated(self):
        before = self.LOG.replace("FROZEN", "[train_qwen] frozen audio_tower: 186376192 parameters; training 596049920")
        for freeze in ("audio", "audio+projector"):
            r = self.check(before, "--freeze", freeze, *self.ARM)
            self.assertEqual(r.returncode, 1, freeze)
            self.assertIn("frozen %s (" % freeze, r.stderr)

    def test_a_log_without_the_loss_setting_or_the_attention_path_fails(self):
        for missing in ("accepts_loss_kwargs False", "attention path: "):
            cut = "".join(line for line in self.log().splitlines(True) if missing not in line)
            r = self.check(cut, "--freeze", "audio", *self.ARM)
            self.assertEqual(r.returncode, 1, missing)
            self.assertIn(missing.strip(), r.stderr)

    def test_a_loss_setting_that_reads_true_is_not_the_one_wanted(self):
        wrong = self.log().replace("accepts_loss_kwargs False", "accepts_loss_kwargs True")
        self.assertEqual(self.check(wrong, "--freeze", "audio", *self.ARM).returncode, 1)

    def test_a_log_cut_short_fails(self):
        cut = self.log().replace("[train_qwen] checkpoint-300 saved whole\n", "")
        r = self.check(cut, "--freeze", "audio", *self.ARM)
        self.assertEqual(r.returncode, 1)
        self.assertIn("checkpoint-300", r.stderr)



class TestSchedule(unittest.TestCase):
    """Frank, 2026-12-21: the warmup and the schedule a run really had, read from the rates its trainer logged.
    The recipe's 2 % warmup and linear schedule are defaults of Qwen's script; nothing of ours sets them."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.state = pathlib.Path(self._tmp.name) / "trainer_state.json"

    def write(self, rate_at, steps=300, every=10):
        history = [{"step": n, "learning_rate": rate_at(n), "loss": 1.0} for n in range(every, steps + 1, every)]
        self.state.write_text(json.dumps({"max_steps": steps, "log_history": history + [{"step": steps, "eval_loss": 0.3}]}))

    @staticmethod
    def linear(lr=2e-5, steps=300, warmup=6):
        def rate(n):                      # what the trainer logs at step n is the rate of the step before it
            s = n - 1
            return lr * (s / warmup if s < warmup else (steps - s) / (steps - warmup))
        return rate

    def check(self, *more):
        return run("schedule", self.state, "--lr", "2e-5", "--steps", "300", *more)

    def test_a_run_warmed_up_over_2_percent_and_then_linear_to_zero_passes(self):
        self.write(self.linear())
        r = self.check()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("schedule ok", r.stdout)
        self.assertIn("warmup 6 of 300 steps", r.stdout)
        self.assertIn("30 logged rates", r.stdout)

    def test_the_rates_a_real_reference_run_logged_pass(self):
        # mcfrs-asr-2, ref-f1204-s1 (2026-12-15), as its trainer_state.json has them
        seen = {10: 1.979591836734694e-05, 160: 9.591836734693878e-06, 290: 7.482993197278913e-07, 300: 6.802721088435375e-08}
        self.state.write_text(json.dumps({"max_steps": 300, "log_history": [{"step": n, "learning_rate": r} for n, r in seen.items()]}))
        self.assertEqual(self.check().returncode, 0)

    def test_another_schedule_another_rate_or_another_length_fails(self):
        import math
        cosine = lambda n: 2e-5 * 0.5 * (1 + math.cos(math.pi * max(0, n - 7) / 294))
        for name, rate in (("cosine", cosine), ("constant", lambda n: 2e-5), ("half the rate", self.linear(lr=1e-5)),
                           ("no warmup share", self.linear(warmup=30))):
            self.write(rate)
            r = self.check()
            self.assertEqual(r.returncode, 1, name)
            self.assertIn("step", r.stderr, name)
        self.write(self.linear(steps=600), steps=600)                     # a run of another length than the arm states
        self.assertEqual(self.check().returncode, 1)

    def test_a_run_that_logged_no_rate_is_said_to_be_unjudged_and_does_not_pass(self):
        self.state.write_text(json.dumps({"max_steps": 300, "log_history": [{"step": 300, "eval_loss": 0.3}]}))
        r = self.check()
        self.assertEqual(r.returncode, 1)
        self.assertIn("no learning rate", r.stderr)


if __name__ == "__main__":
    unittest.main()
