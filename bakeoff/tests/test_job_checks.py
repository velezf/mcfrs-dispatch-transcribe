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


if __name__ == "__main__":
    unittest.main()
