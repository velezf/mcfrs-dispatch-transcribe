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
    LOG = ("[train_qwen] padding side right, checked on every batch\n[train_qwen] weights fp32\n"
           "[train_qwen] frozen audio_tower: 7 parameters; training 5\n"
           "[train_qwen] 300 optimizer steps, seed 1; evaluation batch 1; checkpoints hold the model only\n"
           "[train_qwen] changed from the start: audio_tower 0.0 %, the rest 41.0 %\n"
           "[train_qwen] checkpoint-300 saved whole\n")

    def check(self, text, *args):
        with tempfile.TemporaryDirectory() as d:
            log = pathlib.Path(d) / "train.log"
            log.write_text(text)
            return run("trainlog", log, *args)

    def test_a_log_that_shows_the_arm_as_stated_passes(self):
        r = self.check(self.LOG, "--freeze", "audio", "--steps", "300", "--seed", "1", "--weights", "fp32")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_log_of_another_arm_fails_on_each_difference(self):
        for args in (("--freeze", "none", "--steps", "300", "--seed", "1", "--weights", "fp32"),
                     ("--freeze", "audio", "--steps", "30", "--seed", "1", "--weights", "fp32"),
                     ("--freeze", "audio", "--steps", "300", "--seed", "11", "--weights", "fp32"),
                     ("--freeze", "audio", "--steps", "300", "--seed", "1", "--weights", "bf16")):
            self.assertEqual(self.check(self.LOG, *args).returncode, 1, args)

    def test_a_log_cut_short_fails(self):
        cut = self.LOG.replace("[train_qwen] checkpoint-300 saved whole\n", "")
        r = self.check(cut, "--freeze", "audio", "--steps", "300", "--seed", "1", "--weights", "fp32")
        self.assertEqual(r.returncode, 1)
        self.assertIn("checkpoint-300", r.stderr)


if __name__ == "__main__":
    unittest.main()
