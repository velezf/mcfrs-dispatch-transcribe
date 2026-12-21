"""The S3 backup run on the Pi, infra/pi/backup.sh (ADR 0011).

They run the real script with a fake `aws` first on PATH. The fake keeps each bucket as
a folder, logs every call, and can be told to fail or to lose a file, so the tests can
hold the script to the ADR: it adds and never deletes, and it says "backed up" only when
a listing of the buckets matches the Pi file for file in count and bytes.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "infra/pi/backup.sh"
RAW = "mcfrs-transcribe-raw-data"
LABELS = "mcfrs-transcribe-labels"

FAKE = r'''#!PYTHON
import json, os, shutil, sys
state = os.environ["FAKE_STATE"]
args = sys.argv[1:]
with open(os.path.join(state, "log.jsonl"), "a") as f:
    f.write(json.dumps(args) + "\n")
with open(os.path.join(state, "world.json")) as f:
    world = json.load(f)

def local(url):
    assert url.startswith("s3://"), url
    return os.path.join(state, "buckets", url[5:])

def put(src, url):
    key = url[5:]
    if key in world.get("lose", []):
        return
    dst = local(url)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
    if key in world.get("truncate", []):
        with open(dst, "r+b") as f:
            f.truncate(1)

if args[:2] == ["sts", "get-caller-identity"]:
    if not world.get("identity_ok", True):
        sys.stderr.write("An error occurred (ExpiredToken)\n")
        sys.exit(254)
    print("arn:aws:iam::000000000000:user/test")
elif args[:2] == ["s3", "sync"]:
    if world.get("sync_fails"):
        sys.stderr.write("upload failed: AccessDenied\n")
        sys.exit(1)
    src, url = args[2], args[3].rstrip("/")
    for root, _, files in os.walk(src):
        for name in files:
            path = os.path.join(root, name)
            put(path, url + "/" + os.path.relpath(path, src))
elif args[:2] == ["s3", "cp"]:
    put(args[2], args[3])
elif args[:2] == ["s3", "ls"]:
    if world.get("ls_fails"):
        sys.stderr.write("An error occurred (AccessDenied)\n")
        sys.exit(254)
    url = args[2]
    bucket = url[5:].split("/")[0]
    top = os.path.join(state, "buckets", bucket)
    base = local(url)
    found = False
    for root, _, files in os.walk(base):
        for name in sorted(files):
            path = os.path.join(root, name)
            print("2026-12-12 10:00:00 %10d %s" % (os.path.getsize(path), os.path.relpath(path, top)))
            found = True
    sys.exit(0 if found else 1)       # the real `aws s3 ls` exits 1 on an empty prefix
else:
    sys.stderr.write("fake aws: unexpected call %r\n" % args)
    sys.exit(99)
'''.replace("PYTHON", sys.executable)


class Backup(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        t = pathlib.Path(self._tmp.name)
        self.state = t / "state"
        self.bin = t / "bin"
        self.corpus = t / "corpus"
        self.config = t / "config"
        for d in (self.state, self.bin, self.config):
            d.mkdir()
        fake = self.bin / "aws"
        fake.write_text(FAKE)
        fake.chmod(0o755)
        self.world({})
        for tg, day, stem, size in [("7A2", "2026-12-10", "a", 100), ("7A2", "2026-12-10", "b", 250),
                                    ("7A2", "2026-12-11", "c", 300), ("7A3", "2026-12-11", "d", 40)]:
            d = self.corpus / "archive" / tg / day
            d.mkdir(parents=True, exist_ok=True)
            (d / (stem + ".wav")).write_bytes(b"x" * size)
            (d / (stem + ".json")).write_text("{}")
        labels = self.corpus / "label" / "labels"
        labels.mkdir(parents=True)
        (labels / "clip1.jsonl").write_text('{"tier": "gold"}\n')
        (labels / "clip2.jsonl").write_text('{"tier": "silver"}\n')
        (self.corpus / "label" / "manifest.json").write_text('{"clips": []}')
        (self.config / "splits.json").write_text('{"test": []}')

    def world(self, w):
        (self.state / "world.json").write_text(json.dumps(w))

    def run_backup(self, path=None):
        env = dict(os.environ, FAKE_STATE=str(self.state),
                   PATH=path if path is not None else "%s:%s" % (self.bin, os.environ["PATH"]))
        return subprocess.run(["bash", str(SCRIPT), "--corpus", str(self.corpus), "--config", str(self.config)],
                              capture_output=True, text=True, env=env)

    def calls(self):
        log = self.state / "log.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def remote(self, bucket):
        top = self.state / "buckets" / bucket
        return sorted(str(p.relative_to(top)) for p in top.rglob("*") if p.is_file())

    def test_copies_the_archive_and_the_label_files_and_says_backed_up(self):
        r = self.run_backup()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.remote(RAW), [
            "archive/7A2/2026-12-10/a.json", "archive/7A2/2026-12-10/a.wav",
            "archive/7A2/2026-12-10/b.json", "archive/7A2/2026-12-10/b.wav",
            "archive/7A2/2026-12-11/c.json", "archive/7A2/2026-12-11/c.wav",
            "archive/7A3/2026-12-11/d.json", "archive/7A3/2026-12-11/d.wav"])
        self.assertEqual(self.remote(LABELS), [
            "label/config/splits.json", "label/labels/clip1.jsonl", "label/labels/clip2.jsonl",
            "label/manifest.json"])
        self.assertIn("backed up", r.stdout)
        self.assertIn("8 files", r.stdout)             # the archive
        self.assertIn("4 files", r.stdout)             # the label files

    def test_the_merge_batches_go_along_when_there_are_any(self):
        d = self.corpus / "label" / "merge-batches"
        d.mkdir()
        (d / "batch1.json").write_text("{}")
        r = self.run_backup()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("label/merge-batches/batch1.json", self.remote(LABELS))

    def runs(self):
        """Engine transcripts for the long corpus and the short one (ADR 0011, 2026-12-13)."""
        for corpus, engine, clip in (("label", "g6.xlarge.one", "clip1"), ("label", "g6.xlarge.two", "clip1"),
                                     ("label-short", "g6.xlarge.one", "clip9")):
            d = self.corpus / corpus / "runs" / engine
            d.mkdir(parents=True, exist_ok=True)
            (d / (clip + ".txt")).write_text("engine 7 respond")
        (self.corpus / "label-short" / "manifest.json").write_text('{"clips": []}')

    def test_the_engine_transcripts_of_both_corpora_go_along(self):
        self.runs()
        r = self.run_backup()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        remote = self.remote(LABELS)
        for key in ("label/runs/g6.xlarge.one/clip1.txt", "label/runs/g6.xlarge.two/clip1.txt",
                    "label-short/runs/g6.xlarge.one/clip9.txt", "label-short/manifest.json"):
            self.assertIn(key, remote)
        self.assertIn("backed up", r.stdout)
        self.assertIn("8 files", r.stdout.split("label files")[1])      # 4 as before, 3 transcripts, 1 manifest

    def test_a_backup_that_held_leaves_a_stamp_dated_when_it_started_and_a_failed_one_does_not(self):
        stamp = self.corpus / ".last-backup"
        self.world({"lose": [LABELS + "/label/manifest.json"]})
        r = self.run_backup()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertFalse(stamp.exists())
        shutil.rmtree(self.state / "buckets", ignore_errors=True)
        self.world({})
        before = time.time()
        r = self.run_backup()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(stamp.is_file())
        self.assertLessEqual(abs(stamp.stat().st_mtime - before), 5)      # when it started, not when it ended
        self.assertFalse((self.corpus / ".backup-started").exists())
        self.assertNotIn(".last-backup", " ".join(self.remote(LABELS)))   # the stamp itself is not uploaded

    def training(self):
        """A dataset build and one arm's results (ADR 0013): the Pi holds the only copy once the instance ends."""
        for rel in ("datasets/v3/train.jsonl", "datasets/v3/stats.json",
                    "train-runs/mcfrs-asr-1/frozen-s1/arm.txt", "train-runs/mcfrs-asr-1/frozen-s1/transcripts/clip1.txt"):
            f = self.corpus / "label" / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("x")

    def test_dataset_builds_and_training_results_go_along(self):
        self.training()
        r = self.run_backup()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        remote = self.remote(LABELS)
        for key in ("label/datasets/v3/train.jsonl", "label/datasets/v3/stats.json",
                    "label/train-runs/mcfrs-asr-1/frozen-s1/arm.txt",
                    "label/train-runs/mcfrs-asr-1/frozen-s1/transcripts/clip1.txt"):
            self.assertIn(key, remote)
        self.assertIn("8 files", r.stdout.split("label files")[1])      # 4 as before, 2 of the build, 2 of the arm

    def test_a_training_result_missing_from_the_bucket_fails(self):
        self.training()
        self.world({"lose": [LABELS + "/label/train-runs/mcfrs-asr-1/frozen-s1/transcripts/clip1.txt"]})
        r = self.run_backup()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("train-runs/mcfrs-asr-1/frozen-s1/transcripts", r.stdout + r.stderr)

    def test_an_engine_transcript_missing_from_the_bucket_fails_and_names_its_folder(self):
        self.runs()
        for key in ("label/runs/g6.xlarge.two/clip1.txt", "label-short/runs/g6.xlarge.one/clip9.txt"):
            shutil.rmtree(self.state / "buckets", ignore_errors=True)      # each case starts with empty buckets
            self.world({"lose": [LABELS + "/" + key]})
            r = self.run_backup()
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn(key.rsplit("/", 1)[0], r.stdout + r.stderr)
            self.assertNotIn("backed up", r.stdout)

    def clips(self):
        """The label corpora's audio: the archive's recordings under names with no radio ID."""
        for corpus, clip, size in (("label", "clip1", 500), ("label", "clip2", 700), ("label-short", "clip9", 90)):
            d = self.corpus / corpus / "clips"
            d.mkdir(parents=True, exist_ok=True)
            (d / (clip + ".wav")).write_bytes(b"x" * size)

    def test_the_clips_of_both_corpora_go_to_the_raw_bucket(self):
        # 2026-12-15: a training instance pulls its audio from here, not through the Mac.
        self.clips()
        r = self.run_backup()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        raw = self.remote(RAW)
        for key in ("clips/label/clip1.wav", "clips/label/clip2.wav", "clips/label-short/clip9.wav"):
            self.assertIn(key, raw)
        self.assertEqual([k for k in self.remote(LABELS) if k.endswith(".wav")], [])    # audio is in the raw bucket only
        self.assertIn("clips 3 files, 1290 bytes", r.stdout)
        self.assertIn("backed up", r.stdout)

    def test_a_clip_missing_or_short_in_the_bucket_fails_and_names_its_corpus(self):
        self.clips()
        for world in ({"lose": [RAW + "/clips/label/clip2.wav"]}, {"truncate": [RAW + "/clips/label/clip2.wav"]}):
            shutil.rmtree(self.state / "buckets", ignore_errors=True)
            self.world(world)
            r = self.run_backup()
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("clips/label", r.stdout + r.stderr)
            self.assertNotIn("backed up", r.stdout)

    def draws(self):
        """The lists of drawn calls (ADR 0015 actions 2, 3 and 5), and one of the page's that is rewritten daily."""
        for name in ("short-speech.txt", "top-up-dev.txt", "top-up-test.txt", "first.txt"):
            (self.corpus / "label" / name).write_text("20261204T150000000Z_4005\n")

    def test_the_lists_of_drawn_calls_go_along_and_no_other_list(self):
        # 2026-12-21: a draw is made once, so its list is the only record of which calls were drawn.
        self.draws()
        r = self.run_backup()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        remote = self.remote(LABELS)
        for key in ("label/short-speech.txt", "label/top-up-dev.txt", "label/top-up-test.txt"):
            self.assertIn(key, remote)
        self.assertNotIn("label/first.txt", remote)
        self.assertIn("7 files", r.stdout.split("label files")[1])      # 4 as before, 3 lists
        self.assertIn("backed up", r.stdout)

    def test_a_list_of_drawn_calls_missing_or_short_in_the_bucket_fails(self):
        self.draws()
        for world in ({"lose": [LABELS + "/label/top-up-dev.txt"]}, {"truncate": [LABELS + "/label/short-speech.txt"]}):
            shutil.rmtree(self.state / "buckets", ignore_errors=True)
            self.world(world)
            r = self.run_backup()
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("DIFFERENT label files label", r.stdout + r.stderr)
            self.assertNotIn("backed up", r.stdout)

    def test_it_never_deletes_or_reconfigures(self):
        self.run_backup()
        self.assertTrue([c for c in self.calls() if c[:2] == ["s3", "sync"]])
        for call in self.calls():
            self.assertNotIn("--delete", call)
            self.assertIn(call[:2], (["sts", "get-caller-identity"], ["s3", "sync"], ["s3", "cp"], ["s3", "ls"]))

    def test_a_file_missing_from_the_bucket_fails_and_names_its_day_folder(self):
        self.world({"lose": [RAW + "/archive/7A2/2026-12-11/c.wav"]})
        r = self.run_backup()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("7A2/2026-12-11", r.stdout + r.stderr)
        self.assertNotIn("7A2/2026-12-10", r.stdout + r.stderr)
        self.assertNotIn("backed up", r.stdout)

    def test_a_file_of_the_wrong_size_in_the_bucket_fails(self):
        self.world({"truncate": [RAW + "/archive/7A3/2026-12-11/d.wav"]})
        r = self.run_backup()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("7A3/2026-12-11", r.stdout + r.stderr)
        self.assertNotIn("backed up", r.stdout)

    def test_a_label_file_missing_from_the_bucket_fails(self):
        self.world({"lose": [LABELS + "/label/labels/clip2.jsonl"]})
        r = self.run_backup()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("label", r.stdout + r.stderr)
        self.assertNotIn("backed up", r.stdout)

    def test_refused_credentials_exit_3_before_anything_is_copied(self):
        self.world({"identity_ok": False})
        r = self.run_backup()
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertEqual([c[:2] for c in self.calls()], [["sts", "get-caller-identity"]])
        self.assertNotIn("backed up", r.stdout)

    def test_no_aws_command_exits_3(self):
        r = self.run_backup(path="/usr/bin:/bin")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("aws", r.stderr)

    def test_a_failed_copy_exits_1_without_saying_backed_up(self):
        self.world({"sync_fails": True})
        r = self.run_backup()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertNotIn("backed up", r.stdout)

    def test_a_bucket_that_cannot_be_listed_exits_3(self):
        self.world({"ls_fails": True})
        r = self.run_backup()
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertNotIn("backed up", r.stdout)

    def test_a_missing_archive_is_refused(self):
        r = subprocess.run(["bash", str(SCRIPT), "--corpus", str(self.corpus / "nowhere"),
                            "--config", str(self.config)], capture_output=True, text=True,
                           env=dict(os.environ, FAKE_STATE=str(self.state),
                                    PATH="%s:%s" % (self.bin, os.environ["PATH"])))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertEqual(self.calls(), [])


if __name__ == "__main__":
    unittest.main()
