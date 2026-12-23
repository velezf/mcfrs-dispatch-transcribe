"""bakeoff/shadow.py: which calls the fine-tuned checkpoint transcribes inside a labeling
session, and the record of which checkpoint wrote a run folder.

The calls, transcripts and weights here are invented.
"""
import contextlib
import io
import json
import pathlib
import tempfile
import unittest

from bakeoff import labels, shadow

TRAIN, DEV, TEST = "2026-12-02", "2026-12-04", "2026-12-06"
SPLITS = {"test": [TEST], "dev": [DEV]}


def clip(name, day, seconds=10.0):
    """A manifest entry whose shift day is the given one (18:00 UTC is early afternoon there)."""
    return {"id": name, "wav": "clips/%s.wav" % name, "reference": "refs/%s.txt" % name,
            "start": day + "T18:00:00Z", "duration_s": seconds, "tag": "7A2"}


class ShadowCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.dir = self.root / "corpus"
        self.dir.mkdir()
        self.splits = self.root / "splits.json"
        self.splits.write_text(json.dumps(SPLITS))

    def tearDown(self):
        self._tmp.cleanup()

    def manifest(self, *clips):
        (self.dir / "manifest.json").write_text(json.dumps(
            {"format": 1, "selection": {"talkgroups": [4005], "min_s": 8, "max_s": None}, "clips": list(clips)}))

    def silver(self, name, checks, text="Engine 708 invented"):
        labels.add_label(self.dir, name, text, tier="silver", model="invented-model", checks=checks)

    def gold(self, name, text="Engine 708 invented"):
        labels.add_label(self.dir, name, text, tier="gold", by="tester")

    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = shadow.main(list(argv))
        return code, out.getvalue(), err.getvalue()


class TestManifest(ShadowCase):
    def write(self):
        target = self.dir / "shadow.manifest.json"
        code, out, err = self.run_main("manifest", "--corpus", str(self.dir), "--splits", str(self.splits),
                                       "--out", str(target))
        return code, out, err, target

    def ids(self, target):
        return [c["id"] for c in json.loads(target.read_text())["clips"]]

    def test_a_training_day_gives_its_new_calls_and_the_drafts_that_have_not_passed(self):
        self.manifest(clip("new", TRAIN), clip("failing", TRAIN), clip("passed", TRAIN), clip("gold", TRAIN))
        self.silver("failing", False)
        self.silver("passed", True)
        self.gold("gold")
        code, out, err, target = self.write()
        self.assertEqual(code, 0, err)
        self.assertEqual(self.ids(target), ["new", "failing"])

    def test_a_draft_that_passed_and_then_failed_again_counts_as_it_stands_now(self):
        self.manifest(clip("a", TRAIN))
        self.silver("a", True)
        self.silver("a", False)
        code, _, err, target = self.write()
        self.assertEqual(code, 0, err)
        self.assertEqual(self.ids(target), ["a"])

    def test_a_dev_day_gives_its_new_calls_only(self):
        self.manifest(clip("new", DEV), clip("failing", DEV), clip("gold", DEV))
        self.silver("failing", False)
        self.gold("gold")
        code, _, err, target = self.write()
        self.assertEqual(code, 0, err)
        self.assertEqual(self.ids(target), ["new"])

    def test_a_test_day_gives_nothing_whatever_its_labels(self):
        self.manifest(clip("t-new", TEST), clip("t-failing", TEST), clip("new", TRAIN))
        self.silver("t-failing", False)
        code, out, err, target = self.write()
        self.assertEqual(code, 0, err)
        self.assertEqual(self.ids(target), ["new"])
        self.assertIn("test days 2", out)

    def test_the_file_is_a_manifest_with_the_corpus_s_entries_unchanged_and_in_order(self):
        clips = [clip("b", TRAIN, 12.5), clip("a", TRAIN, 9.0), clip("gold", TRAIN)]
        self.manifest(*clips)
        self.gold("gold")
        code, _, err, target = self.write()
        self.assertEqual(code, 0, err)
        written = json.loads(target.read_text())
        self.assertEqual(written["format"], 1)
        self.assertEqual(written["clips"], clips[:2])
        self.assertEqual(written["selection"], {"talkgroups": [4005], "min_s": 8, "max_s": None})

    def test_it_prints_counts_and_hours_and_never_a_transcript(self):
        self.manifest(clip("new", TRAIN, 1800.0), clip("failing", TRAIN, 1800.0), clip("passed", TRAIN))
        self.silver("failing", False, text="Truck 731 a secret street")
        self.silver("passed", True)
        code, out, err, _ = self.write()
        self.assertEqual(code, 0, err)
        self.assertIn("2 calls, 1.00 hours", out)
        self.assertIn("new 1", out)
        self.assertIn("not passed their checks 1", out)
        self.assertIn("labeled 1", out)
        self.assertNotIn("secret", out + err)

    def test_no_call_to_transcribe_writes_nothing_and_exits_1(self):
        self.manifest(clip("gold", TRAIN))
        self.gold("gold")
        code, _, err, target = self.write()
        self.assertEqual(code, 1)
        self.assertIn("no call", err)
        self.assertFalse(target.exists())

    def test_a_missing_manifest_or_splits_file_exits_2_and_writes_nothing(self):
        code, _, err, target = self.write()
        self.assertEqual(code, 2)
        self.assertIn("manifest", err)
        self.manifest(clip("new", TRAIN))
        self.splits.unlink()
        code, _, err, target = self.write()
        self.assertEqual(code, 2)
        self.assertIn("splits", err)
        self.assertFalse(target.exists())


class TestRecord(ShadowCase):
    def checkpoint(self, weights=b"weights one"):
        d = self.root / "kept" / "m"
        (d / "sub").mkdir(parents=True, exist_ok=True)
        (d / "model.safetensors").write_bytes(weights)
        (d / "sub" / "config.json").write_text("{}")
        return d

    def record(self, checkpoint, source="s3://bucket/models/m/"):
        run = self.dir / "runs" / "g6.xlarge.m"
        code, out, err = self.run_main("record", "--checkpoint", str(checkpoint), "--source", source,
                                       "--run", str(run))
        return code, out, err, run / "checkpoint.json"

    def test_it_writes_each_file_s_size_and_hash_and_where_the_checkpoint_came_from(self):
        import hashlib
        code, _, err, path = self.record(self.checkpoint())
        self.assertEqual(code, 0, err)
        written = json.loads(path.read_text())
        self.assertEqual(written["source"], "s3://bucket/models/m/")
        self.assertEqual(sorted(written["files"]), ["model.safetensors", "sub/config.json"])
        self.assertEqual(written["files"]["model.safetensors"],
                         {"bytes": 11, "sha256": hashlib.sha256(b"weights one").hexdigest()})

    def test_the_same_checkpoint_again_is_accepted_and_the_record_is_left_as_it_was(self):
        d = self.checkpoint()
        _, _, _, path = self.record(d)
        before = path.read_bytes()
        code, _, err, _ = self.record(d, source="s3://bucket/elsewhere/")
        self.assertEqual(code, 0, err)
        self.assertEqual(path.read_bytes(), before)

    def test_another_checkpoint_under_the_same_name_is_refused(self):
        _, _, _, path = self.record(self.checkpoint())
        before = path.read_bytes()
        code, _, err, _ = self.record(self.checkpoint(b"weights two"))
        self.assertEqual(code, 1)
        self.assertIn("another checkpoint", err)
        self.assertEqual(path.read_bytes(), before)

    def test_a_folder_without_files_is_refused(self):
        empty = self.root / "kept" / "none"
        empty.mkdir(parents=True)
        code, _, err, path = self.record(empty)
        self.assertEqual(code, 1)
        self.assertIn("no file", err)
        self.assertFalse(path.exists())
        code, _, err, _ = self.record(self.root / "kept" / "absent")
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
