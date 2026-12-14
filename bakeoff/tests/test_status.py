"""python3 -m bakeoff status: where the label corpus stands, measured when asked. Counts only."""
import contextlib
import datetime
import io
import json
import os
import pathlib

from bakeoff import cli, labels, status
from bakeoff.tests.test_dataset import BuildCase

UTC = datetime.timezone.utc


class Status(BuildCase):
    """Five clips: three on Dec 2 (train), one on Dec 3 (test), one on Dec 4 (dev)."""

    def at(self, *when):
        return lambda: datetime.datetime(*when, tzinfo=UTC)

    def test_each_shift_day_shows_its_role_and_its_labels_by_kind(self):
        labels.add_label(self.dir, self.a, "Engine 701.", tier="gold", by="frank", now=self.at(2026, 12, 10, 12))
        labels.add_label(self.dir, self.b, "Engine 702.", tier="silver", model="m", checks=True)
        labels.add_label(self.dir, self.c, "Engine 703.", tier="silver", model="m", checks=False)
        labels.add_label(self.dir, self.test_clip, "Engine 704.", tier="gold", by="frank", now=self.at(2026, 12, 14, 15))
        rep = status.report(self.dir, self.splits, now=datetime.datetime(2026, 12, 14, 16, tzinfo=UTC))
        days = {d["day"]: d for d in rep["days"]}
        self.assertEqual(days["2026-12-02"], {"day": "2026-12-02", "role": "train", "calls": 3, "gold": 1,
                                              "gold_last_24h": 0, "silver_checked": 1, "silver_unchecked": 1, "none": 0})
        self.assertEqual((days["2026-12-03"]["role"], days["2026-12-03"]["gold"], days["2026-12-03"]["gold_last_24h"]),
                         ("test", 1, 1))
        self.assertEqual((days["2026-12-04"]["role"], days["2026-12-04"]["none"]), ("dev", 1))
        self.assertEqual(rep["gold"], {"train": 1, "dev": 0, "test": 1})
        self.assertEqual(rep["newest_gold"], "2026-12-14T15:00:00Z")
        self.assertEqual(rep["newest_call"], "2026-12-04T15:00:00.000Z")

    def test_archive_days_newer_than_the_corpus_are_named(self):
        archive = self.root / "archive"
        for day, n in (("2026-12-04", 2), ("2026-12-05", 3), ("2026-12-06", 1)):
            (archive / day).mkdir(parents=True)
            for i in range(n):
                (archive / day / ("%d.wav" % i)).write_bytes(b"x")
        rep = status.report(self.dir, self.splits, archive_dir=archive)
        self.assertEqual(rep["archive"], {"newest_day": "2026-12-06", "files_newest_day": 1,     # the corpus ends on
                                          "days_from_the_newest_call": ["2026-12-04", "2026-12-05", "2026-12-06"]})
        # Dec 4 (UTC), a day the archive may hold more of than the corpus does

    def test_label_files_changed_since_the_last_backup_are_counted(self):
        self.label_all()
        rep = status.report(self.dir, self.splits)
        self.assertEqual(rep["backup"], {"last": None, "label_files_changed_since": 5})
        stamp = self.dir.parent / status.BACKUP_STAMP
        stamp.write_text("")
        later = stamp.stat().st_mtime + 100
        os.utime(self.dir / "labels" / (self.a + ".jsonl"), (later, later))
        os.utime(stamp, (later - 50, later - 50))
        for clip in self.ids[1:]:
            os.utime(self.dir / "labels" / (clip + ".jsonl"), (later - 80, later - 80))
        rep = status.report(self.dir, self.splits)
        self.assertEqual(rep["backup"]["label_files_changed_since"], 1)
        self.assertIsNotNone(rep["backup"]["last"])

    def test_builds_and_training_runs_are_listed(self):
        (self.dir / "datasets" / "v3").mkdir(parents=True)
        (self.dir / "train-runs" / "mcfrs-asr-1" / "frozen-s1").mkdir(parents=True)
        (self.dir / "train-runs" / "mcfrs-asr-1" / "bad.failed").mkdir(parents=True)
        rep = status.report(self.dir, self.splits)
        self.assertEqual(rep["builds"], ["v3"])
        self.assertEqual(rep["training_runs"], {"mcfrs-asr-1": ["bad.failed", "frozen-s1"]})

    def test_the_command_prints_counts_and_never_a_transcript(self):
        self.label_all()
        splits = self.root / "splits.json"
        splits.write_text(json.dumps(self.splits))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["status", "--corpus", str(self.dir), "--splits", str(splits)])
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("2026-12-03  test", out)
        self.assertIn("gold: train 3, dev 1, test 1", out)
        self.assertIn("backup: no stamp yet", out)
        self.assertNotIn("changed since", out)                 # without a stamp nothing is known about that
        self.assertNotIn("Engine", out)
        self.assertIn("measured", out)                         # it says when it was measured
