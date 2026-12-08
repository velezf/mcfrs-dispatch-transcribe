"""The dataset build (ADR 0009 decisions 4 and 7): label records in, Qwen JSONL and NeMo
manifests out, split by shift day. Labels here are invented, never real calls."""
import contextlib
import io
import json
import pathlib
import stat
import subprocess
import tempfile
import unittest

from bakeoff import cli, corpus, dataset, labels
from bakeoff.tests.helpers import add_transmission, utc

TG = 4005     # invented for the test; real IDs: mcfrs-scanner/config/mcfrs.tsv


class ShiftDay(unittest.TestCase):
    def test_a_shift_day_runs_0700_to_0700_eastern_and_takes_its_starting_date(self):
        self.assertEqual(dataset.shift_day("2026-12-03T11:59:59.000Z"), "2026-12-02")   # 06:59 EST
        self.assertEqual(dataset.shift_day("2026-12-03T12:00:00.000Z"), "2026-12-03")   # 07:00 EST
        self.assertEqual(dataset.shift_day("2026-12-04T04:30:00.000Z"), "2026-12-03")   # 23:30 EST

    def test_daylight_time_moves_the_boundary_with_the_clock(self):
        self.assertEqual(dataset.shift_day("2026-07-01T10:59:00.000Z"), "2026-06-30")   # 06:59 EDT
        self.assertEqual(dataset.shift_day("2026-07-01T11:00:00.000Z"), "2026-07-01")   # 07:00 EDT

    def test_bands_are_day_0700_to_1900_and_night(self):
        self.assertEqual(dataset.band("2026-12-03T12:00:00.000Z"), "day")       # 07:00
        self.assertEqual(dataset.band("2026-12-03T23:59:00.000Z"), "day")       # 18:59
        self.assertEqual(dataset.band("2026-12-04T00:00:00.000Z"), "night")     # 19:00
        self.assertEqual(dataset.band("2026-12-04T11:59:00.000Z"), "night")     # 06:59


class BuildCase(unittest.TestCase):
    """A corpus of five clips on three shift days: Dec 2 (train), Dec 3 (test), Dec 4 (dev)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.dir = self.root / "corpus"
        spool = self.root / "spool"
        spool.mkdir()
        for start, seconds in ((utc(2026, 12, 2, 15, 0, 0), 3.0),     # Dec 2 10:00 EST, day
                               (utc(2026, 12, 3, 3, 0, 0), 4.0),      # Dec 2 22:00 EST, night
                               (utc(2026, 12, 3, 11, 0, 0), 5.0),     # Dec 3 06:00 EST: still Dec 2
                               (utc(2026, 12, 3, 15, 0, 0), 6.0),     # Dec 3 10:00 EST
                               (utc(2026, 12, 4, 15, 0, 0), 7.0)):    # Dec 4 10:00 EST
            add_transmission(spool, start, TG, seconds)
        corpus.select(spool, self.dir, {TG})
        self.ids = [c["id"] for c in corpus.load_manifest(self.dir)]
        self.a, self.b, self.c, self.test_clip, self.dev_clip = self.ids
        self.splits = {"test": ["2026-12-03"], "dev": ["2026-12-04"]}
        self.out = self.dir / "datasets" / "v1"

    def tearDown(self):
        self._tmp.cleanup()

    def gold(self, clip, text="Engine 714, chest pain.", **fields):
        labels.add_label(self.dir, clip, text, tier="gold", by="frank", fields=fields)

    def silver(self, clip, text="Truck 708.", checks=True):
        labels.add_label(self.dir, clip, text, tier="silver", model="opus", checks=checks)

    def label_all(self):
        for n, clip in enumerate(self.ids):
            self.gold(clip, "Engine %d." % (701 + n))

    def build(self, out=None, **kw):
        return dataset.build(self.dir, self.splits, out or self.out, **kw)

    def lines(self, name, out=None):
        return [json.loads(x) for x in ((out or self.out) / name).read_text().splitlines()]

    def ids_in(self, name):
        return [pathlib.Path(x["audio"]).stem for x in self.lines(name)]


class Build(BuildCase):
    def test_gold_goes_to_the_split_of_its_shift_day(self):
        self.label_all()
        self.build()
        self.assertEqual(self.ids_in("train.jsonl"), [self.a, self.b, self.c])
        self.assertEqual(self.ids_in("test.jsonl"), [self.test_clip])
        self.assertEqual(self.ids_in("dev.jsonl"), [self.dev_clip])

    def test_qwen_lines_carry_the_label_exactly_after_the_language_tag(self):
        self.gold(self.a, "1204 Example Road, chest pain, ALS 1, Paramedic Engine 714, 7 Alpha 1, 1432.")
        self.build()
        self.assertEqual(self.lines("train.jsonl"), [{
            "audio": "clips/%s.wav" % self.a,
            "text": "language English<asr_text>1204 Example Road, chest pain, ALS 1, "
                    "Paramedic Engine 714, 7 Alpha 1, 1432."}])

    def test_nemo_manifest_has_path_duration_and_text(self):
        self.gold(self.a, "Engine 714.")
        self.build()
        self.assertEqual(self.lines("train.nemo.jsonl"),
                         [{"audio_filepath": "clips/%s.wav" % self.a, "duration": 3.0, "text": "Engine 714."}])

    def test_audio_prefix_is_put_before_every_path(self):
        self.gold(self.a)
        self.build(audio_prefix="/data/corpus/")
        self.assertEqual(self.lines("train.jsonl")[0]["audio"], "/data/corpus/clips/%s.wav" % self.a)
        self.assertEqual(self.lines("train.nemo.jsonl")[0]["audio_filepath"], "/data/corpus/clips/%s.wav" % self.a)

    def test_the_label_in_force_is_used(self):
        self.gold(self.a, "Engine 741.")
        self.gold(self.a, "Engine 714.")
        self.build()
        self.assertEqual(self.lines("train.nemo.jsonl")[0]["text"], "Engine 714.")

    def test_a_dispatch_marked_incomplete_is_still_trained_on(self):
        self.gold(self.ids[0], "Engine 714, box area 14.", incomplete=True)
        stats = self.build()
        self.assertEqual(sum(stats["splits"][s]["clips"] for s in dataset.SPLITS), 1)
        self.assertEqual(stats["excluded"].get("unlabeled"), len(self.ids) - 1)

    def test_silver_trains_only_with_passed_checks_and_never_from_a_held_out_day(self):
        self.silver(self.a)
        self.silver(self.b, checks=False)
        self.silver(self.test_clip)
        self.silver(self.dev_clip)
        stats = self.build()
        self.assertEqual(self.ids_in("train.jsonl"), [self.a])
        self.assertEqual(self.ids_in("test.jsonl"), [])
        self.assertEqual(self.ids_in("dev.jsonl"), [])
        self.assertEqual(stats["excluded"]["silver, checks failed"], 1)
        self.assertEqual(stats["excluded"]["silver on a held-out day"], 2)

    def test_labels_that_cannot_be_trained_on_are_left_out_and_counted(self):
        self.gold(self.a, "Engine [?], Truck 708.", quality="poor")
        self.gold(self.b, "", no_speech=True)
        self.gold(self.c, "Engine 714.", unsure=True)
        self.gold(self.test_clip, "Engine [?].")
        stats = self.build()
        for name in ("train.jsonl", "test.jsonl", "dev.jsonl"):
            self.assertEqual(self.ids_in(name), [])
        self.assertEqual(stats["excluded"], {"unlabeled": 1, "marker [?]": 2, "no speech": 1, "unsure": 1})

    def test_duplicate_audio_is_kept_once_and_the_held_out_copy_wins(self):
        spool = self.root / "spool"
        add_transmission(spool, utc(2026, 12, 2, 16, 0, 0), TG, 6.0)     # same bytes as the test clip
        corpus.select(spool, self.dir, {TG})
        twin = "20261202T160000000Z_%d" % TG
        self.gold(twin, "Engine 714.")
        self.gold(self.test_clip, "Engine 714.")
        stats = self.build()
        self.assertEqual(self.ids_in("train.jsonl"), [])
        self.assertEqual(self.ids_in("test.jsonl"), [self.test_clip])
        self.assertEqual(stats["excluded"]["duplicate audio"], 1)

    def test_stats_count_clips_hours_tiers_shift_days_and_bands(self):
        self.label_all()
        self.silver(self.a)                     # gold still in force
        stats = self.build()
        train = stats["splits"]["train"]
        self.assertEqual(train["clips"], 3)
        self.assertAlmostEqual(train["seconds"], 12.0)
        self.assertEqual(train["tiers"], {"gold": 3})
        self.assertEqual(train["shift_days"], {"2026-12-02": 3})
        self.assertEqual(train["bands"], {"day": 1, "night": 2})
        self.assertEqual(stats["splits"]["test"]["shift_days"], {"2026-12-03": 1})
        self.assertEqual(stats["style"], labels.STYLE_VERSION)
        self.assertEqual(stats["shift_start_hour"], dataset.SHIFT_START_HOUR)
        self.assertEqual(stats["days"], {"test": ["2026-12-03"], "dev": ["2026-12-04"]})
        self.assertEqual(json.loads((self.out / "stats.json").read_text()), stats)

    def test_stats_report_training_text_that_also_appears_in_test(self):
        self.gold(self.a, "Engine 714.")
        self.gold(self.b, "Engine 715.")
        self.gold(self.test_clip, "Engine 714.")
        self.assertEqual(self.build()["train_texts_also_in_test"], 1)

    def test_the_same_inputs_give_the_same_bytes(self):
        self.label_all()
        self.build()
        manifest = json.loads((self.dir / "manifest.json").read_text())
        manifest["clips"].reverse()                                    # order must not matter
        (self.dir / "manifest.json").write_text(json.dumps(manifest))
        other = self.dir / "datasets" / "again"
        stats = self.build(out=other)
        names = sorted(p.name for p in self.out.iterdir())
        self.assertEqual(names, ["dev.jsonl", "dev.nemo.jsonl", "stats.json", "test.jsonl",
                                 "test.nemo.jsonl", "train.jsonl", "train.nemo.jsonl"])
        for name in names:
            self.assertEqual((self.out / name).read_bytes(), (other / name).read_bytes(), name)
        self.assertEqual(sorted(stats["sha256"]), [n for n in names if n != "stats.json"])

    def test_outputs_are_private(self):
        self.label_all()
        self.build()
        for p in self.out.iterdir():
            self.assertEqual(stat.S_IMODE(p.stat().st_mode) & 0o037, 0, p.name)


class Refused(BuildCase):
    def assertRefused(self, pattern, **kw):
        with self.assertRaisesRegex(dataset.DatasetError, pattern):
            self.build(**kw)
        self.assertFalse(self.out.exists())

    def test_a_split_day_with_no_clips(self):
        self.label_all()
        self.splits = {"test": ["2026-12-30"], "dev": ["2026-12-04"]}
        self.assertRefused("2026-12-30")

    def test_a_day_in_both_test_and_dev(self):
        self.label_all()
        self.splits = {"test": ["2026-12-03"], "dev": ["2026-12-03"]}
        self.assertRefused("2026-12-03")

    def test_splits_that_are_not_dates_or_have_other_keys(self):
        self.label_all()
        for bad in ({"test": ["Dec 3"], "dev": []}, {"test": ["2026-12-03"]},
                    {"test": ["2026-12-03"], "dev": [], "train": []}, {"test": "2026-12-03", "dev": []}):
            self.splits = bad
            self.assertRefused("splits")

    def test_a_label_in_another_style_version(self):
        self.gold(self.a)
        path = self.dir / "labels" / (self.a + ".jsonl")
        path.write_text(path.read_text().replace('"style": %d' % labels.STYLE_VERSION, '"style": 0'))
        self.assertRefused("style")

    def test_a_labeled_clip_without_its_audio(self):
        self.gold(self.a)
        (self.dir / "clips" / (self.a + ".wav")).unlink()
        self.assertRefused(self.a)

    def test_an_output_folder_that_already_exists(self):
        self.label_all()
        self.build()
        with self.assertRaisesRegex(dataset.DatasetError, "exists"):
            self.build()

    def test_an_output_git_could_commit(self):
        self.label_all()
        repo = self.root / "repo"
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        with self.assertRaises(corpus.PrivacyError):
            self.build(out=repo / "datasets")


class Cli(BuildCase):
    def test_dataset_command_builds_and_prints_counts_only(self):
        self.label_all()
        splits = self.root / "splits.json"
        splits.write_text(json.dumps(self.splits))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["dataset", "--corpus", str(self.dir), "--splits", str(splits), "--out", str(self.out)])
        self.assertEqual(rc, 0)
        self.assertIn("train 3", buf.getvalue())
        self.assertIn("test 1", buf.getvalue())
        self.assertNotIn("Engine", buf.getvalue())
        self.assertEqual(self.ids_in("test.jsonl"), [self.test_clip])

    def test_bad_splits_file_exits_2(self):
        splits = self.root / "splits.json"
        splits.write_text("{not json")
        with contextlib.redirect_stderr(io.StringIO()):
            rc = cli.main(["dataset", "--corpus", str(self.dir), "--splits", str(splits), "--out", str(self.out)])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
