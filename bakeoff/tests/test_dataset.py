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


class TrainingShare(unittest.TestCase):
    """Fewer training calls on purpose, to see whether more calls help (ADR 0013)."""
    ITEMS = [{"clip": {"id": "g%02d" % n}, "label": {"tier": "gold"}} for n in range(8)] + \
            [{"clip": {"id": "s%03d" % n}, "label": {"tier": "silver"}} for n in range(100)]

    def ids(self, share, draw=1):
        return [i["clip"]["id"] for i in dataset.share_of(self.ITEMS, share, draw)]

    def test_gold_and_silver_are_cut_alike(self):
        got = self.ids(0.25)
        self.assertEqual((sum(i[0] == "g" for i in got), sum(i[0] == "s" for i in got)), (2, 25))
        self.assertEqual(got, sorted(got))

    def test_a_smaller_share_is_part_of_a_larger_one_of_the_same_draw(self):
        self.assertLess(set(self.ids(0.25)), set(self.ids(0.5)))

    def test_draws_differ_and_repeat(self):
        self.assertNotEqual(self.ids(0.5, 1), self.ids(0.5, 2))
        self.assertEqual(self.ids(0.5, 2), self.ids(0.5, 2))

    def test_the_whole_is_the_whole(self):
        self.assertEqual(len(self.ids(1)), 108)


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

    def test_a_gold_call_without_speech_trains_on_writing_nothing(self):
        self.gold(self.a, "", no_speech=True)
        self.gold(self.b, "", open_mic=True, no_speech=True)
        self.gold(self.c, "Turn left here.", open_mic=True)
        stats = self.build(gold_repeat=2, short_empties=True)
        self.assertEqual([(pathlib.Path(x["audio"]).stem, x["text"]) for x in self.lines("train.jsonl")],
                         [(self.a, "language English<asr_text>")] * 2 + [(self.b, "language English<asr_text>")] * 2
                         + [(self.c, "language English<asr_text>Turn left here.")] * 2)
        self.assertEqual(self.lines("train.nemo.jsonl")[0]["text"], "")
        self.assertNotIn("no speech", stats["excluded"])
        self.assertEqual(stats["splits"]["train"]["no_speech"], 2)

    def test_a_silver_call_without_speech_trains_when_its_checks_passed(self):
        for clip in (self.a, self.test_clip):
            labels.add_label(self.dir, clip, "", tier="silver", model="rule", checks=True, fields={"no_speech": True})
        stats = self.build(short_empties=True)
        self.assertEqual([x["text"] for x in self.lines("train.jsonl")], ["language English<asr_text>"])
        self.assertEqual((self.ids_in("test.jsonl"), stats["splits"]["test"]["calls_to_score"]), ([], 0))

    def test_a_call_without_speech_stays_out_when_held_out_a_guess_or_unsure(self):
        self.gold(self.test_clip, "", no_speech=True)
        self.gold(self.dev_clip, "", no_speech=True)
        labels.add_label(self.dir, self.a, "", tier="silver", model="opus", checks=False, fields={"no_speech": True})
        self.gold(self.b, "", no_speech=True, unsure=True)
        self.gold(self.c)
        stats = self.build()
        self.assertEqual((self.ids_in("train.jsonl"), self.ids_in("dev.jsonl"), self.ids_in("test.jsonl")), ([self.c], [], []))
        self.assertEqual(stats["excluded"], {"no speech": 2, "silver, checks failed": 1, "unsure": 1})
        self.assertEqual((stats["splits"]["dev"]["calls_to_score"], stats["splits"]["train"]["no_speech"]), (1, 0))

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
        self.gold(self.dev_clip, "", no_speech=True)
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
        self.assertEqual(names, ["dev.jsonl", "dev.manifest.json", "dev.nemo.jsonl", "splits.json",
                                 "stats.json", "test.jsonl", "test.manifest.json", "test.nemo.jsonl",
                                 "train.jsonl", "train.nemo.jsonl"])
        for name in names:
            self.assertEqual((self.out / name).read_bytes(), (other / name).read_bytes(), name)
        self.assertEqual(sorted(stats["sha256"]), [n for n in names if n != "stats.json"])

    def test_the_build_keeps_the_splits_it_was_made_with_for_the_scorer(self):
        self.label_all()
        self.build()
        self.assertEqual(dataset.load_splits(self.out / "splits.json"),
                         {"test": ["2026-12-03"], "dev": ["2026-12-04"]})

    def test_outputs_are_private(self):
        self.label_all()
        self.build()
        for p in self.out.iterdir():
            self.assertEqual(stat.S_IMODE(p.stat().st_mode) & 0o037, 0, p.name)


class HeldOutCalls(BuildCase):
    """ADR 0013 decision 4: every gold call on a held-out day is transcribed and scored."""

    def to_score(self, split):
        """The split's manifest, read the way the engine harness reads a corpus's."""
        folder = self.root / ("as-corpus-" + split)
        folder.mkdir(exist_ok=True)
        (folder / "manifest.json").write_bytes((self.out / (split + ".manifest.json")).read_bytes())
        return corpus.load_manifest(folder)

    def test_every_gold_call_on_a_held_out_day_is_listed_marked_or_not(self):
        self.gold(self.a)
        self.gold(self.test_clip, "Engine [?].")
        self.gold(self.dev_clip, "", no_speech=True)
        stats = self.build(audio_prefix="/d/")
        by_id = {c["id"]: c for c in corpus.load_manifest(self.dir)}
        self.assertEqual(self.to_score("test"), [by_id[self.test_clip]])       # the corpus's own entry,
        self.assertEqual(self.to_score("dev"), [by_id[self.dev_clip]])         # path relative to a corpus
        self.assertEqual(self.ids_in("test.jsonl"), [])          # the evaluation file: clean labels only
        self.assertEqual(self.ids_in("dev.jsonl"), [])
        self.assertEqual(stats["splits"]["test"]["calls_to_score"], 1)
        self.assertEqual(stats["splits"]["dev"]["calls_to_score"], 1)
        self.assertNotIn("calls_to_score", stats["splits"]["train"])

    def test_a_clean_gold_call_is_in_both_files(self):
        self.label_all()
        self.build()
        self.assertEqual([c["id"] for c in self.to_score("test")], [self.test_clip])
        self.assertEqual(self.ids_in("test.jsonl"), [self.test_clip])

    def test_silver_and_unlabeled_calls_are_not_listed_and_no_label_text_is(self):
        self.silver(self.test_clip)
        self.gold(self.dev_clip, "Engine 714, chest pain.")
        self.build()
        self.assertEqual(self.to_score("test"), [])
        self.assertNotIn("Engine", (self.out / "dev.manifest.json").read_text())

    def test_a_listed_call_without_its_audio_is_refused(self):
        self.gold(self.test_clip, "Engine [?].")
        (self.dir / "clips" / (self.test_clip + ".wav")).unlink()
        with self.assertRaisesRegex(dataset.DatasetError, "audio .* is missing"):
            self.build()


class ShortCallsWithoutSpeech(BuildCase):
    """ADR 0015 action 6 (finding R2): every training call under 8 s had an empty target, so
    length alone told the model to write nothing. Until the short-speech probe is read, a
    build leaves those calls out of training unless told to keep them."""

    def long_call(self, seconds=9.0):
        spool = self.root / "spool"
        add_transmission(spool, utc(2026, 12, 2, 16, 0, 0), TG, seconds)
        corpus.select(spool, self.dir, {TG})
        return next(c["id"] for c in corpus.load_manifest(self.dir) if c["id"] not in self.ids)

    def test_the_line_is_eight_seconds(self):
        self.assertEqual(dataset.SHORT_SECONDS, 8)

    def test_a_short_training_call_without_speech_is_left_out_and_counted(self):
        self.gold(self.a, "", no_speech=True)                            # 3 s, gold
        labels.add_label(self.dir, self.b, "", tier="silver", model="rule", checks=True, fields={"no_speech": True})
        self.gold(self.c, "Engine 714.")                                 # 5 s, with words: stays
        stats = self.build()
        self.assertEqual(self.ids_in("train.jsonl"), [self.c])
        self.assertEqual(stats["excluded"], {"short, without speech": 2, "unlabeled": 2})
        self.assertEqual((stats["splits"]["train"]["no_speech"], stats["options"]["short_empties"]), (0, False))

    def test_a_call_of_eight_seconds_or_more_without_speech_still_trains(self):
        long_one = self.long_call(8.0)
        self.gold(long_one, "", no_speech=True)
        self.gold(self.a, "", no_speech=True)
        stats = self.build()
        self.assertEqual(self.ids_in("train.jsonl"), [long_one])
        self.assertEqual(stats["splits"]["train"]["no_speech"], 1)

    def test_told_to_keep_them_the_build_does_and_says_so(self):
        self.gold(self.a, "", no_speech=True)
        stats = self.build(short_empties=True)
        self.assertEqual(self.ids_in("train.jsonl"), [self.a])
        self.assertNotIn("short, without speech", stats["excluded"])
        self.assertTrue(stats["options"]["short_empties"])

    def test_held_out_calls_are_not_touched_by_it(self):
        self.gold(self.dev_clip, "", no_speech=True)                     # 7 s on a dev day
        self.gold(self.a)
        stats = self.build()
        self.assertEqual(stats["excluded"].get("no speech"), 1)          # the usual reason, not the new one
        self.assertEqual(stats["splits"]["dev"]["calls_to_score"], 1)

    def test_the_command_keeps_them_only_when_asked(self):
        self.gold(self.a, "", no_speech=True)
        self.gold(self.c, "Engine 714.")
        splits = self.root / "splits.json"
        splits.write_text(json.dumps(self.splits))
        for flag, kept in (([], [self.c]), (["--short-empties"], [self.a, self.c])):
            out = self.dir / "datasets" / ("kept" if flag else "left")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = cli.main(["dataset", "--corpus", str(self.dir), "--splits", str(splits), "--out", str(out), *flag])
            self.assertEqual(rc, 0)
            self.assertEqual([pathlib.Path(x["audio"]).stem for x in self.lines("train.jsonl", out)], kept)


class DraftsThatFailedTheirChecks(BuildCase):
    """ADR 0015 section 4, arm L2: "every draft without a marker, plus gold". Asked for, a build
    also trains on silver whose checks failed, on training days only."""

    def failed(self, clip, text="Truck 708.", **fields):
        labels.add_label(self.dir, clip, text, tier="silver", model="opus", checks=False, fields=fields)

    def test_a_draft_that_failed_its_checks_trains_when_asked_and_is_counted(self):
        self.silver(self.a)
        self.failed(self.b)
        self.gold(self.c)
        stats = self.build(failed_drafts=True)
        self.assertEqual(self.ids_in("train.jsonl"), [self.a, self.b, self.c])
        self.assertNotIn("silver, checks failed", stats["excluded"])
        train = stats["splits"]["train"]
        self.assertEqual((train["tiers"], train["checks_failed"]), ({"gold": 1, "silver": 2}, 1))
        self.assertTrue(stats["options"]["failed_drafts"])

    def test_not_asked_it_stays_out_as_before(self):
        self.silver(self.a)
        self.failed(self.b)
        stats = self.build()
        self.assertEqual(self.ids_in("train.jsonl"), [self.a])
        self.assertEqual(stats["excluded"]["silver, checks failed"], 1)
        self.assertEqual((stats["splits"]["train"]["checks_failed"], stats["options"]["failed_drafts"]), (0, False))

    def test_one_with_the_guides_marker_or_marked_unsure_stays_out(self):
        self.failed(self.a, "Engine [?], Truck 708.")
        self.failed(self.b, unsure=True)
        self.failed(self.c)
        stats = self.build(failed_drafts=True)
        self.assertEqual(self.ids_in("train.jsonl"), [self.c])
        self.assertEqual(stats["excluded"], {"marker [?]": 1, "unsure": 1, "unlabeled": 2})

    def test_one_on_a_held_out_day_never_trains_and_is_never_scored(self):
        self.failed(self.a)
        self.failed(self.test_clip)
        self.failed(self.dev_clip)
        stats = self.build(failed_drafts=True)
        self.assertEqual(self.ids_in("train.jsonl"), [self.a])
        self.assertEqual((self.ids_in("dev.jsonl"), self.ids_in("test.jsonl")), ([], []))
        self.assertEqual(stats["excluded"]["silver on a held-out day"], 2)
        self.assertEqual((stats["splits"]["dev"]["calls_to_score"], stats["splits"]["test"]["calls_to_score"]), (0, 0))

    def test_the_other_training_rules_still_hold_for_it(self):
        self.failed(self.a, "", no_speech=True)                          # 3 s, without speech: short
        self.failed(self.b)                                              # 4 s
        self.failed(self.c)                                              # 5 s: over the limit below
        stats = self.build(failed_drafts=True, max_train_seconds=4.5)
        self.assertEqual(self.ids_in("train.jsonl"), [self.b])
        self.assertEqual(stats["excluded"], {"short, without speech": 1, "too long to train": 1, "unlabeled": 2})

    def test_it_is_refused_with_silver_left_out(self):
        self.gold(self.a)
        with self.assertRaises(dataset.DatasetError):
            self.build(silver=False, failed_drafts=True)
        self.assertFalse(self.out.exists())

    def test_the_command_takes_it(self):
        self.gold(self.a)
        self.failed(self.b)
        splits = self.root / "splits.json"
        splits.write_text(json.dumps(self.splits))
        for flags, code, kept in (([], 0, [self.a]), (["--failed-drafts"], 0, [self.a, self.b]),
                                  (["--failed-drafts", "--no-silver"], 2, None)):
            out = self.dir / "datasets" / ("b%d" % len(flags))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = cli.main(["dataset", "--corpus", str(self.dir), "--splits", str(splits), "--out", str(out), *flags])
            self.assertEqual(rc, code, flags)
            if kept is None:
                self.assertFalse(out.exists())
            else:
                self.assertEqual([pathlib.Path(x["audio"]).stem for x in self.lines("train.jsonl", out)], kept)


class TrainingOptions(BuildCase):
    """ADR 0013 decision 11."""

    def test_calls_over_the_limit_are_left_out_of_training_only(self):
        self.label_all()
        stats = self.build(max_train_seconds=5.5)
        self.assertEqual(self.ids_in("train.jsonl"), [self.a, self.b, self.c])
        other = self.dir / "datasets" / "short"
        stats = self.build(out=other, max_train_seconds=3.5)
        self.assertEqual([pathlib.Path(x["audio"]).stem for x in self.lines("train.jsonl", other)], [self.a])
        self.assertEqual(len(self.lines("test.jsonl", other)), 1)       # 6 s, still evaluated
        self.assertEqual(len(self.lines("dev.jsonl", other)), 1)
        self.assertEqual(stats["excluded"]["too long to train"], 2)
        self.assertEqual(stats["options"]["max_train_seconds"], 3.5)

    def test_the_limit_is_sixty_seconds_unless_stated(self):
        self.gold(self.a)
        self.assertEqual(dataset.MAX_TRAIN_SECONDS, 60)
        self.assertEqual(self.build()["options"],
                         {"max_train_seconds": 60, "gold_repeat": 1, "silver": True, "gold": True, "failed_drafts": False,
                          "train_share": 1, "share_draw": 1, "short_empties": False})

    def test_gold_can_be_written_more_often_than_silver_in_training_only(self):
        self.gold(self.a)
        self.silver(self.b)
        self.gold(self.dev_clip)
        stats = self.build(gold_repeat=3)
        self.assertEqual(self.ids_in("train.jsonl"), [self.a, self.a, self.a, self.b])
        self.assertEqual(len(self.lines("train.nemo.jsonl")), 4)
        self.assertEqual(self.ids_in("dev.jsonl"), [self.dev_clip])
        train = stats["splits"]["train"]
        self.assertEqual((train["clips"], train["lines"], train["tiers"]), (2, 4, {"gold": 1, "silver": 1}))
        self.assertAlmostEqual(train["seconds"], 7.0)                   # each clip's audio once

    def test_a_build_can_leave_silver_out(self):
        self.gold(self.a)
        self.silver(self.b)
        stats = self.build(silver=False)
        self.assertEqual(self.ids_in("train.jsonl"), [self.a])
        self.assertEqual(stats["excluded"]["silver, left out of this build"], 1)

    def test_a_build_can_leave_gold_out_of_training_and_the_held_out_sets_stay_as_they_are(self):
        # Frank, 2026-12-21: a silver-only arm, to say what the human-corrected labels add.
        self.gold(self.a)
        self.silver(self.b)
        self.silver(self.c, checks=False)
        self.gold(self.test_clip)
        self.gold(self.dev_clip)
        whole = self.build()
        other = self.dir / "datasets" / "silver-only"
        stats = self.build(out=other, gold=False)
        self.assertEqual([pathlib.Path(x["audio"]).stem for x in self.lines("train.jsonl", other)], [self.b])
        self.assertEqual(stats["excluded"]["gold, left out of this build"], 1)
        self.assertEqual(stats["excluded"]["silver, checks failed"], 1)        # every other rule still holds
        self.assertEqual(stats["splits"]["train"]["tiers"], {"silver": 1})
        self.assertEqual((stats["options"]["gold"], whole["options"]["gold"]), (False, True))
        for held in ("dev.jsonl", "dev.manifest.json", "test.jsonl", "test.manifest.json", "splits.json"):
            self.assertEqual(stats["sha256"][held], whole["sha256"][held], held)   # the calls it is scored on are the same
        self.assertEqual(stats["splits"]["dev"]["calls_to_score"], whole["splits"]["dev"]["calls_to_score"])

    def test_a_build_without_gold_and_without_silver_is_refused(self):
        self.gold(self.a)
        with self.assertRaisesRegex(dataset.DatasetError, "nothing"):
            self.build(gold=False, silver=False)
        self.assertFalse(self.out.exists())

    def test_the_command_takes_no_gold(self):
        self.gold(self.a)
        self.silver(self.b)
        splits = self.root / "splits.json"
        splits.write_text(json.dumps(self.splits))
        for flags, code, kept in ((["--no-gold"], 0, [self.b]), (["--no-gold", "--no-silver"], 2, None)):
            out = self.dir / "datasets" / ("g%d" % len(flags))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = cli.main(["dataset", "--corpus", str(self.dir), "--splits", str(splits), "--out", str(out), *flags])
            self.assertEqual(rc, code, flags)
            if kept is None:
                self.assertFalse(out.exists())
            else:
                self.assertEqual([pathlib.Path(x["audio"]).stem for x in self.lines("train.jsonl", out)], kept)

    def test_a_share_cuts_training_only_and_is_counted(self):
        self.label_all()
        stats = self.build(train_share=0.5)
        self.assertEqual(len(self.ids_in("train.jsonl")), 2)
        self.assertEqual((self.ids_in("dev.jsonl"), self.ids_in("test.jsonl")), ([self.dev_clip], [self.test_clip]))
        self.assertEqual(stats["excluded"], {"outside the training share": 1})

    def test_a_share_that_is_not_one_is_refused(self):
        self.label_all()
        for bad in ({"train_share": 0}, {"train_share": 1.5}, {"train_share": float("nan")}, {"share_draw": 0}):
            with self.assertRaises(dataset.DatasetError):
                self.build(**bad)
        self.assertFalse(self.out.exists())

    def test_a_repeat_below_one_or_a_limit_of_nothing_is_refused(self):
        self.gold(self.a)
        for kw in ({"gold_repeat": 0}, {"gold_repeat": 1.5}, {"max_train_seconds": 0}):
            with self.assertRaises(dataset.DatasetError, msg=kw):
                self.build(**kw)

    def test_the_leak_count_ignores_the_time_a_dispatch_ends_with_and_covers_dev(self):
        self.gold(self.a, "Engine 714, box area 14, 1432.")
        self.gold(self.b, "Engine 715, 0101")
        self.gold(self.c, "Engine 716, 0102")
        self.gold(self.test_clip, "Engine 714, box area 14, 0915")
        self.gold(self.dev_clip, "engine 715, 2210.")
        stats = self.build()
        self.assertEqual(stats["train_texts_also_in_test"], 1)
        self.assertEqual(stats["train_texts_also_in_dev"], 1)


class DaysHeldOutAhead(BuildCase):
    """ADR 0015 action 19: a week not recorded yet is named as test now, so nothing can use it
    before the final model is frozen. Such a day has no clips, and the build goes on."""

    def test_a_held_out_day_after_the_newest_call_is_allowed_and_said(self):
        self.label_all()
        self.splits = {"test": ["2026-12-03", "2027-01-22", "2027-01-23"], "dev": ["2026-12-04"]}
        stats = self.build()
        self.assertEqual(stats["days_not_recorded_yet"], ["2027-01-22", "2027-01-23"])
        self.assertEqual(stats["days"]["test"], ["2026-12-03", "2027-01-22", "2027-01-23"])
        self.assertEqual(self.ids_in("test.jsonl"), [self.test_clip])
        self.assertEqual(dataset.load_splits(self.out / "splits.json")["test"], ["2026-12-03", "2027-01-22", "2027-01-23"])

    def test_a_sealed_day_may_have_no_clips_even_after_later_days_are_recorded(self):
        # from 2027-01-22 on `select` keeps the sealed week out, while later days come in
        self.label_all()
        self.splits = {"test": ["2026-12-01", "2026-12-03"], "dev": ["2026-12-04"]}
        with self.assertRaisesRegex(dataset.DatasetError, "2026-12-01"):
            self.build()
        stats = self.build(sealed=["2026-12-01"])
        self.assertEqual((stats["days_sealed"], stats["days_not_recorded_yet"]), (["2026-12-01"], []))
        self.assertEqual(self.ids_in("test.jsonl"), [self.test_clip])

    def test_a_sealed_day_that_has_clips_is_refused(self):
        # its calls should never have reached the corpus: say so rather than build on them
        self.label_all()
        with self.assertRaisesRegex(dataset.DatasetError, "sealed"):
            self.build(sealed=["2026-12-03"])
        self.assertFalse(self.out.exists())

    def test_the_command_reads_the_repos_sealed_days(self):
        self.label_all()
        splits = self.root / "splits.json"
        splits.write_text(json.dumps({"test": ["2026-12-03", "2027-01-22"], "dev": ["2026-12-04"]}))
        with contextlib.redirect_stdout(io.StringIO()):
            rc = cli.main(["dataset", "--corpus", str(self.dir), "--splits", str(splits), "--out", str(self.out)])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads((self.out / "stats.json").read_text())["days_sealed"], ["2027-01-22"])

    def test_with_every_day_recorded_none_is_listed(self):
        self.label_all()
        self.assertEqual(self.build()["days_not_recorded_yet"], [])

    def test_the_repos_splits_file_holds_the_last_full_week_of_collecting_as_test(self):
        splits = dataset.load_splits(pathlib.Path(__file__).resolve().parents[2] / "config" / "splits.json")
        week = ["2027-01-%02d" % d for d in range(22, 29)]
        self.assertEqual([d for d in splits["test"] if d >= "2027"], week)
        self.assertFalse([d for d in splits["dev"] if d >= "2027"])


class Refused(BuildCase):
    def assertRefused(self, pattern, **kw):
        with self.assertRaisesRegex(dataset.DatasetError, pattern):
            self.build(**kw)
        self.assertFalse(self.out.exists())

    def test_a_split_day_with_no_clips(self):
        self.label_all()
        self.splits = {"test": ["2026-12-30"], "dev": ["2026-12-04"]}
        self.assertRefused("2026-12-30")

    def test_a_split_day_before_the_newest_call_with_no_clips(self):
        self.label_all()
        self.splits = {"test": ["2026-12-01", "2026-12-03"], "dev": ["2026-12-04"]}
        self.assertRefused("2026-12-01")

    def test_a_split_whose_only_days_are_still_ahead(self):
        self.label_all()
        self.splits = {"test": ["2026-12-03"], "dev": ["2027-01-22"]}
        self.assertRefused("2027-01-22")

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

    def test_dataset_command_takes_the_training_options(self):
        self.gold(self.a)
        self.gold(self.c)
        self.silver(self.b)
        splits = self.root / "splits.json"
        splits.write_text(json.dumps(self.splits))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["dataset", "--corpus", str(self.dir), "--splits", str(splits), "--out", str(self.out),
                           "--gold-repeat", "2", "--no-silver", "--max-train-seconds", "3.5"])
        self.assertEqual(rc, 0)
        self.assertEqual(self.ids_in("train.jsonl"), [self.a, self.a])
        self.assertIn("train 1 clips, 2 lines", buf.getvalue())
        self.assertIn("training texts also in dev: 0", buf.getvalue())
        self.assertIn("to score: dev 0, test 0", buf.getvalue())

    def test_dataset_command_takes_a_share_of_the_training_calls(self):
        self.label_all()
        splits = self.root / "splits.json"
        splits.write_text(json.dumps(self.splits))
        with contextlib.redirect_stdout(io.StringIO()):
            rc = cli.main(["dataset", "--corpus", str(self.dir), "--splits", str(splits), "--out", str(self.out),
                           "--train-share", "0.67", "--share-draw", "2"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.ids_in("train.jsonl")), 2)
        options = json.loads((self.out / "stats.json").read_text())["options"]
        self.assertEqual((options["train_share"], options["share_draw"]), (0.67, 2))

    def fold(self, day, *more):
        splits = self.root / "splits.json"
        splits.write_text(json.dumps(self.splits))                  # test 2026-12-03, dev 2026-12-04
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return cli.main(["dataset", "--corpus", str(self.dir), "--splits", str(splits), "--out", str(self.out),
                             "--fold-day", day, *more])

    def test_a_fold_holds_out_one_day_and_always_the_test_days(self):
        self.label_all()
        self.assertEqual(self.fold("2026-12-02"), 0)
        self.assertEqual(dataset.load_splits(self.out / "splits.json"), {"test": ["2026-12-03"], "dev": ["2026-12-02"]})
        self.assertEqual(self.ids_in("dev.jsonl"), [self.a, self.b, self.c])
        self.assertEqual(self.ids_in("train.jsonl"), [self.dev_clip])       # the usual dev day trains in this fold
        self.assertEqual(self.ids_in("test.jsonl"), [self.test_clip])

    def test_a_fold_on_a_test_day_or_a_day_that_is_not_a_date_is_refused(self):
        self.label_all()
        self.assertEqual(self.fold("2026-12-03"), 2)
        self.assertEqual(self.fold("tuesday"), 2)
        self.assertFalse(self.out.exists())

    def test_bad_splits_file_exits_2(self):
        splits = self.root / "splits.json"
        splits.write_text("{not json")
        with contextlib.redirect_stderr(io.StringIO()):
            rc = cli.main(["dataset", "--corpus", str(self.dir), "--splits", str(splits), "--out", str(self.out)])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
