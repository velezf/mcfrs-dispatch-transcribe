"""The stage-0 probes (ADR 0013 decision 12; ADR 0015 action 14): the side corpora they
are transcribed from, and the counts read back. Generated audio and invented label texts
throughout; a unit number 799 is on no roster.
"""
import contextlib
import io
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from unittest import mock

from bakeoff import corpus, engines, labels, probes
from bakeoff.tests.helpers import add_transmission, utc

DISPATCH = 4005
FULL = "Medic 799, Paramedic Engine 799, respond to 100 Main Street, cross of Oak Lane, box area 9912, 1432"
HALF = "Medic 799, Paramedic Engine 799, respond to 100 Main Street"


def frames(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes(), w.getframerate(), w.readframes(w.getnframes())


class ProbeCase(unittest.TestCase):
    """A label corpus of five calls: two long dispatches, a long call without speech, a
    short call without speech and a short call with words."""

    SECONDS = (20.0, 12.0, 10.0, 2.0, 4.0)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)
        spool, self.corpus = self.root / "spool", self.root / "label"
        for n, seconds in enumerate(self.SECONDS):
            add_transmission(spool, utc(2026, 12, 4, 15, n, 0), DISPATCH, seconds, tag="Test Disp")
        self.ids = [c["id"] for c in corpus.select(spool, self.corpus, {DISPATCH}).selected]
        self.long1, self.long2, self.silent, self.short_silent, self.short_words = self.ids
        labels.add_label(self.corpus, self.long1, FULL, "gold", {"quality": "clear"}, by="test")
        labels.add_label(self.corpus, self.long2, FULL.replace("1432", "1440"), "gold", {"quality": "clear"}, by="test")
        labels.add_label(self.corpus, self.silent, "", "gold", {"no_speech": True}, by="test")
        labels.add_label(self.corpus, self.short_silent, "", "gold", {"no_speech": True}, by="test")
        labels.add_label(self.corpus, self.short_words, "Medic 799, copy", "gold", {"quality": "clear"}, by="test")

    def run_folder(self, texts, name="run"):
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        for clip, text in texts.items():
            (folder / (clip + ".txt")).write_text(text + "\n")
        return folder

    def manifest_of(self, ids, name="some.manifest.json"):
        path = self.root / name
        clips = [c for c in corpus.load_manifest(self.corpus) if c["id"] in ids]
        path.write_text(json.dumps({"format": 1, "clips": clips}))
        return path


class TestShortSet(unittest.TestCase):
    """ADR 0015 action 5: 40 short dev clips with words, corrected by ear. Which short calls hold
    words is not known before they are heard, so the draw is an order over every short call of the
    dev days, and the set is the first 40 in it that a person found words in."""

    SPLITS = {"dev": ["2026-12-04", "2026-12-09"], "test": ["2026-12-06"]}

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)
        self.spool, self.label, self.short = self.root / "spool", self.root / "label", self.root / "short"
        for day in (4, 9):                                              # two dev days: six short calls and a long one each
            for n in range(6):
                add_transmission(self.spool, utc(2026, 12, day, 15, n, 0), DISPATCH, 3.0 + n / 2, tag="Test Disp")
            add_transmission(self.spool, utc(2026, 12, day, 16, 0, 0), DISPATCH, 20.0, tag="Test Disp")
        add_transmission(self.spool, utc(2026, 12, 4, 17, 0, 0), DISPATCH, 1.0, tag="Test Disp")         # under 2 s: in no corpus
        for n in range(3):
            add_transmission(self.spool, utc(2026, 12, 5, 15, n, 0), DISPATCH, 4.0, tag="Test Disp")     # a training day
            add_transmission(self.spool, utc(2026, 12, 6, 15, n, 0), DISPATCH, 4.0, tag="Test Disp")     # a test day
        self.select()
        corpus.select(self.spool, self.short, {DISPATCH}, min_s=2, max_s=8)
        self.splits = self.root / "splits.json"
        self.splits.write_text(json.dumps(self.SPLITS))
        self.split_of = {day: name for name, days in self.SPLITS.items() for day in days}
        self.list = self.label / "short-speech.txt"

    def select(self):
        corpus.select(self.spool, self.label, {DISPATCH}, min_s=8)       # as a labeling update does: the manifest anew

    def ids(self, folder):
        return [c["id"] for c in corpus.load_manifest(folder)]

    def drawn(self):
        return probes.draw_short(corpus.load_manifest(self.short), self.split_of)

    def bring(self, ids, **kw):
        return probes.bring_short(self.label, self.short, ids, **kw)

    def hear(self, clip, text):
        labels.add_label(self.label, clip, text, "gold", {"quality": "clear"} if text else {"no_speech": True}, by="test")

    def test_the_draw_is_every_short_call_of_the_dev_days_once_in_an_order_of_its_own(self):
        ids = self.drawn()
        dev = [c["id"] for c in corpus.load_manifest(self.short) if c["start"][:10] in ("2026-12-04", "2026-12-09")]
        self.assertEqual(sorted(ids), sorted(dev))
        self.assertEqual(len(ids), 12)
        self.assertNotEqual(ids, sorted(ids))                           # not the order of the day
        self.assertEqual(ids, self.drawn())                             # the same on any machine

    def test_the_draw_takes_turns_across_the_dev_days(self):
        days = [i[:8] for i in self.drawn()]
        for n in range(2, 13, 2):
            self.assertEqual(days[:n].count("20261204"), n // 2, days[:n])

    def test_no_engine_and_no_label_has_a_say_in_the_draw(self):
        before = self.drawn()
        self.hear(before[3], "Medic 799, copy")
        (self.short / "runs" / "an-engine").mkdir(parents=True)
        (self.short / "runs" / "an-engine" / (before[0] + ".txt")).write_text("Hello, how are you doing today?\n")
        self.assertEqual(self.drawn(), before)

    def test_a_corpus_without_a_short_call_on_a_dev_day_is_refused(self):
        with self.assertRaisesRegex(probes.ProbeError, "no short call"):
            probes.draw_short(corpus.load_manifest(self.short), {"2027-01-01": "dev"})
        with self.assertRaisesRegex(probes.ProbeError, "no short call"):
            probes.draw_short(corpus.load_manifest(self.label), self.split_of)       # only calls of 8 s or more

    def test_bring_puts_the_first_calls_of_the_draw_on_the_page_with_their_audio_and_nothing_else(self):
        ids, long = self.drawn(), self.ids(self.label)
        counts = self.bring(ids, open_=4)
        now = corpus.load_manifest(self.label)
        self.assertEqual(sorted(c["id"] for c in now), sorted(long + ids[:4]))
        self.assertEqual([c["id"] for c in now], [c["id"] for c in sorted(now, key=lambda c: (c["start"], c["id"]))])
        for clip in ids[:4]:
            entry = next(c for c in now if c["id"] == clip)
            self.assertEqual(frames(self.label / entry["wav"]), frames(self.short / entry["wav"]))
            self.assertIsNone(labels.current(self.label, clip))         # heard by ear: no draft
            self.assertEqual(labels.transcripts(self.label, clip), {})  # and no engine's transcript beside it
        self.assertEqual((counts["open"], counts["brought"], counts["heard"], counts["with_words"]), (4, 4, 0, 0))
        self.assertFalse(counts["complete"])

    def engines(self, ids, names=("one", "two")):
        for name in names:
            folder = self.short / "runs" / name
            folder.mkdir(parents=True, exist_ok=True)
            for clip in ids:
                (folder / (clip + ".txt")).write_text("%s heard %s\n" % (name, clip))

    def test_with_transcripts_each_engines_transcript_of_a_waiting_call_comes_along_for_the_merge(self):
        # Frank, 2026-12-21: these calls are drafted like any held-out call, no longer typed from the audio alone.
        ids = self.drawn()
        self.engines(ids)
        counts = self.bring(ids, open_=4, transcripts=True)
        for name in ("one", "two"):
            for clip in ids[:4]:
                self.assertEqual((self.label / "runs" / name / (clip + ".txt")).read_text(), "%s heard %s\n" % (name, clip))
            self.assertFalse((self.label / "runs" / name / (ids[4] + ".txt")).exists())      # not waiting yet
        self.assertEqual(counts["transcripts"], 8)
        for clip in ids[:4]:
            self.assertIsNone(labels.current(self.label, clip))         # the draft is the merge's to write, not bring's
        self.assertEqual(self.bring(ids, open_=4, transcripts=True)["transcripts"], 0)       # run twice, done once

    def test_with_transcripts_a_call_an_engine_did_not_transcribe_brings_what_there_is(self):
        ids = self.drawn()
        self.engines(ids[1:], names=("one",))
        self.engines(ids, names=("two",))
        counts = self.bring(ids, open_=2, transcripts=True)
        self.assertEqual(counts["transcripts"], 3)
        self.assertFalse((self.label / "runs" / "one" / (ids[0] + ".txt")).exists())

    def test_without_it_no_transcript_comes_and_a_short_corpus_without_runs_is_no_error(self):
        ids = self.drawn()
        self.assertEqual(self.bring(ids, open_=2, transcripts=True)["transcripts"], 0)       # no runs folder at all
        self.engines(ids)
        self.assertEqual(self.bring(ids, open_=4)["transcripts"], 0)
        self.assertFalse((self.label / "runs").exists())

    def test_as_calls_are_heard_the_next_ones_come_and_the_heard_ones_stay(self):
        ids = self.drawn()
        self.bring(ids, open_=4)
        self.hear(ids[0], "Medic 799, copy")
        self.hear(ids[1], "")
        self.hear(ids[3], "Engine 799, responding")
        counts = self.bring(ids, open_=4)
        self.assertEqual(sorted(set(self.ids(self.label)) & set(ids)), sorted(ids[:7]))       # 3 heard, 4 open
        self.assertEqual((counts["heard"], counts["with_words"], counts["without"], counts["open"], counts["brought"]),
                         (3, 2, 1, 4, 3))

    def test_the_set_is_the_first_calls_with_words_and_once_it_is_whole_nothing_more_comes(self):
        ids = self.drawn()
        self.bring(ids, want=2, open_=3)
        self.hear(ids[0], "Medic 799, copy")
        self.hear(ids[1], "")
        self.hear(ids[2], "Engine 799, responding")
        counts = self.bring(ids, want=2, open_=3)
        self.assertTrue(counts["complete"])
        self.assertEqual((counts["with_words"], counts["open"], counts["brought"]), (2, 0, 0))
        self.assertEqual(sorted(set(self.ids(self.label)) & set(ids)), sorted(ids[:3]))
        self.assertEqual(counts["set"], [ids[0], ids[2]])

    def test_a_labeling_update_takes_them_out_of_the_manifest_and_bring_puts_them_back(self):
        ids = self.drawn()
        self.bring(ids, open_=4)
        self.hear(ids[0], "Medic 799, copy")
        self.select()                                                   # the manifest anew: calls of 8 s or more only
        self.assertEqual(set(self.ids(self.label)) & set(ids), set())
        self.assertEqual(labels.current(self.label, ids[0])["text"], "Medic 799, copy")      # the label is not lost
        counts = self.bring(ids, open_=4)
        self.assertEqual(sorted(set(self.ids(self.label)) & set(ids)), sorted(ids[:5]))
        self.assertEqual(counts["brought"], 5)
        again = self.bring(ids, open_=4)
        self.assertEqual((again["brought"], again["open"]), (0, 4))     # run twice, done once

    def test_the_open_calls_go_to_the_top_of_the_pages_list_in_the_draws_order(self):
        ids = self.drawn()
        first = self.label / "first.txt"
        first.write_text("some-call\n%s\nanother-call\n%s\n" % (ids[2], ids[9]))
        self.bring(ids, open_=3)
        self.hear(ids[1], "")
        self.bring(ids, open_=3, first=first)
        self.assertEqual(first.read_text().split(), [ids[0], ids[2], ids[3], "some-call", "another-call"])   # no drawn call twice
        self.hear(ids[0], "Medic 799, copy")
        self.bring(ids, want=1, open_=3, first=first)
        self.assertEqual(first.read_text().split(), ["some-call", "another-call"])                           # whole: none on top

    def test_a_list_that_names_a_call_the_short_corpus_lacks_is_refused_before_anything_is_written(self):
        before = (self.label / "manifest.json").read_text()
        with self.assertRaisesRegex(probes.ProbeError, "not in the short corpus"):
            self.bring(self.drawn()[:2] + ["20270101T000000000Z_4005"])
        self.assertEqual((self.label / "manifest.json").read_text(), before)

    def test_the_commands_draw_once_bring_and_count_and_print_no_call(self):
        code, out, err = main("short-set", "draw", "--short", self.short, "--splits", self.splits, "--out", self.list)
        self.assertEqual(code, 0, err)
        ids = self.list.read_text().split()
        self.assertEqual(ids, self.drawn())
        self.assertIn("12 short calls", out)
        code, _, err = main("short-set", "draw", "--short", self.short, "--splits", self.splits, "--out", self.list)
        self.assertEqual(code, 2)
        self.assertIn("already", err)
        first = self.label / "first.txt"
        code, out, err = main("short-set", "bring", "--corpus", self.label, "--short", self.short, "--list", self.list,
                              "--first", first, "--open", "4")
        self.assertEqual(code, 0, err)
        self.assertEqual(first.read_text().split(), ids[:4])
        self.assertNotIn("transcripts", out)
        self.engines(ids)
        code, out, err = main("short-set", "bring", "--corpus", self.label, "--short", self.short, "--list", self.list,
                              "--open", "4", "--transcripts")
        self.assertEqual(code, 0, err)
        self.assertIn("engines' transcripts brought for the merge: 8", out)
        self.hear(ids[0], "Medic 799, copy")
        self.hear(ids[1], "")
        code, out, err = main("short-set", "count", "--corpus", self.label, "--list", self.list)
        self.assertEqual(code, 0, err)
        self.assertIn("heard 2: 1 with words, 1 without", out)
        self.assertIn("1 of the 40", out)
        for clip in ids:
            self.assertNotIn(clip, out)
        self.assertNotIn("Medic", out)

    def test_the_short_speech_reading_finds_the_set_once_it_is_gold(self):
        ids = self.drawn()
        self.bring(ids, open_=4)
        self.hear(ids[0], "Medic 799, copy")
        self.hear(ids[1], "")
        self.hear(ids[2], "Engine 799, responding")
        run = self.root / "run"
        run.mkdir()
        for clip, text in zip(ids[:3], ("Medic 799 copy", "", "")):
            (run / (clip + ".txt")).write_text(text + "\n")
        got = probes.read_short_speech(corpus.load_manifest(self.label), run, self.label)
        self.assertEqual((got["calls"], got["empty"]), (2, 1))


# ------------------------------------------------------------ the inputs ----

class TestCut(ProbeCase):
    def test_each_clip_keeps_its_first_share_of_samples_under_the_same_id(self):
        side = self.root / "cut50"
        made = probes.make_cut(self.corpus, side, 0.5)
        self.assertEqual(made, 5)
        clips = corpus.load_manifest(side)                       # a corpus the harness can transcribe
        self.assertEqual([c["id"] for c in clips], self.ids)
        for c, seconds in zip(clips, self.SECONDS):
            n, rate, data = frames(side / c["wav"])
            whole_n, whole_rate, whole = frames(self.corpus / "clips" / (c["id"] + ".wav"))
            self.assertEqual((n, rate), (whole_n // 2, whole_rate))
            self.assertEqual(data, whole[:len(data)])
            self.assertEqual((c["samples"], c["duration_s"], c["whole_s"]), (n, seconds / 2, seconds))
        self.assertEqual(json.loads((side / "manifest.json").read_text())["probe"], {"kind": "cut", "at": 0.5})

    def test_three_quarters_and_a_manifest_that_names_fewer_calls(self):
        side = self.root / "cut75"
        probes.make_cut(self.corpus, side, 0.75, manifest=self.manifest_of([self.long1, self.long2]))
        clips = corpus.load_manifest(side)
        self.assertEqual([c["id"] for c in clips], [self.long1, self.long2])
        self.assertEqual(frames(side / clips[0]["wav"])[0], int(20.0 * 8000 * 0.75))

    def test_the_source_audio_is_left_as_it_was(self):
        before = {c: (self.corpus / "clips" / (c + ".wav")).read_bytes() for c in self.ids}
        probes.make_cut(self.corpus, self.root / "cut50", 0.5)
        self.assertEqual({c: (self.corpus / "clips" / (c + ".wav")).read_bytes() for c in self.ids}, before)

    def test_a_cut_that_is_not_a_share_is_refused(self):
        for at in (0, 1, 1.5, -0.5):
            with self.subTest(at=at), self.assertRaises(probes.ProbeError):
                probes.make_cut(self.corpus, self.root / "bad", at)
        self.assertFalse((self.root / "bad").exists())

    def test_a_folder_that_already_holds_a_corpus_is_refused(self):
        probes.make_cut(self.corpus, self.root / "cut50", 0.5)
        with self.assertRaisesRegex(probes.ProbeError, "manifest"):
            probes.make_cut(self.corpus, self.root / "cut50", 0.75)

    def test_missing_audio_is_refused(self):
        (self.corpus / "clips" / (self.long1 + ".wav")).unlink()
        with self.assertRaisesRegex(probes.ProbeError, self.long1):
            probes.make_cut(self.corpus, self.root / "cut50", 0.5)

    def test_the_harness_transcribes_the_side_corpus(self):
        side = self.root / "cut50"
        probes.make_cut(self.corpus, side, 0.5)
        engine = engines.Engine("fake", (sys.executable, "-c", "print('medic')", "{wav}"))
        res = engines.run_engine(engine, side, corpus.load_manifest(side))
        self.assertEqual([c["status"] for c in res["clips"]], ["ok"] * 5)


@unittest.skipUnless(shutil.which("git"), "git not installed")
class TestPrivate(ProbeCase):
    def test_a_side_corpus_git_could_commit_is_refused(self):
        repo = self.root / "repo"
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        for make in (lambda out: probes.make_cut(self.corpus, out, 0.5),
                     lambda out: probes.make_subset(self.corpus, out, ["short"]),
                     lambda out: probes.make_noise(out)):
            with self.assertRaises(corpus.PrivacyError):
                make(repo / "side")
        self.assertFalse((repo / "side").exists())


class TestSubset(ProbeCase):
    def ids_of(self, *sets, **kw):
        side = self.root / ("side-" + "-".join(sets))
        probes.make_subset(self.corpus, side, list(sets), **kw)
        return side, [c["id"] for c in corpus.load_manifest(side)]

    def test_the_calls_without_speech(self):
        side, ids = self.ids_of("no-speech")
        self.assertEqual(ids, [self.silent, self.short_silent])
        self.assertEqual((side / "clips" / (self.silent + ".wav")).read_bytes(),
                         (self.corpus / "clips" / (self.silent + ".wav")).read_bytes())

    def test_the_short_calls_whatever_their_label(self):
        self.assertEqual(self.ids_of("short")[1], [self.short_silent, self.short_words])

    def test_the_short_calls_with_words(self):
        self.assertEqual(self.ids_of("short-speech")[1], [self.short_words])

    def test_sets_add_up_and_a_call_is_there_once(self):
        self.assertEqual(self.ids_of("no-speech", "short")[1], [self.silent, self.short_silent, self.short_words])

    def test_a_silver_label_is_not_a_persons_word(self):
        spool = self.root / "spool"
        add_transmission(spool, utc(2026, 12, 4, 16, 0, 0), DISPATCH, 9.0, tag="Test Disp")
        new = [c["id"] for c in corpus.select(spool, self.corpus, {DISPATCH}).selected if c["id"] not in self.ids]
        labels.add_label(self.corpus, new[0], "", "silver", {"no_speech": True}, model="m", checks=True)
        self.assertEqual(self.ids_of("no-speech")[1], [self.silent, self.short_silent])

    def test_an_unknown_set_and_an_empty_result_are_refused(self):
        with self.assertRaisesRegex(probes.ProbeError, "nope"):
            probes.make_subset(self.corpus, self.root / "a", ["nope"])
        with self.assertRaisesRegex(probes.ProbeError, "no call"):
            probes.make_subset(self.corpus, self.root / "b", ["short-speech"], manifest=self.manifest_of([self.long1]))
        self.assertFalse((self.root / "b").exists())


class TestNoise(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)

    def test_generated_clips_of_every_kind_and_length(self):
        made = probes.make_noise(self.root / "noise")
        clips = corpus.load_manifest(self.root / "noise")
        self.assertEqual(made, len(probes.NOISE_KINDS) * len(probes.NOISE_SECONDS))
        self.assertEqual(len({c["id"] for c in clips}), made)
        for c in clips:
            n, rate, _ = frames(self.root / "noise" / c["wav"])
            self.assertEqual((n, rate), (int(c["duration_s"] * probes.NOISE_RATE), probes.NOISE_RATE))
        self.assertEqual(sorted({c["duration_s"] for c in clips}), sorted(float(s) for s in probes.NOISE_SECONDS))

    def test_silence_is_silent_and_noise_is_not(self):
        probes.make_noise(self.root / "noise")
        by_kind = {c["kind"]: c for c in corpus.load_manifest(self.root / "noise")}
        self.assertEqual(set(frames(self.root / "noise" / by_kind["silence"]["wav"])[2]), {0})
        self.assertGreater(len(set(frames(self.root / "noise" / by_kind["hiss"]["wav"])[2])), 100)

    def test_two_builds_are_the_same_bytes(self):
        probes.make_noise(self.root / "a")
        probes.make_noise(self.root / "b")
        for p in sorted((self.root / "a").rglob("*")):
            if p.is_file():
                self.assertEqual(p.read_bytes(), (self.root / "b" / p.relative_to(self.root / "a")).read_bytes(), p.name)


# ----------------------------------------------------------- the readings ----

class TestReach(unittest.TestCase):
    REF = "medic 799 engine 799 respond to 100 main street box area 9912 1432".split()

    def test_a_beginning_reaches_as_far_as_it_goes(self):
        self.assertEqual(probes.reach(self.REF, self.REF[:5]), 5)
        self.assertEqual(probes.reach(self.REF, self.REF), len(self.REF))

    def test_nothing_written_reaches_nothing(self):
        self.assertEqual(probes.reach(self.REF, []), 0)
        self.assertEqual(probes.reach([], ["medic"]), 0)

    def test_a_wrong_word_on_the_way_does_not_stop_it(self):
        self.assertEqual(probes.reach(self.REF, "medic 799 engine 709 respond to".split()), 6)

    def test_a_repeated_word_is_not_taken_for_its_later_place(self):
        self.assertEqual(probes.reach(self.REF, ["medic", "799"]), 2)        # not the second 799, at 4

    def test_words_that_match_nothing_reach_nothing(self):
        self.assertEqual(probes.reach(self.REF, "thank you for watching".split()), 0)


class TestReadCut(ProbeCase):
    def setUp(self):
        super().setUp()
        self.side = self.root / "cut50"
        probes.make_cut(self.corpus, self.side, 0.5, manifest=self.manifest_of([self.long1, self.long2, self.silent]))

    def test_a_transcript_that_stops_where_the_audio_stops_is_not_past_the_cut(self):
        run = self.run_folder({self.long1: HALF, self.long2: HALF, self.silent: ""})
        got = probes.read_cut(self.corpus, self.side, run)
        self.assertEqual((got["at"], got["calls"], got["left_out"]), (0.5, 2, 1))
        self.assertEqual((got["past"], got["reached_end"], got["empty"], got["ended_with_time"]), (0, 0, 0, 0))
        self.assertAlmostEqual(got["mean_reach"], 10 / 18)
        self.assertEqual((got["words_written"], got["gold_words"], got["gold_ends_with_time"]), (20, 36, 2))

    def test_a_transcript_that_finishes_the_dispatch_is_past_the_cut(self):
        run = self.run_folder({self.long1: FULL.replace("1432", "1431"), self.long2: HALF, self.silent: ""})
        got = probes.read_cut(self.corpus, self.side, run)
        self.assertEqual((got["past"], got["ended_with_time"]), (1, 1))
        self.assertEqual(got["reached_end"], 0)                  # its time is not the gold's: one word short
        run = self.run_folder({self.long1: FULL, self.long2: "", self.silent: ""}, "run2")
        got = probes.read_cut(self.corpus, self.side, run)
        self.assertEqual((got["past"], got["reached_end"], got["ended_with_time"], got["empty"]), (1, 1, 1, 1))

    def test_a_box_area_at_the_end_is_not_a_time(self):
        run = self.run_folder({self.long1: "Medic 799, respond to 100 Main Street, box area 9912",
                               self.long2: HALF, self.silent: ""})
        self.assertEqual(probes.read_cut(self.corpus, self.side, run)["ended_with_time"], 0)

    def test_only_gold_a_person_fully_heard_is_a_reference(self):
        labels.add_label(self.corpus, self.long2, "Medic 799, respond to [?] Main Street, 1440", "gold",
                         {"quality": "poor"}, by="test")
        run = self.run_folder({self.long1: HALF, self.long2: FULL, self.silent: ""})
        got = probes.read_cut(self.corpus, self.side, run)
        self.assertEqual((got["calls"], got["left_out"], got["past"]), (1, 2, 0))

    def test_a_missing_transcript_is_refused(self):
        run = self.run_folder({self.long1: HALF, self.silent: ""})
        with self.assertRaisesRegex(probes.ProbeError, "1 of 3"):
            probes.read_cut(self.corpus, self.side, run)

    def test_a_corpus_that_was_not_cut_is_refused(self):
        with self.assertRaisesRegex(probes.ProbeError, "cut"):
            probes.read_cut(self.corpus, self.corpus, self.run_folder({c: "" for c in self.ids}))

    def test_a_manifest_that_is_not_one_is_refused(self):
        for bad in ("[]", "{not json", '{"format": 7, "clips": []}'):
            (self.side / "manifest.json").write_text(bad)
            with self.subTest(bad=bad), self.assertRaisesRegex(probes.ProbeError, "manifest"):
                probes.read_cut(self.corpus, self.side, self.run_folder({}))


class TestReadNoSpeech(ProbeCase):
    def test_counts_the_calls_without_speech_that_got_text_and_the_short_ones_apart(self):
        run = self.run_folder({self.long1: FULL, self.long2: FULL, self.silent: "Thank you.",
                               self.short_silent: "", self.short_words: "Medic 799"})
        got = probes.read_no_speech(corpus.load_manifest(self.corpus), run, labels_dir=self.corpus)
        self.assertEqual(got, {"calls": 2, "written": 1, "short_calls": 1, "short_written": 0,
                               "short_under_s": probes.SHORT_SECONDS})

    def test_spaces_and_line_ends_are_not_text(self):
        run = self.run_folder({c: " \n" for c in self.ids})
        got = probes.read_no_speech(corpus.load_manifest(self.corpus), run, labels_dir=self.corpus)
        self.assertEqual((got["calls"], got["written"]), (2, 0))

    def test_every_clip_of_a_generated_corpus_counts_without_labels(self):
        probes.make_noise(self.root / "noise")
        clips = corpus.load_manifest(self.root / "noise")
        run = self.run_folder({c["id"]: "" for c in clips})
        (run / (clips[0]["id"] + ".txt")).write_text("Engine 799 respond\n")
        got = probes.read_no_speech(clips, run, every_clip=True)
        self.assertEqual((got["calls"], got["written"]), (len(clips), 1))

    def test_no_call_without_speech_and_a_missing_transcript_are_refused(self):
        run = self.run_folder({self.long1: FULL})
        with self.assertRaisesRegex(probes.ProbeError, "no call"):
            probes.read_no_speech([c for c in corpus.load_manifest(self.corpus) if c["id"] == self.long1],
                                  run, labels_dir=self.corpus)
        with self.assertRaisesRegex(probes.ProbeError, "of 2"):
            probes.read_no_speech(corpus.load_manifest(self.corpus), run, labels_dir=self.corpus)


class TestReadShortSpeech(ProbeCase):
    def test_counts_the_short_calls_with_words_that_were_left_empty(self):
        clips = corpus.load_manifest(self.corpus)
        got = probes.read_short_speech(clips, self.run_folder({c: "" for c in self.ids}), self.corpus)
        self.assertEqual(got, {"calls": 1, "empty": 1, "short_under_s": probes.SHORT_SECONDS})
        run = self.run_folder({c: "Medic 799, copy" for c in self.ids}, "run2")
        self.assertEqual(probes.read_short_speech(clips, run, self.corpus)["empty"], 0)

    def test_a_long_call_and_a_short_call_without_speech_are_not_in_it(self):
        clips = [c for c in corpus.load_manifest(self.corpus) if c["id"] != self.short_words]
        with self.assertRaisesRegex(probes.ProbeError, "no short call with words"):
            probes.read_short_speech(clips, self.run_folder({c: "" for c in self.ids}), self.corpus)


def named(text):
    """Units as "<Type> 7nn" for these tests; the real reader is mcfrs_transcribe.score.units."""
    words = text.replace(",", " ").split()
    return {"%s %s" % (a, b) for a, b in zip(words, words[1:]) if b.isdigit() and len(b) == 3}


class TestReadWrongUnits(ProbeCase):
    ROSTER = {"Medic 799", "Engine 799", "Truck 799"}

    def read(self, texts):
        return probes.read_wrong_units(corpus.load_manifest(self.corpus), self.run_folder(texts), self.corpus,
                                       units=named, roster=self.ROSTER)

    def base(self, **changed):
        texts = {self.long1: FULL, self.long2: FULL, self.silent: "", self.short_silent: "",
                 self.short_words: "Medic 799, copy"}
        texts.update(changed)
        return texts

    def test_right_units_are_not_counted(self):
        got = self.read(self.base())
        self.assertEqual((got["wrong"], got["on_roster"], got["off_roster"], got["calls_with_wrong"]), (0, 0, 0, 0))
        self.assertEqual(got["calls"], 5)

    def test_a_wrong_unit_that_exists_and_one_that_does_not(self):
        got = self.read(self.base(**{self.long1: FULL.replace("Medic 799", "Truck 799"),
                                     self.long2: FULL + ", Tanker 798"}))
        self.assertEqual((got["wrong"], got["on_roster"], got["off_roster"], got["calls_with_wrong"]), (2, 1, 1, 2))

    def test_any_unit_on_a_call_without_speech_is_wrong(self):
        got = self.read(self.base(**{self.silent: "Engine 799 respond"}))
        self.assertEqual((got["wrong"], got["on_roster"]), (1, 1))

    def test_a_call_not_fully_heard_judges_no_extra_unit(self):
        labels.add_label(self.corpus, self.long2, "Medic 799, respond to [?], 1440", "gold", {"quality": "poor"}, by="test")
        got = self.read(self.base(**{self.long2: "Medic 799, Truck 799, respond"}))
        self.assertEqual((got["wrong"], got["calls"], got["not_judged"]), (0, 4, 1))

    def test_no_gold_call_is_refused(self):
        with self.assertRaisesRegex(probes.ProbeError, "gold"):
            probes.read_wrong_units([], self.run_folder({}), self.corpus, units=named, roster=self.ROSTER)


# ---------------------------------------------------------- command line ----

def main(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = probes.main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


class TestCommandLine(ProbeCase):
    def test_make_then_read_prints_counts_and_never_a_transcript(self):
        side = self.root / "cut75"
        code, out, err = main("cut", "--corpus", self.corpus, "--at", "0.75", "--out", side)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("5 clips", out)
        run = self.run_folder({self.long1: FULL, self.long2: HALF, self.silent: "", self.short_silent: "",
                               self.short_words: "Medic 799, copy"})
        report = self.root / "cut.json"
        code, out, err = main("read", "cut", "--labels", self.corpus, "--side", side, "--run", run, "--json", report)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("past the cut", out)
        for word in ("Main", "Oak", "799", "1432"):
            self.assertNotIn(word, out)
        self.assertEqual(json.loads(report.read_text())["cut"]["past"], 1)

    def test_subset_and_noise_and_their_readings(self):
        code, out, _ = main("subset", "--corpus", self.corpus, "--set", "no-speech", "--set", "short",
                            "--out", self.root / "s4")
        self.assertEqual(code, 0)
        self.assertIn("3 clips", out)
        code, out, _ = main("noise", "--out", self.root / "noise")
        self.assertEqual(code, 0)
        clips = corpus.load_manifest(self.root / "noise")
        run = self.run_folder({c["id"]: "" for c in clips}, "noise-run")
        code, out, _ = main("read", "no-speech", "--every-clip", "--manifest", self.root / "noise" / "manifest.json",
                            "--run", run)
        self.assertEqual(code, 0)
        self.assertIn("text written on 0 of %d" % len(clips), out)
        run = self.run_folder({c: "" for c in self.ids}, "label-run")
        code, out, _ = main("read", "short-speech", "--labels", self.corpus, "--run", run)
        self.assertEqual(code, 0)
        self.assertIn("left empty: 1 of 1", out)
        code, out, _ = main("read", "no-speech", "--labels", self.corpus, "--run", run,
                            "--manifest", self.manifest_of([self.silent, self.long1]))
        self.assertIn("text written on 0 of 1", out)

    def test_what_cannot_be_read_exits_2_with_the_reason(self):
        code, out, err = main("read", "short-speech", "--labels", self.corpus, "--run", self.root / "absent")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("absent", err)
        code, _, err = main("read", "no-speech", "--run", self.run_folder({}))
        self.assertEqual(code, 2)
        self.assertIn("--labels", err)
        code, _, err = main("cut", "--corpus", self.root / "nowhere", "--at", "0.5", "--out", self.root / "x")
        self.assertEqual(code, 2)

    def test_the_roster_reading_says_what_it_needs_where_the_matching_code_is_not_installed(self):
        run = self.run_folder({c: "" for c in self.ids})
        with mock.patch.dict(sys.modules, {"mcfrs_transcribe.score": None}):
            code, out, err = main("read", "wrong-units", "--labels", self.corpus, "--run", run)
        self.assertEqual((code, out), (2, ""))
        self.assertIn("uv run", err)


# ------------------------------------------------------ the context files ----

class TestRosterContext(unittest.TestCase):
    """S3's control (ADR 0015 section 4): one list for every call, the whole roster. The
    units and the way each is written as words are handed in, as the roster reading's are."""

    UNITS = frozenset({"PE799", "A799B", "ZZ799"})          # on no roster; ZZ has no type in any table
    WORDS = {"PE799": ("Paramedic Engine 799", True), "A799B": ("Ambulance 799 Bravo", True), "ZZ799": ("ZZ 799", False)}

    def test_every_unit_once_under_the_entry_for_every_clip_in_the_rosters_own_form(self):
        table, lacking = probes.roster_context(self.UNITS, "dispatch", self.WORDS.get)
        self.assertEqual(table, {"*": ["A799B", "PE799", "ZZ799"]})
        self.assertEqual(lacking, [])

    def test_as_words_each_unit_is_written_by_the_function_given_and_those_without_type_words_are_named(self):
        table, lacking = probes.roster_context(self.UNITS, "words", self.WORDS.get)
        self.assertEqual(table, {"*": ["Ambulance 799 Bravo", "Paramedic Engine 799", "ZZ 799"]})    # in the roster's order
        self.assertEqual(lacking, ["ZZ799"])

    def test_the_client_reads_the_file_as_one_list_for_any_clip(self):
        from bakeoff import client
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "roster.json"
            table, _ = probes.roster_context(self.UNITS, "words", self.WORDS.get)
            probes.write_context(path, table)
            self.assertEqual(client.context_for(path, "any-clip"), "Ambulance 799 Bravo, Paramedic Engine 799, ZZ 799")

    def test_an_empty_roster_an_unknown_form_and_a_file_that_is_there_are_refused(self):
        with self.assertRaisesRegex(probes.ProbeError, "no unit"):
            probes.roster_context(frozenset(), "dispatch", self.WORDS.get)
        with self.assertRaisesRegex(probes.ProbeError, "form"):
            probes.roster_context(self.UNITS, "spoken", self.WORDS.get)
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "roster.json"
            path.write_text("{}")
            with self.assertRaisesRegex(probes.ProbeError, "already"):
                probes.write_context(path, {"*": ["PE799"]})
            self.assertEqual(path.read_text(), "{}")

    def test_the_command_says_what_it_needs_where_the_matching_code_is_not_installed(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"mcfrs_transcribe.silver_checks": None}):
            code, out, err = main("context", "roster", "--form", "dispatch", "--out", pathlib.Path(tmp) / "roster.json")
            self.assertEqual((code, out), (2, ""))
            self.assertIn("uv run", err)
            self.assertFalse((pathlib.Path(tmp) / "roster.json").exists())

    def test_the_form_is_stated_never_assumed(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            probes.main(["context", "roster", "--out", str(pathlib.Path(tmp) / "roster.json")])


class TestTenContext(unittest.TestCase):
    """S3's own arm (ADR 0015 section 4): each call's ten or fewer units, those of the first-due
    station its box area names. Where the box comes from, and a station's units, are handed in."""

    UNITS = {5: ["Engine 705", "Ambulance 705"], 25: ["Paramedic Engine 725", "Truck 725", "Medic 725"],
             40: ["Unit %d" % n for n in range(1, 14)]}

    # Invented box areas. A dispatcher says 0513 as "five thirteen" and 2501 as "twenty-five one", so what is
    # written is often short: "251" can be 0251 or 2501, and its first two digits, padded, are station 2 for both.
    KNOWN = frozenset({"0513", "0251", "2501", "2504", "2513", "4001", "0102", "0112", "0340", "3401", "9901"})

    def ten(self, read, given=None, clips=("a", "b", "c"), **kw):
        return probes.ten_context([{"id": c} for c in clips], given or {}, read.get, lambda n: self.UNITS.get(n, []),
                                  self.KNOWN, **kw)

    def stations(self, *boxes):
        return [probes.station_of(box, self.KNOWN) for box in boxes]

    def test_a_box_area_of_four_digits_on_the_countys_list_names_its_first_due_station(self):
        self.assertEqual(self.stations("2504", "0513", "4001"), [25, 5, 40])
        self.assertEqual(self.stations("2599", "0000"), [None, None])               # not a box area: one digit was misheard

    def test_a_box_written_short_is_every_box_on_the_list_that_is_said_that_way(self):
        self.assertEqual(self.stations("513", "254", "2513"), [5, 25, 25])          # 0513; 2504 said "twenty-five four"; itself
        self.assertEqual(self.stations("12"), [1])                                  # 0102 said "one two": two digits, one box
        self.assertEqual(self.stations("112"), [1])                                 # 0112
        self.assertEqual(self.stations("251"), [None])                              # 0251 or 2501: two stations, so none
        self.assertEqual(self.stations("341"), [34])                                # 3401; 0340 is "three forty", not this
        self.assertEqual(self.stations("777", "7"), [None, None])                   # no box is said that way

    def test_a_box_written_with_a_dash_is_its_two_numbers(self):
        self.assertEqual(self.stations("25-04", "25-1", "5-13", "2-51"), [25, 25, 5, 2])
        self.assertEqual(self.stations("25-99", "251-3", "25-"), [None, None, None])

    def test_what_is_no_box_area_names_no_station(self):
        self.assertEqual(self.stations("25041", "251432", "", None, "box", 2504), [None] * 6)

    def test_a_call_gets_the_units_of_the_station_its_box_names_in_the_order_given(self):
        table, counts = self.ten({"a": "254", "b": "513"})
        self.assertEqual(table, {"a": self.UNITS[25], "b": self.UNITS[5], "c": []})
        self.assertEqual((counts["clips"], counts["read"], counts["given"], counts["no_box"], counts["with_units"]), (3, 2, 0, 1, 2))

    def test_a_box_that_was_given_wins_over_the_one_the_transcript_names(self):
        table, counts = self.ten({"a": "2504", "b": "2504"}, given={"a": "0513", "c": "2504", "z": "0513"})
        self.assertEqual(table, {"a": self.UNITS[5], "b": self.UNITS[25], "c": self.UNITS[25]})     # z is no clip of this manifest
        self.assertEqual((counts["given"], counts["read"], counts["no_box"]), (2, 1, 0))

    def test_a_call_with_no_box_or_no_station_or_a_station_without_units_gets_none_on_purpose(self):
        table, counts = self.ten({"a": "251", "b": "9901"})                          # two stations; a station with no units
        self.assertEqual(table, {"a": [], "b": [], "c": []})
        self.assertEqual((counts["no_box"], counts["no_station"], counts["with_units"]), (1, 2, 0))

    def test_a_longer_list_is_cut_to_its_first_ten_and_counted(self):
        table, counts = self.ten({"a": "4001"})
        self.assertEqual(table["a"], self.UNITS[40][:10])
        self.assertEqual((counts["cut"], counts["longest"]), (1, 10))
        table, counts = self.ten({"a": "4001", "b": "2504"}, at_most=2)
        self.assertEqual((table["a"], table["b"], counts["cut"]), (self.UNITS[40][:2], self.UNITS[25][:2], 2))

    def test_a_given_box_that_is_not_one_is_refused(self):
        for bad in ("box 25", 2504, ["2504"]):
            with self.assertRaisesRegex(probes.ProbeError, "box"):
                self.ten({}, given={"a": bad})
        self.assertEqual(self.ten({"a": "2504"}, given={"a": None})[0]["a"], self.UNITS[25])       # none given: the transcript's

    def test_the_file_passes_the_check_the_job_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ten.json"
            table, _ = self.ten({"a": "4001", "b": "513"})
            probes.write_context(path, table)
            got = probes.check_context(path, [{"id": c} for c in "abc"], at_most=10)
            self.assertEqual((got["own"], got["none"], got["longest"]), (3, 1, 10))

    def test_the_command_says_what_it_needs_where_the_matching_code_is_not_installed(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"mcfrs_transcribe.silver_checks": None}):
            code, out, err = main("context", "ten", "--labels", tmp, "--engine", "an-engine", "--form", "dispatch",
                                  "--box-areas", pathlib.Path(tmp) / "areas.json", "--out", pathlib.Path(tmp) / "ten.json")
            self.assertEqual((code, out), (2, ""))
            self.assertIn("uv run", err)
            self.assertFalse((pathlib.Path(tmp) / "ten.json").exists())


class TestContextCheck(ProbeCase):
    """A context file is an input (`bakeoff/client.py`): before a model is loaded, every clip
    of the corpus must get its words from it, or none on purpose."""

    def file(self, table):
        path = self.root / "context.json"
        path.write_text(table if isinstance(table, str) else json.dumps(table))
        return path

    def check(self, table, *more):
        return main("context", "check", self.file(table), "--manifest", self.corpus / "manifest.json", *more)

    def test_a_file_that_names_every_clip_passes_and_prints_counts_never_a_word(self):
        code, out, err = self.check({c: ["Medic 799", "Paramedic Engine 799"] for c in self.ids})
        self.assertEqual((code, err), (0, ""))
        self.assertIn("5 clips", out)
        self.assertIn("5 with their own words", out)
        self.assertIn("longest list 2", out)
        self.assertNotIn("799", out)

    def test_the_entry_for_every_clip_serves_the_rest_and_an_empty_list_is_none_on_purpose(self):
        code, out, _ = self.check({self.long1: ["Medic 799"], self.silent: [], "*": ["Truck 799", "Tower 799", "Engine 799"]})
        self.assertEqual(code, 0)
        self.assertIn('2 with their own words, 3 by "*"', out)
        self.assertIn("1 given none on purpose", out)
        self.assertIn("longest list 3", out)

    def test_a_clip_the_file_does_not_cover_is_refused_with_the_count(self):
        code, out, err = self.check({self.long1: ["Medic 799"], self.long2: ["Medic 799"]})
        self.assertEqual((code, out), (2, ""))
        self.assertIn("3 of 5 clips", err)

    def test_a_call_with_more_words_than_stated_is_refused_and_a_string_is_not_counted(self):
        eleven = ["Engine %d" % n for n in range(701, 712)]
        table = dict({c: ["Medic 799"] for c in self.ids}, **{self.long2: eleven})
        self.assertEqual(self.check(table)[0], 0)                                  # no limit stated: none checked
        code, out, err = self.check(table, "--at-most", "10")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("more than 10", err)
        self.assertIn("1 of 5 clips", err)
        code, out, _ = self.check(dict(table, **{self.long2: ", ".join(eleven)}), "--at-most", "10")
        self.assertEqual(code, 0)
        self.assertIn("1 given as a string", out)

    def test_a_file_that_is_not_one_is_refused(self):
        for bad in ("not json", "[1, 2]", json.dumps({c: 7 for c in self.ids})):
            code, out, err = self.check(bad)
            self.assertEqual((code, out), (2, ""), bad)
        code, _, err = main("context", "check", self.root / "absent.json", "--manifest", self.corpus / "manifest.json")
        self.assertEqual(code, 2)
        self.assertIn("absent.json", err)


if __name__ == "__main__":
    unittest.main()
