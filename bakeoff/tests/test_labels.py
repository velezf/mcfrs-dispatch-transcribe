"""Label records (ADR 0009 decision 4): engine transcripts kept unchanged, every label an
appended revision, fields beside the text as docs/transcript-style.md defines them.

The transcripts and labels here are invented, never real calls.
"""
import datetime
import pathlib
import re
import stat
import subprocess
import sys
import tempfile
import threading
import unittest

from bakeoff import corpus, labels

CLIP = "20261202T004512345Z_4005"
REPO = pathlib.Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "transcript-style.md"


def clock(*times):
    """A `now` that returns the given UTC datetimes in turn."""
    it = iter(times)
    return lambda: next(it)


def at(minute):
    return datetime.datetime(2026, 12, 5, 15, minute, 0, tzinfo=datetime.timezone.utc)


class LabelCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self._tmp.name) / "corpus"
        self.dir.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def path(self, clip=CLIP):
        return self.dir / "labels" / (clip + ".jsonl")

    def raw(self, clip=CLIP):
        return self.path(clip).read_bytes()


class Records(LabelCase):
    def test_transcripts_and_labels_are_revisions_in_order(self):
        labels.add_transcript(self.dir, CLIP, "p25", "  engine seven fourteen chest pain ", now=clock(at(0)))
        labels.add_label(self.dir, CLIP, "Engine 714, chest pain.", tier="gold", by="frank",
                         fields={"quality": "clear"}, now=clock(at(1)))
        history = labels.history(self.dir, CLIP)
        self.assertEqual([h["rev"] for h in history], [1, 2])
        self.assertEqual([h["kind"] for h in history], ["transcript", "label"])
        self.assertEqual(history[0]["at"], "2026-12-05T15:00:00Z")
        self.assertEqual(history[1]["at"], "2026-12-05T15:01:00Z")
        self.assertEqual(history[1]["by"], "frank")
        self.assertEqual(history[1]["fields"], {"quality": "clear"})

    def test_engine_transcript_is_kept_exactly_as_written(self):
        text = "  engine seven fourteen, CHEST pain [noise] "
        labels.add_transcript(self.dir, CLIP, "p25", text)
        self.assertEqual(labels.transcripts(self.dir, CLIP), {"p25": text})

    def test_a_rerun_engine_replaces_its_transcript_and_keeps_the_old_line(self):
        labels.add_transcript(self.dir, CLIP, "p25", "first run")
        labels.add_transcript(self.dir, CLIP, "parakeet", "other engine")
        labels.add_transcript(self.dir, CLIP, "p25", "second run")
        self.assertEqual(labels.transcripts(self.dir, CLIP), {"p25": "second run", "parakeet": "other engine"})
        self.assertEqual(len(labels.history(self.dir, CLIP)), 3)

    def test_a_correction_appends_and_never_rewrites_earlier_bytes(self):
        labels.add_label(self.dir, CLIP, "Engine 741, chest pain.", tier="gold", by="frank")
        before = self.raw()
        labels.add_label(self.dir, CLIP, "Engine 714, chest pain.", tier="gold", by="frank")
        self.assertTrue(self.raw().startswith(before))
        self.assertEqual(labels.current(self.dir, CLIP)["text"], "Engine 714, chest pain.")

    def test_each_label_records_the_style_guide_version(self):
        entry = labels.add_label(self.dir, CLIP, "Engine 714.", tier="gold", by="frank")
        self.assertEqual(entry["style"], labels.STYLE_VERSION)
        self.assertEqual(labels.history(self.dir, CLIP)[0]["style"], labels.STYLE_VERSION)

    def test_style_version_matches_the_guide(self):
        found = re.findall(r"^Version: (\d+)\b", GUIDE.read_text(), re.M)
        self.assertEqual(found, [str(labels.STYLE_VERSION)],
                         "docs/transcript-style.md states its version once, equal to labels.STYLE_VERSION")

    def test_files_are_private_to_the_login_user_and_group(self):
        labels.add_label(self.dir, CLIP, "Engine 714.", tier="gold", by="frank")
        self.assertEqual(stat.S_IMODE(self.path().stat().st_mode) & 0o037, 0)
        self.assertEqual(stat.S_IMODE(self.path().parent.stat().st_mode) & 0o027, 0)

    def test_an_unlabeled_clip_has_no_history(self):
        self.assertEqual(labels.history(self.dir, CLIP), [])
        self.assertIsNone(labels.current(self.dir, CLIP))
        self.assertEqual(labels.transcripts(self.dir, CLIP), {})

    def test_concurrent_appends_get_distinct_revisions(self):
        def one(n):
            labels.add_label(self.dir, CLIP, "Engine %d." % n, tier="gold", by="frank")
        threads = [threading.Thread(target=one, args=(n,)) for n in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(sorted(h["rev"] for h in labels.history(self.dir, CLIP)), list(range(1, 21)))

    def test_appends_from_separate_processes_get_distinct_revisions(self):
        code = ("import sys\nfrom bakeoff import labels\n"
                "for n in range(25):\n"
                "    labels.add_label(sys.argv[1], sys.argv[2], 'Engine %d.' % n, tier='gold', by='frank')\n")
        procs = [subprocess.Popen([sys.executable, "-B", "-c", code, str(self.dir), CLIP], cwd=REPO)
                 for _ in range(4)]
        self.assertEqual([p.wait() for p in procs], [0] * 4)
        self.assertEqual(sorted(h["rev"] for h in labels.history(self.dir, CLIP)), list(range(1, 101)))


class Current(LabelCase):
    def test_gold_outranks_a_later_silver(self):
        labels.add_label(self.dir, CLIP, "Engine 714.", tier="gold", by="frank")
        labels.add_label(self.dir, CLIP, "Engine 741.", tier="silver", model="opus", checks=True)
        self.assertEqual(labels.current(self.dir, CLIP)["text"], "Engine 714.")

    def test_latest_silver_when_there_is_no_gold(self):
        labels.add_label(self.dir, CLIP, "Engine 741.", tier="silver", model="opus", checks=False)
        labels.add_label(self.dir, CLIP, "Engine 714.", tier="silver", model="opus", checks=True)
        current = labels.current(self.dir, CLIP)
        self.assertEqual((current["text"], current["checks"]), ("Engine 714.", True))

    def test_transcripts_alone_are_not_a_label(self):
        labels.add_transcript(self.dir, CLIP, "p25", "engine seven fourteen")
        self.assertIsNone(labels.current(self.dir, CLIP))


class Refused(LabelCase):
    """A label that breaks the style guide's fields or markers is refused and nothing is written."""

    def assertRefused(self, **kw):
        args = dict(text="Engine 714.", tier="gold", by="frank")
        args.update(kw)
        with self.assertRaises(labels.LabelError):
            labels.add_label(self.dir, CLIP, **args)
        self.assertFalse(self.path().exists())

    def test_unknown_field(self):
        self.assertRefused(fields={"loud": True})

    def test_quality_outside_the_guide(self):
        self.assertRefused(fields={"quality": "bad"})

    def test_flag_that_is_not_a_boolean(self):
        self.assertRefused(fields={"clipped": "yes"})

    def test_no_speech_with_text(self):
        self.assertRefused(fields={"no_speech": True})

    def test_empty_text_that_is_not_marked_no_speech(self):
        self.assertRefused(text="")
        self.assertRefused(text="   ", fields={"quality": "poor"})

    def test_marker_other_than_the_guides(self):
        self.assertRefused(text="Engine [inaudible], Truck 708.")

    def test_text_on_more_than_one_line(self):
        self.assertRefused(text="Engine 714,\nchest pain.")

    def test_unknown_tier(self):
        self.assertRefused(tier="bronze")

    def test_gold_without_a_labeler(self):
        self.assertRefused(by=None)

    def test_silver_without_model_or_checks(self):
        self.assertRefused(tier="silver", by=None, model="opus")
        self.assertRefused(tier="silver", by=None, checks=True)

    def test_clip_id_that_leaves_the_labels_folder(self):
        for bad in ("../x", "a/b", "", ".hidden"):
            with self.assertRaises(labels.LabelError):
                labels.add_label(self.dir, bad, "Engine 714.", tier="gold", by="frank")

    def test_no_speech_with_empty_text_is_accepted(self):
        entry = labels.add_label(self.dir, CLIP, "", tier="gold", by="frank", fields={"no_speech": True})
        self.assertEqual(entry["text"], "")

    def test_a_dispatch_read_with_a_part_left_out_can_be_marked(self):
        entry = labels.add_label(self.dir, CLIP, "Engine 714, 7 Alpha 1, box area 14.", tier="gold",
                                 by="frank", fields={"incomplete": True})
        self.assertEqual(entry["fields"], {"incomplete": True})

    def test_incomplete_is_true_or_false_like_the_other_flags(self):
        with self.assertRaises(labels.LabelError):
            labels.add_label(self.dir, CLIP, "Engine 714.", tier="gold", by="frank", fields={"incomplete": "yes"})

    def test_an_open_mic_is_marked_with_or_without_words_in_it(self):
        quiet = labels.add_label(self.dir, CLIP, "", tier="gold", by="frank", fields={"open_mic": True, "no_speech": True})
        self.assertEqual(quiet["fields"], {"open_mic": True, "no_speech": True})
        heard = labels.add_label(self.dir, CLIP, "Turn left here.", tier="gold", by="frank", fields={"open_mic": True})
        self.assertEqual(heard["fields"], {"open_mic": True})

    def test_the_dispatchers_tones_are_marked(self):
        for tone in ("alarm_tone", "attention_tone"):
            fields = {tone: True, "no_speech": True}
            self.assertEqual(labels.add_label(self.dir, CLIP, "", tier="gold", by="frank", fields=fields)["fields"], fields)

    def test_an_open_mic_alone_does_not_excuse_empty_text(self):
        with self.assertRaisesRegex(labels.LabelError, "no speech"):
            labels.add_label(self.dir, CLIP, "", tier="gold", by="frank", fields={"open_mic": True})
        with self.assertRaisesRegex(labels.LabelError, "open_mic is true or false"):
            labels.add_label(self.dir, CLIP, "Engine 714.", tier="gold", by="frank", fields={"open_mic": "yes"})

    def test_the_guides_marker_is_accepted(self):
        entry = labels.add_label(self.dir, CLIP, "Engine [?], Truck 708.", tier="gold", by="frank",
                                 fields={"quality": "poor", "unsure": True})
        self.assertEqual(entry["text"], "Engine [?], Truck 708.")


class Damaged(LabelCase):
    """A damaged file is reported, never skipped or written past."""

    def test_torn_last_line_is_reported_and_blocks_appends(self):
        labels.add_label(self.dir, CLIP, "Engine 714.", tier="gold", by="frank")
        with open(self.path(), "ab") as f:
            f.write(b'{"rev": 2, "kind": "lab')
        before = self.raw()
        with self.assertRaisesRegex(labels.LabelError, "line 2"):
            labels.history(self.dir, CLIP)
        with self.assertRaises(labels.LabelError):
            labels.add_label(self.dir, CLIP, "Engine 724.", tier="gold", by="frank")
        self.assertEqual(self.raw(), before)

    def test_complete_last_line_without_its_line_end_blocks_appends(self):
        labels.add_label(self.dir, CLIP, "Engine 714.", tier="gold", by="frank")
        self.path().write_bytes(self.raw().rstrip(b"\n"))
        before = self.raw()
        with self.assertRaises(labels.LabelError):
            labels.add_label(self.dir, CLIP, "Engine 724.", tier="gold", by="frank")
        self.assertEqual(self.raw(), before)

    def test_line_that_is_not_a_revision(self):
        self.path().parent.mkdir()
        self.path().write_text('{"rev": 1, "kind": "label"}\n["not", "a", "record"]\n')
        with self.assertRaisesRegex(labels.LabelError, "line 2"):
            labels.history(self.dir, CLIP)


class Privacy(unittest.TestCase):
    def test_refuses_a_corpus_git_could_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            with self.assertRaises(corpus.PrivacyError):
                labels.add_label(repo / "data", CLIP, "Engine 714.", tier="gold", by="frank")
            self.assertFalse((repo / "data" / "labels").exists())


class TestRoute(LabelCase):
    """How a silver was made, when not by the plain merge of the engines' transcripts."""

    def silver(self, **kw):
        return labels.add_label(self.dir, CLIP, "Engine 708", tier="silver", model="invented", checks=False, **kw)

    def test_a_silver_may_say_the_route_it_was_made_by(self):
        self.silver(route="fine-tuned:mine")
        self.assertEqual(labels.current(self.dir, CLIP)["route"], "fine-tuned:mine")

    def test_a_silver_made_by_the_plain_merge_has_no_route(self):
        self.silver()
        self.assertNotIn("route", labels.current(self.dir, CLIP))

    def test_routes_names_every_route_in_a_clip_s_history_also_under_a_later_label(self):
        self.assertEqual(labels.routes(self.dir, CLIP), [])
        self.silver()
        self.assertEqual(labels.routes(self.dir, CLIP), [])
        self.silver(route="fine-tuned:mine")
        self.silver()
        labels.add_label(self.dir, CLIP, "Engine 708", tier="gold", by="tester")
        self.assertEqual(labels.routes(self.dir, CLIP), ["fine-tuned:mine"])

    def test_a_route_that_is_not_text_and_a_route_on_a_gold_are_refused_with_nothing_written(self):
        for bad in ("", 3, " "):
            with self.assertRaises(labels.LabelError):
                self.silver(route=bad)
        with self.assertRaises(labels.LabelError):
            labels.add_label(self.dir, CLIP, "Engine 708", tier="gold", by="tester", route="fine-tuned:mine")
        self.assertEqual(labels.history(self.dir, CLIP), [])


if __name__ == "__main__":
    unittest.main()
