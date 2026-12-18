"""The correction page (ADR 0009 decision 5): play a clip, edit the best guess, save a gold
label record. A real server on a free loopback port, over a corpus selected from a synthetic
spool. Labels here are invented."""
import contextlib
import datetime
import io
import json
import pathlib
import tempfile
import threading
import unittest

from bakeoff import cli, corpus, dataset, label_page, labels
from bakeoff.tests.helpers import add_transmission, utc
from bakeoff.tests.test_refs_page import PageCase as _RefsCase

TG = 4005


class PageCase(unittest.TestCase):
    """Four clips: two on shift day Dec 2 (one by day, one at night), two on Dec 3 by day."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self._tmp.name)
        self.spool, self.corpus = root / "spool", root / "corpus"
        for start, seconds in ((utc(2026, 12, 2, 15, 0, 0), 2.0),     # Dec 2 10:00 EST, day
                               (utc(2026, 12, 2, 16, 0, 0), 2.5),     # Dec 2 11:00 EST, day
                               (utc(2026, 12, 3, 3, 0, 0), 3.0),      # Dec 2 22:00 EST, night
                               (utc(2026, 12, 3, 15, 0, 0), 3.5)):    # Dec 3 10:00 EST, day
            add_transmission(self.spool, start, TG, seconds, tag="Test Disp")
        self.ids = [c["id"] for c in corpus.select(self.spool, self.corpus, {TG}).selected]
        self.d2a, self.d2b, self.n2, self.d3 = self.ids
        self.splits = root / "splits.json"
        self.server = self.make_server()
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True).start()

    def make_server(self):
        return label_page.make_server(self.corpus, port=0, by="frank")

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    request = _RefsCase.request

    def clips(self):
        status, _, body = self.request("GET", "/api/clips")
        self.assertEqual(status, 200)
        return json.loads(body)

    def clip(self, clip_id):
        return next(c for c in self.clips() if c["id"] == clip_id)

    def save(self, clip_id, text, fields=None, headers=None, host=None):
        body = json.dumps({"text": text, "fields": fields or {}})
        return self.request("PUT", "/labels/" + clip_id, body,
                            {"Content-Type": "application/json", **(headers or {})}, host=host)

    def guess(self, clip_id, text):
        labels.add_label(self.corpus, clip_id, text, tier="silver", model="opus", checks=False)


class Listing(PageCase):
    def test_the_queue_takes_turns_across_shift_days_and_day_and_night(self):
        self.assertEqual([c["id"] for c in self.clips()], [self.d2a, self.n2, self.d3, self.d2b])

    def test_each_clip_names_its_shift_day_and_band(self):
        c = self.clip(self.n2)
        self.assertEqual((c["shift_day"], c["band"]), ("2026-12-02", "night"))
        self.assertEqual(c["duration_s"], 3.0)

    def test_a_merged_guess_is_offered_as_the_draft(self):
        self.guess(self.d2a, "Engine 714.")
        c = self.clip(self.d2a)
        self.assertEqual((c["draft"], c["text"], c["gold"]), ("Engine 714.", "", False))
        self.assertIsNone(self.clip(self.d2b)["draft"])

    def test_the_engines_transcripts_are_listed_beside_it(self):
        labels.add_transcript(self.corpus, self.d2a, "p25", "engine 714")
        labels.add_transcript(self.corpus, self.d2a, "parakeet", "engine seven fourteen")
        self.assertEqual(self.clip(self.d2a)["engines"], {"p25": "engine 714", "parakeet": "engine seven fourteen"})

    def test_a_clip_selected_after_the_page_started_appears(self):
        add_transmission(self.spool, utc(2026, 12, 4, 15, 0, 0), TG, 4.0, tag="Test Disp")
        corpus.select(self.spool, self.corpus, {TG})
        self.assertEqual(len(self.clips()), 5)
        status, ctype, _ = self.request("GET", "/clips/20261204T150000000Z_%d.wav" % TG)
        self.assertEqual((status, ctype), (200, "audio/wav"))


def _call(day, hour, minute=0, second=0):
    """A manifest entry for a call starting at that Eastern Standard Time on that date."""
    start = utc(*day, hour, minute, second) + datetime.timedelta(hours=5)
    return {"id": start.strftime("%Y%m%dT%H%M%S000Z") + "_%d" % TG,
            "start": start.isoformat(timespec="milliseconds").replace("+00:00", "Z")}


def _bin(clip):
    """The three-hour bin of the shift day a call falls in, 0 for 07:00 to 10:00."""
    return dataset.shift_hour(clip["start"]) // 3


class RandomDraw(unittest.TestCase):
    """ADR 0015 action 1: from DRAWN_FROM on, held-out calls are drawn at random within the
    day, a seeded shuffle within each three-hour bin, the empty bins served first."""

    NEW = (2026, 12, 18)                       # a held-out shift day drawn at random
    OLD = (2026, 12, 15)                       # one from before, left as it was

    def day(self, day, per_bin=6):
        """per_bin calls in each of the day's eight three-hour bins, ten minutes apart."""
        first = utc(*day, 7) + datetime.timedelta(hours=5)
        out = []
        for b in range(8):
            for k in range(per_bin):
                t = first + datetime.timedelta(hours=3 * b, minutes=10 * k)
                out.append({"id": t.strftime("%Y%m%dT%H%M%S000Z") + "_%d" % TG,
                            "start": t.isoformat(timespec="milliseconds").replace("+00:00", "Z")})
        return out

    def queue(self, clips, held=("2026-12-15", "2026-12-18"), done=()):
        return label_page.queue(clips, first=held, done=done)

    def test_the_day_it_starts_is_the_one_the_adr_names(self):
        self.assertEqual(label_page.DRAWN_FROM, "2026-12-18")

    def test_the_first_eight_calls_are_one_from_each_three_hour_bin(self):
        order = self.queue(self.day(self.NEW))
        self.assertEqual(sorted(_bin(c) for c in order[:8]), list(range(8)))
        self.assertEqual(sorted(_bin(c) for c in order[8:16]), list(range(8)))

    def test_within_a_bin_the_order_is_not_oldest_first(self):
        clips = [_call(self.NEW, 7, m) for m in range(40)]         # forty calls, one bin
        order = self.queue(clips)
        self.assertEqual(sorted(c["id"] for c in order), sorted(c["id"] for c in clips))
        self.assertNotEqual([c["id"] for c in order], sorted(c["id"] for c in clips))
        self.assertNotEqual([c["id"] for c in order], sorted((c["id"] for c in clips), reverse=True))

    def test_the_draw_is_the_same_every_time_and_whatever_order_the_manifest_is_in(self):
        clips = self.day(self.NEW)
        self.assertEqual(self.queue(clips), self.queue(clips))
        self.assertEqual(self.queue(clips), self.queue(list(reversed(clips))))

    def test_a_call_that_arrives_later_does_not_reorder_the_others(self):
        clips = [_call(self.NEW, 7, m) for m in range(40)]
        before = [c["id"] for c in self.queue(clips)]
        late = _call(self.NEW, 9, 59)
        after = [c["id"] for c in self.queue(clips + [late]) if c["id"] != late["id"]]
        self.assertEqual(after, before)

    def test_bins_without_gold_are_served_before_a_bin_that_has_some(self):
        clips = self.day(self.NEW)
        morning = [c for c in clips if _bin(c) == 0]
        done = {morning[0]["id"], morning[3]["id"]}                 # two gold, 07:00 to 10:00
        waiting = [c for c in self.queue(clips, done=done) if c["id"] not in done]
        self.assertNotIn(0, [_bin(c) for c in waiting[:14]])        # two rounds of the other seven
        self.assertEqual(sorted(_bin(c) for c in waiting[14:22]), list(range(8)))

    def test_a_bin_with_no_calls_is_passed_over(self):
        clips = [c for c in self.day(self.NEW) if _bin(c) != 5]
        order = self.queue(clips)
        self.assertEqual(sorted(_bin(c) for c in order[:7]), [0, 1, 2, 3, 4, 6, 7])

    def test_a_held_out_day_from_before_keeps_its_order(self):
        clips = self.day(self.OLD)
        day = sorted((c for c in clips if _bin(c) < 4), key=lambda c: c["start"])
        night = sorted((c for c in clips if _bin(c) >= 4), key=lambda c: c["start"])
        turns = [c for pair in zip(day, night) for c in pair]
        self.assertEqual(self.queue(clips), turns)
        self.assertEqual(self.queue(clips, done={day[5]["id"]}), turns)

    def test_a_training_day_keeps_its_order_whatever_its_date(self):
        clips = self.day((2026, 12, 19))
        day = sorted((c for c in clips if _bin(c) < 4), key=lambda c: c["start"])
        night = sorted((c for c in clips if _bin(c) >= 4), key=lambda c: c["start"])
        self.assertEqual(self.queue(clips), [c for pair in zip(day, night) for c in pair])

    def test_held_out_days_still_come_before_the_rest(self):
        clips = self.day((2026, 12, 19), per_bin=1) + self.day(self.NEW, per_bin=1)
        self.assertEqual({dataset.shift_day(c["start"]) for c in self.queue(clips)[:8]}, {"2026-12-18"})


class RandomDrawOnThePage(PageCase):
    """The page tells the queue which calls are gold, so a bin with gold waits its turn."""

    def setUp(self):
        self._calls = [utc(2026, 12, 18, 12, 0, 0), utc(2026, 12, 18, 12, 30, 0),     # 07:00, 07:30 EST
                       utc(2026, 12, 18, 13, 0, 0), utc(2026, 12, 18, 16, 0, 0)]      # 08:00, 11:00 EST
        super().setUp()

    def make_server(self):
        for start in self._calls:
            add_transmission(self.spool, start, TG, 2.0, tag="Test Disp")
        corpus.select(self.spool, self.corpus, {TG})
        self.splits.write_text(json.dumps({"test": [], "dev": ["2026-12-18"]}))
        return label_page.make_server(self.corpus, port=0, by="frank", splits=self.splits)

    def test_once_a_bin_has_gold_the_other_bin_is_served_next(self):
        held = [c for c in self.clips() if c["split"] == "dev"]
        early = [c["id"] for c in held if c["start"] < "2026-12-18T15:00"]
        late = [c["id"] for c in held if c["start"] >= "2026-12-18T15:00"]
        self.assertEqual((len(early), len(late)), (3, 1))
        self.assertEqual(self.save(early[-1], "Engine 714.")[0], 200)
        waiting = [c["id"] for c in self.clips() if c["split"] == "dev" and not c["gold"]]
        self.assertEqual(waiting[0], late[0])
        self.assertEqual(self.clips()[0]["id"], early[-1])            # the gold call holds the bin's first turn


class HeldOutDaysFirst(PageCase):
    """With a splits file, the test and dev shift days are served before the rest."""

    def make_server(self):
        self.splits.write_text(json.dumps({"test": ["2026-12-03"], "dev": []}))
        return label_page.make_server(self.corpus, port=0, by="frank", splits=self.splits)

    def test_clips_on_held_out_days_come_first_then_the_usual_turns(self):
        self.assertEqual([c["id"] for c in self.clips()], [self.d3, self.d2a, self.n2, self.d2b])

    def test_each_clip_names_its_split(self):
        self.assertEqual([c["split"] for c in self.clips()], ["test", "train", "train", "train"])

    def test_held_out_days_take_turns_among_themselves(self):
        self.splits.write_text(json.dumps({"test": ["2026-12-03"], "dev": ["2026-12-02"]}))
        clips = self.clips()
        self.assertEqual([c["id"] for c in clips], [self.d2a, self.n2, self.d3, self.d2b])
        self.assertEqual([c["split"] for c in clips], ["dev", "dev", "test", "dev"])

    def test_the_splits_file_is_read_on_every_listing(self):
        self.splits.write_text(json.dumps({"test": [], "dev": []}))
        self.assertEqual([c["id"] for c in self.clips()], [self.d2a, self.n2, self.d3, self.d2b])

    def test_a_day_with_no_clips_yet_is_allowed(self):
        self.splits.write_text(json.dumps({"test": ["2026-12-03", "2026-12-12"], "dev": []}))
        self.assertEqual(self.clips()[0]["id"], self.d3)

    def test_a_broken_splits_file_is_reported_not_ignored(self):
        self.splits.write_text("{not json")
        status, _, body = self.request("GET", "/api/clips")
        self.assertEqual(status, 500)
        self.assertIn("splits", body.decode() if isinstance(body, bytes) else body)


class NoSplits(PageCase):
    def test_without_a_splits_file_every_clip_is_train(self):
        self.assertEqual({c["split"] for c in self.clips()}, {"train"})



class CallsToCheckAgain(PageCase):
    """Saved calls somebody should hear once more, each with a note, mixed into the list."""
    def make_server(self):
        self.first, self.review = self.splits.parent / "first.txt", self.splits.parent / "review.jsonl"
        return label_page.make_server(self.corpus, port=0, by="frank", first=self.first, review=self.review)

    def gold(self, clip_id, text="Engine 714."):
        return labels.add_label(self.corpus, clip_id, text, tier="gold", by="frank", fields={"quality": "clear"})["rev"]

    def ask(self, *asked):
        self.review.write_text("".join(json.dumps({"id": i, "rev": rev, "note": note}) + "\n" for i, rev, note in asked))

    def test_without_the_file_nothing_is_to_check(self):
        self.gold(self.d2a)
        self.assertIsNone(self.clip(self.d2a)["review"])

    def test_a_saved_call_comes_back_with_its_note_and_its_text(self):
        self.ask((self.d2b, self.gold(self.d2b), "Sample Drive?"))
        c = self.clips()[0]
        self.assertEqual((c["id"], c["review"], c["gold"], c["text"]), (self.d2b, "Sample Drive?", True, "Engine 714."))

    def test_they_are_spread_through_the_first_list(self):
        self.first.write_text("%s\n%s\n" % (self.d3, self.n2))
        self.ask((self.d2b, self.gold(self.d2b), "x"))
        self.assertEqual([c["id"] for c in self.clips()], [self.d3, self.d2b, self.n2, self.d2a])

    def test_saving_it_unchanged_is_an_answer_and_is_recorded_once(self):
        self.ask((self.d2b, self.gold(self.d2b), "x"))
        for _ in range(2):
            status, _, body = self.save(self.d2b, "Engine 714.", {"quality": "clear"})
            self.assertEqual(status, 200)
            self.assertIsNone(json.loads(body)["review"])
        self.assertEqual(len(labels.history(self.corpus, self.d2b)), 2)
        self.assertIsNone(self.clip(self.d2b)["review"])

    def test_a_correction_is_an_answer(self):
        self.ask((self.d2b, self.gold(self.d2b), "x"))
        self.save(self.d2b, "Engine 715.")
        c = self.clip(self.d2b)
        self.assertEqual((c["review"], c["text"]), (None, "Engine 715."))

    def test_a_call_that_is_not_gold_or_not_here_is_passed_over(self):
        self.ask((self.d2b, 1, "x"), ("20260101T000000000Z_4005", 1, "x"))
        self.assertEqual([c["id"] for c in self.clips()], [self.d2a, self.n2, self.d3, self.d2b])
        self.assertIsNone(self.clip(self.d2b)["review"])

    def test_a_damaged_file_is_said_not_skipped(self):
        for bad in ("not json\n", '{"id": "x"}\n'):
            self.review.write_text(bad)
            status, _, body = self.request("GET", "/api/clips")
            self.assertEqual(status, 500)
            self.assertIn(b"line 1", body if isinstance(body, bytes) else body.encode())


class HintsBesideADraft(PageCase):
    """What a check says about a draft, shown while that draft is the label in force."""
    def make_server(self):
        self.hints = self.splits.parent / "hints.jsonl"
        return label_page.make_server(self.corpus, port=0, by="frank", hints=self.hints)

    def hint(self, *rows):
        self.hints.write_text("".join(json.dumps({"id": i, "rev": rev, "note": note}) + "\n" for i, rev, note in rows))

    def test_a_draft_carries_its_hint_and_keeps_its_place(self):
        self.guess(self.d2b, "Example Rd.")
        usual = [c["id"] for c in self.clips()]
        self.assertIsNone(self.clip(self.d2b)["hint"])
        self.hint((self.d2b, 1, "Example Rd is not on the list."))
        self.assertEqual(self.clip(self.d2b)["hint"], "Example Rd is not on the list.")
        self.assertEqual([c["id"] for c in self.clips()], usual)

    def test_a_hint_about_an_older_draft_is_not_shown(self):
        self.guess(self.d2b, "Example Rd.")
        self.hint((self.d2b, 1, "x"))
        self.guess(self.d2b, "Example Road.")
        self.assertIsNone(self.clip(self.d2b)["hint"])

    def test_once_saved_the_hint_is_gone(self):
        self.guess(self.d2b, "Example Rd.")
        self.hint((self.d2b, 1, "x"))
        _, _, body = self.save(self.d2b, "Example Road.")
        self.assertIsNone(json.loads(body)["hint"])

    def test_a_damaged_file_is_said(self):
        self.hints.write_text("not json\n")
        self.assertEqual(self.request("GET", "/api/clips")[0], 500)


class HeldOutCallsAreUnmarked(PageCase):
    """ADR 0015 actions 15 and 16: a call on a test or dev day carries no hint beside its draft,
    and when its gold is brought back the page does not say what to listen for. A note steers
    the reference toward the list it came from, on the days every system is scored on."""

    def make_server(self):
        self.splits.write_text(json.dumps({"test": ["2026-12-03"], "dev": []}))
        self.hints, self.review = self.splits.parent / "hints.jsonl", self.splits.parent / "review.jsonl"
        return label_page.make_server(self.corpus, port=0, by="frank", splits=self.splits,
                                      hints=self.hints, review=self.review)

    def rows(self, path, *rows):
        path.write_text("".join(json.dumps({"id": i, "rev": rev, "note": note}) + "\n" for i, rev, note in rows))

    def gold(self, clip_id):
        return labels.add_label(self.corpus, clip_id, "Engine 714.", tier="gold", by="frank", fields={"quality": "clear"})["rev"]

    def test_a_held_out_draft_shows_no_hint_and_a_training_draft_keeps_its_own(self):
        self.guess(self.d3, "Example Rd.")
        self.guess(self.d2b, "Example Rd.")
        self.rows(self.hints, (self.d3, 1, "Example Rd is not on the list."), (self.d2b, 1, "Example Rd is not on the list."))
        self.assertIsNone(self.clip(self.d3)["hint"])
        self.assertEqual(self.clip(self.d2b)["hint"], "Example Rd is not on the list.")

    def test_held_out_gold_comes_back_to_be_heard_without_its_note(self):
        self.rows(self.review, (self.d3, self.gold(self.d3), "Sample Drive?"), (self.d2b, self.gold(self.d2b), "Sample Drive?"))
        self.assertEqual(self.clip(self.d3)["review"], "")
        self.assertEqual(self.clip(self.d2b)["review"], "Sample Drive?")

    def test_saving_it_is_still_the_answer(self):
        self.rows(self.review, (self.d3, self.gold(self.d3), "Sample Drive?"))
        _, _, body = self.save(self.d3, "Engine 714.", {"quality": "clear"})
        self.assertIsNone(json.loads(body)["review"])
        self.assertEqual(len(labels.history(self.corpus, self.d3)), 2)

    def test_a_day_that_joins_the_splits_loses_its_notes_at_the_next_listing(self):
        self.guess(self.d2b, "Example Rd.")
        self.rows(self.hints, (self.d2b, 1, "x"))
        self.assertEqual(self.clip(self.d2b)["hint"], "x")
        self.splits.write_text(json.dumps({"test": ["2026-12-03"], "dev": ["2026-12-02"]}))
        self.assertIsNone(self.clip(self.d2b)["hint"])

    def test_the_page_words_a_check_without_a_note(self):
        _, _, body = self.request("GET", "/")
        self.assertIn("Check again.", body if isinstance(body, str) else body.decode())


class ListingWithAFirstFile(PageCase):
    """A list of calls to serve before all others, in its order (Frank, 2026-12-15: "organize
    the calls so I get the goldens and silvers we need out of the way sooner")."""
    def make_server(self):
        self.splits.write_text(json.dumps({"test": ["2026-12-03"], "dev": []}))
        self.first = self.splits.parent / "first.txt"
        return label_page.make_server(self.corpus, port=0, by="frank", splits=self.splits, first=self.first)

    def test_without_the_file_the_order_is_the_usual_one(self):
        self.assertEqual([c["id"] for c in self.clips()], [self.d3, self.d2a, self.n2, self.d2b])

    def test_listed_calls_come_first_in_the_files_order_then_the_usual_order(self):
        self.first.write_text("# hardest first\n%s\n\n%s\n" % (self.d2b, self.n2))
        self.assertEqual([c["id"] for c in self.clips()], [self.d2b, self.n2, self.d3, self.d2a])

    def test_the_file_is_read_on_every_listing(self):
        self.first.write_text(self.n2 + "\n")
        self.assertEqual(self.clips()[0]["id"], self.n2)
        self.first.write_text(self.d2a + "\n")
        self.assertEqual(self.clips()[0]["id"], self.d2a)

    def test_unknown_and_repeated_ids_are_passed_over(self):
        self.first.write_text("20260101T000000000Z_4005\n%s\n%s\n" % (self.n2, self.n2))
        ids = [c["id"] for c in self.clips()]
        self.assertEqual(ids, [self.n2, self.d3, self.d2a, self.d2b])

    def test_a_call_already_gold_keeps_its_usual_place(self):
        self.first.write_text("%s\n%s\n" % (self.d2b, self.n2))
        self.save(self.d2b, "Engine 7 respond.")
        self.assertEqual([c["id"] for c in self.clips()], [self.n2, self.d3, self.d2a, self.d2b])

class Saving(PageCase):
    def test_a_save_is_a_gold_revision_with_the_guides_fields_and_the_labeler(self):
        self.guess(self.d2a, "Engine 741.")
        status, _, body = self.save(self.d2a, " Engine 714. ", {"quality": "rough", "clipped": True})
        self.assertEqual(status, 200)
        label = labels.current(self.corpus, self.d2a)
        self.assertEqual((label["tier"], label["by"], label["text"]), ("gold", "frank", "Engine 714."))
        self.assertEqual(label["fields"], {"quality": "rough", "clipped": True})
        self.assertEqual(len(labels.history(self.corpus, self.d2a)), 2)      # the guess is kept
        reply = json.loads(body)
        self.assertEqual((reply["text"], reply["gold"], reply["draft"]), ("Engine 714.", True, None))
        self.assertEqual(self.clip(self.d2a)["fields"], {"quality": "rough", "clipped": True})

    def test_a_correction_is_another_revision(self):
        self.save(self.d2a, "Engine 741.")
        self.save(self.d2a, "Engine 714.")
        self.assertEqual([h["text"] for h in labels.history(self.corpus, self.d2a)], ["Engine 741.", "Engine 714."])
        self.assertEqual(self.clip(self.d2a)["text"], "Engine 714.")

    def test_saving_the_same_label_again_adds_nothing(self):
        self.save(self.d2a, "Engine 714.", {"quality": "clear"})
        self.save(self.d2a, "Engine 714.", {"quality": "clear"})
        self.assertEqual(len(labels.history(self.corpus, self.d2a)), 1)

    def test_incomplete_is_saved_beside_the_text(self):
        status, _, _ = self.save(self.d2a, "Engine 714, box area 14.", {"incomplete": True})
        self.assertEqual(status, 200)
        self.assertEqual(labels.current(self.corpus, self.d2a)["fields"], {"incomplete": True})

    def test_a_tactical_dispatch_is_flagged_until_the_labeler_says_otherwise(self):
        fire = "Units operate on 7 Alpha 4, 100 Sample Road, house fire."
        self.guess(self.d2a, fire)
        self.guess(self.d2b, "Engine 714.")
        self.assertEqual((self.clip(self.d2a)["tactical"], self.clip(self.d2b)["tactical"]), (True, False))
        self.assertFalse(self.clip(self.d3)["tactical"])                       # no label yet
        self.assertEqual(self.save(self.d2a, fire)[0], 200)                    # gold from before the field
        self.assertTrue(self.clip(self.d2a)["tactical"])
        status, _, body = self.save(self.d2a, fire, {"tactical": False})
        self.assertEqual((status, json.loads(body)["tactical"]), (200, False))
        self.assertFalse(self.clip(self.d2a)["tactical"])
        self.assertEqual(labels.current(self.corpus, self.d2a)["fields"], {"tactical": False})

    def test_no_speech_is_saved_with_empty_text(self):
        status, _, _ = self.save(self.d2a, "", {"no_speech": True})
        self.assertEqual(status, 200)
        self.assertTrue(self.clip(self.d2a)["gold"])

    def test_a_drafts_fields_come_with_it_until_the_call_is_saved(self):
        fields = {"alarm_tone": True, "no_speech": True}
        labels.add_label(self.corpus, self.d2a, "", tier="silver", model="rule", checks=False, fields=fields)
        self.guess(self.d2b, "Engine 714.")
        self.assertEqual((self.clip(self.d2a)["draft_fields"], self.clip(self.d2b)["draft_fields"]), (fields, {}))
        self.save(self.d2a, "", {"no_speech": True})
        self.assertEqual((self.clip(self.d2a)["fields"], self.clip(self.d2a)["draft_fields"]), ({"no_speech": True}, {}))

    def test_an_open_mic_is_saved_and_comes_back_with_the_call(self):
        fields = {"open_mic": True, "no_speech": True}
        self.assertEqual(self.save(self.d2a, "", fields)[0], 200)
        self.assertEqual(self.clip(self.d2a)["fields"], fields)

    def test_a_label_that_breaks_the_guide_is_refused_with_the_reason_and_nothing_written(self):
        for text, fields in (("Engine [inaudible].", {}), ("Engine 714.", {"quality": "bad"}),
                             ("Engine 714.", {"no_speech": True}), ("Engine 714.", {"loud": True})):
            status, _, body = self.save(self.d2a, text, fields)
            self.assertEqual(status, 400, (text, fields))
            self.assertTrue(body.strip())
        self.assertEqual(labels.history(self.corpus, self.d2a), [])

    def test_a_body_that_is_not_the_json_asked_for_is_refused(self):
        for body in ("Engine 714.", "[]", '{"text": 5, "fields": {}}', '{"text": "x", "fields": []}'):
            status, _, _ = self.request("PUT", "/labels/" + self.d2a, body)
            self.assertEqual(status, 400, body)
        self.assertEqual(labels.history(self.corpus, self.d2a), [])

    def test_an_unknown_clip_is_not_found(self):
        self.assertEqual(self.save("20260101T000000000Z_1", "Engine 714.")[0], 404)
        self.assertEqual(self.save("..%2Fx", "Engine 714.")[0], 404)


class Serving(PageCase):
    def test_listens_on_loopback_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_the_page_is_html_with_a_content_security_policy_and_names_the_guides_fields(self):
        status, ctype, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertTrue(ctype.startswith("text/html"))
        for word in ("clear", "rough", "poor", "clipped", "overlap", "no_speech", "unsure", "incomplete", "tactical", "open_mic", "alarm_tone", "attention_tone", "[?]"):
            self.assertIn(word.encode(), body)

    def test_audio_is_served_for_manifest_clips_only(self):
        status, ctype, body = self.request("GET", "/clips/%s.wav" % self.d2a)
        self.assertEqual((status, ctype), (200, "audio/wav"))
        self.assertEqual(body, (self.corpus / "clips" / (self.d2a + ".wav")).read_bytes())
        self.assertEqual(self.request("GET", "/clips/nope.wav")[0], 404)
        self.assertEqual(self.request("GET", "/manifest.json")[0], 404)

    def test_another_host_or_origin_is_refused(self):
        self.assertEqual(self.request("GET", "/api/clips", host="evil.example")[0], 403)
        self.assertEqual(self.request("GET", "/api/clips", headers={"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.save(self.d2a, "Engine 714.", host="evil.example")[0], 403)
        self.assertEqual(self.save(self.d2a, "Engine 714.", headers={"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(labels.history(self.corpus, self.d2a), [])


class Cli(unittest.TestCase):
    def test_label_refuses_a_corpus_without_a_manifest(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["label", "--corpus", tmp, "--port", "0"]), 2)

    def test_label_refuses_a_missing_splits_file(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()) as err:
            spool, corp = pathlib.Path(tmp) / "spool", pathlib.Path(tmp) / "corpus"
            add_transmission(spool, utc(2026, 12, 2, 15, 0, 0), TG, 2.0, tag="Test Disp")
            corpus.select(spool, corp, {TG})
            rc = cli.main(["label", "--corpus", str(corp), "--port", "0", "--splits", str(corp / "none.json")])
        self.assertEqual(rc, 2)
        self.assertIn("no splits file", err.getvalue())


class RepoSplits(unittest.TestCase):
    def test_the_repos_splits_file_loads_and_holds_out_test_and_dev_days(self):
        from bakeoff import dataset
        splits = dataset.load_splits(pathlib.Path(__file__).resolve().parents[2] / "config" / "splits.json")
        self.assertTrue(splits["test"])
        self.assertTrue(splits["dev"])


if __name__ == "__main__":
    unittest.main()
