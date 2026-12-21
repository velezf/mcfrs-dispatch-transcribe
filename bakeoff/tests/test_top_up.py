"""The top-up of the earlier held-out days (ADR 0015 actions 2 and 3, R1): their gold came from
the first hours of each band, so each gets four more calls from each of its six thin
three-hour bins, drawn the way the correction page draws a held-out day."""
import contextlib
import datetime
import io
import json
import pathlib
import shutil
import tempfile
import unittest

from bakeoff import corpus, dataset, label_page, labels, top_up
from bakeoff.tests.helpers import add_transmission, utc

DISPATCH = 4005
SPLITS = {"dev": ["2026-12-04", "2026-12-09", "2026-12-18"], "test": ["2026-12-06"]}


def main(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = top_up.main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


class TopUpCase(unittest.TestCase):
    """Two dev days and a test day before the page's random draw, a dev day in it, and a training
    day. Every three-hour bin of a shift day holds six calls, but for one bin of 2026-12-09 that
    holds two. On each day the first bin of each band has three gold calls, as the old order left it."""

    @classmethod
    def setUpClass(cls):
        cls._made = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._made.cleanup)
        made = pathlib.Path(cls._made.name)
        for day in (4, 5, 6, 9, 18):
            for b in range(8):
                for n in range(2 if (day, b) == (9, 6) else 6):
                    start = utc(2026, 12, day, 12, 0, 0) + datetime.timedelta(hours=3 * b, minutes=10 * n)
                    add_transmission(made / "spool", start, DISPATCH, 8.5, tag="Test Disp")
        corpus.select(made / "spool", made / "label", {DISPATCH}, min_s=8)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)
        self.label = self.root / "label"                                   # the manifest; no test here reads audio
        shutil.copytree(pathlib.Path(self._made.name) / "label", self.label, ignore=shutil.ignore_patterns("clips"))
        self.clips = corpus.load_manifest(self.label)
        self.split_of = {day: name for name, days in SPLITS.items() for day in days}
        self.splits = self.root / "splits.json"
        self.splits.write_text(json.dumps(SPLITS))
        for day in ("2026-12-04", "2026-12-06", "2026-12-09"):
            for b in (0, 4):
                for clip in self.of(day, b)[:3]:
                    self.hear(clip)
        self.list = self.label / "top-up.txt"

    def bin(self, clip_id):
        start = next(c["start"] for c in self.clips if c["id"] == clip_id)
        return dataset.shift_day(start), dataset.shift_hour(start) // label_page.BIN_HOURS

    def of(self, day, b):
        return [c["id"] for c in self.clips if self.bin(c["id"]) == (day, b)]

    def hear(self, clip):
        labels.add_label(self.label, clip, "Medic 799, copy", "gold", {"quality": "clear"}, by="test")

    def draft(self, clip):
        labels.add_label(self.label, clip, "Medic 799, copy", "silver", model="a-model", checks=True)

    def gold(self):
        out = set()
        for c in self.clips:
            cur = labels.current(self.label, c["id"])
            if cur is not None and cur["tier"] == "gold":
                out.add(c["id"])
        return out

    def drawn(self, **kw):
        return top_up.draw(self.clips, self.split_of, self.gold(), **kw)


class TestDraw(TopUpCase):
    def test_four_calls_from_each_of_the_six_bins_with_the_least_gold(self):
        ids = [i for i in self.drawn() if self.bin(i)[0] == "2026-12-04"]
        self.assertEqual(len(ids), 24)
        self.assertEqual(len(set(ids)), 24)
        per_bin = {b: sum(1 for i in ids if self.bin(i)[1] == b) for b in range(8)}
        self.assertEqual(per_bin, {0: 0, 1: 4, 2: 4, 3: 4, 4: 0, 5: 4, 6: 4, 7: 4})

    def test_the_thin_bins_are_found_by_their_gold_not_by_their_place_in_the_day(self):
        for clip in self.of("2026-12-04", 2)[:4] + self.of("2026-12-04", 7)[:5]:
            self.hear(clip)                                                 # now bins 2 and 7 hold the most gold
        ids = [i for i in self.drawn() if self.bin(i)[0] == "2026-12-04"]
        self.assertEqual(sorted({self.bin(i)[1] for i in ids}), [0, 1, 3, 4, 5, 6])

    def test_a_call_already_gold_is_never_drawn(self):
        self.hear(self.of("2026-12-04", 1)[0])
        self.assertEqual(set(self.drawn()) & self.gold(), set())

    def test_within_a_bin_the_calls_are_the_first_of_the_pages_draw(self):
        ids = self.drawn()
        by_time = True
        for b in (1, 2, 3, 5, 6, 7):
            waiting = [i for i in self.of("2026-12-04", b) if i not in self.gold()]
            got = [i for i in ids if self.bin(i) == ("2026-12-04", b)]
            self.assertEqual(got, sorted(waiting, key=label_page._draw)[:4])
            by_time = by_time and got == sorted(waiting)[:4]
        self.assertFalse(by_time)                                           # not the first calls of each bin by the clock
        self.assertEqual(ids, self.drawn())                                 # the same on any machine

    def test_a_bin_with_fewer_calls_gives_what_it_has(self):
        ids = [i for i in self.drawn() if self.bin(i)[0] == "2026-12-09"]
        self.assertEqual(sum(1 for i in ids if self.bin(i)[1] == 6), 2)
        self.assertEqual(len(ids), 22)

    def test_only_the_named_splits_days_from_before_the_random_draw(self):
        self.assertEqual({self.bin(i)[0] for i in self.drawn()}, {"2026-12-04", "2026-12-09"})
        self.assertEqual({self.bin(i)[0] for i in self.drawn(splits=("test",))}, {"2026-12-06"})
        self.assertEqual({self.bin(i)[0] for i in self.drawn(splits=("dev", "test"))},
                         {"2026-12-04", "2026-12-06", "2026-12-09"})

    def test_the_days_and_their_bins_take_turns(self):
        ids = self.drawn()
        self.assertEqual([self.bin(i)[0] for i in ids[:4]], ["2026-12-04", "2026-12-09"] * 2)
        first_round = ids[:12]                                              # one call from every thin bin of both days
        self.assertEqual(sorted(self.bin(i) for i in first_round),
                         sorted((d, b) for d in ("2026-12-04", "2026-12-09") for b in (1, 2, 3, 5, 6, 7)))

    def test_no_draft_has_a_say_in_the_draw(self):
        before = self.drawn()
        self.draft(before[0])
        self.draft(before[5])
        self.assertEqual(self.drawn(), before)

    def test_a_split_without_such_a_day_is_refused(self):
        with self.assertRaisesRegex(top_up.TopUpError, "no held-out day"):
            top_up.draw(self.clips, {"2026-12-18": "dev"}, set())


class TestStateAndBring(TopUpCase):
    def test_the_state_counts_listed_and_gold_calls_by_day(self):
        ids = self.drawn()
        for clip in [i for i in ids if self.bin(i)[0] == "2026-12-04"][:5]:
            self.hear(clip)
        s = top_up.state(ids, self.label)
        self.assertEqual((s["listed"], s["gold"], s["missing"]), (46, 5, 0))
        self.assertEqual(s["days"], {"2026-12-04": {"listed": 24, "gold": 5}, "2026-12-09": {"listed": 22, "gold": 0}})

    def test_a_listed_call_the_manifest_lacks_is_counted_not_lost(self):
        ids = self.drawn() + ["20261204T000000000Z_4005"]
        self.assertEqual(top_up.state(ids, self.label)["missing"], 1)

    def test_bring_puts_the_waiting_calls_at_the_top_of_the_pages_list_in_the_draws_order(self):
        ids = self.drawn()
        first = self.label / "first.txt"
        other = self.of("2026-12-05", 0)[:2]
        first.write_text("".join(i + "\n" for i in [ids[7]] + other))
        self.hear(ids[0])
        self.hear(ids[3])
        r = top_up.bring(ids, self.label, first)
        waiting = [i for n, i in enumerate(ids) if n not in (0, 3)]
        self.assertEqual(first.read_text().split(), waiting + other)        # none twice, the rest below
        self.assertEqual((r["waiting"], r["gold"]), (44, 2))

    def test_bring_makes_the_list_where_there_is_none(self):
        ids = self.drawn()
        first = self.label / "first.txt"
        top_up.bring(ids, self.label, first)
        self.assertEqual(first.read_text().split(), ids)


class TestCommandLine(TopUpCase):
    def test_draw_once_bring_and_count_and_print_no_call(self):
        code, out, err = main("draw", "--corpus", self.label, "--splits", self.splits, "--split", "dev", "--out", self.list)
        self.assertEqual(code, 0, err)
        ids = self.list.read_text().split()
        self.assertEqual(ids, self.drawn())
        self.assertIn("46 calls", out)
        self.assertIn("2026-12-09: 22", out)
        code, _, err = main("draw", "--corpus", self.label, "--splits", self.splits, "--split", "dev", "--out", self.list)
        self.assertEqual(code, 2)
        self.assertIn("already", err)
        first = self.label / "first.txt"
        code, out, err = main("bring", "--corpus", self.label, "--list", self.list, "--first", first)
        self.assertEqual(code, 0, err)
        self.assertEqual(first.read_text().split(), ids)
        self.hear(ids[0])
        code, out, err = main("count", "--corpus", self.label, "--list", self.list)
        self.assertEqual(code, 0, err)
        self.assertIn("1 of 46", out)
        self.assertIn("2026-12-04: 1 of 24", out)
        for clip in ids:
            self.assertNotIn(clip, out)
        self.assertNotIn("Medic", out)

    def test_a_list_that_cannot_be_read_is_an_error(self):
        code, _, err = main("count", "--corpus", self.label, "--list", self.root / "nothing.txt")
        self.assertEqual(code, 2)
        self.assertIn("cannot read", err)


if __name__ == "__main__":
    unittest.main()
