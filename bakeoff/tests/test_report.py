"""The report: per-engine field accuracy, corpus WER, wall time, RTF and peak RSS.

The corpus here is written by hand the way `select`, `run` and the matching step lay it
out; transcripts and field values are invented.
"""
import json
import pathlib
import tempfile
import unittest

from bakeoff import report
from bakeoff.fields import FieldsError

MB = 1_000_000


def m(value):
    return {"matched": True, "value": value}


def doc(units=(), call_type=None, address=None):
    return {"units": list(units), "call_type": call_type, "address": address}


class CorpusCase(unittest.TestCase):
    CLIPS = [("c1", 2.0), ("c2", 4.0), ("c3", 6.0)]

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.corpus = pathlib.Path(self._tmp.name) / "corpus"
        (self.corpus / "refs").mkdir(parents=True)
        clips = [{"id": cid, "wav": "clips/%s.wav" % cid, "reference": "refs/%s.txt" % cid,
                  "tgid": 4005, "duration_s": d} for cid, d in self.CLIPS]
        (self.corpus / "manifest.json").write_text(json.dumps({"format": 1, "selection": {}, "clips": clips}))

    def tearDown(self):
        self._tmp.cleanup()

    def ref(self, cid, text, fields=None):
        (self.corpus / "refs" / (cid + ".txt")).write_text(text)
        if fields is not None:
            (self.corpus / "refs" / (cid + ".fields.json")).write_text(json.dumps(fields))

    def engine(self, name, clips, transcripts=None, fields=None):
        run = self.corpus / "runs" / name
        run.mkdir(parents=True)
        results = {"engine": name, "platform": {"system": "Linux", "machine": "aarch64"},
                   "clips": [{"id": cid, "status": st, "returncode": 0 if st == "ok" else 1,
                              "wall_s": w, "peak_rss_bytes": rss, "error": None if st == "ok" else st}
                             for cid, st, w, rss in clips]}
        (run / "results.json").write_text(json.dumps(results))
        for cid, text in (transcripts or {}).items():
            (run / (cid + ".txt")).write_text(text + "\n")
        for cid, f in (fields or {}).items():
            (run / (cid + ".fields.json")).write_text(json.dumps(f))


class Build(CorpusCase):
    def setUp(self):
        super().setUp()
        self.ref("c1", "Engine seven oh eight, structure fire.",
                 doc([m("E708")], m("Fire"), m("1 Example Rd")))
        self.ref("c2", "Medic 708 respond", doc([m("M708")], m("Medical"), None))
        self.ref("c3", "")                                   # not transcribed yet
        self.engine("alpha",
                    [("c1", "ok", 1.0, 100 * MB), ("c2", "ok", 2.0, 200 * MB), ("c3", "ok", 3.0, 150 * MB)],
                    {"c1": "engine 708 structure fire", "c2": "medic 709 respond", "c3": "anything"},
                    {"c1": doc([m("E708")], m("Fire"), m("1 Example Rd")),
                     "c2": doc([m("M709")], m("Medical"), None)})
        self.engine("beta",
                    [("c1", "failed", 0.5, 10 * MB), ("c2", "timeout", 9.0, 20 * MB), ("c3", "ok", 6.0, 30 * MB)],
                    {"c3": "anything"})

    def engines(self):
        return {e["name"]: e for e in report.build(self.corpus)["engines"]}

    def test_corpus_counts(self):
        r = report.build(self.corpus)
        self.assertEqual((r["clips"], r["audio_s"]), (3, 12.0))
        self.assertEqual((r["references_filled"], r["reference_fields"]), (2, 2))

    def test_corpus_wer_over_filled_references(self):
        e = self.engines()
        self.assertAlmostEqual(e["alpha"]["wer"], 1 / 7)       # 709 for 708, of 4 + 3 words
        self.assertEqual(e["alpha"]["wer_clips"], 2)

    def test_failed_and_timed_out_clips_count_as_empty_transcripts(self):
        self.assertAlmostEqual(self.engines()["beta"]["wer"], 1.0)

    def test_field_accuracy(self):
        f = self.engines()["alpha"]["fields"]
        self.assertAlmostEqual(f["units"]["recall"], 0.5)
        self.assertAlmostEqual(f["units"]["precision"], 0.5)
        self.assertAlmostEqual(f["call_type"]["accuracy"], 1.0)
        self.assertEqual(f["address"]["correct"], 1)
        self.assertEqual(f["address"]["n/a"], 1)

    def test_engine_without_any_field_files_is_not_scored(self):
        e = self.engines()["beta"]
        self.assertIsNone(e["fields"])
        self.assertEqual(e["field_files"], 0)

    def test_timing_from_ok_clips(self):
        a, b = self.engines()["alpha"], self.engines()["beta"]
        self.assertAlmostEqual(a["wall_median_s"], 2.0)
        self.assertAlmostEqual(a["wall_p90_s"], 2.8)
        self.assertAlmostEqual(a["rtf"], 6.0 / 12.0)
        self.assertEqual(a["peak_rss_bytes"], 200 * MB)
        self.assertAlmostEqual(b["wall_median_s"], 6.0)
        self.assertAlmostEqual(b["wall_p90_s"], 6.0)
        self.assertAlmostEqual(b["rtf"], 1.0)
        self.assertEqual(b["peak_rss_bytes"], 30 * MB)

    def test_status_counts(self):
        b = self.engines()["beta"]
        self.assertEqual((b["ok"], b["failed"], b["timeout"], b["error"], b["not_run"]), (1, 1, 1, 0, 0))

    def test_markdown(self):
        text = report.render(report.build(self.corpus))
        self.assertIn("| alpha |", text)
        self.assertIn("| beta |", text)
        self.assertIn("does not decide", text)
        self.assertIn("50.0 % (1/2)", text)                   # alpha units recall
        self.assertIn("14.3 %", text)                         # alpha WER
        self.assertIn("not scored", text)                     # beta fields

    def test_write_puts_the_report_in_the_corpus_directory(self):
        path = report.write(self.corpus)
        self.assertEqual(path, self.corpus / "report.md")
        self.assertIn("| alpha |", path.read_text())


class Edges(CorpusCase):
    def test_no_engine_runs_yet(self):
        r = report.build(self.corpus)
        self.assertEqual(r["engines"], [])
        self.assertIn("No engine runs", report.render(r))

    def test_clip_the_engine_never_ran_is_counted_and_scored_empty(self):
        self.ref("c1", "engine 708")
        self.ref("c2", "medic 708")
        self.engine("alpha", [("c1", "ok", 1.0, MB)], {"c1": "engine 708"})
        e = report.build(self.corpus)["engines"][0]
        self.assertEqual(e["not_run"], 2)
        self.assertAlmostEqual(e["wer"], 2 / 4)

    def test_no_ok_clips_leaves_timing_empty(self):
        self.engine("alpha", [("c1", "error", 0.0, None)])
        e = report.build(self.corpus)["engines"][0]
        self.assertIsNone(e["wall_median_s"])
        self.assertIsNone(e["rtf"])
        self.assertIsNone(e["peak_rss_bytes"])
        report.render(report.build(self.corpus))              # renders without numbers

    def test_malformed_fields_file_is_an_error(self):
        self.ref("c1", "engine 708", doc([m("E708")]))
        self.engine("alpha", [("c1", "ok", 1.0, MB)], {"c1": "engine 708"}, {"c1": {"units": "E708"}})
        with self.assertRaises(FieldsError):
            report.build(self.corpus)


if __name__ == "__main__":
    unittest.main()


class OwnDrafts(CorpusCase):
    """A reference corrected from an engine's draft leans toward that engine: it is not scored there."""

    def setUp(self):
        super().setUp()
        self.ref("c1", "medic seven oh eight respond", doc([m("M708")]))
        self.ref("c2", "engine seven oh eight respond", doc([m("E708")]))
        self.ref("c3", "")
        for name in ("alpha", "beta"):
            self.engine(name, [("c1", "ok", 1.0, MB), ("c2", "ok", 1.0, MB), ("c3", "ok", 1.0, MB)],
                        {"c1": "medic 708 respond", "c2": "engine 709 respond"},
                        {"c1": doc([m("M708")]), "c2": doc([m("E709")])})
        (self.corpus / "refs" / "c1.draft.json").write_text('{"engine": "alpha"}')
        (self.corpus / "refs" / "c2.draft.json").write_text('{"engine": null}')
        self.rep = report.build(self.corpus)
        self.by_name = {e["name"]: e for e in self.rep["engines"]}

    def test_an_engine_is_not_scored_on_the_clips_it_drafted(self):
        alpha, beta = self.by_name["alpha"], self.by_name["beta"]
        self.assertEqual((alpha["wer_clips"], beta["wer_clips"]), (1, 2))
        self.assertEqual(alpha["fields"]["units"]["tp"], 0)          # only c2, where it misheard
        self.assertEqual(beta["fields"]["units"]["tp"], 1)
        self.assertEqual(alpha["own_drafts"], 1)
        c1 = alpha["per_clip"][0]
        self.assertTrue(c1["own_draft"])
        self.assertIsNone(c1["wer"])

    def test_the_report_counts_drafts_per_engine_and_says_what_was_left_out(self):
        self.assertEqual(self.rep["drafts"], {"alpha": 1})
        text = report.render(self.rep)
        self.assertIn("not scored on the clips whose reference it drafted", text)
        self.assertIn("own draft", text)

    def test_a_bad_draft_record_is_an_error_not_a_silent_score(self):
        (self.corpus / "refs" / "c2.draft.json").write_text("{not json")
        from bakeoff import corpus
        with self.assertRaises(corpus.SelectionError):
            report.build(self.corpus)
