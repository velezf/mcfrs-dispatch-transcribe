"""Field scoring after matching: units as set overlap, call type and address per clip.

Field values are invented; real ones come from the matching step (ADR 0005).
"""
import json
import pathlib
import tempfile
import unittest

from bakeoff import fields
from bakeoff.fields import CORRECT, MISSING, NA, UNSCORED, WRONG, FieldsError


def m(value):
    return {"matched": True, "value": value}


UNMATCHED = {"matched": False, "value": None}


def doc(units=(), call_type=None, address=None):
    return {"units": list(units), "call_type": call_type, "address": address}


class Load(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, obj):
        p = self.dir / "c1.fields.json"
        p.write_text(obj if isinstance(obj, str) else json.dumps(obj))
        return p

    def test_valid_document(self):
        d = doc([m("E708"), UNMATCHED], m("Structure fire"), None)
        d["raw_text"] = "extra keys are ignored"
        self.assertEqual(fields.load_fields(self.write(d))["call_type"], m("Structure fire"))

    def test_missing_file_is_none(self):
        self.assertIsNone(fields.load_fields(self.dir / "absent.fields.json"))

    def test_malformed_documents_name_the_file(self):
        bad = [
            "{not json",
            [],
            {"units": [], "call_type": None},                       # address key missing
            {"units": {}, "call_type": None, "address": None},       # units not a list
            doc([{"matched": "yes", "value": "E708"}]),              # matched not a bool
            doc([], {"matched": True, "value": None}),               # matched without a value
            doc([], None, {"matched": True, "value": ""}),           # matched with an empty value
            doc([], "Structure fire"),                               # scalar not an object
        ]
        for b in bad:
            with self.assertRaisesRegex(FieldsError, "c1.fields.json", msg=repr(b)):
                fields.load_fields(self.write(b))


class ScalarFields(unittest.TestCase):
    def outcome(self, ref, hyp, key="call_type"):
        return getattr(fields.score_clip(doc(**{key: ref}), None if hyp is None else doc(**{key: hyp})), key)

    def test_same_matched_value_is_correct(self):
        self.assertEqual(self.outcome(m("Structure fire"), m("Structure fire")), CORRECT)

    def test_comparison_ignores_case_and_surrounding_space(self):
        self.assertEqual(self.outcome(m("Structure fire"), m(" structure FIRE ")), CORRECT)

    def test_different_matched_value_is_wrong(self):
        self.assertEqual(self.outcome(m("Structure fire"), m("Vehicle fire")), WRONG)

    def test_unmatched_or_absent_engine_field_is_missing(self):
        self.assertEqual(self.outcome(m("Structure fire"), UNMATCHED), MISSING)
        self.assertEqual(fields.score_clip(doc(call_type=m("X")), doc()).call_type, MISSING)

    def test_no_engine_fields_file_is_missing(self):
        self.assertEqual(fields.score_clip(doc(address=m("1 Example Rd")), None).address, MISSING)

    def test_field_absent_from_reference(self):
        self.assertEqual(fields.score_clip(doc(), doc()).address, NA)
        self.assertEqual(self.outcome(None, UNMATCHED, "address"), NA)
        # The engine claims an address the reference transcript does not contain.
        self.assertEqual(self.outcome(None, m("1 Example Rd"), "address"), WRONG)

    def test_reference_that_did_not_match_is_unscored(self):
        self.assertEqual(self.outcome(UNMATCHED, m("1 Example Rd"), "address"), UNSCORED)
        self.assertEqual(self.outcome(UNMATCHED, None, "address"), UNSCORED)


class Units(unittest.TestCase):
    def test_set_overlap(self):
        s = fields.score_clip(doc([m("E708"), m("M708")]), doc([m("E708"), m("T708")]))
        self.assertEqual((s.units_tp, s.units_fn, s.units_fp), (1, 1, 1))
        self.assertFalse(s.units_exact)

    def test_exact_set_ignores_order_case_and_duplicates(self):
        s = fields.score_clip(doc([m("E708"), m("M708")]), doc([m("m708"), m("E708"), m("E708")]))
        self.assertEqual((s.units_tp, s.units_fn, s.units_fp), (2, 0, 0))
        self.assertTrue(s.units_exact)

    def test_unmatched_units_do_not_count_on_either_side(self):
        s = fields.score_clip(doc([m("E708"), UNMATCHED]), doc([m("E708"), UNMATCHED]))
        self.assertEqual((s.units_tp, s.units_fn, s.units_fp), (1, 0, 0))
        self.assertEqual(s.units_ref_unmatched, 1)

    def test_no_engine_fields_file_misses_every_unit(self):
        s = fields.score_clip(doc([m("E708"), m("M708")]), None)
        self.assertEqual((s.units_tp, s.units_fn, s.units_fp), (0, 2, 0))

    def test_no_units_on_either_side_has_no_exact_verdict(self):
        self.assertIsNone(fields.score_clip(doc(), doc()).units_exact)


class Aggregate(unittest.TestCase):
    def test_accuracy_counts_and_unit_rates(self):
        scores = [
            fields.score_clip(doc([m("E708"), m("M708")], m("Fire"), m("1 Example Rd")),
                              doc([m("E708")], m("Fire"), m("2 Example Rd"))),
            fields.score_clip(doc([m("T708")], m("Medical"), UNMATCHED),
                              doc([m("T708"), m("E709")], UNMATCHED, m("3 Example Rd"))),
            fields.score_clip(doc([], None, None), doc([], None, None)),
        ]
        a = fields.aggregate(scores)
        self.assertEqual(a["clips"], 3)
        self.assertEqual(a["call_type"]["correct"], 1)
        self.assertEqual(a["call_type"]["missing"], 1)
        self.assertEqual(a["call_type"][NA], 1)
        self.assertAlmostEqual(a["call_type"]["accuracy"], 0.5)
        self.assertEqual(a["address"]["wrong"], 1)
        self.assertEqual(a["address"][UNSCORED], 1)
        self.assertAlmostEqual(a["address"]["accuracy"], 0.0)
        u = a["units"]
        self.assertEqual((u["tp"], u["fn"], u["fp"]), (2, 1, 1))
        self.assertAlmostEqual(u["recall"], 2 / 3)
        self.assertAlmostEqual(u["precision"], 2 / 3)
        self.assertEqual((u["exact"], u["exact_of"]), (0, 2))

    def test_nothing_to_score(self):
        a = fields.aggregate([])
        self.assertEqual(a["clips"], 0)
        self.assertIsNone(a["call_type"]["accuracy"])
        self.assertIsNone(a["units"]["recall"])
        self.assertIsNone(a["units"]["precision"])


if __name__ == "__main__":
    unittest.main()
