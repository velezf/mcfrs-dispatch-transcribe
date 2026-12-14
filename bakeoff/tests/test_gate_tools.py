"""The parts of infra/aws/rehearsal_gates.py and token_ceiling.py that need no model. The
gates themselves need torch and the real model: they were run on a tiny random model on a
CPU when written (2026-12-14), with and without the padding fix, and are proven on the
instance by `train-job.sh --gates-only`."""
import importlib.util
import json
import pathlib
import tempfile
import unittest

from bakeoff.tests.helpers import write_wav

REPO = pathlib.Path(__file__).resolve().parents[2]


def tool(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "infra/aws" / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class TestRows(unittest.TestCase):
    def test_training_calls_are_taken_once_each_and_ordered_by_length(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            for name, secs in (("a", 3.0), ("b", 1.0), ("c", 2.0)):
                write_wav(d / (name + ".wav"), secs)
            lines = [{"audio": str(d / (n + ".wav")), "text": "x"} for n in ("a", "b", "a", "c", "a")]   # gold repeated
            (d / "train.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
            gates = tool("rehearsal_gates")
            rows = gates.rows_by_length(d / "train.jsonl")
            self.assertEqual([pathlib.Path(r["audio"]).stem for r in rows], ["b", "c", "a"])
            self.assertEqual(gates.seconds(str(d / "a.wav")), 3.0)


class TestCeiling(unittest.TestCase):
    def test_a_transcript_near_the_limit_counts_as_at_the_ceiling(self):
        ceiling = tool("token_ceiling")
        self.assertEqual(ceiling.count([10, 503, 504, 512], 512), (4, 2, 512))
        self.assertEqual(ceiling.count([], 512), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
