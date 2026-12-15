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


class FakeBench:
    """What gate_memory touches, with a card whose peak grows by 1 GB each optimizer step."""
    cuda = True

    def __init__(self, first_gb):
        bench = self
        self.steps, self.first_gb = 0, first_gb

        class P:
            requires_grad, dtype = True, "torch.float32"
            def numel(self): return 10

        class Model:
            def parameters(self): return [P()]
            def train(self): pass
            def eval(self): pass

        class Optimizer:
            def __init__(self, params, lr): pass
            def step(self): bench.steps += 1
            def zero_grad(self, set_to_none=True): pass

        class Loss:
            loss = None
            def backward(self): pass
        Loss.loss = Loss()

        class Cuda:
            def reset_peak_memory_stats(self): pass
            def max_memory_allocated(self): return (bench.first_gb + max(bench.steps - 1, 0)) * 2 ** 30

        class Torch:
            cuda = Cuda()
            class optim:
                AdamW = Optimizer
        self.model, self.torch, self._loss = Model(), Torch(), Loss

    def batch(self, rows): return rows
    def forward(self, batch): return self._loss
    def per_row(self, batch): return []


class TestMemoryGate(unittest.TestCase):
    """2026-12-14: float32 at batch 8 passed the gate at 18.2 GB after one step, under a limit
    of 21 GB on a 22 GB card, and ran out of memory at step 3 of the arm."""
    def setUp(self):
        self.gates = tool("rehearsal_gates")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rows = []
        for i in range(4):
            wav = pathlib.Path(self.tmp.name) / ("c%d.wav" % i)
            write_wav(wav, seconds=1 + i)
            self.rows.append({"audio": str(wav), "text": "x"})

    def test_the_limit_is_four_fifths_of_the_card_unless_stated(self):
        self.assertAlmostEqual(self.gates.memory_limit_gb(None, 22.0), 17.6)
        self.assertAlmostEqual(self.gates.memory_limit_gb(None, 44.7), 35.76)
        self.assertEqual(self.gates.memory_limit_gb(30.0, 44.7), 30.0)
        self.assertIsNone(self.gates.memory_limit_gb(None, None))              # no GPU: nothing to compare with

    def test_the_peak_is_read_after_several_optimizer_steps_not_one(self):
        bench = FakeBench(first_gb=16.0)
        result = self.gates.gate_memory(bench, self.rows, 2, 17.6, False, steps=3)
        self.assertEqual(bench.steps, 3)
        self.assertEqual(result["optimizer_steps"], 3)
        self.assertEqual(result["peak_gb_after_first_step"], 16.0)
        self.assertEqual(result["peak_gb"], 18.0)
        self.assertFalse(result["pass"])                                       # one step alone would have passed

    def test_a_run_that_stays_under_the_limit_passes(self):
        self.assertTrue(self.gates.gate_memory(FakeBench(first_gb=10.0), self.rows, 2, 17.6, False, steps=3)["pass"])

    def test_without_a_gpu_it_passes_only_when_that_is_allowed(self):
        bench = FakeBench(first_gb=1.0)
        bench.cuda = False
        self.assertFalse(self.gates.gate_memory(bench, self.rows, 2, None, False, steps=3)["pass"])
        self.assertTrue(self.gates.gate_memory(bench, self.rows, 2, None, True, steps=3)["pass"])
