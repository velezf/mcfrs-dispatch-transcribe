"""The parts of infra/aws/rehearsal_gates.py and token_ceiling.py that need no model. The
gates themselves need torch and the real model: they were run on a tiny random model on a
CPU when written (2026-12-14), with and without the padding fix, and are proven on the
instance by `train-job.sh --gates-only`."""
import contextlib
import importlib.util
import io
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


class TestGateOptions(unittest.TestCase):
    """The gates take the launcher's freezes by the launcher's names (ADR 0015 F20)."""
    def run_gates(self, freeze):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            write_wav(d / "a.wav", 1.0)
            (d / "train.jsonl").write_text(json.dumps({"audio": str(d / "a.wav"), "text": "x"}) + "\n")
            with self.assertRaises(SystemExit) as e:        # one call is too few: it stops before any model is loaded
                tool("rehearsal_gates").main(["--script", "sft.py", "--model", "m", "--train", str(d / "train.jsonl"),
                                              "--freeze", freeze, "--weights", "fp32"])
            return str(e.exception)

    def test_every_freeze_the_launcher_knows_is_taken(self):
        for freeze in tool("train_qwen").FREEZES:
            self.assertIn("at least 10 training calls", self.run_gates(freeze), freeze)

    def test_a_freeze_the_launcher_does_not_know_is_refused(self):
        self.assertEqual(self.run_gates("projector"), "2")


class TestWeightParts(unittest.TestCase):
    """weight_movement.py reports the projector apart: under `--freeze audio` it trains (ADR 0015 F20)."""
    def test_a_tensor_is_the_encoders_the_projectors_or_the_rests_by_its_name(self):
        part = tool("weight_movement").part_of
        self.assertEqual(part("thinker.audio_tower.layers.0.fc1.weight"), "audio encoder")
        self.assertEqual(part("thinker.audio_tower.proj1.weight"), "projector")
        self.assertEqual(part("thinker.audio_tower.proj2.bias"), "projector")
        self.assertEqual(part("thinker.model.layers.0.mlp.gate_proj.weight"), "the rest")
        self.assertEqual(part("thinker.lm_head.weight"), "the rest")

    def test_a_projection_inside_the_encoders_layers_is_the_encoders(self):
        part = tool("weight_movement").part_of
        self.assertEqual(part("thinker.audio_tower.layers.3.self_attn.out_proj.weight"), "audio encoder")
        self.assertEqual(part("thinker.audio_tower.layers.3.proj1.weight"), "audio encoder")
        self.assertEqual(part("thinker.model.proj1.weight"), "the rest")                # not in the audio part

    def test_the_parts_and_the_projectors_names_are_the_launchers(self):
        moved = tool("weight_movement")
        self.assertEqual(moved.PROJECTOR, tool("train_qwen").PROJECTOR)
        self.assertEqual(moved.PARTS, ("audio encoder", "projector", "the rest"))


class TestCeiling(unittest.TestCase):
    def test_a_transcript_near_the_limit_counts_as_at_the_ceiling(self):
        ceiling = tool("token_ceiling")
        self.assertEqual(ceiling.count([10, 503, 504, 512], 512), (4, 2, 512))
        self.assertEqual(ceiling.count([], 512), (0, 0, 0))

    def folder(self, d, written, text="engine twelve respond"):
        """A run's folder: a short transcript per clip, and beside it the tokens the model wrote."""
        d = pathlib.Path(d)
        for clip, n in written.items():
            (d / (clip + ".txt")).write_text(text)
            if n is not None:
                (d / "out").mkdir(exist_ok=True)
                lists = {name: [0] * n for name in ("id", "piece", "logprob", "entropy")}
                (d / "out" / (clip + ".scores.json")).write_text(json.dumps({"text": text, "tokens": lists}))
        return str(d)

    def run_main(self, ceiling, folder):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = ceiling.main(["no-such-checkpoint", folder, "--limit", "512"])
        return rc, out.getvalue(), err.getvalue()

    def test_a_loop_the_library_collapsed_is_counted_from_the_tokens_the_model_wrote(self):
        """mcfrs-asr-3: nine loops to the limit left one to eighteen words on file, and the count
        from that text found none of them (the review's finding 9)."""
        ceiling = tool("token_ceiling")
        ceiling.text_lengths = lambda checkpoint, files: self.fail("the text on file was counted")
        with tempfile.TemporaryDirectory() as d:
            rc, out, err = self.run_main(ceiling, self.folder(d, {"a": 512, "b": 40, "c": 1}))
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(out, "token ceiling: 1 of 3 transcripts within 8 tokens of the 512-token limit; longest 512 tokens; "
                              "counted from the tokens the model wrote\n")

    def test_the_lengths_are_of_the_token_lists_by_clip(self):
        ceiling = tool("token_ceiling")
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(ceiling.generated(self.folder(d, {"a": 512, "b": 0, "c": None})), {"a": 512, "b": 0})

    def test_without_token_lists_the_text_on_file_is_counted_and_the_line_says_what_that_misses(self):
        ceiling = tool("token_ceiling")
        asked = []
        ceiling.text_lengths = lambda checkpoint, files: asked.append((checkpoint, [pathlib.Path(f).name for f in files])) or [3, 510]
        with tempfile.TemporaryDirectory() as d:
            rc, out, err = self.run_main(ceiling, self.folder(d, {"a": None, "b": None}))
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(asked, [("no-such-checkpoint", ["a.txt", "b.txt"])])
        self.assertEqual(out, "token ceiling: 1 of 2 transcripts within 8 tokens of the 512-token limit; longest 510 tokens; "
                              "counted from the text on file, which does not show a loop the library collapsed\n")

    def test_token_lists_for_some_transcripts_only_are_not_counted(self):
        ceiling = tool("token_ceiling")
        ceiling.text_lengths = lambda checkpoint, files: self.fail("the text on file was counted")
        with tempfile.TemporaryDirectory() as d:
            rc, out, err = self.run_main(ceiling, self.folder(d, {"a": 512, "b": None}))
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("1 of 2 transcripts have their token lists", err)

    def test_a_scores_file_without_its_token_lists_is_not_counted(self):
        ceiling = tool("token_ceiling")
        with tempfile.TemporaryDirectory() as d:
            folder = self.folder(d, {"a": 512, "b": 40})
            (pathlib.Path(folder) / "out" / "b.scores.json").write_text(json.dumps({"text": "x"}))
            rc, out, err = self.run_main(ceiling, folder)
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("b.scores.json", err)

    def test_no_transcripts_is_a_failure(self):
        ceiling = tool("token_ceiling")
        with tempfile.TemporaryDirectory() as d:
            rc, out, err = self.run_main(ceiling, d)
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("no transcripts", err)


if __name__ == "__main__":
    unittest.main()


class FakeBench:
    """What gate_memory touches, with a card whose peak grows by 1 GB each optimizer step."""
    cuda = True

    def __init__(self, first_gb, fails_at=None, error=None):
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
            def step(self):
                if fails_at is not None and bench.steps + 1 == fails_at:
                    raise error
                bench.steps += 1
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
        self.assertAlmostEqual(self.gates.memory_limit_gb(None, 44.4, 0.9), 39.96)    # a stated share (ADR 0016, M2's gate)
        self.assertEqual(self.gates.memory_limit_gb(30.0, 44.4, 0.9), 30.0)

    def test_the_share_of_the_card_is_above_0_and_at_most_1(self):
        for bad in ("0", "1.2", "-0.5", "most"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.gates.main(["--script", "sft.py", "--model", "m", "--train", "t.jsonl", "--freeze", "none", "--weights", "fp32",
                                 "--memory-share", bad])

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


class OutOfMemory(RuntimeError):
    """As torch.OutOfMemoryError is: a RuntimeError of its own class."""


class TestAGateThatRunsOutOfMemory(unittest.TestCase):
    """ADR 0015, M2: the 1.7B model may not fit the card at batch 8. Its gate is there to say
    so: a traceback and no gates.json says nothing of how far it got (Frank, 2026-12-18: it
    must fail safe)."""
    def setUp(self):
        self.gates = tool("rehearsal_gates")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rows = []
        for i in range(4):
            wav = pathlib.Path(self.tmp.name) / ("c%d.wav" % i)
            write_wav(wav, seconds=1 + i)
            self.rows.append({"audio": str(wav), "text": "x"})

    def bench(self, error, fails_at=2):
        bench = FakeBench(first_gb=40.0, fails_at=fails_at, error=error)
        bench.torch.OutOfMemoryError = OutOfMemory
        return bench

    def test_running_out_of_memory_is_a_failed_gate_with_what_it_reached(self):
        result = self.gates.gate_memory(self.bench(OutOfMemory("CUDA out of memory. Tried to allocate 2.00 GiB")),
                                        self.rows, 2, 35.6, False, steps=3)
        self.assertFalse(result["pass"])
        self.assertTrue(result["out_of_memory"])
        self.assertEqual(result["optimizer_steps_done"], 1)
        self.assertEqual(result["peak_gb_after_first_step"], 40.0)
        self.assertEqual(result["peak_gb"], 40.0)
        self.assertEqual(result["batch"], 2)
        self.assertEqual(result["trainable_parameters"], 10)

    def test_running_out_before_the_first_step_ends_is_a_failed_gate_too(self):
        result = self.gates.gate_memory(self.bench(OutOfMemory("CUDA out of memory."), fails_at=1), self.rows, 2, 35.6, False, steps=3)
        self.assertFalse(result["pass"])
        self.assertTrue(result["out_of_memory"])
        self.assertEqual(result["optimizer_steps_done"], 0)
        self.assertIsNone(result["peak_gb_after_first_step"])

    def test_an_older_library_says_it_in_a_plain_runtime_error(self):
        bench = self.bench(RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"))
        del bench.torch.OutOfMemoryError
        self.assertTrue(self.gates.gate_memory(bench, self.rows, 2, 35.6, False, steps=3)["out_of_memory"])

    def test_another_error_is_not_swallowed(self):
        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            self.gates.gate_memory(self.bench(RuntimeError("shape mismatch")), self.rows, 2, 35.6, False, steps=3)

    def test_a_gate_that_fits_says_it_did_not_run_out(self):
        result = self.gates.gate_memory(FakeBench(first_gb=10.0), self.rows, 2, 35.6, False, steps=3)
        self.assertFalse(result["out_of_memory"])
        self.assertEqual(result["optimizer_steps_done"], 3)

    def test_the_overfit_gate_is_not_run_on_a_model_that_did_not_fit(self):
        ran = []
        memory = {"pass": False, "out_of_memory": True}
        result = self.gates.overfit_unless_out_of_memory(memory, lambda: ran.append(1) or {"pass": True})
        self.assertEqual(ran, [])
        self.assertFalse(result["pass"])
        self.assertIn("out of memory", result["not_run"])
        self.assertEqual(self.gates.overfit_unless_out_of_memory({"pass": True, "out_of_memory": False}, lambda: {"pass": True}),
                         {"pass": True})

    def test_the_lines_say_out_of_memory_and_that_the_overfit_gate_was_not_run(self):
        memory = self.gates.gate_memory(self.bench(OutOfMemory("CUDA out of memory.")), self.rows, 2, 35.6, False, steps=3)
        report = {"padding": {"pass": True, "rows_starting_with_padding": 0, "rows": []}, "memory": memory,
                  "overfit": self.gates.overfit_unless_out_of_memory(memory, None)}
        lines = self.gates.lines(report)
        self.assertEqual(len(lines), 4)
        self.assertIn("FAIL", lines[1])
        self.assertIn("ran out of memory at optimizer step 2 of 3", lines[1])
        self.assertIn("40.0 GB", lines[1])
        self.assertIn("not run", lines[2])
        self.assertEqual(lines[3], "[gate] A GATE FAILED")

    def test_the_lines_of_gates_that_passed_are_as_they_were(self):
        memory = self.gates.gate_memory(FakeBench(first_gb=10.0), self.rows, 2, 35.6, False, steps=3)
        overfit = {"pass": True, "calls": 10, "steps": 40, "learning_rate": 1e-4, "loss_before": 2.0, "loss_after": 0.05,
                   "token_accuracy_before": 0.5, "token_accuracy_after": 0.99}
        lines = self.gates.lines({"padding": {"pass": True, "rows_starting_with_padding": 0, "rows": []},
                                  "memory": memory, "overfit": overfit})
        self.assertIn("longest batch: PASS; 2 calls of 3 to 4 s; after the first optimizer step 10.0 GB, peak over 3 steps 12.0 GB, "
                      "limit 35.6 GB; 10 trainable parameters in torch.float32", lines[1])
        self.assertIn("ten-call overfit: PASS; 10 calls, 40 steps at 0.0001; loss 2.000 to 0.050", lines[2])
        self.assertEqual(lines[3], "[gate] ALL GATES PASSED")


class Leading:
    """What gate_padding asks of a batch's attention mask: how many rows start with padding."""
    def __init__(self, n): self.n = n
    def __getitem__(self, key): return self
    def __eq__(self, other): return self
    def sum(self): return self.n


class PaddingBench:
    """What gate_padding touches: label tokens and losses by a row's audio path, alone and in a batch."""
    def __init__(self, tokens, alone, together, leading=0):
        self.tokens, self.alone, self.together, self.leading, self.batches = tokens, alone, together, leading, []

    def batch(self, rows):
        self.batches.append([r["audio"] for r in rows])
        return {"attention_mask": Leading(self.leading), "rows": rows}

    def per_row(self, batch):
        losses = self.alone if len(batch["rows"]) == 1 else self.together
        return [(losses[r["audio"]], self.tokens[r["audio"]], 1.0) for r in batch["rows"]]

    def target_tokens(self, row):
        return self.tokens[row["audio"]]


class TestThePaddingCheckAndRowsWithFewLabelTokens(unittest.TestCase):
    """2026-12-19, run mcfrs-asr-4: the longest training call was one without speech, 4 label tokens.
    Its mean loss was 1.443 alone and 1.506 in the batch, where it is not padded at all; the two
    padded rows agreed within 0.008. A mean over 4 tokens moves with bfloat16 arithmetic far more
    than one over 40, so such a row is no measure of what padding does (docs/first-session-2026-12-19.md)."""
    def setUp(self):
        self.gates = tool("rehearsal_gates")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rows = []
        for i in range(7):                                              # by length, as rows_by_length gives them
            wav = pathlib.Path(self.tmp.name) / ("c%d.wav" % i)
            write_wav(wav, seconds=1 + i)
            self.rows.append({"audio": str(wav), "text": "x"})
        self.path = [r["audio"] for r in self.rows]

    def pick(self, tokens, least=20):
        three, passed = self.gates.padding_rows(self.rows, lambda row: tokens[self.path.index(row["audio"])], least)
        return [self.path.index(r["audio"]) for r in three], [self.path.index(r["audio"]) for r in passed]

    def test_the_shortest_the_middle_and_the_longest_call_when_each_has_enough_label_tokens(self):
        self.assertEqual(self.pick([43, 30, 30, 63, 30, 30, 79]), ([0, 3, 6], []))

    def test_a_longest_call_with_few_label_tokens_gives_way_to_the_next_longest_and_is_named(self):
        self.assertEqual(self.pick([43, 30, 30, 63, 30, 30, 4]), ([0, 3, 5], [6]))
        self.assertEqual(self.pick([43, 30, 30, 63, 30, 4, 4]), ([0, 3, 4], [6, 5]))

    def test_a_shortest_or_a_middle_call_with_few_gives_way_to_its_neighbour(self):
        self.assertEqual(self.pick([4, 30, 30, 63, 30, 30, 79]), ([1, 3, 6], [0]))
        self.assertEqual(self.pick([43, 30, 30, 4, 30, 30, 79]), ([0, 4, 6], [3]))       # the longer neighbour first
        self.assertEqual(self.pick([43, 30, 30, 4, 4, 30, 79]), ([0, 2, 6], [3, 4]))

    def test_no_call_is_taken_twice(self):
        three, _ = self.pick([43, 4, 4, 4, 4, 30, 79])
        self.assertEqual(three, [0, 5, 6])
        self.assertEqual(len(set(three)), 3)

    def test_fewer_than_three_calls_with_enough_label_tokens_is_no_check(self):
        with self.assertRaisesRegex(self.gates.TooFewRows, "2 of 7"):
            self.pick([43, 4, 4, 4, 4, 4, 79])

    def bench(self, tokens, alone, together, **kw):
        by = lambda values: dict(zip(self.path, values))
        return PaddingBench(by(tokens), by(alone), by(together), **kw)

    def test_the_gate_judges_the_rows_with_enough_tokens_and_records_the_one_it_passed_over(self):
        # the losses of 2026-12-19 on the three rows first taken; the next longest agrees as the others do
        bench = self.bench([43, 30, 30, 63, 30, 79, 4], [1.156, 1, 1, 0.962, 1, 0.555, 1.443], [1.164, 1, 1, 0.968, 1, 0.558, 1.506])
        result = self.gates.gate_padding(bench, self.rows, 0.03)
        self.assertTrue(result["pass"])
        self.assertEqual([r["target_tokens"] for r in result["rows"]], [43, 63, 79])
        self.assertEqual(result["passed_over"], [{"seconds": 7.0, "target_tokens": 4}])
        self.assertEqual(result["least_tokens"], 20)
        self.assertEqual(bench.batches[0], [self.path[0], self.path[3], self.path[5]])       # the batch is the judged rows

    def test_a_row_with_enough_tokens_whose_loss_moves_still_fails_the_gate(self):
        bench = self.bench([43, 30, 30, 63, 30, 30, 79], [1.156, 1, 1, 0.962, 1, 1, 0.555], [1.164, 1, 1, 0.968, 1, 1, 0.655])
        self.assertFalse(self.gates.gate_padding(bench, self.rows, 0.03)["pass"])
        leading = self.bench([43, 30, 30, 63, 30, 30, 79], [1] * 7, [1] * 7, leading=1)
        self.assertFalse(self.gates.gate_padding(leading, self.rows, 0.03)["pass"])           # a row that starts with padding

    def test_too_few_such_rows_is_a_failed_gate_that_says_so_and_not_a_crash(self):
        bench = self.bench([43, 4, 4, 4, 4, 4, 79], [1] * 7, [1] * 7)
        result = self.gates.gate_padding(bench, self.rows, 0.03)
        self.assertFalse(result["pass"])
        self.assertIn("2 of 7", result["not_judged"])
        report = {"padding": result, "memory": self.gates.gate_memory(FakeBench(first_gb=10.0), self.rows[:4], 2, 35.6, False, steps=3),
                  "overfit": {"pass": True, "calls": 10, "steps": 40, "learning_rate": 1e-4, "loss_before": 2.0, "loss_after": 0.05,
                              "token_accuracy_before": 0.5, "token_accuracy_after": 0.99}}
        lines = self.gates.lines(report)
        self.assertIn("padding invariance: FAIL; not judged: ", lines[0])
        self.assertEqual(lines[3], "[gate] A GATE FAILED")

    def test_the_line_names_what_was_passed_over(self):
        bench = self.bench([43, 30, 30, 63, 30, 79, 4], [1.156, 1, 1, 0.962, 1, 0.555, 1.443], [1.164, 1, 1, 0.968, 1, 0.558, 1.506])
        padding = self.gates.gate_padding(bench, self.rows, 0.03)
        line = self.gates.lines({"padding": padding, "memory": self.gates.gate_memory(FakeBench(first_gb=10.0), self.rows[:4], 2, 35.6, False, steps=3),
                                 "overfit": {"pass": False, "not_run": "x"}})[0]
        self.assertIn("padding invariance: PASS; 0 rows start with padding; supervised alone/in batch/target 43/43/43, 63/63/63, 79/79/79", line)
        self.assertIn("1 call passed over, under 20 label tokens (4 tokens at 7 s): not judged", line)

    def test_the_least_label_tokens_can_be_stated(self):
        with self.assertRaises(SystemExit):
            self.gates.main(["--script", "sft.py", "--model", "m", "--train", "t.jsonl", "--freeze", "none", "--weights", "fp32",
                             "--padding-min-tokens", "many"])
        self.assertEqual(self.gates.PADDING_MIN_TOKENS, 20)
