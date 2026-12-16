"""The training pieces (ADR 0013): the audio preparation the starting model was trained on,
and the launcher that freezes the audio encoder around Qwen's fine-tuning script as shipped.
No sox, torch or GPU here: sox is a fake on PATH, the model a stand-in."""
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
PREP = REPO / "infra/aws/prep-audio.sh"
LAUNCHER = REPO / "infra/aws/train_qwen.py"

FAKE_SOX = r'''#!PYTHON
import json, os, sys
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
args = [a for a in sys.argv[1:] if a != "-R"]
if os.environ.get("FAKE_FAIL") and os.environ["FAKE_FAIL"] in args[0]:
    open(args[1], "wb").write(b"RIFFhalf")
    sys.exit(2)
open(args[1], "wb").write(b"RIFFprepared")
'''.replace("PYTHON", sys.executable)

# The chain on the model card of the checkpoint we start from (ADR 0013, "Sources").
CHAIN = ["rate", "16000", "channels", "1", "sinc", "300-3400", "bandreject", "1200", "5q",
         "bandreject", "1800", "5q", "bandreject", "1000", "8q", "norm", "-3"]


class TestPrepAudio(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.t = pathlib.Path(self._tmp.name)
        (self.t / "bin").mkdir()
        fake = self.t / "bin/sox"
        fake.write_text(FAKE_SOX)
        fake.chmod(0o755)
        self.src, self.dst = self.t / "src", self.t / "dst"
        self.src.mkdir()
        for name in ("a.wav", "b.wav"):
            (self.src / name).write_bytes(b"RIFFraw")
        (self.src / "notes.txt").write_text("not audio")
        self.env = dict(os.environ, PATH="%s:%s" % (self.t / "bin", os.environ["PATH"]), FAKE_LOG=str(self.t / "log"))

    def run_prep(self, *args, **env):
        return subprocess.run(["bash", str(PREP)] + [str(a) for a in args], capture_output=True, text=True,
                              env=dict(self.env, **env), timeout=30)

    def calls(self):
        log = self.t / "log"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def test_every_wav_gets_the_cards_chain_and_nothing_else_is_touched(self):
        r = self.run_prep(self.src, self.dst)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(sorted(p.name for p in self.dst.iterdir()), ["a.wav", "b.wav"])
        self.assertEqual(len(self.calls()), 2)
        for call, name in zip(self.calls(), ("a.wav", "b.wav")):
            self.assertEqual(call[0], "-R")                     # no dither noise: the same bytes every run
            self.assertEqual(os.path.realpath(call[1]), os.path.realpath(self.src / name))
            self.assertTrue(os.path.realpath(call[2]).startswith(os.path.realpath(self.dst / name)))
            self.assertEqual(call[3:], CHAIN)
        self.assertEqual((self.src / "a.wav").read_bytes(), b"RIFFraw")
        self.assertIn("2 prepared", r.stdout)

    def test_a_rerun_skips_what_is_done(self):
        self.run_prep(self.src, self.dst)
        r = self.run_prep(self.src, self.dst)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(self.calls()), 2)
        self.assertIn("0 prepared, 2 already there", r.stdout)

    def test_a_failed_file_leaves_no_output_and_exits_1(self):
        r = self.run_prep(self.src, self.dst, FAKE_FAIL="a.wav")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(sorted(p.name for p in self.dst.iterdir()), ["b.wav"])      # the rest still ran

    def test_a_folder_with_no_wav_is_an_error_not_a_quiet_success(self):
        empty = self.t / "empty"
        empty.mkdir()
        (empty / "day").mkdir()
        r = self.run_prep(empty, self.dst)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("no .wav", r.stdout + r.stderr)

    def test_names_with_spaces_are_prepared(self):
        (self.src / "two words.wav").write_bytes(b"RIFFraw")
        r = self.run_prep(self.src, self.dst)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("two words.wav", [p.name for p in self.dst.iterdir()])

    def test_the_same_folder_twice_is_refused(self):
        r = self.run_prep(self.src, self.src)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertEqual(self.calls(), [])

    def test_no_sox_exits_3(self):
        tools = self.t / "tools"                      # a PATH with bash's helpers and no sox, on any machine
        tools.mkdir()
        for name in ("bash", "basename", "sed", "mkdir", "mv", "rm", "dirname"):
            for d in ("/usr/bin", "/bin"):
                if os.path.exists(os.path.join(d, name)):
                    os.symlink(os.path.join(d, name), tools / name)
                    break
        r = self.run_prep(self.src, self.dst, PATH=str(tools))
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)


class Param:
    def __init__(self, n):
        self.n, self.requires_grad = n, True

    def numel(self):
        return self.n


class Module:
    def __init__(self, params=(), **children):
        self._own, self._children = list(params), children
        for name, child in children.items():
            setattr(self, name, child)

    def named_children(self):
        return list(self._children.items())

    def parameters(self):
        out = list(self._own)
        for child in self._children.values():
            out += child.parameters()
        return out


def launcher():
    spec = importlib.util.spec_from_file_location("train_qwen", LAUNCHER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestFreeze(unittest.TestCase):
    def model(self, **thinker_children):
        return Module(thinker=Module(**thinker_children))

    def test_the_audio_encoder_is_frozen_and_the_rest_still_trains(self):
        audio, text = Module([Param(300), Param(17)]), Module([Param(310)])
        m = self.model(audio_tower=audio, model=text)
        name, frozen, trainable = launcher().freeze_audio_encoder(m)
        self.assertEqual((name, frozen, trainable), ("audio_tower", 317, 310))
        self.assertTrue(all(not p.requires_grad for p in audio.parameters()))
        self.assertTrue(all(p.requires_grad for p in text.parameters()))

    def test_no_audio_part_is_an_error_not_a_full_fine_tune(self):
        with self.assertRaises(SystemExit) as e:
            launcher().freeze_audio_encoder(self.model(model=Module([Param(5)])))
        self.assertIn("audio", str(e.exception))

    def test_two_audio_parts_are_an_error(self):
        m = self.model(audio_tower=Module([Param(1)]), audio_projector=Module([Param(1)]), model=Module([Param(1)]))
        with self.assertRaises(SystemExit):
            launcher().freeze_audio_encoder(m)

    def test_nothing_left_to_train_is_an_error(self):
        with self.assertRaises(SystemExit):
            launcher().freeze_audio_encoder(self.model(audio_tower=Module([Param(3)])))

    def test_a_model_without_a_thinker_is_an_error(self):
        with self.assertRaises(SystemExit):
            launcher().freeze_audio_encoder(Module())


FAKE_SFT = """
import json, os, sys
class V:                       # a stand-in tensor holding one number
    def __init__(self, x): self.x = x
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def clone(self): return V(self.x)
    def __ne__(self, other): return V(float(self.x != other.x))
    def mean(self): return self
    def item(self): return self.x
    def bfloat16(self): return V(float(round(self.x)))      # coarse on purpose: 1.2 rounds back to 1
class P(V):
    def __init__(self, n): self.n, self.requires_grad, self.x = n, True, 1.0
    def numel(self): return self.n
class M:
    def __init__(self, params=(), **kids):
        self.own, self.kids, self.floated = list(params), kids, False
        for k, v in kids.items(): setattr(self, k, v)
    def named_children(self): return list(self.kids.items())
    def parameters(self): return self.own + [p for k in self.kids.values() for p in k.parameters()]
    def float(self): self.floated = True; return self
MODEL = M(thinker=M(audio_tower=M([P(7)]), model=M([P(5)])))
def patch_outer_forward(model):
    model.patched = True
    if "--odd-start" in sys.argv:                     # a start that bfloat16 cannot hold exactly
        for p in model.parameters(): p.x = 1.3
class TrainingArguments:
    def __init__(self, **kw): self.kw = kw
class DataCollatorForQwen3ASRFinetuning:
    def __call__(self, features):
        return {"attention_mask": [[0, 1], [1, 1]] if "--left-pad" in sys.argv else [[1, 1], [1, 0]]}
class State:
    global_step = 50
class MakeEveryCheckpointInferableCallback:
    def on_save(self, args, state, control, **kwargs): MODEL.saves = getattr(MODEL, "saves", 0) + 1
def main():
    import qwen_asr.core.transformers_backend.processing_qwen3_asr as proc
    if "--skip-patch" not in sys.argv: patch_outer_forward(MODEL)
    built = None if "--skip-args" in sys.argv else TrainingArguments(num_train_epochs=1.0, learning_rate=2e-5, save_steps=50, eval_steps=50).kw
    DataCollatorForQwen3ASRFinetuning()(None)
    if "--still" not in sys.argv: MODEL.thinker.model.own[0].x = 1.2 if "--small-move" in sys.argv else 2.0
    if "--skip-patch" not in sys.argv: MakeEveryCheckpointInferableCallback().on_save(None, State(), None)
    if "--move-audio" in sys.argv: MODEL.thinker.audio_tower.own[0].x = 2.0
    out = sys.argv[sys.argv.index("--output_dir") + 1]
    steps = 3 if "--stale-only" in sys.argv else (built or {}).get("max_steps", 3)
    if "--no-save" not in sys.argv:
        ck = os.path.join(out, "checkpoint-%d" % steps)
        os.makedirs(ck, exist_ok=True)
        open(os.path.join(ck, "model.safetensors"), "w").write("x")
        json.dump({"global_step": 1 if "--wrong-step" in sys.argv else steps}, open(os.path.join(ck, "trainer_state.json"), "w"))
        if "--no-preproc" not in sys.argv: open(os.path.join(ck, "preprocessor_config.json"), "w").write("{}")
    json.dump({"argv": sys.argv[1:], "training": built, "patched": getattr(MODEL, "patched", False),
               "floated": MODEL.floated, "saves": getattr(MODEL, "saves", 0), "padding": proc.Qwen3ASRProcessorKwargs._defaults["text_kwargs"]["padding_side"],
               "audio": [p.requires_grad for p in MODEL.thinker.audio_tower.parameters()],
               "text": [p.requires_grad for p in MODEL.thinker.model.parameters()]}, open(sys.argv[sys.argv.index("--out") + 1], "w"))
"""

FAKE_PROCESSING = """
class Qwen3ASRProcessorKwargs:
    _defaults = {"text_kwargs": {"padding": False, "padding_side": "left"}}
"""


class TestLauncher(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.t = pathlib.Path(self._tmp.name)
        (self.t / "sft.py").write_text(FAKE_SFT)
        pkg = self.t / "lib/qwen_asr/core/transformers_backend"
        pkg.mkdir(parents=True)
        (pkg / "processing_qwen3_asr.py").write_text(FAKE_PROCESSING)
        (self.t / "model").mkdir()
        (self.t / "a.wav").write_bytes(b"RIFF")
        for name in ("train.jsonl", "dev.jsonl"):
            (self.t / name).write_text(json.dumps({"audio": str(self.t / "a.wav"), "text": "x"}) + "\n")
        self.out = self.t / "out.json"

    def args(self, **change):
        a = {"--model_path": self.t / "model", "--train_file": self.t / "train.jsonl",
             "--eval_file": self.t / "dev.jsonl", "--output_dir": self.t / "run",
             "--max_steps": 300, "--seed": 7, "--weights": "bf16"}
        a.update(change)
        return [str(x) for pair in a.items() if pair[1] is not None for x in pair]

    def launch(self, *args):
        env = dict(os.environ, PYTHONPATH=str(self.lib if hasattr(self, "lib") else self.t / "lib"))
        return subprocess.run([sys.executable, str(LAUNCHER)] + [str(a) for a in args], capture_output=True, text=True,
                              timeout=30, env=env)

    def ran(self):
        return json.loads(self.out.read_text()) if self.out.exists() else None

    def test_freeze_audio_runs_the_shipped_script_with_its_own_arguments_and_the_encoder_frozen(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(), "--lr", "2e-5", "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = self.ran()
        self.assertNotIn("--freeze", out["argv"])
        self.assertIn("--lr", out["argv"])
        self.assertEqual((out["patched"], out["audio"], out["text"]), (True, [False], [True]))
        self.assertIn("frozen audio_tower: 7 parameters; training 5", r.stdout)

    def test_the_step_count_and_the_seed_reach_the_trainer_and_not_the_scripts_own_arguments(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(), "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = self.ran()
        self.assertEqual(out["training"], {"num_train_epochs": 1.0, "learning_rate": 2e-5, "max_steps": 300, "seed": 7,
                                           "eval_steps": 50, "save_steps": 300,
                                           "per_device_eval_batch_size": 1, "save_only_model": True})
        self.assertNotIn("--max_steps", out["argv"])
        self.assertNotIn("--seed", out["argv"])
        self.assertIn("300 optimizer steps, seed 7", r.stdout)

    def test_it_evaluates_as_often_as_asked_and_saves_only_the_last_step(self):
        # 45 s of a 222 s arm went into checkpoints nothing read (run mcfrs-asr-2)
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(), "--save_steps", 50, "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        training = self.ran()["training"]
        self.assertEqual((training["eval_steps"], training["save_steps"]), (50, 300))
        self.assertIn("saved at the last step only", r.stdout)

    def test_the_step_count_and_the_seed_must_be_stated_as_whole_numbers(self):
        for change in ({"--max_steps": None}, {"--seed": None}, {"--max_steps": 0}, {"--max_steps": "2.5"},
                       {"--seed": "x"}):
            r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(**change), "--out", self.out)
            self.assertNotEqual(r.returncode, 0, change)
            self.assertIn(list(change)[0], r.stderr)
            self.assertIsNone(self.ran(), change)

    def test_a_run_whose_steps_and_seed_were_never_applied_exits_non_zero(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(), "--skip-args", "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("step count and seed", r.stderr)

    def test_the_processor_pads_on_the_right_while_training(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(), "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.ran()["padding"], "right")
        self.assertIn("padding side right", r.stdout)

    def test_a_batch_that_still_starts_with_padding_stops_the_run(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(), "--left-pad", "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("starts with padding", r.stderr)

    def test_without_the_package_to_patch_nothing_runs(self):
        self.lib = self.t / "nowhere"
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(), "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("padding side", r.stderr)
        self.assertIsNone(self.ran())

    def test_the_weight_precision_is_stated_and_fp32_converts_the_model_before_training(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(**{"--weights": "fp32"}), "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(self.ran()["floated"])
        self.assertIn("weights fp32", r.stdout)
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(**{"--output_dir": self.t / "run2"}), "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse(self.ran()["floated"])
        self.assertIn("weights bf16", r.stdout)
        for change in ({"--weights": None}, {"--weights": "fp16"}):
            r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(**change, **{"--output_dir": self.t / "run3"}))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--weights", r.stderr)

    def test_it_reports_how_much_of_each_part_changed(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(), "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("changed from the start: audio_tower 0.0 % (0.0 % once rounded to bfloat16), "
                      "the rest 100.0 % (100.0 % once rounded to bfloat16)", r.stdout)
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(**{"--output_dir": self.t / "run2"}),
                        "--still", "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)          # one step at rate 0 moves nothing
        self.assertIn("the rest 0.0 %", r.stdout)

    def test_a_change_too_small_to_survive_serving_precision_is_reported_as_such(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(**{"--weights": "fp32"}),
                        "--small-move", "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("the rest 100.0 % (0.0 % once rounded to bfloat16)", r.stdout)

    def test_weights_that_did_not_move_are_unchanged_once_rounded_whatever_the_start(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(), "--odd-start", "--still", "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("audio_tower 0.0 % (0.0 % once rounded to bfloat16), the rest 0.0 % (0.0 % once rounded to bfloat16)",
                      r.stdout)

    def test_the_change_so_far_is_printed_at_every_save_after_the_scripts_own_work(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(), "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.ran()["saves"], 1)                       # the script's callback still ran
        self.assertIn("[train_qwen] step 50: changed from the start: audio_tower 0.0 %", r.stdout)

    def test_a_frozen_encoder_that_changed_exits_non_zero(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(), "--move-audio", "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("frozen", r.stderr)
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(**{"--output_dir": self.t / "run2"}),
                        "--move-audio", "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_the_checkpoint_of_the_last_step_must_be_there_whole(self):
        for n, flag in enumerate(("--no-save", "--stale-only", "--wrong-step", "--no-preproc")):
            r = self.launch("--script", self.t / "sft.py", "--freeze", "none",
                            *self.args(**{"--output_dir": self.t / ("run-%d" % n)}), flag, "--out", self.out)
            self.assertNotEqual(r.returncode, 0, flag)
            self.assertIn("checkpoint-300", r.stderr, flag)

    def test_an_output_folder_that_already_holds_something_is_refused(self):
        (self.t / "run/checkpoint-600").mkdir(parents=True)
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(), "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--output_dir", r.stderr)
        self.assertIsNone(self.ran())

    def test_freeze_none_trains_everything_and_says_so(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(), "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((self.ran()["audio"], self.ran()["text"]), ([True], [True]))
        self.assertIn("nothing frozen: training 12", r.stdout)

    def test_the_freeze_must_be_chosen(self):
        r = self.launch("--script", self.t / "sft.py", *self.args(), "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIsNone(self.ran())

    def test_a_run_that_never_froze_exits_non_zero(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(), "--skip-patch", "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unfrozen", r.stderr)

    def test_a_file_that_is_not_the_script_is_refused(self):
        (self.t / "other.py").write_text("x = 1\n")
        r = self.launch("--script", self.t / "other.py", "--freeze", "audio", *self.args())
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not the fine-tuning script", r.stderr)

    def test_a_model_path_that_is_not_a_local_folder_is_refused_before_the_script_runs(self):
        for change in ({"--model_path": "Qwen/Qwen3-ASR-1.7B"}, {"--model_path": None}):
            r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(**change), "--out", self.out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--model_path", r.stderr)
            self.assertIsNone(self.ran())

    def test_training_without_an_evaluation_file_is_refused(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(**{"--eval_file": None}), "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--eval_file", r.stderr)
        self.assertIsNone(self.ran())

    def test_audio_missing_from_a_data_file_is_found_before_the_script_runs(self):
        (self.t / "dev.jsonl").write_text(json.dumps({"audio": str(self.t / "gone.wav"), "text": "x"}) + "\n")
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(), "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("gone.wav", r.stderr)
        self.assertIsNone(self.ran())

    def test_a_run_that_saved_no_checkpoint_exits_non_zero(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(), "--no-save", "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no checkpoint", r.stderr)


if __name__ == "__main__":
    unittest.main()
