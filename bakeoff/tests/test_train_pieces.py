"""The training pieces (ADR 0013): the audio preparation the starting model was trained on,
and the launcher that freezes the audio encoder around Qwen's fine-tuning script as shipped.
No sox, torch or GPU here: sox is a fake on PATH, the model a stand-in."""
import importlib.util
import json
import re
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


class Config:
    def __init__(self, attention):
        self._attn_implementation = attention


class Module:
    def __init__(self, params=(), config=None, **children):
        self._own, self._children = list(params), children
        if config is not None:
            self.config = config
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


def tower(**more):
    """An audio part as qwen-asr 0.0.6 builds it: the encoder, with proj1 and proj2 inside it (ADR 0015 F20)."""
    return Module([Param(17)], layers=Module([Param(300)]), proj1=Module([Param(40)]), proj2=Module([Param(2)]), **more)


class TestFreeze(unittest.TestCase):
    def model(self, **thinker_children):
        return Module(thinker=Module(**thinker_children))

    def test_the_encoder_is_frozen_and_its_projector_and_the_rest_still_train(self):
        audio, text = tower(), Module([Param(310)])
        m = self.model(audio_tower=audio, model=text)
        name, frozen, trainable = launcher().freeze_audio_encoder(m)
        self.assertEqual((name, frozen, trainable), ("audio_tower", 317, 352))
        self.assertTrue(all(not p.requires_grad for p in audio._own + audio.layers.parameters()))
        self.assertTrue(all(p.requires_grad for p in audio.proj1.parameters() + audio.proj2.parameters()))
        self.assertTrue(all(p.requires_grad for p in text.parameters()))

    def test_with_the_projector_the_whole_audio_part_is_frozen_as_it_was_before_adr_0015(self):
        audio, text = tower(), Module([Param(310)])
        m = self.model(audio_tower=audio, model=text)
        name, frozen, trainable = launcher().freeze_audio_encoder(m, with_projector=True)
        self.assertEqual((name, frozen, trainable), ("audio_tower", 359, 310))
        self.assertTrue(all(not p.requires_grad for p in audio.parameters()))
        self.assertTrue(all(p.requires_grad for p in text.parameters()))

    def test_an_audio_part_without_both_projector_layers_is_an_error_and_freezes_nothing(self):
        # freezing all of it would be the old freeze under the new name
        for audio in (Module([Param(300), Param(17)]), Module([Param(300)], proj1=Module([Param(40)])),
                      Module([Param(300)], audio_proj=Module([Param(40)]), proj2=Module([Param(2)]))):
            m = self.model(audio_tower=audio, model=Module([Param(310)]))
            with self.assertRaises(SystemExit) as e:
                launcher().freeze_audio_encoder(m)
            self.assertIn("proj1", str(e.exception))
            self.assertTrue(all(p.requires_grad for p in m.parameters()))

    def test_a_projector_inside_the_encoders_layers_is_not_the_projector(self):
        # the encoder's own layers have parts named out_proj; only proj1 and proj2 right under the audio part stay trainable
        layers = Module([Param(300)], out_proj=Module([Param(9)]), proj1=Module([Param(5)]))
        audio = Module(layers=layers, proj1=Module([Param(40)]), proj2=Module([Param(2)]))
        m = self.model(audio_tower=audio, model=Module([Param(310)]))
        self.assertEqual(launcher().freeze_audio_encoder(m), ("audio_tower", 314, 352))
        self.assertTrue(all(not p.requires_grad for p in layers.parameters()))

    def test_no_audio_part_is_an_error_not_a_full_fine_tune(self):
        for with_projector in (False, True):
            with self.assertRaises(SystemExit) as e:
                launcher().freeze_audio_encoder(self.model(model=Module([Param(5)])), with_projector=with_projector)
            self.assertIn("audio", str(e.exception))

    def test_two_audio_parts_are_an_error(self):
        for with_projector in (False, True):
            m = self.model(audio_tower=tower(), audio_projector=Module([Param(1)]), model=Module([Param(1)]))
            with self.assertRaises(SystemExit):
                launcher().freeze_audio_encoder(m, with_projector=with_projector)

    def test_nothing_left_to_train_is_an_error(self):
        with self.assertRaises(SystemExit):
            launcher().freeze_audio_encoder(self.model(audio_tower=tower()), with_projector=True)

    def test_a_model_without_a_thinker_is_an_error(self):
        with self.assertRaises(SystemExit):
            launcher().freeze_audio_encoder(Module())

    def test_the_freeze_is_applied_by_its_name_and_the_line_says_which(self):
        counts = {"audio": "frozen audio (the encoder in audio_tower; its projector proj1, proj2 trains): 317 parameters; training 352",
                  "audio+projector": "frozen audio+projector (all of audio_tower): 359 parameters; training 310",
                  "none": "nothing frozen: training 669"}
        self.assertEqual(set(launcher().FREEZES), set(counts))
        for freeze, line in counts.items():
            m = self.model(audio_tower=tower(), model=Module([Param(310)]))
            self.assertEqual(launcher().apply_freeze(m, freeze), line)
        with self.assertRaises(SystemExit):
            launcher().apply_freeze(self.model(audio_tower=tower(), model=Module([Param(310)])), "some")


class TestAttentionPath(unittest.TestCase):
    """ADR 0015 F18: what the loaded model reports, the audio part's own configuration first."""
    def model(self, audio="sdpa", text="sdpa", outer=None):
        cfg = lambda value: None if value is False else Config(value)
        thinker = Module(audio_tower=tower(config=cfg(audio)), model=Module([Param(310)], config=cfg(text)))
        return Module(thinker=thinker, config=cfg(outer) if outer is not None else None)

    def test_it_reports_each_part_and_that_sdpa_does_not_apply_the_windows(self):
        got = launcher().attention_path(self.model(), flash_attn=False)
        self.assertEqual(got, {"audio_part": "audio_tower", "audio": ["sdpa"], "rest": ["sdpa"],
                               "flash_attn_installed": False, "windows": "not applied"})
        self.assertEqual(launcher().attention_line(got),
                         "attention path: audio_tower reports sdpa; the rest reports sdpa; flash_attn not installed; "
                         "the encoder's 8-second windows not applied (ADR 0015 F18: only flash_attention_2 applies them)")

    def test_flash_attention_in_the_audio_parts_own_configuration_applies_the_windows(self):
        got = launcher().attention_path(self.model(audio="flash_attention_2"), flash_attn=True)
        self.assertEqual((got["audio"], got["windows"], got["flash_attn_installed"]), (["flash_attention_2"], "applied", True))
        self.assertIn("audio_tower reports flash_attention_2; the rest reports sdpa; flash_attn installed; "
                      "the encoder's 8-second windows applied", launcher().attention_line(got))

    def test_an_argument_that_reached_only_the_outer_configuration_changes_nothing(self):
        # upstream issue 201: attn_implementation does not reach the nested configuration
        got = launcher().attention_path(self.model(outer="flash_attention_2"), flash_attn=True)
        self.assertEqual((got["audio"], got["windows"]), (["sdpa"], "not applied"))
        self.assertEqual(got["rest"], ["flash_attention_2", "sdpa"])

    def test_a_model_that_reports_nothing_is_recorded_as_not_known_never_guessed(self):
        for audio in (False, None):                      # no configuration at all; one with the value unset
            got = launcher().attention_path(self.model(audio=audio), flash_attn=False)
            self.assertEqual(got["windows"], "not known", audio)
        self.assertEqual(launcher().attention_path(self.model(audio=False), flash_attn=False)["audio"], [])
        self.assertEqual(launcher().attention_path(self.model(audio=None), flash_attn=False)["audio"], ["unset"])
        self.assertIn("audio_tower reports nothing; the rest reports sdpa; flash_attn not installed; the encoder's 8-second windows not known",
                      launcher().attention_line(launcher().attention_path(self.model(audio=False), flash_attn=False)))

    def test_another_flash_attention_is_not_taken_for_the_one_that_applies_the_windows(self):
        # transformers 4.57.6 also knows flash_attention_3 and kernels named for flash-attn; what the encoder does
        # with its windows under those has not been read
        for other in ("flash_attention_3", "kernels-community/flash-attn"):
            got = launcher().attention_path(self.model(audio=other), flash_attn=False)
            self.assertEqual((got["audio"], got["windows"]), ([other], "not known"), other)
        self.assertEqual(launcher().attention_path(self.model(audio="eager"), flash_attn=False)["windows"], "not applied")

    def test_a_model_it_cannot_read_is_recorded_as_such_and_stops_nothing(self):
        got = launcher().attention_path(Module(), flash_attn=False)
        self.assertEqual((got["audio_part"], got["audio"], got["windows"]), (None, [], "not known"))
        self.assertIn("attention path: the audio part was not found; the rest reports nothing;", launcher().attention_line(got))

    def test_whether_flash_attn_is_installed_is_looked_up_when_not_given(self):
        self.assertIs(launcher().attention_path(self.model())["flash_attn_installed"],
                      importlib.util.find_spec("flash_attn") is not None)


FAKE_SFT = """
import inspect, json, os, sys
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
class C:                       # a stand-in configuration
    def __init__(self, attention): self._attn_implementation = attention
class M:
    def __init__(self, params=(), config=None, **kids):
        self.own, self.kids, self.floated = list(params), kids, False
        if config is not None: self.config = config
        for k, v in kids.items(): setattr(self, k, v)
    def named_children(self): return list(self.kids.items())
    def parameters(self): return self.own + [p for k in self.kids.values() for p in k.parameters()]
    def float(self): self.floated = True; return self
    def forward(self, input_ids=None, labels=None): return None
# proj1 and proj2 are inside the audio part, as in qwen-asr 0.0.6 (ADR 0015 F20)
MODEL = M(thinker=M(audio_tower=M([P(7)], config=C("flash_attention_2" if "--flash-audio" in sys.argv else "sdpa"),
                                  proj1=M([P(3)]), proj2=M([P(1)])),
                    model=M([P(5)], config=C("sdpa"))),
          config=C("flash_attention_2") if "--flash-outer" in sys.argv else None)
PROJECTOR = MODEL.thinker.audio_tower.proj1.own + MODEL.thinker.audio_tower.proj2.own
def patch_outer_forward(model):
    model.patched = True
    model.forward = lambda input_ids=None, labels=None, **kwargs: None      # as the script's own patch: it takes **kwargs
    if "--odd-start" in sys.argv:                     # a start that bfloat16 cannot hold exactly
        for p in model.parameters(): p.x = 1.3
class TrainingArguments:
    def __init__(self, **kw): self.kw = kw
class DataCollatorForQwen3ASRFinetuning:
    def __call__(self, features):
        return {"attention_mask": [[0, 1], [1, 1]] if "--left-pad" in sys.argv else [[1, 1], [1, 0]]}
class State:
    global_step = 50
    max_steps = 300
class Args:
    eval_steps = 50
class MakeEveryCheckpointInferableCallback:
    def on_save(self, args, state, control, **kwargs): MODEL.saves = getattr(MODEL, "saves", 0) + 1
def trainer_divides_the_loss(model):        # as transformers 4.57.6 decides it (trainer.py 635-641, 4059-4064; ADR 0015 F19)
    if hasattr(model, "accepts_loss_kwargs"):
        accepts = model.accepts_loss_kwargs
    else:
        accepts = any(k.kind == inspect.Parameter.VAR_KEYWORD for k in inspect.signature(model.forward).parameters.values())
    return not accepts
def main():
    import qwen_asr.core.transformers_backend.processing_qwen3_asr as proc
    if "--skip-patch" not in sys.argv: patch_outer_forward(MODEL)
    divides = trainer_divides_the_loss(MODEL)             # the trainer decides when it is built, after the patch
    built = None if "--skip-args" in sys.argv else TrainingArguments(num_train_epochs=1.0, learning_rate=2e-5, save_steps=50, eval_steps=50).kw
    DataCollatorForQwen3ASRFinetuning()(None)
    if "--still" not in sys.argv:                         # training moves what may be trained
        for p in MODEL.thinker.model.own + [q for q in PROJECTOR if q.requires_grad]:
            p.x = 1.2 if "--small-move" in sys.argv else 2.0
    if "--skip-patch" not in sys.argv:                    # a trainer calls every hook a callback has, in this order
        cb, quiet = MakeEveryCheckpointInferableCallback(), lambda *a, **k: None
        for event in ("on_train_begin", "on_step_end", "on_evaluate"):
            getattr(cb, event, quiet)(Args(), State(), None)
        cb.on_save(None, State(), None)
        getattr(cb, "on_train_end", quiet)(Args(), State(), None)
    if "--move-audio" in sys.argv: MODEL.thinker.audio_tower.own[0].x = 2.0
    if "--move-projector" in sys.argv: PROJECTOR[0].x = 2.0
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
               "divides": divides,
               "audio": [p.requires_grad for p in MODEL.thinker.audio_tower.own],
               "projector": [p.requires_grad for p in PROJECTOR],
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
        self.assertEqual(out["projector"], [True, True])               # ADR 0015 F20: the bridge into the text model trains
        self.assertIn("[train_qwen] frozen audio (the encoder in audio_tower; its projector proj1, proj2 trains): "
                      "7 parameters; training 9", r.stdout)
        self.assertIn("changed from the start: the encoder in audio_tower 0.0 % (0.0 % once rounded to bfloat16), "
                      "its projector 100.0 % (100.0 % once rounded to bfloat16), the rest 100.0 %", r.stdout)

    def test_freeze_audio_and_projector_freezes_the_whole_audio_part_as_freeze_audio_did_before(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio+projector", *self.args(), "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = self.ran()
        self.assertNotIn("audio+projector", out["argv"])
        self.assertEqual((out["audio"], out["projector"], out["text"]), ([False], [False, False], [True]))
        self.assertIn("[train_qwen] frozen audio+projector (all of audio_tower): 11 parameters; training 5", r.stdout)
        self.assertIn("changed from the start: the encoder in audio_tower 0.0 % (0.0 % once rounded to bfloat16), "
                      "its projector 0.0 % (0.0 % once rounded to bfloat16), the rest 100.0 %", r.stdout)

    def test_a_freeze_it_does_not_know_is_refused_and_the_usage_names_the_three(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "projector", *self.args(), "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--freeze audio|audio+projector|none", r.stderr)
        self.assertIsNone(self.ran())

    def test_the_trainer_is_told_to_divide_the_loss_over_accumulated_batches_itself(self):
        # ADR 0015 F19: the script's forward takes **kwargs, so the trainer skipped its division and --grad_acc N
        # multiplied the loss by N
        for n, freeze in enumerate(("none", "audio", "audio+projector")):
            r = self.launch("--script", self.t / "sft.py", "--freeze", freeze,
                            *self.args(**{"--output_dir": self.t / ("run-%d" % n)}), "--grad_acc", 4, "--out", self.out)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertTrue(self.ran()["divides"], freeze)
            self.assertIn("--grad_acc", self.ran()["argv"])            # the script's own option, passed on as it was
            self.assertIn("[train_qwen] accepts_loss_kwargs False: the trainer divides the loss over accumulated batches",
                          r.stdout)

    def test_the_attention_path_the_model_reports_is_in_the_log_of_every_run(self):
        # ADR 0015 F18
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(), "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("[train_qwen] attention path: audio_tower reports sdpa; the rest reports sdpa; flash_attn not installed; "
                      "the encoder's 8-second windows not applied", r.stdout)
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(**{"--output_dir": self.t / "run2"}),
                        "--flash-audio", "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("[train_qwen] attention path: audio_tower reports flash_attention_2;", r.stdout)
        self.assertIn("the encoder's 8-second windows applied", r.stdout)

    def test_an_attention_argument_that_reached_only_the_outer_configuration_is_not_what_is_recorded(self):
        (self.t / "lib/flash_attn").mkdir()
        (self.t / "lib/flash_attn/__init__.py").write_text("")
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(), "--flash-outer", "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("[train_qwen] attention path: audio_tower reports sdpa; the rest reports flash_attention_2, sdpa; "
                      "flash_attn installed; the encoder's 8-second windows not applied", r.stdout)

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

    def test_with_keep_checkpoints_every_evaluation_is_saved_and_the_script_never_sees_the_word(self):
        # Frank, 2026-12-21 (ADR 0017): chosen arms keep every checkpoint, for learning curves read afterwards.
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(), "--save_steps", 50,
                        "--save_total_limit", 6, "--keep_checkpoints", "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = self.ran()
        self.assertEqual((out["training"]["eval_steps"], out["training"]["save_steps"]), (50, 50))
        self.assertNotIn("--keep_checkpoints", out["argv"])
        self.assertIn("--save_total_limit", out["argv"])                  # the script's own option, passed on
        self.assertIn("300 optimizer steps, seed 7; evaluation batch 1; saved at every evaluation", r.stdout)
        self.assertEqual({k: out["training"][k] for k in ("max_steps", "seed", "save_only_model")},
                         {"max_steps": 300, "seed": 7, "save_only_model": True})     # nothing else of the run changes

    def test_the_log_carries_the_clock_at_the_start_each_evaluation_each_save_and_the_end(self):
        # Frank, 2026-12-21: training time at each checkpoint, apart from evaluating and saving, and something to
        # line the GPU's power samples up with. One clock, the instance's, in UTC.
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(), "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        clock = re.findall(r"^\[train_qwen\] clock (\S+) step (\d+) (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z)$", r.stdout, re.M)
        self.assertEqual([(event, step) for event, step, _ in clock],
                         [("train_begin", "50"), ("step_end", "50"), ("evaluate", "50"), ("save", "50"), ("train_end", "50")])
        self.assertEqual([t for _, _, t in clock], sorted(t for _, _, t in clock))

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
        self.assertIn("changed from the start: the encoder in audio_tower 0.0 % (0.0 % once rounded to bfloat16), "
                      "its projector 100.0 % (100.0 % once rounded to bfloat16), "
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
        self.assertIn("the encoder in audio_tower 0.0 % (0.0 % once rounded to bfloat16), "
                      "its projector 0.0 % (0.0 % once rounded to bfloat16), the rest 0.0 % (0.0 % once rounded to bfloat16)",
                      r.stdout)

    def test_the_change_so_far_is_printed_at_every_save_after_the_scripts_own_work(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio", *self.args(), "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.ran()["saves"], 1)                       # the script's callback still ran
        self.assertIn("[train_qwen] step 50: changed from the start: the encoder in audio_tower 0.0 %", r.stdout)

    def test_a_frozen_encoder_that_changed_exits_non_zero(self):
        for n, freeze in enumerate(("audio", "audio+projector")):
            r = self.launch("--script", self.t / "sft.py", "--freeze", freeze, *self.args(**{"--output_dir": self.t / ("run-%d" % n)}),
                            "--move-audio", "--out", self.out)
            self.assertNotEqual(r.returncode, 0, freeze)
            self.assertIn("the frozen encoder in audio_tower changed", r.stderr)
        r = self.launch("--script", self.t / "sft.py", "--freeze", "none", *self.args(**{"--output_dir": self.t / "run2"}),
                        "--move-audio", "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_projector_that_changed_fails_only_the_freeze_that_froze_it(self):
        r = self.launch("--script", self.t / "sft.py", "--freeze", "audio+projector", *self.args(), "--move-projector", "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("the frozen projector of audio_tower changed", r.stderr)
        for n, freeze in enumerate(("audio", "none")):                 # there it is meant to change
            r = self.launch("--script", self.t / "sft.py", "--freeze", freeze, *self.args(**{"--output_dir": self.t / ("run-%d" % n)}),
                            "--move-projector", "--out", self.out)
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
        self.assertEqual((self.ran()["audio"], self.ran()["projector"], self.ran()["text"]), ([True], [True, True], [True]))
        self.assertIn("nothing frozen: training 16", r.stdout)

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
