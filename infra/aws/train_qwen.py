"""Run Qwen's fine-tuning script as shipped, with the freeze stated (ADR 0013).

    env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python infra/aws/train_qwen.py \
        --script ~/asr/Qwen3-ASR/finetuning/qwen3_asr_sft.py --freeze audio|audio+projector|none \
        --max_steps N --seed N --weights bf16|fp32 \
        --model_path ~/asr/models/qwen3-asr-p25-0.6b --train_file train.jsonl --eval_file dev.jsonl \
        --output_dir ~/train-out --save_steps N [the script's other arguments]

(`env -u LD_LIBRARY_PATH`: the image's CUDA breaks PyTorch's cuDNN, as for the engines.)

The script (QwenLM/Qwen3-ASR, at the commit pinned in versions.env) trains every parameter.
Nothing of it is copied or edited. It calls `patch_outer_forward(model)` once, right after
loading the model; this launcher replaces that one function with a wrapper, and the freeze
is applied there. Which is better is not known (ADR 0013), so the choice has no default:

- `--freeze audio` freezes the audio encoder and leaves its projector trainable: `proj1`
  and `proj2`, the two layers inside the audio part that map the encoder into the language
  model (ADR 0015 F20). An audio part without both is refused;
- `--freeze audio+projector` freezes the whole audio part, the projector included. This is
  what `--freeze audio` did before ADR 0015, as in run mcfrs-asr-1
  (docs/rehearsal-2026-12-14.md);
- `--freeze none` trains everything.

At the same hook the model gets `accepts_loss_kwargs = False` (ADR 0015 F19). The script's
forward takes `**kwargs`; seeing that, the trainer assumes the model divides its loss over
accumulated batches and skips its own division, and the model does not divide. With
`--grad_acc N` the loss and the gradients were N times too large. Now the trainer divides.

And the log gets the attention path the loaded model reports (ADR 0015 F18): the audio
part and the rest apart, read from the configuration each module holds, and whether
`flash_attn` is installed. The encoder's 8-second windows are applied only under
flash_attention_2, and an `attn_implementation` argument does not reach the audio part's
own configuration, so the line says what the model holds, not what was asked for. The
launcher changes nothing about the attention.

A run is a stated number of optimizer steps with a stated seed (ADR 0013 decision 8). The
script has an option for neither: it counts in epochs and leaves the seed at the library's
default. The launcher wraps the `TrainingArguments` the script builds and adds `max_steps`
and `seed` there; `max_steps` overrides the script's `--epochs`.

The script and the `qwen-asr` package disagree about padding, and the launcher settles it
(found 2026-12-14 by reading both and running the collator). The script hides the prompt
from the loss by position, which is right only when text is padded on the right; the
package's processor pads on the left. As shipped, every row of a batch but the longest is
trained mostly on the chat template and the audio placeholders. The launcher sets the
processor's padding side to right for this process only (serving runs elsewhere and keeps
left, which generation needs), and stops the run if a batch still starts with padding.

The weights' precision is stated (`--weights`), with no default. The script loads the model
in bfloat16 and trains those numbers directly, so an update smaller than half the gap
between two bfloat16 values is rounded away; at the script's learning rate that is most of
them. `fp32` converts the model to float32 at the hook, before the optimizer exists; the
trainer's bfloat16 autocast still does the arithmetic. `bf16` is the script as shipped.
Which trains better here is an experiment (ADR 0013).

Also added where the script builds its training arguments: evaluation one call at a time
(the script leaves the library's 8, and held-out calls have no length limit), and
checkpoints without the optimizer's state (nothing here resumes, and it triples their size).
Only the last step is saved: `--save_steps` sets how often the run evaluates. The script ties
the two together, and its checkpoints along the way, which nothing reads, took about 45 of
the 222 seconds of a 300-step arm (run mcfrs-asr-2).

At the save and at the end it prints what share of the weights changed from the start,
the audio encoder, its projector and the rest apart, from a sample of tensors, and beside
each the share still changed once rounded to bfloat16, which is how a checkpoint is served.

The launcher stops before the script runs when:
- `--freeze` is not given, or is not one of the three;
- `--max_steps` (1 or more) or `--seed` is not given as a whole number, or `--weights`
  is not `bf16` or `fp32`;
- the package's processor cannot be found to set its padding side;
- `--output_dir` already holds something (an older checkpoint there would be kept, counted
  and possibly served in place of this run's);
- `--model_path` is not a local folder (the script would fall back to another model, and it
  can only make a checkpoint loadable from a local one);
- `--eval_file` is missing (the script then cannot evaluate, and stops inside the trainer);
- an `audio` path in the train or evaluation file does not exist.
And after it, non-zero when the script never reached the hook (nothing was frozen and the
loss setting was not applied), when the script never built its training arguments through
the launcher (so the step count and seed were not applied), when a frozen encoder or a
frozen projector changed, or when `checkpoint-<max_steps>` is not
there whole (weights, a `trainer_state.json` at that step, and the `preprocessor_config.json`
the script copies in so the folder can be served). The trainer saves at the last step
whatever `--save_steps` is, but evaluates there only when `--save_steps` divides the count.

`--keep_checkpoints` (ADR 0017) has the run save at every evaluation as well, the model alone, as
many as the script's `--save_total_limit` keeps; nothing else of the run changes. Every run's log
carries `clock` lines (see `clock`).
"""
import datetime
import importlib.util
import json
import os
import sys


KEEP = "--keep_checkpoints"         # save at every evaluation, not at the last step alone (ADR 0017: chosen arms)
FREEZES = ("audio", "audio+projector", "none")      # what --freeze may be; train-job.sh and the gates take the same
PROJECTOR = ("proj1", "proj2")      # the projector's layers, inside the audio part (qwen-asr 0.0.6; ADR 0015 F20)


def _audio_part(model):
    """(name, module) of the one child of `model.thinker` whose name says audio, else (None, None)."""
    thinker = getattr(model, "thinker", None)
    audio = [] if thinker is None else [(name, child) for name, child in thinker.named_children() if "audio" in name.lower()]
    return audio[0] if len(audio) == 1 else (None, None)


def _projector(part):
    """The parameters of the projector's layers right under the audio part, or None unless all of them are there."""
    layers = dict(part.named_children())
    if not all(name in layers for name in PROJECTOR):
        return None
    return [p for name in PROJECTOR for p in layers[name].parameters()]


def freeze_audio_encoder(model, with_projector=False):
    """Freeze the audio encoder: the one child of `model.thinker` whose name says audio, less
    its projector (`PROJECTOR`), which stays trainable (ADR 0015 F20). `with_projector`
    freezes the projector too, the whole audio part, which is what this did before ADR 0015.
    Returns the part's name and the frozen and still-trainable parameter counts; SystemExit
    when that cannot be done, with nothing frozen."""
    thinker = getattr(model, "thinker", None)
    if thinker is None:
        raise SystemExit("cannot freeze the audio encoder: the model has no .thinker")
    name, part = _audio_part(model)
    if part is None:
        raise SystemExit("cannot freeze the audio encoder: expected one audio part under .thinker, found %r"
                         % ([child for child, _ in thinker.named_children()],))
    kept = []
    if not with_projector:
        kept = _projector(part)
        if kept is None:            # freezing all of it would be the old freeze under the new name
            raise SystemExit("cannot leave the projector trainable: %s has no %s right under it (found %r)"
                             % (name, " and ".join(PROJECTOR), [child for child, _ in part.named_children()]))
    kept = {id(p) for p in kept}
    freezing = [p for p in part.parameters() if id(p) not in kept]
    frozen = sum(p.numel() for p in freezing)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) - sum(p.numel() for p in freezing if p.requires_grad)
    if not frozen or not trainable:
        raise SystemExit("freezing %s leaves %d frozen and %d trainable parameters: not training" % (name, frozen, trainable))
    for p in freezing:
        p.requires_grad = False
    return name, frozen, trainable


def apply_freeze(model, freeze):
    """Do what `--freeze` says to the model. Returns the line that says what was done; the
    two frozen kinds start it with their own name, which train-job.sh looks for in the log."""
    if freeze == "audio":
        name, frozen, trainable = freeze_audio_encoder(model)
        return "frozen audio (the encoder in %s; its projector %s trains): %d parameters; training %d" % (
            name, ", ".join(PROJECTOR), frozen, trainable)
    if freeze == "audio+projector":
        return "frozen audio+projector (all of %s): %d parameters; training %d" % freeze_audio_encoder(model, with_projector=True)
    if freeze == "none":
        return "nothing frozen: training %d" % sum(p.numel() for p in model.parameters() if p.requires_grad)
    raise SystemExit("--freeze must be one of %s, got %r" % (", ".join(FREEZES), freeze))


def _modules(module):
    yield module
    for _, child in module.named_children():
        yield from _modules(child)


def _reported(modules):
    """What the modules' own configurations give as their attention, each value once."""
    values = {m.config._attn_implementation for m in modules if hasattr(getattr(m, "config", None), "_attn_implementation")}
    return sorted("unset" if v is None else str(v) for v in values)


def attention_path(model, flash_attn=None):
    """The attention the loaded model itself reports, the audio part and the rest apart
    (ADR 0015 F18). It is read from the configuration each module holds, never from what was
    asked for: an `attn_implementation` argument does not reach the audio part's own
    configuration (upstream issue 201). The encoder's 8-second windows are applied only under
    flash_attention_2 (qwen-asr 0.0.6), so `windows` is "applied" when that is all the audio
    part reports, and "not applied" when it reports another attention, such as sdpa. It is
    "not known", never guessed, when the audio part reports nothing, more than one thing or
    another flash attention (transformers also has flash_attention_3 and kernels named for
    flash-attn), or when the model cannot be read. Nothing here stops a run."""
    try:
        if flash_attn is None:
            flash_attn = importlib.util.find_spec("flash_attn") is not None
        name, part = _audio_part(model)
        inside = list(_modules(part)) if part is not None else []
        ids = {id(m) for m in inside}
        audio, rest = _reported(inside), _reported(m for m in _modules(model) if id(m) not in ids)
    except Exception:
        name, audio, rest = None, [], []
    if audio == ["flash_attention_2"]:
        windows = "applied"
    elif len(audio) == 1 and audio[0] != "unset" and "flash" not in audio[0]:
        windows = "not applied"
    else:
        windows = "not known"
    return {"audio_part": name, "audio": audio, "rest": rest, "flash_attn_installed": bool(flash_attn), "windows": windows}


WINDOWS = {"applied": "applied (by flash_attention_2)",
           "not applied": "not applied (ADR 0015 F18: only flash_attention_2 applies them)",
           "not known": "not known (the audio part's own configuration does not settle it)"}


def attention_line(path):
    """One line for the log from `attention_path`."""
    said = lambda values: ", ".join(values) or "nothing"
    audio = "%s reports %s" % (path["audio_part"], said(path["audio"])) if path["audio_part"] else "the audio part was not found"
    return "attention path: %s; the rest reports %s; flash_attn %s; the encoder's 8-second windows %s" % (
        audio, said(path["rest"]), "installed" if path["flash_attn_installed"] else "not installed", WINDOWS[path["windows"]])


def _value(args, name):
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None


def _missing_audio(path):
    """The first `audio` path in a JSONL data file that is not a file, or None."""
    with open(path) as f:
        for line in f:
            if line.strip():
                audio = json.loads(line).get("audio")
                if not (isinstance(audio, str) and os.path.isfile(audio)):
                    return audio
    return None


PROCESSING = "qwen_asr.core.transformers_backend.processing_qwen3_asr"
SAMPLE = 12        # tensors per part compared with the start


def set_right_padding():
    """Make the package's processor pad text on the right in this process."""
    try:
        defaults = importlib.import_module(PROCESSING).Qwen3ASRProcessorKwargs._defaults["text_kwargs"]
    except Exception as e:
        raise SystemExit("cannot set the processor's padding side (%s: %s): training as shipped would put the loss "
                         "on the prompt, so nothing is run" % (type(e).__name__, e))
    defaults["padding_side"] = "right"


def guard_padding(collator_class):
    """Wrap the script's collator: a batch with a row that starts with padding stops the run."""
    shipped = collator_class.__call__

    def checked(self, features):
        batch = shipped(self, features)
        if any(int(row[0]) == 0 for row in batch["attention_mask"]):
            raise RuntimeError("a batch row starts with padding: the processor still pads on the left, "
                               "and the script would train on the prompt")
        return batch

    collator_class.__call__ = checked


def _parts(model):
    """(name of the audio part, the encoder's parameters, its projector's, every other parameter)."""
    name, part = _audio_part(model)
    inside = list(part.parameters()) if part is not None else []
    projector = (_projector(part) or []) if part is not None else []
    ids, bridge = {id(p) for p in inside}, {id(p) for p in projector}
    return name or "audio", [p for p in inside if id(p) not in bridge], projector, [p for p in model.parameters() if id(p) not in ids]


def _sample(params):
    step = max(1, len(params) // SAMPLE)
    return params[::step][:SAMPLE]


def snapshot(model):
    """Copies of a sample of each part's tensors, to compare with after training."""
    name, encoder, projector, rest = _parts(model)
    copies = lambda params: [(p, p.detach().float().cpu().clone()) for p in _sample(params)]
    return name, copies(encoder), copies(projector), copies(rest)


def changed_share(pairs, rounded=False):
    """The share of sampled values that differ from their copy, or None with nothing sampled.
    `rounded`: after rounding to bfloat16, the precision a checkpoint is served in
    (bakeoff/serve.py), so a change that would not survive serving is not counted."""
    total = sum(p.numel() for p, _ in pairs)
    if not total:
        return None
    if rounded:                       # both sides rounded: the start need not be a bfloat16 value itself
        differ = lambda p, before: p.detach().bfloat16().float().cpu() != before.bfloat16().float()
    else:
        differ = lambda p, before: p.detach().float().cpu() != before
    return sum(differ(p, before).float().mean().item() * p.numel() for p, before in pairs) / total


def change_report(snap):
    """The encoder's and the projector's changed shares, and the report line for the three parts."""
    part, encoder, projector, rest = snap
    pct = lambda x: "not sampled" if x is None else "%.1f %%" % (100 * x)
    both = lambda pairs: "%s (%s once rounded to bfloat16)" % (pct(changed_share(pairs)), pct(changed_share(pairs, True)))
    return changed_share(encoder), changed_share(projector), \
        "changed from the start: the encoder in %s %s, its projector %s, the rest %s" % (part, both(encoder), both(projector), both(rest))


def clock(event, state):
    """One line with the time, in UTC by this machine's clock, and the step: `[train_qwen] clock EVENT step N TIME`.
    The events are train_begin, step_end (only a step that is evaluated), evaluate (the evaluation is done), save
    (the checkpoint is written) and train_end, so a run's time splits into training, evaluating and saving, and
    the GPU's samples, taken on the same machine, can be laid beside it. It never stops a run."""
    try:
        now = datetime.datetime.now(datetime.timezone.utc)
        print("[train_qwen] clock %s step %s %s.%03dZ" % (event, getattr(state, "global_step", "?"),
                                                        now.strftime("%Y-%m-%dT%H:%M:%S"), now.microsecond // 1000), flush=True)
    except Exception:                                   # a clock is not worth a run
        pass


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    script, freeze = _value(argv, "--script"), _value(argv, "--freeze")
    if script is None or freeze not in FREEZES:
        raise SystemExit("usage: train_qwen.py --script PATH --freeze %s --max_steps N --seed N "
                         "--weights bf16|fp32 [the script's arguments]\n" % "|".join(FREEZES) + __doc__)
    weights = _value(argv, "--weights")
    if weights not in ("bf16", "fp32"):
        raise SystemExit("--weights must be stated: bf16 (the script as shipped) or fp32, got %r" % (weights,))
    numbers = {}
    for name, least in (("--max_steps", 1), ("--seed", 0)):
        text = _value(argv, name)
        if text is None or not text.isdigit() or int(text) < least:
            raise SystemExit("%s must be stated as a whole number, %d or more, got %r" % (name, least, text))
        numbers[name] = int(text)
    steps, seed = numbers["--max_steps"], numbers["--seed"]
    rest = list(argv)
    keep_checkpoints = KEEP in rest                     # a word of this launcher's, without a value: not the script's
    while KEEP in rest:
        rest.remove(KEEP)
    for name in ("--script", "--freeze", "--max_steps", "--seed", "--weights"):
        i = rest.index(name)
        del rest[i:i + 2]
    path = os.path.expanduser(script)

    model = _value(rest, "--model_path")
    if model is None or not os.path.isdir(os.path.expanduser(model)):
        raise SystemExit("--model_path must be a local folder holding the checkpoint to start from, got %r" % (model,))
    if not _value(rest, "--eval_file"):
        raise SystemExit("--eval_file is required: without it the script cannot evaluate")
    out = _value(rest, "--output_dir")
    if not out:
        raise SystemExit("--output_dir is required")
    out = os.path.expanduser(out)
    if os.path.isdir(out) and os.listdir(out):
        raise SystemExit("--output_dir %s already holds something: train each run into a new folder" % out)
    for name in ("--train_file", "--eval_file"):
        data = _value(rest, name)
        if not data or not os.path.isfile(data):
            raise SystemExit("%s is not a file: %r" % (name, data))
        gone = _missing_audio(data)
        if gone is not None:
            raise SystemExit("%s names audio that does not exist: %r" % (name, gone))

    spec = importlib.util.spec_from_file_location("qwen3_asr_sft", path)
    sft = importlib.util.module_from_spec(spec)
    sys.modules["qwen3_asr_sft"] = sft
    spec.loader.exec_module(sft)
    wrapped = ("patch_outer_forward", "main", "TrainingArguments", "DataCollatorForQwen3ASRFinetuning",
               "MakeEveryCheckpointInferableCallback")
    if not all(callable(getattr(sft, name, None)) for name in wrapped):
        raise SystemExit("%s is not the fine-tuning script this launcher wraps (it lacks one of %s)"
                         % (path, ", ".join(wrapped)))
    set_right_padding()
    guard_padding(sft.DataCollatorForQwen3ASRFinetuning)
    print("[train_qwen] padding side right, checked on every batch", flush=True)
    shipped_arguments = sft.TrainingArguments
    built = []

    def arguments(*args, **kwargs):
        kwargs.update(max_steps=steps, seed=seed, per_device_eval_batch_size=1, save_only_model=True)
        if not keep_checkpoints:
            kwargs["save_steps"] = steps
        print("[train_qwen] %d optimizer steps, seed %d; evaluation batch 1; saved at %s, the model alone"
              % (steps, seed, "every evaluation" if keep_checkpoints else "the last step only"), flush=True)
        built.append(1)
        return shipped_arguments(*args, **kwargs)

    sft.TrainingArguments = arguments
    shipped = sft.patch_outer_forward
    reached = []

    def patched(model):
        result = shipped(model)
        # The script's forward takes **kwargs, so the trainer takes the model to divide its loss over
        # accumulated batches and skips its own division; the model does not divide (ADR 0015 F19).
        model.accepts_loss_kwargs = False
        print("[train_qwen] accepts_loss_kwargs %s: the trainer divides the loss over accumulated batches itself (ADR 0015 F19)"
              % model.accepts_loss_kwargs, flush=True)
        if weights == "fp32":
            model.float()
        print("[train_qwen] weights %s" % weights, flush=True)
        print("[train_qwen] %s" % attention_line(attention_path(model)), flush=True)
        print("[train_qwen] %s" % apply_freeze(model, freeze), flush=True)
        reached.append(snapshot(model))
        return result

    sft.patch_outer_forward = patched
    shipped_on_save = sft.MakeEveryCheckpointInferableCallback.on_save

    def on_save(self, args, state, control, **kwargs):
        result = shipped_on_save(self, args, state, control, **kwargs)
        clock("save", state)                            # the checkpoint is written: before the report below, which is ours
        if reached:
            print("[train_qwen] step %d: %s" % (state.global_step, change_report(reached[0])[2]), flush=True)
        return result

    def on_step_end(self, args, state, control, **kwargs):
        every, step = getattr(args, "eval_steps", None), getattr(state, "global_step", None)
        if isinstance(every, int) and every > 0 and isinstance(step, int) and (step % every == 0 or step >= steps):
            clock("step_end", state)                    # a step that is evaluated: the evaluation starts here

    callback = sft.MakeEveryCheckpointInferableCallback
    callback.on_save = on_save
    callback.on_step_end = on_step_end
    callback.on_train_begin = lambda self, args, state, control, **kwargs: clock("train_begin", state)
    callback.on_evaluate = lambda self, args, state, control, **kwargs: clock("evaluate", state)
    callback.on_train_end = lambda self, args, state, control, **kwargs: clock("train_end", state)
    sys.argv = [path] + rest
    sft.main()
    if not reached:
        raise SystemExit("the script never reached the launcher's hook: the model trained unfrozen, in the script's own "
                         "precision, and the trainer was not told to divide the loss over accumulated batches")
    if not built:
        raise SystemExit("the script never built its training arguments through the launcher: "
                         "the step count and seed were not applied")
    moved_encoder, moved_projector, line = change_report(reached[0])
    print("[train_qwen] %s" % line, flush=True)
    for moved, what, frozen_by in ((moved_encoder, "encoder in", ("audio", "audio+projector")),
                                   (moved_projector, "projector of", ("audio+projector",))):
        if freeze in frozen_by and moved:
            raise SystemExit("the frozen %s %s changed (%.1f %% of sampled values): the freeze did not hold"
                             % (what, reached[0][0], 100 * moved))
    last = os.path.join(out, "checkpoint-%d" % steps)
    try:
        with open(os.path.join(last, "trainer_state.json")) as f:
            reached_step = json.load(f).get("global_step")
    except (OSError, ValueError):
        reached_step = None
    whole = all(os.path.isfile(os.path.join(last, name)) for name in ("model.safetensors", "preprocessor_config.json"))
    if not whole or reached_step != steps:
        raise SystemExit("no checkpoint of the last step: %s must hold model.safetensors, preprocessor_config.json "
                         "and a trainer_state.json at step %d (found step %r)" % (last, steps, reached_step))
    print("[train_qwen] checkpoint-%d saved whole" % steps, flush=True)

if __name__ == "__main__":
    main()
