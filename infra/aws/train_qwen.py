"""Run Qwen's fine-tuning script as shipped, with the freeze stated (ADR 0013).

    env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python infra/aws/train_qwen.py \
        --script ~/asr/Qwen3-ASR/finetuning/qwen3_asr_sft.py --freeze audio|none \
        --max_steps N --seed N --weights bf16|fp32 \
        --model_path ~/asr/models/qwen3-asr-p25-0.6b --train_file train.jsonl --eval_file dev.jsonl \
        --output_dir ~/train-out --save_steps N [the script's other arguments]

(`env -u LD_LIBRARY_PATH`: the image's CUDA breaks PyTorch's cuDNN, as for the engines.)

The script (QwenLM/Qwen3-ASR, at the commit pinned in versions.env) trains every parameter.
Nothing of it is copied or edited. It calls `patch_outer_forward(model)` once, right after
loading the model; this launcher replaces that one function with a wrapper, and with
`--freeze audio` the audio encoder is frozen there. Which is better is not known
(ADR 0013), so the choice has no default.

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
the audio encoder and the rest apart, from a sample of tensors, and beside each the share
still changed once rounded to bfloat16, which is how a checkpoint is served.

The launcher stops before the script runs when:
- `--freeze` is not given;
- `--max_steps` (1 or more) or `--seed` is not given as a whole number, or `--weights`
  is not `bf16` or `fp32`;
- the package's processor cannot be found to set its padding side;
- `--output_dir` already holds something (an older checkpoint there would be kept, counted
  and possibly served in place of this run's);
- `--model_path` is not a local folder (the script would fall back to another model, and it
  can only make a checkpoint loadable from a local one);
- `--eval_file` is missing (the script then cannot evaluate, and stops inside the trainer);
- an `audio` path in the train or evaluation file does not exist.
And after it, non-zero when the freeze was asked for and never happened, when the script
never built its training arguments through the launcher (so the step count and seed were
not applied), when a frozen audio encoder changed, or when `checkpoint-<max_steps>` is not
there whole (weights, a `trainer_state.json` at that step, and the `preprocessor_config.json`
the script copies in so the folder can be served). The trainer saves at the last step
whatever `--save_steps` is, but evaluates there only when `--save_steps` divides the count.
"""
import importlib.util
import json
import os
import sys


def freeze_audio_encoder(model):
    """Freeze the one child of `model.thinker` whose name says audio. Returns its name and
    the frozen and still-trainable parameter counts; SystemExit when that cannot be done."""
    thinker = getattr(model, "thinker", None)
    if thinker is None:
        raise SystemExit("cannot freeze the audio encoder: the model has no .thinker")
    audio = [(name, child) for name, child in thinker.named_children() if "audio" in name.lower()]
    if len(audio) != 1:
        raise SystemExit("cannot freeze the audio encoder: expected one audio part under .thinker, found %r of %r"
                         % ([name for name, _ in audio], [name for name, _ in thinker.named_children()]))
    name, part = audio[0]
    frozen = 0
    for p in part.parameters():
        p.requires_grad = False
        frozen += p.numel()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not frozen or not trainable:
        raise SystemExit("freezing %s leaves %d frozen and %d trainable parameters: not training" % (name, frozen, trainable))
    return name, frozen, trainable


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
    """(name of the audio part, its parameters, every other parameter)."""
    audio = [(name, child) for name, child in model.thinker.named_children() if "audio" in name.lower()]
    name, part = audio[0] if len(audio) == 1 else ("audio", None)
    inside = list(part.parameters()) if part is not None else []
    ids = {id(p) for p in inside}
    return name, inside, [p for p in model.parameters() if id(p) not in ids]


def _sample(params):
    step = max(1, len(params) // SAMPLE)
    return params[::step][:SAMPLE]


def snapshot(model):
    """Copies of a sample of each part's tensors, to compare with after training."""
    name, audio, rest = _parts(model)
    return name, [(p, p.detach().float().cpu().clone()) for p in _sample(audio)], \
        [(p, p.detach().float().cpu().clone()) for p in _sample(rest)]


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
    """The audio part's changed share, and the report line for both parts."""
    part, audio, rest = snap
    pct = lambda x: "not sampled" if x is None else "%.1f %%" % (100 * x)
    both = lambda pairs: "%s (%s once rounded to bfloat16)" % (pct(changed_share(pairs)), pct(changed_share(pairs, True)))
    return changed_share(audio), "changed from the start: %s %s, the rest %s" % (part, both(audio), both(rest))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    script, freeze = _value(argv, "--script"), _value(argv, "--freeze")
    if script is None or freeze not in ("audio", "none"):
        raise SystemExit("usage: train_qwen.py --script PATH --freeze audio|none --max_steps N --seed N "
                         "--weights bf16|fp32 [the script's arguments]\n" + __doc__)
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
        kwargs.update(max_steps=steps, seed=seed, save_steps=steps, per_device_eval_batch_size=1, save_only_model=True)
        print("[train_qwen] %d optimizer steps, seed %d; evaluation batch 1; saved at the last step only, the model alone"
              % (steps, seed), flush=True)
        built.append(1)
        return shipped_arguments(*args, **kwargs)

    sft.TrainingArguments = arguments
    shipped = sft.patch_outer_forward
    reached = []

    def patched(model):
        result = shipped(model)
        if weights == "fp32":
            model.float()
        print("[train_qwen] weights %s" % weights, flush=True)
        if freeze == "audio":
            name, frozen, trainable = freeze_audio_encoder(model)
            print("[train_qwen] frozen %s: %d parameters; training %d" % (name, frozen, trainable), flush=True)
        else:
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print("[train_qwen] nothing frozen: training %d" % trainable, flush=True)
        reached.append(snapshot(model))
        return result

    sft.patch_outer_forward = patched
    shipped_on_save = sft.MakeEveryCheckpointInferableCallback.on_save

    def on_save(self, args, state, control, **kwargs):
        result = shipped_on_save(self, args, state, control, **kwargs)
        if reached:
            print("[train_qwen] step %d: %s" % (state.global_step, change_report(reached[0])[1]), flush=True)
        return result

    sft.MakeEveryCheckpointInferableCallback.on_save = on_save
    sys.argv = [path] + rest
    sft.main()
    if not reached:
        raise SystemExit("the script never reached the launcher's hook: with --freeze audio the model trained unfrozen")
    if not built:
        raise SystemExit("the script never built its training arguments through the launcher: "
                         "the step count and seed were not applied")
    moved_audio, line = change_report(reached[0])
    print("[train_qwen] %s" % line, flush=True)
    if freeze == "audio" and moved_audio:
        raise SystemExit("the frozen %s changed (%.1f %% of sampled values): the freeze did not hold"
                         % (reached[0][0], 100 * moved_audio))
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
