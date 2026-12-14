"""Run Qwen's fine-tuning script as shipped, with the freeze stated (ADR 0013).

    env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python infra/aws/train_qwen.py \
        --script ~/asr/Qwen3-ASR/finetuning/qwen3_asr_sft.py --freeze audio|none \
        --model_path ~/asr/models/qwen3-asr-p25-0.6b --train_file train.jsonl --eval_file dev.jsonl \
        --output_dir ~/train-out --save_steps N [the script's other arguments]

(`env -u LD_LIBRARY_PATH`: the image's CUDA breaks PyTorch's cuDNN, as for the engines.)

The script (QwenLM/Qwen3-ASR, at the commit pinned in versions.env) trains every parameter.
Nothing of it is copied or edited. It calls `patch_outer_forward(model)` once, right after
loading the model; this launcher replaces that one function with a wrapper, and with
`--freeze audio` the audio encoder is frozen there. Which is better is not known
(ADR 0013), so the choice has no default.

The launcher stops before the script runs when:
- `--freeze` is not given;
- `--model_path` is not a local folder (the script would fall back to another model, and it
  can only make a checkpoint loadable from a local one);
- `--eval_file` is missing (the script then cannot evaluate, and stops inside the trainer);
- an `audio` path in the train or evaluation file does not exist.
And after it, non-zero when the freeze was asked for and never happened, or when no
checkpoint with weights was saved: the script saves only every `--save_steps`, so a short
run with the default saves nothing.
"""
import glob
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


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    script, freeze = _value(argv, "--script"), _value(argv, "--freeze")
    if script is None or freeze not in ("audio", "none"):
        raise SystemExit("usage: train_qwen.py --script PATH --freeze audio|none [the script's arguments]\n" + __doc__)
    rest = list(argv)
    for name in ("--script", "--freeze"):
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
    if not callable(getattr(sft, "patch_outer_forward", None)) or not callable(getattr(sft, "main", None)):
        raise SystemExit("%s is not the fine-tuning script this launcher wraps (no patch_outer_forward or main)" % path)
    shipped = sft.patch_outer_forward
    reached = []

    def patched(model):
        result = shipped(model)
        if freeze == "audio":
            name, frozen, trainable = freeze_audio_encoder(model)
            print("[train_qwen] frozen %s: %d parameters; training %d" % (name, frozen, trainable), flush=True)
        else:
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print("[train_qwen] nothing frozen: training %d" % trainable, flush=True)
        reached.append(freeze)
        return result

    sft.patch_outer_forward = patched
    sys.argv = [path] + rest
    sft.main()
    if not reached:
        raise SystemExit("the script never reached the launcher's hook: with --freeze audio the model trained unfrozen")
    saved = glob.glob(os.path.join(os.path.expanduser(out), "checkpoint-*", "model.safetensors"))
    if not saved:
        raise SystemExit("no checkpoint with weights under %s: the script saves only every --save_steps; "
                         "set it to no more than the run's optimizer steps" % out)
    print("[train_qwen] %d checkpoint(s) saved" % len(saved), flush=True)


if __name__ == "__main__":
    main()
