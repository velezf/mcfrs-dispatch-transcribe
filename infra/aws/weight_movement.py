"""How far a checkpoint's weights moved from the model it started from (ADR 0013).

    ~/asr/venv-train/bin/python infra/aws/weight_movement.py START_FOLDER CHECKPOINT_FOLDER [--json FILE]

Reads every `*.safetensors` in both folders and compares the floating-point tensors they
share, in float32, the audio encoder, its projector and the rest apart. The projector is
`proj1` and `proj2` inside the audio part; under `--freeze audio` it trains while the
encoder is frozen (ADR 0015 F20). For each part, and within it for each band of the
starting weight's size:

- the share of values that changed at all;
- the share still changed once both sides are rounded to bfloat16, the precision a
  checkpoint is served in: a change that does not survive that is not in any transcript;
- the mean absolute change, and the size of the change relative to the size of the weights.

The bands answer one question: whether training in bfloat16 freezes the larger weights, whose
neighbouring values are further apart, while the small ones move. Needs torch and
safetensors, which the training environment has. Prints numbers only.
"""
import argparse
import glob
import json
import os
import sys

BANDS = ((0.0, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, float("inf")))
AUDIO = "audio_tower"
PROJECTOR = ("proj1", "proj2")      # right under the audio part; as PROJECTOR in train_qwen.py, kept equal by a test
PARTS = ("audio encoder", "projector", "the rest")


def part_of(key):
    """Which part a tensor belongs to, by its name in the checkpoint."""
    names = key.split(".")
    if AUDIO not in names:
        return "the rest"
    under = names[names.index(AUDIO) + 1:][:1]
    return "projector" if under and under[0] in PROJECTOR else "audio encoder"


def band_name(lo, hi):
    return "under %g" % hi if lo == 0 else ("%g and over" % lo if hi == float("inf") else "%g to %g" % (lo, hi))


def _tensors(folder):
    from safetensors.torch import load_file
    files = sorted(glob.glob(os.path.join(os.path.expanduser(folder), "*.safetensors")))
    if not files:
        raise SystemExit("no .safetensors file in %s" % folder)
    out = {}
    for f in files:
        out.update(load_file(f))
    return out


def _empty():
    return {"values": 0, "changed": 0, "changed_bf16": 0, "abs_change": 0.0, "sq_change": 0.0, "sq_start": 0.0}


def _add(acc, start, end, mask=None):
    import torch
    if mask is not None:
        start, end = start[mask], end[mask]
    if start.numel() == 0:
        return
    delta = end - start
    acc["values"] += start.numel()
    acc["changed"] += int((delta != 0).sum())
    acc["changed_bf16"] += int((end.to(torch.bfloat16) != start.to(torch.bfloat16)).sum())
    acc["abs_change"] += float(delta.abs().sum())
    acc["sq_change"] += float((delta.double() ** 2).sum())
    acc["sq_start"] += float((start.double() ** 2).sum())


def _finish(acc):
    n = acc["values"]
    if not n:
        return {"values": 0}
    return {"values": n, "changed": acc["changed"] / n, "changed_once_bf16": acc["changed_bf16"] / n,
            "mean_abs_change": acc["abs_change"] / n,
            "relative_change": (acc["sq_change"] ** 0.5) / max(acc["sq_start"] ** 0.5, 1e-30)}


def movement(start, end):
    """{part: {"all": numbers, "bands": {band: numbers}}} for the float tensors both hold."""
    shared = sorted(k for k in start if k in end and start[k].is_floating_point() and start[k].shape == end[k].shape)
    if not shared:
        raise SystemExit("the two folders share no floating-point tensor of the same shape")
    acc = {part: {"all": _empty(), "bands": {band_name(*b): _empty() for b in BANDS}}
           for part in PARTS}
    for key in shared:
        part = part_of(key)
        a, b = start[key].float().flatten(), end[key].float().flatten()
        _add(acc[part]["all"], a, b)
        size = a.abs()
        for lo, hi in BANDS:
            _add(acc[part]["bands"][band_name(lo, hi)], a, b, (size >= lo) & (size < hi))
    report = {part: {"all": _finish(v["all"]), "bands": {name: _finish(x) for name, x in v["bands"].items()}}
              for part, v in acc.items()}
    report["tensors"] = {"compared": len(shared), "only_in_start": len(set(start) - set(end)),
                         "only_in_checkpoint": len(set(end) - set(start)),
                         "start_dtypes": sorted({str(start[k].dtype) for k in shared}),
                         "checkpoint_dtypes": sorted({str(end[k].dtype) for k in shared})}
    return report


def render(report):
    row = lambda name, r: ("  %-14s no values" % name) if not r["values"] else (
        "  %-14s %11d values: changed %5.1f %%, once bfloat16 %5.1f %%, mean change %.2e, relative %.2e"
        % (name, r["values"], 100 * r["changed"], 100 * r["changed_once_bf16"], r["mean_abs_change"], r["relative_change"]))
    t = report["tensors"]
    lines = ["%d tensors compared (%d only in the start, %d only in the checkpoint); start %s, checkpoint %s"
             % (t["compared"], t["only_in_start"], t["only_in_checkpoint"], ", ".join(t["start_dtypes"]),
                ", ".join(t["checkpoint_dtypes"]))]
    for part in PARTS:
        lines.append(part)
        lines.append(row("all", report[part]["all"]))
        lines += [row(name, r) for name, r in report[part]["bands"].items()]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(prog="weight_movement.py", description="How far a checkpoint moved from its start.")
    p.add_argument("start")
    p.add_argument("checkpoint")
    p.add_argument("--json")
    a = p.parse_args(argv)
    report = movement(_tensors(a.start), _tensors(a.checkpoint))
    if a.json:
        with open(os.path.expanduser(a.json), "w") as f:
            json.dump(report, f, indent=1)
    print(render(report), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
