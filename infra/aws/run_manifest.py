#!/usr/bin/env python3
"""What a session was set to run, and what its runs then recorded, as one JSON file.

    python3 infra/aws/run_manifest.py --plan PLAN --builds FOLDER --commit COMMIT --out FILE \\
        [--launch launch.json] [--results FOLDER]

Frank, 2026-12-21 (ADR 0015, "Amended 2026-12-21, before the run"): one machine-readable
record per session of the dataset snapshot, the model revisions, each step's training
configuration, seed, effective batch, optimizer steps and training exposure, the software
versions, the hardware and the decoding configuration. It is made before the launch from
the plan and the builds, and made again after the session with `--results`, the run's
folder under `corpus/label/train-runs`, which adds what each step left there.

- **--plan** is the plan file train-run.sh is given (`infra/aws/recipe_plan.py` prints it).
- **--builds** holds the builds' `stats.json` (`corpus/label/datasets` on the Pi).
- **The model revisions and the software pins** are read from `infra/aws/versions.env`, the
  one authority for them; the decoding configuration from `infra/aws/engines-stage0.json`
  and `engine-checkpoint.json`, which are what the job serves with.
- **The warmup and the schedule** are defaults of Qwen's script at the pinned commit, which
  nothing of ours sets: they are recorded as expected, and `--results` adds whether each
  trained step's logged rates agree (`job_checks.py schedule`).

It reads counts, hashes and settings and never a call's text. Standard library only.
"""
import argparse
import contextlib
import datetime
import io
import json
import math
import pathlib
import shlex
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import job_checks  # noqa: E402

MODELS = {"qwen3-asr-p25-0.6b": "HF_QWEN_P25", "qwen3-asr-0.6b": "HF_QWEN_SMALL", "qwen3-asr-1.7b": "HF_QWEN_LARGE"}
FLAGS = ("--optional", "--serve-only", "--gates-only", "--keep-weights")      # the words of a step that take no value
MACHINE = "g6e.xlarge"                                                         # the card every arm of a session shares (ADR 0015 section 4)


class ManifestError(Exception):
    pass


def versions(path):
    """versions.env as a dict: NAME=value lines, comments and empty lines passed over."""
    out = {}
    for line in pathlib.Path(path).read_text().splitlines():
        name, eq, value = line.partition("=")
        if eq and not line.startswith("#"):
            out[name.strip()] = value.strip()
    return out


def model_of(name, pins):
    """{"name", "repository", "revision"} of a starting model, or the name alone for a checkpoint of this session."""
    if name not in MODELS:
        return {"name": name, "checkpoint_of_this_session": True}
    key = MODELS[name]
    return {"name": name, "repository": pins[key], "revision": pins[key + "_REV"]}


def decoding(entry):
    """The decoding configuration an engine entry serves with, read from its server command."""
    server = entry["server"]
    value = lambda flag: server[server.index(flag) + 1] if flag in server else None
    return {"backend": value("--backend"), "max_new_tokens": int(value("--max-new-tokens")) if value("--max-new-tokens") else None,
            "language": value("--language"), "token_scores": "--token-scores" in server,
            "encoder_windows": "--encoder-windows" in server,
            "search": "the package's own generate call, no sampling option given", "weights_served_as": "bfloat16 on a GPU (bakeoff/serve.py)"}


def parse_step(line):
    words = shlex.split(line)
    step = {"name": words[0], "options": {}}
    rest = words[1:]
    while rest:
        word = rest.pop(0)
        if word in FLAGS:
            step["options"][word] = True
        elif word.startswith("--") and rest:
            step["options"][word] = rest.pop(0)
        else:
            raise ManifestError("step %s: cannot read %r" % (words[0], word))
    return step


def describe(step, builds, pins, engines):
    o = step["options"]
    kind = "gates" if o.get("--gates-only") else "serve" if o.get("--serve-only") else "train"
    out = {"name": step["name"], "kind": kind, "optional": bool(o.get("--optional")), "needs": o.get("--needs"),
           "build": o.get("--build")}
    build = builds.get(o.get("--build"))
    if build is None:
        raise ManifestError("step %s names the build %r, which --builds does not hold" % (step["name"], o.get("--build")))
    if kind == "serve":
        entry = next((e for e in engines["stage0"] if e["name"] in ("STAGE0_NAME-" + o["--engine"], o["--engine"])), None)
        if entry is None:
            raise ManifestError("step %s serves the entry %r, which engines-stage0.json lacks" % (step["name"], o["--engine"]))
        named = o.get("--model") or next((stem for stem in sorted(MODELS, key=len, reverse=True) if stem in o["--engine"]), None)   # an entry that names its own model
        out.update(engine=o["--engine"], corpus=o.get("--corpus", "calls"), context=o.get("--context"),
                   model=model_of(named, pins), decoding=decoding(entry), calls_to_score=build["dev_calls_to_score"])
        return out
    batch, accum = int(o.get("--batch", 8)), int(o.get("--accum", 1))
    out.update(start=model_of(o.get("--start", "qwen3-asr-p25-0.6b"), pins), freeze=o.get("--freeze"), weights=o.get("--weights"),
               batch=batch, memory_share=float(o["--memory-share"]) if "--memory-share" in o else None)
    if kind == "train":
        steps = int(o["--steps"])
        seen = steps * batch * accum
        out.update(learning_rate=float(o["--lr"]), accumulation=accum, effective_batch=batch * accum, optimizer_steps=steps,
                   seed=int(o["--seed"]), save_steps=int(o.get("--save-steps", 50)),
                   warmup_steps_expected=max(1, math.ceil(job_checks.WARMUP * steps)),
                   exposure={"training_lines": build["train_lines"], "lines_seen": seen,
                             "passes": round(seen / build["train_lines"], 4) if build["train_lines"] else None},
                   decoding=decoding(engines["checkpoint"]), calls_to_score=build["dev_calls_to_score"])
    return out


def load_builds(folder):
    out = {}
    for stats in sorted(pathlib.Path(folder).glob("*/stats.json")):
        s = json.loads(stats.read_text())
        out[stats.parent.name] = {"options": s.get("options"), "sha256": s.get("sha256"), "style": s.get("style"),
                                  "train_lines": s["splits"]["train"]["lines"], "train_clips": s["splits"]["train"]["clips"],
                                  "train_tiers": s["splits"]["train"].get("tiers"),
                                  "train_seconds": s["splits"]["train"].get("seconds"),
                                  "train_shift_days": s["splits"]["train"].get("shift_days"),
                                  "dev_calls_to_score": s["splits"]["dev"].get("calls_to_score"),
                                  "held_out_days": s.get("days")}
    return out


def observed(step, results):
    """What a step left in the run's folder: whether it is there, its own record, and for a trained step whether
    its logged rates are the recipe's schedule."""
    folder = pathlib.Path(results) / step["name"]
    if not folder.is_dir():
        failed = folder.with_name(folder.name + ".failed")
        return {"ran": False, "failed": failed.is_dir()}
    out = {"ran": True}
    for name in ("arm.txt", "machine.txt"):
        if (folder / name).is_file():
            out[name.split(".")[0]] = (folder / name).read_text().strip()
    if (folder / "transcripts").is_dir():
        out["transcripts"] = sum(1 for p in (folder / "transcripts").iterdir() if p.suffix == ".txt")
    if (folder / "versions").is_dir():
        out["versions"] = {p.name: p.read_text().strip()[:2000] for p in sorted((folder / "versions").iterdir()) if p.is_file()}
    state = folder / "trainer_state.json"
    if step["kind"] == "train" and state.is_file():
        said = io.StringIO()
        try:
            with contextlib.redirect_stdout(said):
                job_checks.schedule(str(state), step["learning_rate"], step["optimizer_steps"])
            out["schedule"] = said.getvalue().strip()
        except job_checks.Failed as e:
            out["schedule"] = "NOT the recipe's: %s" % e
    return out


def make(plan, builds_folder, commit, launch=None, results=None, pins_path=None, now=None):
    pins = versions(pins_path or HERE / "versions.env")
    engines = {"stage0": json.loads((HERE / "engines-stage0.json").read_text())["engines"],
               "checkpoint": json.loads((HERE / "engine-checkpoint.json").read_text())["engines"][0]}
    builds = load_builds(builds_folder)
    lines = [line for line in pathlib.Path(plan).read_text().splitlines() if line.strip() and not line.startswith("#")]
    steps = [describe(parse_step(line), builds, pins, engines) for line in lines]
    if not steps:
        raise ManifestError("%s holds no step" % plan)
    used = sorted({s["build"] for s in steps})
    out = {"format": 1, "made": (now or datetime.datetime.now(datetime.timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "commit": commit,
           "hardware": dict({"instance_type": MACHINE}, **(json.loads(pathlib.Path(launch).read_text()) if launch else {"launched": False})),
           "software": {k: v for k, v in pins.items() if not k.startswith("HF_")},
           "recipe_defaults_expected": {"warmup_ratio": job_checks.WARMUP, "lr_scheduler_type": "linear",
                                        "source": "defaults of finetuning/qwen3_asr_sft.py at QWEN3_ASR_COMMIT; the launcher sets neither"},
           "builds": {name: builds[name] for name in used},
           "steps": steps}
    if results:
        for step in out["steps"]:
            step["observed"] = observed(step, results)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("--plan", required=True)
    p.add_argument("--builds", required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--launch")
    p.add_argument("--results")
    a = p.parse_args(argv)
    try:
        manifest = make(a.plan, a.builds, a.commit, a.launch, a.results)
    except (ManifestError, OSError, ValueError, KeyError) as e:
        print("run_manifest: %s" % e, file=sys.stderr)
        return 1
    pathlib.Path(a.out).write_text(json.dumps(manifest, indent=1) + "\n")
    kinds = [s["kind"] for s in manifest["steps"]]
    print("wrote %s: %d steps (%d train, %d serve, %d gates), %d builds"
          % (a.out, len(kinds), kinds.count("train"), kinds.count("serve"), kinds.count("gates"), len(manifest["builds"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
