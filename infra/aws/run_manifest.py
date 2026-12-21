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
- **With `--results` every step that ran is held to what the plan states:** what the step
  recorded of itself (`arm.txt`), what its trainer's state says it did (steps, batch), the
  number of transcripts, and the schedule. Anything else is a discrepancy: listed in the
  file, printed as `DISCREPANCY`, and the exit is 3, so that it is read before a comparison
  that depends on the step (Frank, 2026-12-21).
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
import re
import shlex
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import job_checks  # noqa: E402

MODELS = {"qwen3-asr-p25-0.6b": "HF_QWEN_P25", "qwen3-asr-0.6b": "HF_QWEN_SMALL", "qwen3-asr-1.7b": "HF_QWEN_LARGE"}
RECORDED = ("run", "arm", "serve", "gates", "commit", "start", "model", "engine", "corpus", "build", "freeze", "weights", "steps",
            "seed", "lr", "batch", "accum", "save_steps", "scored", "context", "memory", "share")   # the words of a step's arm.txt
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
        # Every arm is evaluated at each save step; an arm that keeps its checkpoints has one at each. What each will
        # have seen: lines exactly, audio at the build's mean seconds a line (exact only at whole passes).
        every, mean = out["save_steps"], (build.get("train_seconds") or 0) / build["train_lines"] if build["train_lines"] else 0
        out["checkpoints_planned"] = [
            {"step": n, "lines_seen": n * batch * accum, "passes": round(n * batch * accum / build["train_lines"], 4),
             "audio_seconds_expected": round(n * batch * accum * mean, 1)}
            for n in range(every, steps + 1, every)] if every > 0 else []
        if "--retain-if-left" in o:
            out["retain_if_left_minutes"] = int(o["--retain-if-left"])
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


CLOCK = re.compile(r"^\[train_qwen\] clock (\S+) step (\d+) (\S+)$")


def clock_of(log):
    """A run's time by evaluated step, from the launcher's clock lines: seconds of training up to the step (the
    evaluations and saves before it taken out), then of evaluating it, then of saving it (None when the step was not
    saved, or the line is missing). One clock, the instance's, as the GPU's samples have."""
    stamp = lambda text: datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=datetime.timezone.utc)
    events = [(m.group(1), int(m.group(2)), m.group(3)) for m in map(CLOCK.match, log.splitlines()) if m]
    begin = next((stamp(at) for event, _, at in events if event == "train_begin"), None)
    if begin is None:
        return []
    out, paused = [], 0.0
    ends = [(step, at) for event, step, at in events if event == "step_end"]
    for step, at in ends:
        t0 = stamp(at)
        evaluated = next((stamp(a) for e, s, a in events if e == "evaluate" and s == step), None)
        saved = next((stamp(a) for e, s, a in events if e == "save" and s == step), None)
        out.append({"step": step, "at": at, "training_seconds": round((t0 - begin).total_seconds() - paused, 3),
                    "evaluation_seconds": None if evaluated is None else round((evaluated - t0).total_seconds(), 3),
                    "saving_seconds": None if evaluated is None or saved is None else round((saved - evaluated).total_seconds(), 3)})
        last = saved or evaluated
        if last is not None:
            paused += (last - t0).total_seconds()
    return out


def observed(step, results, commit=None):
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
    wrong = out["discrepancies"] = []
    words = out.get("arm", "").split()                               # "run R arm A commit C start S ...": a word, then its value
    recorded = {w: words[n + 1] for n, w in enumerate(words[:-1]) if w in RECORDED and words[n + 1] not in RECORDED}
    stated = {"build": step["build"]}
    if step["kind"] == "train":
        stated.update(start=step["start"]["name"], freeze=step["freeze"], weights=step["weights"], steps=step["optimizer_steps"],
                      seed=step["seed"], lr=step["learning_rate"], batch=step["batch"], accum=step["accumulation"],
                      save_steps=step["save_steps"])
    elif step["kind"] == "serve":
        stated.update(model=step["model"]["name"], engine=step["engine"], corpus=step["corpus"], context=step["context"] or "none")
    for word, want in stated.items():
        got = recorded.get(word)
        if got is None:                                              # not in the step's record: nothing to hold it to
            continue
        same = float(got) == float(want) if isinstance(want, (int, float)) else got == str(want)
        if not same:
            wrong.append("%s: the step recorded %r, the plan states %r" % (word, got, want))
    if recorded and commit and not (recorded.get("commit", "").startswith(commit) or commit.startswith(recorded.get("commit", "?"))):
        wrong.append("commit: the step recorded %r, the manifest is of %r" % (recorded.get("commit"), commit))
    if step.get("corpus", "calls") == "calls" and step["kind"] != "gates" and "transcripts" in out \
            and out["transcripts"] != step["calls_to_score"]:
        wrong.append("transcripts: %d, and the build has %d calls to score" % (out["transcripts"], step["calls_to_score"]))
    if (folder / "train.log").is_file():
        clock = clock_of((folder / "train.log").read_text(errors="replace"))
        if clock:
            out["clock"] = clock
    if (folder / "checkpoints.json").is_file():                      # an arm that kept every checkpoint (checkpoint_record.py)
        record = json.loads((folder / "checkpoints.json").read_text())
        out["checkpoints"] = [{"step": c["step"], "written": c.get("written"), "bytes": c.get("bytes"),
                               "weights_sha256": (c.get("files", {}).get("model.safetensors") or {}).get("sha256"),
                               "files": {name: f.get("sha256") for name, f in c.get("files", {}).items()},
                               "total_flos": (c.get("trainer_state") or {}).get("total_flos")} for c in record.get("checkpoints", [])]
    archive = folder.with_name(folder.name + ".archive.json")        # what of them reached the bucket (train-job.sh)
    if archive.is_file():
        out["archive"] = json.loads(archive.read_text())
    state = folder / "trainer_state.json"
    if step["kind"] == "train" and state.is_file():
        s = json.loads(state.read_text())
        out["effective"] = {k: s.get(k) for k in ("max_steps", "global_step", "train_batch_size", "save_steps")}
        for key, want in (("max_steps", step["optimizer_steps"]), ("global_step", step["optimizer_steps"]),
                          ("train_batch_size", step["batch"]), ("save_steps", step["save_steps"])):
            if s.get(key) != want:
                wrong.append("%s: the trainer's state has %r, the plan states %r" % (key, s.get(key), want))
        said = io.StringIO()
        try:
            with contextlib.redirect_stdout(said):
                job_checks.schedule(str(state), step["learning_rate"], step["optimizer_steps"])
            out["schedule"] = said.getvalue().strip()
        except job_checks.Failed as e:
            out["schedule"] = "NOT the recipe's: %s" % e
            wrong.append("schedule: %s" % e)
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
        out["discrepancies"] = []
        for step in out["steps"]:
            step["observed"] = observed(step, results, commit)
            out["discrepancies"] += [{"step": step["name"], "what": what} for what in step["observed"].get("discrepancies", [])]
        kept = [s for s in out["steps"] if "archive" in s["observed"]]
        out["retention"] = {"arms": [s["name"] for s in kept],
                            "archived": sum(len(s["observed"]["archive"].get("archived", [])) for s in kept),
                            "not_archived": [{"step": s["name"], "checkpoint": n} for s in kept
                                             for n in s["observed"]["archive"].get("not_archived", [])]}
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
    if a.results:
        ran = sum(1 for s in manifest["steps"] if s["observed"]["ran"])
        for d in manifest["discrepancies"]:
            print("DISCREPANCY %s: %s" % (d["step"], d["what"]), file=sys.stderr)
        if manifest["discrepancies"]:
            print("%d DISCREPANCIES: read them before any comparison that depends on these steps" % len(manifest["discrepancies"]),
                  file=sys.stderr)
            return 3
        print("no discrepancy in the %d step%s that ran" % (ran, "" if ran == 1 else "s"))
        lost = manifest["retention"]["not_archived"]
        if manifest["retention"]["arms"]:
            print("checkpoints kept for learning curves: %d archived from %d arm(s)%s"
                  % (manifest["retention"]["archived"], len(manifest["retention"]["arms"]),
                     "; NOT ARCHIVED: %s" % ", ".join("%s checkpoint-%d" % (x["step"], x["checkpoint"]) for x in lost) if lost else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
