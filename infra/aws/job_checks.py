"""Checks infra/aws/train-job.sh makes, each of which can fail. Standard library only, and
written to run from a file or from standard input (`python3 - build ... < job_checks.py`),
which is how the job runs it on the Pi without depending on the Pi's checkout.

    job_checks.py build FOLDER --prefix AUDIO_PREFIX --score dev|test
        A dataset build is whole and is the one that was built: every file named in its
        stats.json has the recorded sha256; train.jsonl and dev.jsonl have lines; the audio
        paths start with the prefix the instance will have; there are calls to score.
        Prints the counts and the start of train.jsonl's sha256.

    job_checks.py transcripts MANIFEST FOLDER
        FOLDER holds <clip>.txt for every clip in MANIFEST, and MANIFEST is not empty. An
        empty transcript counts (the model wrote nothing); a missing one does not.

    job_checks.py trainlog LOG --freeze audio|audio+projector|none --steps N --seed N --weights bf16|fp32
    job_checks.py schedule TRAINER_STATE --lr RATE --steps N [--warmup SHARE]
        The launcher's own lines in a training log say this arm: padding, weights, the freeze
        by its name, that the trainer divides the loss over accumulated batches, the attention
        path the model reported (ADR 0015 F18 to F20), steps and seed, and the whole
        checkpoint of the last step. A log of a launcher from before ADR 0015 lacks three of
        them and fails, so an arm trained from an older commit is not taken for this one.

Exit 0 when the check holds, 1 with the reason on standard error when it does not.
"""
import argparse
import hashlib
import json
import math
import os
import sys


class Failed(Exception):
    pass


def _lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build(folder, prefix, score):
    try:
        with open(os.path.join(folder, "stats.json")) as f:
            recorded = json.load(f)["sha256"]
    except (OSError, ValueError, KeyError) as e:
        raise Failed("%s is not a dataset build: no readable stats.json (%s)" % (folder, e))
    needed = ("train.jsonl", "dev.jsonl", score + ".manifest.json", "splits.json")
    for name in needed:
        if name not in recorded:
            raise Failed("%s: stats.json records no %s" % (folder, name))
    sums = {}
    for name in sorted(recorded):
        try:
            with open(os.path.join(folder, name), "rb") as f:
                sums[name] = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            raise Failed("%s: %s is missing" % (folder, name))
        if sums[name] != recorded[name]:
            raise Failed("%s: %s is not the file that was built (sha256 differs from stats.json)" % (folder, name))
    counts = {}
    for name in ("train.jsonl", "dev.jsonl"):
        rows = _lines(os.path.join(folder, name))
        if not rows:
            raise Failed("%s: %s has no lines" % (folder, name))
        off = [r["audio"] for r in rows if not str(r.get("audio", "")).startswith(prefix)]
        if off:
            raise Failed("%s: %s names audio outside %s (%d of %d lines): build it with --audio-prefix %s"
                         % (folder, name, prefix, len(off), len(rows), prefix))
        counts[name] = len(rows)
    with open(os.path.join(folder, score + ".manifest.json")) as f:
        calls = len(json.load(f).get("clips", []))
    if not calls:
        raise Failed("%s: no calls to score in %s.manifest.json" % (folder, score))
    print("build ok: train %d lines, dev %d lines, %d calls to score, train.jsonl sha256 %s"
          % (counts["train.jsonl"], counts["dev.jsonl"], calls, sums["train.jsonl"][:12]))


def transcripts(manifest, folder):
    try:
        with open(manifest) as f:
            clips = [c["id"] for c in json.load(f)["clips"]]
    except (OSError, ValueError, KeyError) as e:
        raise Failed("%s is not a manifest (%s)" % (manifest, e))
    if not clips:
        raise Failed("%s lists no calls" % manifest)
    have = sum(1 for c in clips if os.path.isfile(os.path.join(folder, c + ".txt")))
    if have != len(clips):
        raise Failed("transcripts for %d of %d calls in %s" % (have, len(clips), folder))
    print("transcripts ok: %d of %d" % (have, len(clips)))


FREEZES = ("audio", "audio+projector", "none")      # train_qwen.py's FREEZES; a test keeps them equal


def trainlog(path, freeze, steps, seed, weights):
    try:
        with open(path) as f:
            ours = [line.strip() for line in f if line.startswith("[train_qwen] ")]
    except OSError as e:
        raise Failed("no training log (%s)" % e)
    wanted = ["[train_qwen] padding side right",
              "[train_qwen] weights %s" % weights,
              "[train_qwen] nothing frozen:" if freeze == "none" else "[train_qwen] frozen %s (" % freeze,
              "[train_qwen] accepts_loss_kwargs False",
              "[train_qwen] attention path: ",
              "[train_qwen] %d optimizer steps, seed %d;" % (steps, seed),
              "[train_qwen] changed from the start:",
              "[train_qwen] checkpoint-%d saved whole" % steps]
    for start in wanted:
        if not any(line.startswith(start) for line in ours):
            raise Failed("%s does not say %r: not this arm, or not finished" % (path, start.strip()))
    print("training log ok: %s" % next(line for line in ours if "changed from the start" in line))


WARMUP = 0.02                 # the script's default --warmup_ratio at the pinned commit; its --lr_scheduler_type is linear


def schedule(path, lr, steps, warmup=WARMUP):
    """The rates a run's trainer logged are the recipe's: a linear warmup over `warmup` of
    the steps, then linear to zero at the last step, from the stated rate. The trainer logs
    at step n the rate of the step before it. A logged rate may be a step and a half of
    the schedule away, no more: that forgives a rounding of the warmup and tells a cosine,
    a constant, another rate or another length apart."""
    try:
        with open(path) as f:
            state = json.load(f)
    except (OSError, ValueError) as e:
        raise Failed("no trainer state (%s)" % e)
    logged = [(e["step"], e["learning_rate"]) for e in state.get("log_history", []) if "learning_rate" in e]
    if not logged:
        raise Failed("%s logged no learning rate: the schedule is not judged" % path)
    if state.get("max_steps") != steps:
        raise Failed("%s ran %r steps, not the %d this arm states" % (path, state.get("max_steps"), steps))
    warm = max(1, math.ceil(warmup * steps))
    slack = 1.5 * lr / max(1, steps - warm)
    for n, rate in logged:
        s = n - 1
        want = lr * (s / warm if s < warm else (steps - s) / max(1, steps - warm))
        if abs(rate - want) > slack:
            raise Failed("at step %d the rate was %.4g, and warmup %d of %d steps then linear to zero from %g gives %.4g"
                         % (n, rate, warm, steps, lr, want))
    print("schedule ok: warmup %d of %d steps, then linear to zero from %g; %d logged rates agree" % (warm, steps, lr, len(logged)))


def main(argv=None):
    p = argparse.ArgumentParser(prog="job_checks.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("folder")
    b.add_argument("--prefix", required=True)
    b.add_argument("--score", required=True, choices=("dev", "test"))
    t = sub.add_parser("transcripts")
    t.add_argument("manifest")
    t.add_argument("folder")
    g = sub.add_parser("trainlog")
    g.add_argument("log")
    g.add_argument("--freeze", required=True, choices=FREEZES)
    g.add_argument("--steps", required=True, type=int)
    g.add_argument("--seed", required=True, type=int)
    g.add_argument("--weights", required=True, choices=("bf16", "fp32"))
    s = sub.add_parser("schedule")
    s.add_argument("state")
    s.add_argument("--lr", required=True, type=float)
    s.add_argument("--steps", required=True, type=int)
    s.add_argument("--warmup", type=float, default=WARMUP)
    a = p.parse_args(argv)
    try:
        if a.cmd == "schedule":
            schedule(os.path.expanduser(a.state), a.lr, a.steps, a.warmup)
        elif a.cmd == "build":
            build(os.path.expanduser(a.folder), a.prefix, a.score)
        elif a.cmd == "transcripts":
            transcripts(os.path.expanduser(a.manifest), os.path.expanduser(a.folder))
        else:
            trainlog(os.path.expanduser(a.log), a.freeze, a.steps, a.seed, a.weights)
    except Failed as e:
        print("job check failed: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
