#!/usr/bin/env python3
"""The bake-off of training recipes (ADR 0013) as commands: which dataset builds to make on
the Pi, and one plan file per fold for train-run.sh.

    python3 infra/aws/recipe_plan.py builds --run mcfrs-asr-3 --fold 2026-12-03 --fold 2026-12-04 ...
    python3 infra/aws/recipe_plan.py plan --run mcfrs-asr-3 --fold 2026-12-04 > f1204.plan

`builds` prints one `bakeoff dataset` command per line, to run in the Pi's checkout, all in
one go: labels saved in between would give the folds different training sets. `plan` prints
the steps of one fold for one launched `g6e.xlarge`; its first lines say how long it should
take, for the launch's --cap-min. Each step names its own build, which overrides the one
train-run.sh is given (give it the fold's whole build, `<run>-f<mmdd>`).

A fold is one instance, and arms are compared within a fold, against its own baseline and
reference. ARMS is the one statement of the arms: each differs from the reference in one
thing. The half and quarter arms train the reference recipe, for as many steps, on that
share of the calls, other calls for each seed. Seeds run one after another, so a run cut by
its cap leaves whole seeds. The baseline runs twice: the same weights, so the difference
between the two is what chance alone does.
"""
import argparse
import datetime
import sys

REFERENCE = {"freeze": "none", "weights": "fp32", "steps": 300, "lr": "2e-5", "share": None}
ARMS = {                                   # name: what it changes
    "ref": {},
    "frozen": {"freeze": "audio"},
    "bf16": {"weights": "bf16"},
    "lr5e-6": {"lr": "5e-6"},
    "steps150": {"steps": 150},
    "steps600": {"steps": 600},
    "half": {"share": 0.5},
    "quarter": {"share": 0.25},
}
SEEDS = (1, 2, 3)
AUDIO_PREFIX = "/home/ubuntu/job/label/"           # as JOB_LABEL in train-job.sh
# Measured 2026-12-15 on g6e.xlarge (docs/rehearsal-2026-12-15.md), in minutes.
SETUP_MIN, GATES_MIN, BASE_MIN = 12, 6, 3
STEP_MIN, AROUND_MIN = 4.5 / 300, 2                # one training step; what surrounds an arm's training


def build_name(run, fold, share=None, draw=None):
    name = "%s-f%s" % (run, fold[5:].replace("-", ""))
    return name if share is None else "%s-%02d-d%d" % (name, round(share * 100), draw)


def builds(run, folds):
    for fold in folds:
        made = [(None, None)] + [(a["share"], s) for a in ARMS.values() if "share" in a for s in SEEDS]
        for share, draw in made:
            more = "" if share is None else " --train-share %s --share-draw %d" % (share, draw)
            yield ("python3 -m bakeoff dataset --corpus corpus/label --splits config/splits.json --fold-day %s "
                   "--audio-prefix %s%s --out corpus/label/datasets/%s"
                   % (fold, AUDIO_PREFIX, more, build_name(run, fold, share, draw)))


def step(name, run, fold, seed, **change):
    a = {**REFERENCE, **change}
    save = 1 if a["steps"] == 1 else 100 if a["steps"] > 300 else 50
    return "%s --build %s --freeze %s --weights %s --steps %d --save-steps %d --seed %d --lr %s" % (
        name, build_name(run, fold, a["share"], seed), a["freeze"], a["weights"], a["steps"], save, seed, a["lr"])


def plan(run, fold):
    f = "f" + fold[5:].replace("-", "")
    lines = ["gates-%s-%s --build %s --gates-only --freeze none --weights %s" % (w, f, build_name(run, fold), w)
             for w in ("fp32", "bf16")]
    lines += [step("base-%s-s%d" % (f, n), run, fold, n, steps=1) for n in (1, 2)]
    minutes = SETUP_MIN + 2 * GATES_MIN + 2 * BASE_MIN
    for seed in SEEDS:
        for arm, change in ARMS.items():
            lines.append(step("%s-%s-s%d" % (arm, f, seed), run, fold, seed, **change))
            minutes += {**REFERENCE, **change}["steps"] * STEP_MIN + AROUND_MIN
    yield "# %s, fold %s: %d steps, about %d minutes by the timings of 2026-12-15" % (run, fold, len(lines), minutes)
    yield "# made by infra/aws/recipe_plan.py; change the arms there, not here"
    yield from lines


def _day(value):
    return datetime.date.fromisoformat(value).isoformat()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("what", choices=("builds", "plan"))
    p.add_argument("--run", required=True, help="mcfrs-asr-N")
    p.add_argument("--fold", required=True, action="append", type=_day, help="a shift day held out; repeat for `builds`")
    a = p.parse_args(argv)
    if a.what == "plan" and len(a.fold) != 1:
        p.error("a plan is for one fold")
    print("\n".join(builds(a.run, a.fold) if a.what == "builds" else plan(a.run, a.fold[0])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
