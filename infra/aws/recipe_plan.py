#!/usr/bin/env python3
"""The run plan of ADR 0015 section 4 (`mcfrs-asr-3`) as commands: the dataset builds to make
on the Pi, the plan file of one `g6e.xlarge` session for train-run.sh, and stage 2's later.

    python3 infra/aws/recipe_plan.py builds --run mcfrs-asr-3
    python3 infra/aws/recipe_plan.py plan --run mcfrs-asr-3 --stats FOLDER > mcfrs-asr-3.plan
    python3 infra/aws/recipe_plan.py stage2 --run mcfrs-asr-3 --stats FOLDER --arm l2 [--arm m1] > mcfrs-asr-3-stage2.plan

It replaced ADR 0013's plan (a fold per day, eight arms of three seeds), which ADR 0015 action 10
dropped: nothing here can make those arms. Their numbers stay in the ADRs. This file launches
nothing and reaches no machine; every launch is Frank's to approve, with a cap and an estimate.

**`builds`** prints one `bakeoff dataset` command per line, to run in the Pi's checkout, all in
one go: a label saved in between would give the arms different snapshots (section 4, P6). There
is one build for the reference and one for each label arm (`BUILDS`). All hold out every dev day
and every test day of `config/splits.json`; none is a fold, none is a share (F4, F5).

**`plan`** reads each build's `stats.json` from `--stats`: the folder that holds the builds
(`corpus/label/datasets` on the Pi), or a copy of it with `<build>/stats.json` alone, which holds
counts and hashes and no call. It refuses builds that were not made by `builds`' commands, that
do not hold the same held-out files (so they are not of one snapshot), or that do not differ
from the reference as their arm says. Then it prints the session's steps for train-run.sh. Its
first lines say how long the session should take, by stage, for the launch's cap. Each step
names its own build, which overrides the one train-run.sh is given (give it the reference's).

**Steps are stated as passes** over the arm's own training set (F6, action 22), and computed
here, from the builds' stats, so that the plan file holds plain step counts a person has read
before anything is launched. `steps_from_passes` is the one place they are made:

- The reference is `REFERENCE_STEPS` optimizer steps of the recipe's batch on the whole build.
  Every arm on another build gets the same number of passes, so fewer or more steps. T1 gets
  `T1_PASSES`.
- **A pass is counted in lines of `train.jsonl`,** not in calls (`training_lines`). The trainer
  draws its batches from the lines, so a pass over the lines is what it calls an epoch, and a
  gold call a build writes twice is two samples in every pass. With gold written once, which
  these builds must be, the two counts are the same number.
- A run evaluates at each `EVALS`th of its steps, so the count is rounded to a multiple of
  that, at most 3 steps away. The schedule falls to zero at a run's last step, so rows of dev
  loss line up across arms by share of the run, not by step number.

**The order** is the gates, stage 0, then stage 1: seed 1 of every arm, the reference's other
seeds, what stage 0 repeats on A0's checkpoint, and M2 last. M2 is the one run whose time is an
estimate (`--m2-min`), so nothing waits behind it.

- **A gate that fails:** the reference's stops the session (train-run.sh stops at a failed
  step). The 1.7B model's own gate is `--optional`: if it fails, M2, which `--needs` it, is
  left out and the rest runs. That gate is run at M2's batch, which is the recipe's unless
  `--m2-batch` and `--m2-accum` state another: ADR 0015 does not say what M2 does if the
  1.7B model does not fit, so nothing here chooses for it.
- **Stage 0 is one table, `STAGE0`,** with `AFTER_A0` for what it repeats on A0. A step that is
  not written yet is printed as a line starting `TO-FILL`. That is no arm name, so
  train-run.sh refuses the whole plan until each such line is filled in here or taken out.
- **Two rules the driver does not check,** because each needs a score read on the Pi between
  steps: B0's two transcriptions more than 1 point apart stops the session, and S5 decides how
  M1 and M2 train. The plan prints the first as a command to run as soon as both are back.

**`stage2`** prints a second session: seeds 2 and 3 for at most two named arms, after that
session's own gate and one more transcription of the starting model, so the two sessions can be
compared (docs/rehearsal-2026-12-15.md, lessons 3 and 4). Its gates have other names than the
first session's: train-job.sh refuses a step the Pi already holds results for.

Every plan ends with the one scoring command for all its arms and baselines, so they share
resamples. The first system named is the one the others are compared with.
"""
import argparse
import json
import pathlib
import re
import sys

# The models an arm may start from, by their folders under ~/asr/models on the instance
# (setup-gpu.sh, at the revisions in versions.env); train-job.sh --start takes these names.
P25 = "qwen3-asr-p25-0.6b"             # trunk-reporter/qwen3-asr-p25-0.6B, the starting model (ADR 0009)
STOCK_SMALL = "qwen3-asr-0.6b"         # stock Qwen/Qwen3-ASR-0.6B
STOCK_LARGE = "qwen3-asr-1.7b"         # stock Qwen/Qwen3-ASR-1.7B

# ADR 0015 section 4, "Held fixed in every arm": ADR 0013's reference recipe. The linear schedule
# and the 2 % warmup are the fine-tuning script's own defaults at the pinned commit (ADR 0013).
RECIPE = {"freeze": "none", "weights": "fp32", "lr": "2e-5", "batch": 8, "accum": 1}
REFERENCE_STEPS = 300                  # "the passes that 300 steps of 8 give on the whole build"
T1_PASSES = 2.5                        # "about 2.5 passes"
EVALS = 6                              # evaluations in a run, the last on its last step (300 steps: every 50)
SEEDS = (1, 2, 3)

# The builds: what each adds to the `bakeoff dataset` command. A0's is the reference: checked
# silver and gold, the short calls without speech left out (ADR 0015 action 6).
BUILDS = {
    "a0": "",
    "l1": " --no-silver",              # gold only (ADR 0013 decision 11's first comparison)
    "l2": " --failed-drafts",          # every draft without a marker, plus gold
    "l3": " --short-empties",          # the reference with the short empties kept: the way that is not the reference
}
# What stats.json must record for each: {option: value}, beside WRITTEN_ONCE below.
BUILD_OPTIONS = {
    "a0": {"silver": True, "failed_drafts": False, "short_empties": False},
    "l1": {"silver": False, "failed_drafts": False, "short_empties": False},
    "l2": {"silver": True, "failed_drafts": True, "short_empties": False},
    "l3": {"silver": True, "failed_drafts": False, "short_empties": True},
}
WRITTEN_ONCE = {"gold_repeat": 1, "train_share": 1}        # every call once, and all of them
HELD_OUT = ("dev.jsonl", "dev.manifest.json", "test.jsonl", "test.manifest.json", "splits.json")

# Stage 1's arms: what each differs from A0 in. This is the one statement of the arms.
ARMS = {
    "a0": {},
    "l1": {"build": "l1"},
    "l2": {"build": "l2"},
    "l3": {"build": "l3"},
    "m1": {"start": STOCK_SMALL},
    "m2": {"start": STOCK_LARGE},
    "t1": {"passes": T1_PASSES},
}
GATE_REF, GATE_M2 = "gates-ref", "gates-m2"

AUDIO_PREFIX = "/home/ubuntu/job/label/"           # as JOB_LABEL in train-job.sh
# Measured 2026-12-15 on g6e.xlarge (docs/rehearsal-2026-12-15.md), in minutes, for the 0.6B models.
SETUP_MIN, GATES_MIN, BASE_MIN = 12, 6, 3
STEP_MIN, AROUND_MIN = 4.5 / 300, 2                # one training step; what surrounds an arm's training
TIMED_WITH_CALLS = 49                              # the calls each run evaluated on and transcribed that day
# ADR 0015 section 4, "Size, time and cost": figures it states, not measurements.
STAGE0_MIN = 45                                    # all of stage 0
M2_MIN = 30                                        # "25 to 30, if its gate passes": an estimate until its gate has run
DOLLARS_AN_HOUR = 1.861                            # one g6e.xlarge


class PlanError(Exception):
    """The plan cannot be made as asked."""


def passes_of(steps, lines, batch):
    """How many times `steps` optimizer steps of `batch` lines go over `lines` training lines."""
    return steps * batch / lines


def steps_from_passes(passes, lines, batch, evals=EVALS):
    """(optimizer steps, steps between evaluations) for `passes` over `lines` training lines at
    `batch` lines an optimizer step (the batch, times the accumulation if there is any). The
    steps are a multiple of `evals`, so the last step is evaluated, which train-job.sh
    requires. Refused when that rounding would move the passes by more than a tenth: a set
    that small cannot be given these passes."""
    if not (passes > 0 and lines >= 1 and batch >= 1):
        raise PlanError("passes, lines and batch are all above 0, not %r, %r and %r" % (passes, lines, batch))
    exact = passes * lines / batch
    every = max(1, round(exact / evals))
    steps = every * evals
    if abs(steps - exact) > 0.1 * exact:
        raise PlanError("%.2f passes over %d lines are %.1f steps of %d, and %d evaluations need %d: too few lines"
                        % (passes, lines, exact, batch, evals, steps))
    return steps, every


def training_lines(stats):
    """The lines of a build's train.jsonl, from its stats.json: what one pass goes over."""
    try:
        lines = stats["splits"]["train"]["lines"]
    except (KeyError, TypeError):
        lines = None
    if not (isinstance(lines, int) and lines >= 1):
        raise PlanError("a build's stats.json must give its training lines (splits.train.lines), got %r" % (lines,))
    return lines


def build_name(run, build):
    return "%s-%s" % (run, build)


def builds(run):
    yield "# %s: the builds of ADR 0015 section 4, P6. Run them in the Pi's checkout in one go: a label saved" % run
    yield "# in between gives the arms different snapshots, and `plan` refuses builds whose held-out files differ."
    for build, flags in BUILDS.items():
        yield ("python3 -m bakeoff dataset --corpus corpus/label --splits config/splits.json --audio-prefix %s%s "
               "--out corpus/label/datasets/%s" % (AUDIO_PREFIX, flags, build_name(run, build)))


def load_builds(run, folder):
    """{build: its stats} for the four builds, checked: made as `builds` says, of one snapshot,
    and each differing from the reference as its arm says."""
    made = "make the builds with `recipe_plan.py builds --run %s`, on the Pi, in one go" % run
    out = {}
    for build in BUILDS:
        name = build_name(run, build)
        path = pathlib.Path(folder) / name / "stats.json"
        try:
            stats = json.loads(path.read_text())
            options, sums = stats["options"], stats["sha256"]
            to_score = stats["splits"]["dev"]["calls_to_score"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise PlanError("build %s: no readable stats.json at %s (%s: %s); %s" % (name, path, type(e).__name__, e, made)) from None
        training_lines(stats)
        for key, want in {**BUILD_OPTIONS[build], **WRITTEN_ONCE}.items():
            if key not in options:
                raise PlanError("build %s: its stats.json records no %s option: it was made before that option existed; %s"
                                % (name, key, made))
            if options[key] != want or isinstance(options[key], bool) != isinstance(want, bool):     # True is not a 1
                raise PlanError("build %s was made with %s %r, and arm %s needs %r; %s" % (name, key, options[key], build, want, made))
        if not to_score:
            raise PlanError("build %s has no dev calls to score" % name)
        if any(held not in sums for held in HELD_OUT):
            raise PlanError("build %s: its stats.json lacks the hash of a held-out file (%s)" % (name, ", ".join(HELD_OUT)))
        out[build] = stats
    ref, ref_name = out["a0"], build_name(run, "a0")
    for build, stats in out.items():
        name = build_name(run, build)
        for key in ("days", "style"):
            if stats.get(key) != ref.get(key):
                raise PlanError("builds %s and %s differ in their %s: they are not builds of one splits file and guide; %s"
                                % (ref_name, name, key, made))
        if stats["options"].get("max_train_seconds") != ref["options"].get("max_train_seconds"):
            raise PlanError("build %s was made with another max_train_seconds than %s; %s" % (name, ref_name, made))
        for held in HELD_OUT:
            if stats["sha256"][held] != ref["sha256"][held]:
                raise PlanError("builds %s and %s hold another %s: a held-out label changed between them, so they are "
                                "not of one snapshot; %s" % (ref_name, name, held, made))
    whole = training_lines(ref)
    for build, more in (("l1", False), ("l2", True), ("l3", True)):
        lines = training_lines(out[build])
        if (lines > whole) != more or lines == whole:
            raise PlanError("arm %s: build %s has %d training lines and the reference's has %d; it should have %s, or the "
                            "arm tests nothing" % (build, build_name(run, build), lines, whole, "more" if more else "fewer"))
    return out


def recipe(stats, arm, **stated):
    """An arm's whole recipe: the reference's, with what the arm changes and what was `stated`
    on the command line (M2's batch), and its steps from passes."""
    a = {"start": P25, "build": "a0", **RECIPE, **ARMS[arm], **stated}
    reference = passes_of(REFERENCE_STEPS, training_lines(stats["a0"]), RECIPE["batch"] * RECIPE["accum"])
    lines, a_step = training_lines(stats[a["build"]]), a["batch"] * a["accum"]
    try:
        a["steps"], a["save"] = steps_from_passes(a.pop("passes", reference), lines, a_step)
    except PlanError as e:
        raise PlanError("arm %s: %s" % (arm, e)) from None
    a["passes"] = passes_of(a["steps"], lines, a_step)
    return a


def recipes_for(stats, m2):
    return {arm: recipe(stats, arm, **(m2 if arm == "m2" else {})) for arm in ARMS}


def train_line(name, run, a, seed, words=""):
    """One training step for train-run.sh. `words` are the driver's own (--needs, --takes) and train-job.sh's flags."""
    return ("%s%s --build %s --start %s --freeze %s --weights %s --lr %s --batch %d --accum %d --steps %d --save-steps %d "
            "--seed %d" % (name, words, build_name(run, a["build"]), a["start"], a["freeze"], a["weights"], a["lr"],
                           a["batch"], a["accum"], a["steps"], a["save"], seed))


def base_line(name, run, start, words="", **stated):
    """A model as it is: one step at rate 0, so its checkpoint is the starting model, saved and
    served the way every arm's is (train-job.sh). The same seed each time: nothing may differ."""
    return train_line(name, run, {"start": start, "build": "a0", **RECIPE, **stated, "steps": 1, "save": 1}, 1, words)


def gate_line(name, run, start, words="", batch=RECIPE["batch"]):
    return "%s%s --gates-only --build %s --start %s --freeze %s --weights %s --batch %d" % (
        name, words, build_name(run, "a0"), start, RECIPE["freeze"], RECIPE["weights"], batch)


def to_fill(name, what):
    """A step that is not written yet. train-run.sh takes no line that starts like this."""
    return "TO-FILL %s: %s" % (name, what)


STREAM = "(ADR 0015 action 14, the stage-0 work)"

# Stage 0, in order: (name, a line's maker or None when it is not written yet, what it is).
# A maker takes the run. Fill a None in with the step once bakeoff/serve.py has its option.
STAGE0 = (
    ("b0-1", lambda run: base_line("b0-1", run, P25), "B0: qwen3-asr-p25-0.6B as it is"),
    ("b0-2", lambda run: base_line("b0-2", run, P25), "B0 again: the difference is the noise between identical models"),
    ("s1-stock-06b", lambda run: base_line("s1-stock-06b", run, STOCK_SMALL), "S1: stock Qwen/Qwen3-ASR-0.6B as it is"),
    # Stage 0 trains nothing, so S2 does not wait on whether the 1.7B model can be trained at the
    # recipe's batch: its one step at rate 0 is on one call with bfloat16 weights, the lightest way
    # the job saves a model untouched. The values served are the same. If it fails, it costs S2 alone.
    ("s2-stock-17b", lambda run: base_line("s2-stock-17b", run, STOCK_LARGE, " --optional", weights="bf16", batch=1),
     "S2: stock Qwen/Qwen3-ASR-1.7B as it is"),
    ("s3-units", None, "S3: B0 with ten or fewer context units per call, the units of the first-due stations for the "
                       "box area, as words and never as an instruction"),
    ("s3-roster", None, "S3's control: B0 with the whole roster as context, expected to fail (G7)"),
    ("s4-language", None, "S4: B0 with the language not forced, on the no-speech and short calls"),
    ("s5-windows-06b", None, "S5: S1 with the encoder's 8-second windows applied (F18), if that option is written in time"),
    ("s5-windows-17b", None, "S5: S2 with the encoder's 8-second windows applied (F18), if that option is written in time"),
    ("probe-cut-b0", None, "probe on B0: audio cut at half and at three quarters; is anything written past the cut?"),
    ("probe-nospeech-b0", None, "probe on B0: no-speech and noise clips; is anything written?"),
    ("probe-short-b0", None, "probe on B0: the short-speech set (P3); how many calls with words are left empty?"),
    ("probe-cut-s3", None, "the cut probe again with S3's context in place (R9)"),
    ("probe-nospeech-s3", None, "the no-speech probe again with S3's context in place (R9)"),
)
# What stage 0 repeats on A0's checkpoint, which a0-s1 leaves on the instance (--keep-weights)
# as ~/train/a0-s1/checkpoint-<its steps>.
AFTER_A0 = (
    ("s3-units-a0", None, "S3 on A0's checkpoint: the context units of s3-units"),
    ("probe-cut-a0", None, "probe on A0's checkpoint: audio cut at half and at three quarters"),
    ("probe-nospeech-a0", None, "probe on A0's checkpoint: no-speech and noise clips"),
    ("probe-short-a0", None, "probe on A0's checkpoint: the short-speech set (P3)"),
)


def table_lines(run, table):
    return [to_fill(name, what + " " + STREAM) if make is None else make(run) for name, make, what in table]


def train_minutes(a, m2_min):
    return m2_min if a["start"] == STOCK_LARGE else a["steps"] * STEP_MIN + AROUND_MIN


def runs_of(lines):
    """The names of the steps in `lines` that leave transcripts: not comments, gates or lines to fill."""
    return [line.split()[0] for line in lines if line[:1] != "#" and not line.startswith("TO-FILL") and "--gates-only" not in line]


def score_command(run, systems, json_name):
    """One scoring command for `systems`, a list of (name, [step names]); the first is the baseline."""
    folder = "corpus/label/train-runs/%s" % run
    named = " ".join("--system %s=%s" % (name, ",".join("%s/%s/transcripts" % (folder, s) for s in steps)) for name, steps in systems)
    return ("uv run python -m mcfrs_transcribe.score --corpus corpus/label --splits config/splits.json --days dev "
            "--json %s/%s %s" % (folder, json_name, named))


def departs(recipes):
    """The line that says M2 is not trained at the batch held fixed in every arm, or nothing."""
    m2 = recipes.get("m2")
    if m2 and (m2["batch"], m2["accum"]) != (RECIPE["batch"], RECIPE["accum"]):
        yield ("#   m2 departs from the recipe held fixed: batch %d, accumulation %d (--m2-batch, --m2-accum). ADR 0015 "
               "section 4 holds batch %d and no accumulation in every arm: write the change there before the run"
               % (m2["batch"], m2["accum"], RECIPE["batch"]))


def low(stats):
    """The line that says why the estimate is a low one: these builds score more calls than the timings did."""
    return ("#   the timings were taken with %d calls to score after each run; these builds have %d dev calls to score, and "
            "evaluating and transcribing grow with that: read the estimate as low"
            % (TIMED_WITH_CALLS, stats["a0"]["splits"]["dev"]["calls_to_score"]))


def head(run, stats, recipes):
    """The comment lines that state the builds and the passes a plan was made from."""
    ref = recipes["a0"]
    said = []
    for build in BUILDS:
        train = stats[build]["splits"]["train"]
        failed = " (%d drafts that failed their checks)" % train.get("checks_failed", 0) if build == "l2" else ""
        said.append("%s %s %d lines%s" % (build, build_name(run, build), train["lines"], failed))
    yield "# made by infra/aws/recipe_plan.py from the builds' stats.json; change the arms there, not here"
    yield "# builds of one snapshot (the same held-out files in each): %s" % "; ".join(said)
    yield ("# passes over an arm's own training lines (ADR 0015 F6): the reference is %d steps of %d on %d lines, %.2f passes"
           % (ref["steps"], ref["batch"], training_lines(stats["a0"]), ref["passes"]))
    yield "#   %s" % "; ".join("%s %d steps, %.2f" % (arm, a["steps"], a["passes"]) for arm, a in recipes.items() if arm != "a0")
    yield "#   an evaluation at each %dth of a run; rate %s, batch %d, nothing frozen, float32 weights in every arm" % (
        EVALS, RECIPE["lr"], RECIPE["batch"])
    yield from departs(recipes)


def plan(run, stats, m2_min=M2_MIN, m2=None):
    recipes = recipes_for(stats, m2 or {})
    takes_m2 = " --needs %s --takes %d" % (GATE_M2, m2_min)
    gates = [gate_line(GATE_REF, run, P25), gate_line(GATE_M2, run, STOCK_LARGE, " --optional", recipes["m2"]["batch"])]
    stage0 = table_lines(run, STAGE0)
    first = [train_line("%s-s1" % arm, run, a, 1, " --keep-weights" if arm == "a0" else "")
             for arm, a in recipes.items() if arm != "m2"]
    more = [train_line("a0-s%d" % seed, run, recipes["a0"], seed) for seed in SEEDS[1:]]
    after = table_lines(run, AFTER_A0)
    last = [train_line("m2-s1", run, recipes["m2"], 1, takes_m2)]
    lines = gates + stage0 + first + more + after + last
    lacking = sum(1 for line in lines if line.startswith("TO-FILL"))

    setup = SETUP_MIN + len(gates) * GATES_MIN
    stage1 = sum(train_minutes(a, m2_min) for arm, a in recipes.items() if arm != "m2") \
        + (len(SEEDS) - 1) * train_minutes(recipes["a0"], m2_min)
    total = setup + STAGE0_MIN + stage1 + m2_min
    written0 = [line for line in stage0 if not line.startswith("TO-FILL")]
    yield ("# %s, ADR 0015 section 4: %d steps for one g6e.xlarge session, about %d minutes by the timings of 2026-12-15"
           % (run, len(lines) - lacking, round(total)))
    yield ("#   setup and gates %d; stage 0 %d, the ADR's figure for all of it (its %d steps written so far are not timed "
           "apart); stage 1 without M2 %d; M2 %d, an estimate until its gate has run"
           % (setup, STAGE0_MIN, len(written0), round(stage1), m2_min))
    yield ("#   about $%.2f at $%.3f an hour. Every launch is Frank's to approve, with a cap above this estimate"
           % (total / 60 * DOLLARS_AN_HOUR, DOLLARS_AN_HOUR))
    yield low(stats)
    yield from head(run, stats, recipes)
    if lacking:
        yield ("# NOT WHOLE: %d lines below start with TO-FILL, steps of stage 0 that are not written yet. train-run.sh "
               "refuses this plan until each is filled in or taken out (STAGE0 and AFTER_A0 in recipe_plan.py)" % lacking)
    yield "#"
    yield "# Setup and gates. The session stops if %s fails. If %s fails, M2 is left out and the rest runs." % (GATE_REF, GATE_M2)
    yield from gates
    yield "# Stage 0: no training. The first two are the same model transcribed twice. As soon as both are back, on the Pi:"
    yield "#   " + score_command(run, [("b0-1", ["b0-1"]), ("b0-2", ["b0-2"])], "b0.json")
    yield ("# If their word error rates are more than 1 point apart the session stops (section 4, \"Stops\"): the driver "
           "does not check this. Stop it and end the instance.")
    yield from stage0
    yield "# Stage 1: nine runs. Seed 1 of every arm, then the reference's other seeds. Each arm is compared with a0-s1."
    yield from first + more
    if after:
        yield "# What stage 0 repeats on A0's checkpoint, which a0-s1 left on the instance."
        yield from after
    yield "# M2 last: its time is an estimate, so nothing waits behind it. It runs only if %s passed." % GATE_M2
    yield from last
    yield "#"
    yield ("# Score every arm and baseline in one go, on the Pi, so that all share resamples. a0-s1 is named first: every "
           "other system is compared with it, paired by call. Leave out a step that did not run.")
    runs = runs_of(lines)
    yield "# " + score_command(run, [(name, [name]) for name in ["a0-s1"] + [n for n in runs if n != "a0-s1"]], "score.json")


def stage2(run, stats, arms, m2_min=M2_MIN, m2=None):
    recipes = recipes_for(stats, m2 or {})
    large = [arm for arm in arms if recipes[arm]["start"] == STOCK_LARGE]
    # train-job.sh refuses a step whose folder the Pi already holds for this run: the gates get new names.
    gate_ref, gate_m2 = GATE_REF + "-2", GATE_M2 + "-2"
    gates = [gate_line(gate_ref, run, P25)]
    if large:
        gates.append(gate_line(gate_m2, run, STOCK_LARGE, " --optional", recipes["m2"]["batch"]))
    base = [base_line("b0-3", run, P25)]
    takes_m2 = " --needs %s --takes %d" % (gate_m2, m2_min)
    runs = [train_line("%s-s%d" % (arm, seed), run, recipes[arm], seed, takes_m2 if arm in large else "")
            for arm in arms for seed in SEEDS[1:]]
    lines = gates + base + runs
    total = SETUP_MIN + len(gates) * GATES_MIN + BASE_MIN + sum((len(SEEDS) - 1) * train_minutes(recipes[arm], m2_min) for arm in arms)
    yield ("# %s, stage 2 of ADR 0015 section 4: %d steps for one more g6e.xlarge session, about %d minutes by the timings of "
           "2026-12-15" % (run, len(lines), round(total)))
    yield ("#   seeds %s for %s; about $%.2f at $%.3f an hour. Every launch is Frank's to approve, with a cap above this estimate"
           % (" and ".join(str(s) for s in SEEDS[1:]), " and ".join(arms), total / 60 * DOLLARS_AN_HOUR, DOLLARS_AN_HOUR))
    yield low(stats)
    yield "#   an arm is named here only if its seed 1 was 1 point of word errors or more from a0-s1, or its guard moved"
    yield from head(run, stats, {arm: recipes[arm] for arm in ["a0"] + [a for a in ARMS if a in arms]})
    yield "#"
    yield "# This session's own gate, and the starting model once more: b0-3 against b0-1 and b0-2 says how far apart the sessions are."
    yield from lines
    yield "#"
    yield ("# Score, on the Pi, in one go. Three seeds under one name; a0 is named first, and every other system is compared "
           "with it. Leave out a step that did not run.")
    seeds = lambda arm: ["%s-s%d" % (arm, seed) for seed in SEEDS]
    yield "# " + score_command(run, [("a0", seeds("a0"))] + [(arm, seeds(arm)) for arm in arms]
                               + [(b, [b]) for b in ("b0-1", "b0-2", "b0-3")], "score-stage2.json")


def _run(value):
    if not re.fullmatch(r"mcfrs-asr-[0-9]+", value):
        raise argparse.ArgumentTypeError("a run is mcfrs-asr-N, as train-run.sh takes it, not %r" % value)
    return value


def _count(value):
    try:
        count = int(value)
    except ValueError:
        count = 0
    if count < 1:
        raise argparse.ArgumentTypeError("a whole number, 1 or more, not %r" % value)
    return count


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="what", required=True)
    made = {}
    for what, said in (("builds", "the dataset builds, as commands for the Pi"),
                       ("plan", "the session's steps: gates, stage 0, stage 1"),
                       ("stage2", "a later session: seeds 2 and 3 for at most two arms")):
        made[what] = s = sub.add_parser(what, help=said)
        s.add_argument("--run", required=True, type=_run, help="mcfrs-asr-N")
        if what != "builds":
            s.add_argument("--stats", required=True, help="the folder that holds the builds, or their stats.json files "
                                                          "as <build>/stats.json")
            s.add_argument("--m2-min", type=_count, default=M2_MIN,
                           help="minutes a run from the 1.7B model is given (default: %(default)s, ADR 0015's estimate)")
            s.add_argument("--m2-batch", type=_count, default=RECIPE["batch"],
                           help="M2's batch, and its gate's (default: %(default)s, the recipe's; ADR 0015 does not say "
                                "what M2 does if the 1.7B model does not fit at it)")
            s.add_argument("--m2-accum", type=_count, default=RECIPE["accum"],
                           help="batches M2 adds up before one optimizer step (default: %(default)s, none)")
    made["stage2"].add_argument("--arm", action="append", default=[], choices=[arm for arm in ARMS if arm != "a0"],
                                help="an arm to give seeds 2 and 3; once or twice")
    a = p.parse_args(argv)
    if a.what == "stage2" and not (1 <= len(a.arm) <= 2 and len(set(a.arm)) == len(a.arm)):
        made["stage2"].error("stage 2 is for one or two arms, each named once (ADR 0015 section 4)")
    try:
        if a.what == "builds":
            lines = list(builds(a.run))
        else:
            stats, m2 = load_builds(a.run, a.stats), {"batch": a.m2_batch, "accum": a.m2_accum}
            lines = list(plan(a.run, stats, a.m2_min, m2) if a.what == "plan" else stage2(a.run, stats, a.arm, a.m2_min, m2))
    except PlanError as e:
        print("recipe_plan: %s" % e, file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
