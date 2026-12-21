#!/usr/bin/env python3
"""The run plan of ADR 0015 section 4 (`mcfrs-asr-3`) as commands: the dataset builds to make
on the Pi, the plan file of one `g6e.xlarge` session for train-run.sh, and stage 2's later.

    python3 infra/aws/recipe_plan.py builds --run mcfrs-asr-3
    python3 infra/aws/recipe_plan.py plan --run mcfrs-asr-3 --stats FOLDER [--context-ten FILE [--context-given FILE]] > mcfrs-asr-3.plan
    python3 infra/aws/recipe_plan.py first --run mcfrs-asr-N --stats FOLDER > first.plan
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
seeds, what stage 0 repeats on A0's checkpoint, and M2 last. M2 is the one training run whose
time is an estimate (`--m2-min`), so nothing waits behind it.

- **A gate that fails:** the reference's stops the session (train-run.sh stops at a failed
  step). The 1.7B model's own gate is `--optional`: if it fails, M2, which `--needs` it, is
  left out and the rest runs. That gate is run at M2's batch.
- **M2 trains at batch `M2_BATCH` with accumulation `M2_ACCUM`** (Frank, 2026-12-19; ADR 0016):
  the 1.7B model passes its gate at no batch on this card, since 38.0 GB of 44.4 are in use
  whatever the batch, and at batch 4 three steps on the longest calls peaked at 39.3 GB. So
  its gate states `M2_MEMORY_SHARE` of the card in place of the gates' own four fifths, for
  this arm alone. **A1 is its control:** A0 trained at that batch and accumulation, an optimizer
  step still 8 lines. Read against A0 it says what that alone does; M2 read against A1 differs
  in its start alone. `--m2-batch` and `--m2-accum` state another pair, which A1 follows; the
  recipe's own pair leaves A1 out.
- **Stage 0 is `stage0`,** with `after_a0` for what it repeats on A0. Nothing in it trains:
  each step is `train-job.sh --serve-only`, one entry of `infra/aws/engines-stage0.json`
  serving one model over one corpus (the dev calls, the same calls cut at a share of their
  audio, or generated noise), and its transcripts come back in a folder named for the step.
  B0, S1 and S2 are such steps too: a model "as it is" is the model's own folder, served.
- **A probe that only reads a run another step made is not a step.** The calls without
  speech, the short calls with words and the wrong units are in the dev calls B0 (and A0)
  already transcribed, so the plan prints each as a comment line with the reading command for
  the Pi (`bakeoff.probes read`). Nothing is transcribed twice for a reading.
- **Only B0's two runs stop the session if they fail.** Every other step of stage 0 is
  `--optional`: it costs itself and what is read against it (`--needs`), never stage 1. S2
  and S5 on the 1.7B model do not wait on that model's training gate: serving trains nothing.
- **Two more runs of B0 than the ADR's two, each to show a thing instead of assuming it:**
  `b0-plain` is B0 without `--token-scores` (every other step and arm keeps them: section 4,
  "Held fixed in every arm"), so that the scores change no transcript is seen in the first
  minutes of a session, without making B0's own pair differ; `b0-saved` is B0 through one
  training step at rate 0, saved and served the way an arm's checkpoint is, so what that
  route alone changes is seen once.
- **The context files of S3 are inputs** (`bakeoff/client.py`), by their paths under
  `corpus/label` on the Pi. The whole roster, the control, is made by `bakeoff.probes context
  roster`. The file of each call's ten or fewer units is made by `bakeoff.probes context ten`
  (the units of the first-due station for the box area a first transcript of the call names;
  Frank, 2026-12-18), not here: give its path with `--context-ten`. Without it the steps that
  need it are printed as comment lines that say so, and the rest of the plan runs.
- **S3 may have a second arm** (Frank, 2026-12-18): `--context-given FILE` names a second
  ten-unit file, one in which a box area was given for the calls that have one (`bakeoff.probes
  context ten --boxes`) where the first reads every box from a transcript. It is served
  exactly as the first is, in steps named `s3-given` for `s3-units`, each right after the
  first arm's own, and the two are scored in the one command. It says what knowing a call's
  box area is worth. It needs the first arm, which it is read against.
- **Two rules the driver does not check,** because each needs a score read on the Pi between
  steps: B0's two transcriptions more than 1 point apart stops the session, and S5 decides how
  M1 and M2 train. The plan prints the first as a command to run as soon as both are back.
- **The time of stage 0 is the sum of its steps,** printed beside the 45 minutes ADR 0015 gives
  all of it. One figure in it is measured (a 0.6B checkpoint loaded and 49 calls transcribed,
  2026-12-15); how that splits into the load and the calls, the 1.7B model's times and the
  time around a step are guesses, named as such in the plan's head.

**`first`** prints a short session to run before the run itself, under a run name of its own
and with that run's reference build alone (`<run>-a0`, made as `builds` says):

- **What only a GPU can show:** the reference's gates, B0 twice, `b0-plain` and the noise
  probe, each written as `plan` writes it. Nothing here trains an arm.
- **The 1.7B model's ladder (Frank, 2026-12-18):** its gates at each batch of `LADDER`, last.
  Every rung runs whatever the others say, because each leaves the memory it reached; a rung
  that fails, by running out of memory or otherwise, leaves its numbers on the Pi under
  `<step>.failed` and stops nothing. M2 then trains at the largest batch whose gate passed,
  with the accumulation that keeps an optimizer step at the recipe's lines (`--m2-batch`,
  `--m2-accum` of `plan`), written into ADR 0015 before the run. If none passes, M2 is left
  out. A rung's time is a guess: the reference's gates, times `SLOWER_LARGE`.

**M2 fails safe (the same day):** `m2-s1` is `--optional` as its gate is. Whatever the 1.7B
model does while it trains, the steps before it are on the Pi and train-run.sh ends the
instance; a step that is not optional would leave it up until its cap.

**`stage2`** prints a second session: seeds 2 and 3 for at most two named arms, after that
session's own gate and one more transcription of the starting model, so the two sessions can be
compared (docs/rehearsal-2026-12-15.md, lessons 3 and 4). Its gates have other names than the
first session's: train-job.sh refuses a step the Pi already holds results for.

Every plan ends with the one scoring command for all its arms and baselines, so they share
resamples. The first system named is the one the others are compared with.
"""
import argparse
import collections
import json
import math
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
    "ls": " --no-gold",                # silver only: the reference's checked silver, without its gold (ADR 0017)
}
# What stats.json must record for each: {option: value}, beside WRITTEN_ONCE below.
BUILD_OPTIONS = {
    "a0": {"silver": True, "failed_drafts": False, "short_empties": False},
    "l1": {"silver": False, "failed_drafts": False, "short_empties": False},
    "l2": {"silver": True, "failed_drafts": True, "short_empties": False},
    "l3": {"silver": True, "failed_drafts": False, "short_empties": True},
    "ls": {"silver": True, "failed_drafts": False, "short_empties": False, "gold": False},
}
WITH_GOLD = [build for build in BUILD_OPTIONS if build != "ls"]     # a build made before the gold option existed is one of these
WRITTEN_ONCE = {"gold_repeat": 1, "train_share": 1}        # every call once, and all of them
HELD_OUT = ("dev.jsonl", "dev.manifest.json", "test.jsonl", "test.manifest.json", "splits.json")

# Stage 1's arms: what each differs from A0 in. This is the one statement of the arms.
ARMS = {
    "a0": {},
    "l1": {"build": "l1"},
    "l2": {"build": "l2"},
    "l3": {"build": "l3"},
    # Frank, 2026-12-21 (ADR 0017): the human-corrected labels alone and the machine's alone, each at the
    # reference's optimizer steps and with everything else the reference's. L1 stays gold alone at its passes.
    "lg": {"build": "l1", "steps": REFERENCE_STEPS},
    "ls": {"build": "ls", "steps": REFERENCE_STEPS},
    "m1": {"start": STOCK_SMALL},
    "m2": {"start": STOCK_LARGE},
    "t1": {"passes": T1_PASSES},
    "a1": {},                          # A0 at M2's batch and accumulation: its control, when those are not the recipe's
}
CONTROL = "a1"
# The arms that may keep every checkpoint, for learning curves read afterwards, in Frank's order of priority
# (2026-12-21; ADR 0017). Each asks the driver for it with --retain-if-left: only while that much time is left.
RETAIN = ("a0-s1", "m1-s1", "t1-s1", "lg-s1", "ls-s1", "a0-s2", "a0-s3")
CONTINGENCY_MIN = 45                   # what the session keeps free of retention: M2's estimate and half as much again
RETAIN_MIN = 7                         # a guess until one has run: five more saves, hashing six checkpoints, five uploads
M2_BATCH, M2_ACCUM = 4, 2              # Frank, 2026-12-19 (ADR 0016): the largest batch the 1.7B model runs at; 8 lines a step
M2_MEMORY_SHARE = 0.9                  # of the card, for M2's gate alone: measured 39.3 GB of 44.4 over three steps (88 %)
GATE_REF, GATE_M2 = "gates-ref", "gates-m2"
LADDER = (8, 4, 2)                     # `first`: the batches the 1.7B model's gate is run at; M2 trains at the largest that passed

# What stage 0 serves: entries of infra/aws/engines-stage0.json, as train-job.sh --serve-only names them.
AGAIN = "a0-s1-again"                              # a0-s1's checkpoint served a second time, right after it is trained
RUN1, RUN2, PLAIN = "run1", "run2", "plain"        # the model as it is, twice; and once without token scores
WITH_TEN, WITH_ROSTER, LANGUAGE_OPEN = "context-ten", "context-roster", "language-open"
S1, S2 = "s1-qwen3-asr-0.6b", "s2-qwen3-asr-1.7b"  # the stock models: these entries name their own model
S5_SMALL, S5_LARGE = "s5-qwen3-asr-0.6b-windows", "s5-qwen3-asr-1.7b-windows"
LARGE = (S2, S5_LARGE)                             # the entries that serve the 1.7B model
CUTS = (50, 75)                                    # "audio cut at half and at three quarters", in hundredths
NOISE_CLIPS = 12                                   # what `bakeoff.probes noise` makes; a test keeps it equal
ROSTER = "context/roster.json"                     # under corpus/label on the Pi, unless --context-roster says another
CONTEXT_PATH = r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)*\.json"     # as train-job.sh takes --context
LABEL = "corpus/label"
RUNS = LABEL + "/train-runs/%s"                    # where train-job.sh puts a step's folder, on the Pi

AUDIO_PREFIX = "/home/ubuntu/job/label/"           # as JOB_LABEL in train-job.sh
# Measured 2026-12-15 on g6e.xlarge (docs/rehearsal-2026-12-15.md), in minutes, for the 0.6B models.
SETUP_MIN, GATES_MIN, BASE_MIN = 12, 6, 3
STEP_MIN, AROUND_MIN = 4.5 / 300, 2                # one training step; what surrounds an arm's training
TIMED_WITH_CALLS = 49                              # the calls each run evaluated on and transcribed that day
# Serving. One figure is measured (the same day): the reference arm's checkpoint, a 0.6B model, was loaded and
# transcribed TIMED_WITH_CALLS calls in SERVE_MIN minutes. The rest are guesses until a session has run.
SERVE_MIN = 1.5
LOAD_MIN, LOAD_LARGE_MIN = 0.5, 1.0                # guesses: the load's share of SERVE_MIN; the 1.7B model's load
CALL_MIN = (SERVE_MIN - LOAD_MIN) / TIMED_WITH_CALLS    # so a call takes about 1.2 s: it follows from the guess above
SLOWER_LARGE = 2                                   # a guess: the 1.7B model's time for a call against the 0.6B's
SERVE_AROUND_MIN = 0.5                             # a guess: the checks on the Pi, the corpus, the copy back, the comparison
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


def made_how(run):
    return "make the builds with `recipe_plan.py builds --run %s`, on the Pi, in one go" % run


def load_build(run, folder, build):
    """One build's stats, checked: made as `builds` says for its arm, with dev calls to score."""
    made, name = made_how(run), build_name(run, build)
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
    if build in WITH_GOLD and options.get("gold", True) is not True:
        raise PlanError("build %s was made without its gold, and arm %s trains on gold; %s" % (name, build, made))
    if not to_score:
        raise PlanError("build %s has no dev calls to score" % name)
    if any(held not in sums for held in HELD_OUT):
        raise PlanError("build %s: its stats.json lacks the hash of a held-out file (%s)" % (name, ", ".join(HELD_OUT)))
    return stats


def load_builds(run, folder):
    """{build: its stats} for the five builds, checked: made as `builds` says, of one snapshot,
    and each differing from the reference as its arm says."""
    made = made_how(run)
    out = {build: load_build(run, folder, build) for build in BUILDS}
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
    silver = ref["splits"]["train"].get("tiers", {}).get("silver")
    if training_lines(out["ls"]) != silver:
        raise PlanError("arm ls: build %s has %d training lines and the reference's checked silver is %r lines: they are not "
                        "of one snapshot, or it is not the reference's silver alone; %s"
                        % (build_name(run, "ls"), training_lines(out["ls"]), silver, made))
    for build, more in (("l1", False), ("l2", True), ("l3", True), ("ls", False)):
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
        if "steps" in a:                                # an arm stated in optimizer steps, not passes (ADR 0017)
            if a["steps"] % EVALS:
                raise PlanError("%d steps are not %d evaluations' worth" % (a["steps"], EVALS))
            a["save"] = a["steps"] // EVALS
        else:
            a["steps"], a["save"] = steps_from_passes(a.pop("passes", reference), lines, a_step)
    except PlanError as e:
        raise PlanError("arm %s: %s" % (arm, e)) from None
    a["passes"] = passes_of(a["steps"], lines, a_step)
    return a


def recipes_for(stats, m2=None):
    """{arm: its recipe}. `m2` is M2's batch and accumulation (default: M2_BATCH, M2_ACCUM); its
    control trains the same way, and is no arm when that is the recipe's own."""
    m2 = {"batch": M2_BATCH, "accum": M2_ACCUM, **(m2 or {})}
    own = (m2["batch"], m2["accum"]) == (RECIPE["batch"], RECIPE["accum"])
    return {arm: recipe(stats, arm, **(m2 if arm in ("m2", CONTROL) else {})) for arm in ARMS if not (arm == CONTROL and own)}


def train_line(name, run, a, seed, words=""):
    """One training step for train-run.sh. `words` are the driver's own (--needs, --takes) and train-job.sh's flags."""
    return ("%s%s --build %s --start %s --freeze %s --weights %s --lr %s --batch %d --accum %d --steps %d --save-steps %d "
            "--seed %d" % (name, words, build_name(run, a["build"]), a["start"], a["freeze"], a["weights"], a["lr"],
                           a["batch"], a["accum"], a["steps"], a["save"], seed))


def base_line(name, run, start, words="", **stated):
    """A model through one training step at rate 0: its checkpoint is the starting model, saved
    and served the way every arm's is (train-job.sh). Stage 0 keeps one such run, `b0-saved`."""
    return train_line(name, run, {"start": start, "build": "a0", **RECIPE, **stated, "steps": 1, "save": 1}, 1, words)


def gate_line(name, run, start, words="", batch=RECIPE["batch"], share=None):
    """A gate step. `share`: the share of the card its memory gate allows, in place of the gates' own."""
    return "%s%s --gates-only --build %s --start %s --freeze %s --weights %s --batch %d%s" % (
        name, words, build_name(run, "a0"), start, RECIPE["freeze"], RECIPE["weights"], batch,
        "" if share is None else " --memory-share %g" % share)


# One step of a plan: its line for train-run.sh, the minutes it is given, and whether it leaves
# transcripts of the dev calls whole (what the scoring command at the end names).
Step = collections.namedtuple("Step", "line minutes scored")
# What stage 0 is made for: the run, the dev calls a build names, and the two context files of S3
# (`ten` is None when the file of each call's own units was not given), and the second ten-unit file,
# in which a box was given for the calls that have one (`given`; None for no second arm).
Session = collections.namedtuple("Session", "run calls ten roster given", defaults=(None,))


def name_of(step):
    return step.line.split()[0]


def serve_minutes(calls, large=False, share=1.0):
    """The minutes a step that serves one model over `calls` clips is given: a guess built on
    SERVE_MIN. `share` is the part of each clip's audio that is there (a cut corpus)."""
    load, a_call = (LOAD_LARGE_MIN, CALL_MIN * SLOWER_LARGE) if large else (LOAD_MIN, CALL_MIN)
    return SERVE_AROUND_MIN + load + calls * a_call * share


def serve_step(s, name, engine, model=None, corpus="calls", context=None, words=" --optional"):
    """A step that serves `model` as it is (None when the entry names its own) over one corpus:
    calls, cutNN or noise (train-job.sh --serve-only). Optional unless `words` says otherwise."""
    line = "%s%s --serve-only --build %s --engine %s%s --corpus %s%s" % (
        name, words, build_name(s.run, "a0"), engine, " --model %s" % model if model else "", corpus,
        " --context %s" % context if context else "")
    clips, share = (NOISE_CLIPS, 1.0) if corpus == "noise" else (s.calls, 1.0 if corpus == "calls" else int(corpus[3:]) / 100)
    return Step(line, serve_minutes(clips, engine in LARGE, share), corpus == "calls")


def train_step(line, minutes):
    return Step(line, minutes, "--gates-only" not in line)


def saved_minutes(calls):
    """The one-step baseline: BASE_MIN was measured with TIMED_WITH_CALLS calls to transcribe."""
    return BASE_MIN + max(0, calls - TIMED_WITH_CALLS) * CALL_MIN


def reading(s, kind, of, name=None):
    """A comment line: the command, for the Pi, that reads a probe's counts from the transcripts
    the step `of` left. `kind` is a reading of `bakeoff.probes read`, or `noise` for a generated
    corpus. The counts also go to <name>.reading.json in the run's folder, beside the steps'."""
    folder = RUNS % s.run
    if kind == "cut":
        where = "--labels %s --side %s/%s" % (LABEL, folder, of)            # the cut corpus's manifest came back there
    elif kind == "noise":
        kind, where = "no-speech --every-clip", "--manifest %s/%s/manifest.json" % (folder, of)
    else:
        where = "--labels %s --manifest %s/datasets/%s/dev.manifest.json" % (LABEL, LABEL, build_name(s.run, "a0"))
    return "#   %s -m bakeoff.probes read %s %s --run %s/%s/transcripts --json %s/%s.reading.json" % (
        "uv run python" if kind == "wrong-units" else "python3", kind, where, folder, of, folder, name or of)


def same_bytes(s, one, other):
    """A comment line: the command, for the Pi, that says whether two steps left the same transcripts."""
    folder = RUNS % s.run
    return "#   diff -rq -x out -x results.json %s/%s/transcripts %s/%s/transcripts" % (folder, one, folder, other)


def not_written(step, why):
    """A step that cannot run yet, as a comment line that says what is missing; the rest of the plan runs."""
    return "#   %s   <- %s" % (step.line, why)


TEN_HERE = "CONTEXT-TEN"                           # stands where the path of the ten-unit file goes, in a step not written
NO_TEN = "not a step: the file of each call's ten or fewer context units was not given (--context-ten)"


def with_ten(s, steps, readings=()):
    """The steps that send each call its own context words, and how they are read: as they are
    when the ten-unit file was given, else as comment lines that say what is missing."""
    if s.ten:
        return list(steps) + list(readings)
    return [not_written(step, NO_TEN) for step in steps]


def second_arm(s, steps, readings=()):
    """The same steps and readings for S3's second arm, or nothing: each `s3-units` step again
    as `s3-given`, with the file in which a box was given, needing its own arm's run."""
    if not s.given:
        return []
    again = lambda text: text.replace("s3-units", "s3-given")
    return ([Step(again(step.line).replace(" --context %s" % s.ten, " --context %s" % s.given), step.minutes, step.scored)
             for step in steps] + [again(line) for line in readings])


def interleaved(first, second):
    """Each step of the first arm followed by the second arm's own, then what is left of either."""
    out = []
    for n, item in enumerate(first):
        out.append(item)
        if n < len(second) and isinstance(item, Step):
            out.append(second[n])
    return out + [item for item in second[len(first):]]


def cut_probe(s, suffix, engine, model, context=None, words=" --optional"):
    """The cut probe on one model: (its steps, the lines that read them)."""
    names = ["probe-cut%d-%s" % (cut, suffix) for cut in CUTS]
    steps = [serve_step(s, name, engine, model, "cut%d" % cut, context, words) for name, cut in zip(names, CUTS)]
    return steps, [reading(s, "cut", name) for name in names]


def b0_twice(s):
    """B0's two runs, which stop the session if they fail, and how the pair is read."""
    yield serve_step(s, "b0-1", RUN1, P25, words="")
    yield serve_step(s, "b0-2", RUN2, P25, words="")
    yield "# B0: qwen3-asr-p25-0.6B as it is, served twice the same way. As soon as both are back, on the Pi:"
    yield "#   " + score_command(s.run, [("b0-1", ["b0-1"]), ("b0-2", ["b0-2"])], "b0.json")
    yield ("# If their word error rates are more than 1 point apart the session stops (section 4, \"Stops\"): the driver "
           "does not check this. Stop it and end the instance.")


def b0_plain(s):
    """B0 once more without token scores, and the comparison that says they change no transcript."""
    yield serve_step(s, "b0-plain", PLAIN, P25)
    yield ("# b0-plain is b0-1 served without --token-scores, which every other step and every arm keeps (section 4, \"Held "
           "fixed in every arm\"). That keeping them changes no transcript is by construction and was never run on a GPU. "
           "On the Pi, as soon as it is back; no output and exit 0 means the same bytes:")
    yield same_bytes(s, "b0-1", "b0-plain")
    yield ("# If b0-1 and b0-2 differ from each other as well, the same command on that pair says how many files chance "
           "alone changes: read b0-plain against that count. B0's own pair is two identical runs either way.")


def noise_probe(s):
    """The step that serves B0 over generated noise clips, and its reading."""
    return serve_step(s, "probe-noise-b0", RUN1, P25, "noise"), reading(s, "noise", "probe-noise-b0")


def stage0(s):
    """Stage 0 of ADR 0015 section 4, in order: its steps (Step) and its comment lines (str).
    B0 is qwen3-asr-p25-0.6B as it is; every step but its two runs is optional."""
    a0 = build_name(s.run, "a0")
    ten = s.ten or TEN_HERE
    yield ("# Stage 0: no training (ADR 0015 section 4). Each step serves a model as it is over one corpus "
           "(train-job.sh --serve-only, the entries of infra/aws/engines-stage0.json): calls is the dev calls of %s, cutNN "
           "those calls' first NN hundredths, noise generated clips. Its transcripts come back to %s/<step>." % (a0, RUNS % s.run))
    yield ("# A probe that only reads a run another step made is a command for the Pi below, never a step. Only b0-1 and "
           "b0-2 stop the session if they fail; every other step here costs itself and what is read against it.")
    yield from b0_twice(s)
    yield from b0_plain(s)
    yield train_step(base_line("b0-saved", s.run, P25, " --optional"), saved_minutes(s.calls))
    yield ("# b0-saved is B0 through one training step at rate 0: saved and served the way an arm's checkpoint is. An arm "
           "differs from B0 by its training only if this route changes nothing. On the Pi:")
    yield same_bytes(s, "b0-1", "b0-saved")
    yield serve_step(s, "s1-stock-06b", S1)
    yield serve_step(s, "s2-stock-17b", S2)
    yield ("# S1 and S2: stock Qwen/Qwen3-ASR-0.6B and Qwen/Qwen3-ASR-1.7B as they are. S2 does not wait on the 1.7B "
           "model's training gate: serving trains nothing.")
    yield ("# s3-units: S3, B0 with ten or fewer context units per call, as words and never as an instruction. The words "
           "are in the file given with --context-ten, which `bakeoff.probes context ten` makes: the units of the first-due "
           "station for the box area a first transcript of the call names (Frank, 2026-12-18).")
    units = [serve_step(s, "s3-units", WITH_TEN, P25, context=ten)]
    yield from with_ten(s, units)
    if s.given:
        yield ("# s3-given: S3's second arm, served as s3-units is, with the file in which a box area was given for the "
               "calls that have one (`context ten --boxes`). Read against s3-units, it says what knowing the box is worth.")
    yield from second_arm(s, units)
    yield "# s3-roster: S3's control, B0 with the whole roster as every call's context, expected to fail (G7)."
    yield serve_step(s, "s3-roster", WITH_ROSTER, P25, context=s.roster)
    yield ("# s4-language: S4, B0 with the language not forced. It serves all the dev calls; the calls without speech and "
           "the short ones among them are read from it, on the Pi:")
    yield serve_step(s, "s4-language", LANGUAGE_OPEN, P25)
    yield reading(s, "no-speech", "s4-language", "s4-language.no-speech")
    yield reading(s, "short-speech", "s4-language", "s4-language.short-speech")
    yield ("# s5-windows-06b: S5, S1 with the encoder's windows applied by block mask (F18). It is read against S1, so "
           "it runs only if S1 did.")
    yield serve_step(s, "s5-windows-06b", S5_SMALL, words=" --optional --needs s1-stock-06b")
    yield "# s5-windows-17b: S5, S2 with the encoder's windows applied. It runs only if S2 did."
    yield serve_step(s, "s5-windows-17b", S5_LARGE, words=" --optional --needs s2-stock-17b")
    yield ("# S5 is measured here and decides nothing about how this session trains: its rule for training is deferred "
           "(ADR 0015, \"Amended 2026-12-21, before the run\"). Nothing can train with the windows applied, so M1 and M2 "
           "train with full attention whatever S5 shows, and are read as such. If either stock model with the windows "
           "beats itself without them by more than the floor, training with them is an arm of a later round.")
    steps, readings = cut_probe(s, "b0", RUN1, P25)
    yield "# probe-cut-b0: the probe on B0 with the audio cut at half and at three quarters. Is anything written past the cut?"
    yield from steps + readings
    yield ("# probe-nospeech-b0: the dev calls without speech are a reading of b0-1, no engine run; the noise clips are "
           "the step probe-noise-b0. Is anything written?")
    noise, read_noise = noise_probe(s)
    yield noise
    yield reading(s, "no-speech", "b0-1", "probe-nospeech-b0")
    yield read_noise
    yield ("# probe-short-b0: the short-speech set (P3) is in the dev calls: a reading of b0-1, no engine run. How many "
           "calls with words are left empty? It refuses until that set is gold (ADR 0015 action 5).")
    yield reading(s, "short-speech", "b0-1", "probe-short-b0")
    yield "# probe-units-b0: of the wrong units, how many are on the roster? A reading of b0-1, no engine run."
    yield reading(s, "wrong-units", "b0-1", "probe-units-b0")
    yield "# probe-cut-s3: the cut probe again with S3's context in place (R9). A cut keeps its calls' IDs, so S3's files serve it."
    steps, readings = cut_probe(s, "s3-units", WITH_TEN, P25, ten, " --optional --needs s3-units")
    again = second_arm(s, steps, readings)
    yield from with_ten(s, interleaved(steps, again[:len(steps)]), readings + again[len(steps):])
    steps, readings = cut_probe(s, "s3-roster", WITH_ROSTER, P25, s.roster, " --optional --needs s3-roster")
    yield from steps + readings
    yield ("# probe-nospeech-s3: the no-speech probe again with S3's context in place (R9). The dev calls without speech "
           "are readings of the S3 runs, no engine run; the noise clips are a step for the roster, whose one list serves any clip.")
    yield serve_step(s, "probe-noise-s3-roster", WITH_ROSTER, P25, "noise", s.roster, " --optional --needs s3-roster")
    if s.ten:
        yield reading(s, "no-speech", "s3-units", "s3-units.no-speech")
    if s.given:
        yield reading(s, "no-speech", "s3-given", "s3-given.no-speech")
    yield reading(s, "no-speech", "s3-roster", "s3-roster.no-speech")
    yield reading(s, "noise", "probe-noise-s3-roster")
    yield ("#   probe-noise-s3-units is not a step: a noise clip has no box area, and what a clip without one gets from "
           "the ten-unit file is not decided.")


def after_a0(s, checkpoint):
    """What stage 0 repeats on A0's checkpoint, `ARM/checkpoint-N` as train-job.sh --model takes it:
    steps and comment lines. Each step runs only if a0-s1 did, and none stops the session."""
    words = " --optional --needs a0-s1"
    yield ("# What stage 0 repeats on A0's checkpoint, %s, which a0-s1 left on the instance (--keep-weights) and these "
           "steps leave there. The dev calls themselves A0 has transcribed already: a0-s1." % checkpoint)
    yield "# s3-units-a0: S3 on A0's checkpoint, with the context units of s3-units."
    units = [serve_step(s, "s3-units-a0", WITH_TEN, checkpoint, context=s.ten or TEN_HERE, words=words)]
    yield from with_ten(s, units)
    yield from second_arm(s, units)
    steps, readings = cut_probe(s, "a0", RUN1, checkpoint, words=words)
    yield "# probe-cut-a0: the cut probe on A0's checkpoint."
    yield from steps + readings
    yield ("# probe-nospeech-a0: the dev calls without speech are a reading of a0-s1, no engine run; the noise clips are "
           "the step probe-noise-a0.")
    yield serve_step(s, "probe-noise-a0", RUN1, checkpoint, "noise", words=words)
    yield reading(s, "no-speech", "a0-s1", "probe-nospeech-a0")
    yield reading(s, "noise", "probe-noise-a0")
    yield "# probe-short-a0: the short-speech set (P3) on A0: a reading of a0-s1, no engine run."
    yield reading(s, "short-speech", "a0-s1", "probe-short-a0")
    yield "# probe-units-a0: of A0's wrong units, how many are on the roster? A reading of a0-s1, no engine run."
    yield reading(s, "wrong-units", "a0-s1", "probe-units-a0")


def steps_of(items):
    return [item for item in items if isinstance(item, Step)]


def lines_of(items):
    """A plan's lines from its steps and comment lines."""
    return [item.line if isinstance(item, Step) else item for item in items]


def before_launch(s):
    """The comment lines that say what to make and check on the Pi before anything is launched."""
    manifest = "%s/datasets/%s/dev.manifest.json" % (LABEL, build_name(s.run, "a0"))
    yield ("# Before the launch, on the Pi, in the checkout. The context files of S3 are inputs (bakeoff/client.py), read "
           "from %s; a step whose file is missing or does not cover its corpus fails, and costs that step alone." % LABEL)
    yield ("#   uv run python -m bakeoff.probes context roster --form FORM --out %s/%s" % (LABEL, s.roster))
    yield ("# once, if it is not there. FORM is words or dispatch: the form the ten-unit file writes a unit in, or the "
           "control differs from it in more than its size.")
    yield "#   python3 -m bakeoff.probes context check %s/%s --manifest %s" % (LABEL, s.roster, manifest)
    if s.ten:
        yield ("#   uv run python -m bakeoff.probes context ten --labels %s --manifest %s --engine ENGINE --box-areas BOX-AREAS "
               "--form FORM --out %s/%s" % (LABEL, manifest, LABEL, s.ten))
        yield ("# once, if it is not there, in the same FORM. ENGINE is the label records' name for the model B0 is: the "
               "transcript a labeling update left is that model's own first pass, and names the call's box area. BOX-AREAS "
               "is the county's list of box areas, a JSON file: a written box names a station only through it.")
        yield "#   python3 -m bakeoff.probes context check %s/%s --manifest %s --at-most 10" % (LABEL, s.ten, manifest)
    if s.given:
        yield ("#   uv run python -m bakeoff.probes context ten --labels %s --manifest %s --engine ENGINE --box-areas BOX-AREAS "
               "--boxes BOXES --form FORM --out %s/%s" % (LABEL, manifest, LABEL, s.given))
        yield ("# the second arm's file, made the same way and once: BOXES gives a box area for the calls that have one "
               "(JSON, clip ID to box area), and wins over the transcript's.")
        yield "#   python3 -m bakeoff.probes context check %s/%s --manifest %s --at-most 10" % (LABEL, s.given, manifest)


def train_minutes(a, m2_min):
    return m2_min if a["start"] == STOCK_LARGE else a["steps"] * STEP_MIN + AROUND_MIN


def score_command(run, systems, json_name):
    """One scoring command for `systems`, a list of (name, [step names]); the first is the baseline."""
    folder = RUNS % run
    named = " ".join("--system %s=%s" % (name, ",".join("%s/%s/transcripts" % (folder, s) for s in steps)) for name, steps in systems)
    return ("uv run python -m mcfrs_transcribe.score --corpus corpus/label --splits config/splits.json --days dev "
            "--json %s/%s %s" % (folder, json_name, named))


def departs(recipes):
    """The line that says M2 and its control are not trained at the batch held fixed in every arm, or nothing."""
    m2 = recipes.get("m2")
    if m2 and (m2["batch"], m2["accum"]) != (RECIPE["batch"], RECIPE["accum"]):
        yield ("#   m2 and a1 depart from the recipe held fixed: batch %d, accumulation %d (--m2-batch, --m2-accum; Frank, "
               "2026-12-19, ADR 0016). The 1.7B model passes its gate at no batch on this card, so m2's gate allows %g of "
               "the card. a1 is a0 trained that way: read against a0 it says what that alone does, and m2 read against a1 "
               "differs in its start alone" % (m2["batch"], m2["accum"], M2_MEMORY_SHARE))


def dev_calls(stats):
    """The calls the reference build's dev manifest names: what every run transcribes and is scored on."""
    return stats["a0"]["splits"]["dev"]["calls_to_score"]


def low(stats):
    """The line that says why a training run's estimate is a low one: these builds score more calls than the timings did."""
    return ("#   a training run's timings were taken with %d calls to score after it; these builds have %d dev calls to score, and "
            "evaluating and transcribing grow with that: read every training run here as low (by this tool's guess of a "
            "call's time, about %.1f minutes a run)"
            % (TIMED_WITH_CALLS, dev_calls(stats), max(0, dev_calls(stats) - TIMED_WITH_CALLS) * CALL_MIN))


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


def serving_said():
    """The comment lines that say which of stage 0's minutes are measured and which are guessed."""
    yield ("#   stage 0 by its steps. What is measured (2026-12-15): a 0.6B checkpoint loaded and %d calls transcribed in %s "
           "minutes; the one-step baseline in %d. What is a guess: the load is %s of those minutes (%s for the 1.7B model, "
           "which is given %d times the time a call), %s minutes go around a step, a cut call takes its share of a whole one"
           % (TIMED_WITH_CALLS, SERVE_MIN, BASE_MIN, LOAD_MIN, LOAD_LARGE_MIN, SLOWER_LARGE, SERVE_AROUND_MIN))
    yield ("#   not allowed for: keeping token scores, the roster's long prompt, making the cut corpora. No step of stage 0 "
           "has run on a GPU: read its figure as a guess, and set the cap by the whole estimate, not by the ADR's 45")


def retained(stats, first, more, m2_min, s):
    """`first` and `more` again, with --retain-if-left on the arms of RETAIN, and those arms' names in the plan's
    order. An arm asks for: the plan's own estimate of everything from it to the end (read as `low` says a
    training run is), the contingency, its own archive, and one more archive for every arm of higher priority
    that comes after it, so that a lower priority never takes a higher one's time."""
    extra = max(0, dev_calls(stats) - TIMED_WITH_CALLS) * CALL_MIN
    trained = first + more
    after = sum(step.minutes for step in steps_of(list(after_a0(s, "a0-s1/checkpoint-0")))) + serve_minutes(s.calls, False, 1.0) + m2_min
    asks = {}
    for n, step in enumerate(trained):
        name = name_of(step)
        if name not in RETAIN:
            continue
        to_end = sum(t.minutes + extra for t in trained[n:]) + after
        ahead = sum(1 for t in trained[n + 1:] if name_of(t) in RETAIN and RETAIN.index(name_of(t)) < RETAIN.index(name))
        asks[name] = math.ceil(to_end + CONTINGENCY_MIN + RETAIN_MIN * (1 + ahead))
    word = lambda step: step._replace(line=step.line.replace(name_of(step), "%s --retain-if-left %d" % (name_of(step), asks[name_of(step)]), 1)) \
        if name_of(step) in asks else step
    return [word(step) for step in first], [word(step) for step in more], list(asks)


def plan(run, stats, m2_min=M2_MIN, m2=None, ten=None, roster=ROSTER, given=None):
    recipes = recipes_for(stats, m2)
    s = Session(run, dev_calls(stats), ten, roster, given)
    takes_m2 = " --optional --needs %s --takes %d" % (GATE_M2, m2_min)
    gates = [train_step(gate_line(GATE_REF, run, P25), GATES_MIN),
             train_step(gate_line(GATE_M2, run, STOCK_LARGE, " --optional", recipes["m2"]["batch"], M2_MEMORY_SHARE), GATES_MIN)]
    zero = list(stage0(s))
    first = [train_step(train_line("%s-s1" % arm, run, a, 1, " --keep-weights" if arm == "a0" else ""), train_minutes(a, m2_min))
             for arm, a in recipes.items() if arm != "m2"]
    more = [train_step(train_line("a0-s%d" % seed, run, recipes["a0"], seed), train_minutes(recipes["a0"], m2_min))
            for seed in SEEDS[1:]]
    first, more, kept = retained(stats, first, more, m2_min, s)
    checkpoint = "a0-s1/checkpoint-%d" % recipes["a0"]["steps"]
    again = [serve_step(s, AGAIN, RUN1, checkpoint, words=" --optional --needs a0-s1")]
    after = list(after_a0(s, checkpoint))
    last = [train_step(train_line("m2-s1", run, recipes["m2"], 1, takes_m2), m2_min)]
    steps = gates + steps_of(zero) + first[:1] + again + first[1:] + more + steps_of(after) + last

    minutes = lambda some: sum(step.minutes for step in steps_of(some))
    setup = SETUP_MIN + minutes(gates)
    total = setup + minutes(zero) + minutes(first + more) + minutes(again) + minutes(after) + m2_min
    yield ("# %s, ADR 0015 section 4: %d steps for one g6e.xlarge session, about %d minutes: by the timings of 2026-12-15 "
           "where there are any, by guesses elsewhere" % (run, len(steps), round(total)))
    yield ("#   setup and gates %d; stage 0 %d by its steps, against the %d ADR 0015 gives all of it; stage 1 without M2 %d; "
           "what is repeated on A0 %d; M2 %d, an estimate until its gate has run"
           % (setup, round(minutes(zero)), STAGE0_MIN, round(minutes(first + more)), round(minutes(again + after)), m2_min))
    yield ("#   about $%.2f at $%.3f an hour. Every launch is Frank's to approve, with a cap above this estimate"
           % (total / 60 * DOLLARS_AN_HOUR, DOLLARS_AN_HOUR))
    yield low(stats)
    yield ("#   %d arms may keep every checkpoint (%s; ADR 0017): about %d minutes each, not in the figure above, and "
           "only while the session would still end %d minutes before its cap: the driver decides at each (--retain-if-left)"
           % (len(kept), ", ".join(kept), RETAIN_MIN, CONTINGENCY_MIN))
    yield from serving_said()
    yield "#   by step, in minutes: %s" % ", ".join("%s %.1f" % (name_of(step), step.minutes) for step in steps_of(zero + after))
    if not ten:
        lacking = [item.split()[1] for item in zero + after if not isinstance(item, Step) and NO_TEN in item]
        yield ("#   NOT IN THIS PLAN: %s. They need the file of each call's ten or fewer context units: give its path under "
               "%s on the Pi with --context-ten. `bakeoff.probes context ten` makes it (Frank, 2026-12-18): the units of "
               "the first-due station for the box area, which is not known before a call is transcribed, so it is the one a "
               "first transcript of the call names" % (", ".join(lacking), LABEL))
    yield from head(run, stats, recipes)
    yield "#"
    yield from before_launch(s)
    yield "#"
    yield "# Setup and gates. The session stops if %s fails. If %s fails, M2 is left out and the rest runs." % (GATE_REF, GATE_M2)
    yield from lines_of(gates)
    yield from lines_of(zero)
    yield ("# Stage 1: %d runs. Seed 1 of every arm, then the reference's other seeds. Each arm is compared with a0-s1."
           % (len(first + more) + 1))
    yield from lines_of(first[:1])
    yield ("# %s: a0-s1's checkpoint transcribed a second time, served as b0-1 is, before any other arm: the same "
           "checkpoint under the same conditions (ADR 0016, Q4). It is optional, so it stops nothing, and it comes here "
           "so that the cap cuts an arm sooner than this control. On the Pi; no output and exit 0 means the same bytes:" % AGAIN)
    yield same_bytes(s, "a0-s1", AGAIN)
    yield from lines_of(again)
    yield from lines_of(first[1:] + more)
    yield from lines_of(after)
    yield ("# M2 last: its time is an estimate, so nothing waits behind it. It runs only if %s passed. m2-s1 is optional: "
           "if it fails while it trains, what ran before it is on the Pi and the instance is still ended." % GATE_M2)
    yield from lines_of(last)
    yield "#"
    yield ("# Score every run of the dev calls in one go, on the Pi, so that all share resamples. a0-s1 is named first: every "
           "other system is compared with it, paired by call. Leave out a step that did not run. A cut or a noise corpus "
           "has no gold to be scored against: those are read by the commands above.")
    runs = [name_of(step) for step in steps if step.scored]
    yield "# " + score_command(run, [(name, [name]) for name in ["a0-s1"] + [n for n in runs if n != "a0-s1"]], "score.json")


def first(run, stats):
    """A short session before the run: what only a GPU can show, then the 1.7B model's ladder.
    `stats` is {"a0": the reference build's}: no other build is used."""
    s = Session(run, dev_calls(stats), None, ROSTER)
    folder, whole = RUNS % run, RECIPE["batch"] * RECIPE["accum"]
    gate = train_step(gate_line(GATE_REF, run, P25), GATES_MIN)
    pair, plain, (noise, read_noise) = list(b0_twice(s)), list(b0_plain(s)), noise_probe(s)
    rung_min = GATES_MIN * SLOWER_LARGE
    ladder = [train_step(gate_line("%s-b%d" % (GATE_M2, batch), run, STOCK_LARGE, " --optional", batch), rung_min) for batch in LADDER]
    steps = [gate] + steps_of(pair + plain) + [noise] + ladder
    total = SETUP_MIN + sum(step.minutes for step in steps)
    yield ("# %s, a first session before ADR 0015 section 4's run: %d steps for one g6e.xlarge session, about %d minutes"
           % (run, len(steps), round(total)))
    yield ("#   about $%.2f at $%.3f an hour. Every launch is Frank's to approve, with a cap above this estimate"
           % (total / 60 * DOLLARS_AN_HOUR, DOLLARS_AN_HOUR))
    yield ("#   setup %d and the reference's gates %d as measured 2026-12-15; a rung of the ladder %d, a guess (those gates "
           "times %d, if it passes; one that runs out of memory ends sooner)" % (SETUP_MIN, GATES_MIN, rung_min, SLOWER_LARGE))
    yield from serving_said()
    yield "#   made by infra/aws/recipe_plan.py from %s's stats.json; nothing here trains an arm" % build_name(run, "a0")
    yield ("#   this session has a run name of its own: train-job.sh refuses a step whose folder the Pi already holds, and "
           "the run's own plan has steps of these names")
    yield "#"
    yield ("# What only a GPU can show. The session stops if %s, b0-1 or b0-2 fails; every other step costs itself. Each "
           "step's folder comes back to %s/<step>." % (GATE_REF, folder))
    yield gate.line
    yield from lines_of(pair + plain)
    yield "# probe-noise-b0: B0 over generated noise clips. Is anything written?"
    yield noise.line
    yield read_noise
    yield "#"
    yield ("# The 1.7B model's ladder (Frank, 2026-12-18): its gates at batch %s, last, so nothing waits behind them. Every "
           "rung runs whatever the others say: each leaves the memory it reached. A rung that fails, by running out of "
           "memory or otherwise, leaves its numbers under <step>.failed and stops nothing."
           % ", ".join(str(batch) for batch in LADDER))
    yield from lines_of(ladder)
    yield "# Read the rungs on the Pi. A rung that failed is the folder whose name ends in .failed:"
    yield "#   grep -H 'longest batch' %s/%s-b*/gates.log" % (folder, GATE_M2)
    yield ("# M2 trains at the largest batch whose gate passed, with the accumulation that keeps an optimizer step at %d "
           "lines: %s. A batch under %d departs from the recipe held fixed: write it into ADR 0015 before the run. If none "
           "passes, M2 is left out."
           % (whole, "; ".join("batch %d is `plan --m2-batch %d --m2-accum %d`" % (batch, batch, whole // batch)
                               for batch in LADDER if batch != RECIPE["batch"]), RECIPE["batch"]))


def stage2(run, stats, arms, m2_min=M2_MIN, m2=None):
    recipes = recipes_for(stats, m2)
    if CONTROL in arms and CONTROL not in recipes:
        raise PlanError("%s is no arm when M2 trains at the recipe's own batch and accumulation" % CONTROL)
    large = [arm for arm in arms if recipes[arm]["start"] == STOCK_LARGE]
    # train-job.sh refuses a step whose folder the Pi already holds for this run: the gates get new names.
    gate_ref, gate_m2 = GATE_REF + "-2", GATE_M2 + "-2"
    gates = [gate_line(gate_ref, run, P25)]
    if large:
        gates.append(gate_line(gate_m2, run, STOCK_LARGE, " --optional", recipes["m2"]["batch"], M2_MEMORY_SHARE))
    base = serve_step(Session(run, dev_calls(stats), None, ROSTER), "b0-3", RUN1, P25, words="")     # as b0-1 was served
    takes_m2 = " --optional --needs %s --takes %d" % (gate_m2, m2_min)
    runs = [train_line("%s-s%d" % (arm, seed), run, recipes[arm], seed, takes_m2 if arm in large else "")
            for arm in arms for seed in SEEDS[1:]]
    lines = gates + [base.line] + runs
    total = SETUP_MIN + len(gates) * GATES_MIN + base.minutes + sum((len(SEEDS) - 1) * train_minutes(recipes[arm], m2_min) for arm in arms)
    yield ("# %s, stage 2 of ADR 0015 section 4: %d steps for one more g6e.xlarge session, about %d minutes by the timings of "
           "2026-12-15 (b0-3, which only serves, by a guess built on them: %.1f)" % (run, len(lines), round(total), base.minutes))
    yield ("#   seeds %s for %s; about $%.2f at $%.3f an hour. Every launch is Frank's to approve, with a cap above this estimate"
           % (" and ".join(str(s) for s in SEEDS[1:]), " and ".join(arms), total / 60 * DOLLARS_AN_HOUR, DOLLARS_AN_HOUR))
    yield low(stats)
    yield "#   an arm is named here only if its seed 1 was 1 point of word errors or more from a0-s1, or its guard moved"
    yield from head(run, stats, {arm: recipes[arm] for arm in ["a0"] + [a for a in ARMS if a in arms]})
    yield "#"
    yield ("# This session's own gate, and the starting model once more, served as b0-1 was: b0-3 against b0-1 and b0-2 says "
           "how far apart the sessions are.")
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


def _context(value):
    if not re.fullmatch(CONTEXT_PATH, value):
        raise argparse.ArgumentTypeError("a context file is named by its path under %s on the Pi, ending in .json, "
                                         "as train-job.sh --context takes it, not %r" % (LABEL, value))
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
                       ("first", "a short session before the run: what only a GPU can show, and the 1.7B model's gates "
                                 "at batch %s" % ", ".join(str(batch) for batch in LADDER)),
                       ("stage2", "a later session: seeds 2 and 3 for at most two arms")):
        made[what] = s = sub.add_parser(what, help=said)
        s.add_argument("--run", required=True, type=_run, help="mcfrs-asr-N")
        if what != "builds":
            s.add_argument("--stats", required=True, help="the folder that holds the builds, or their stats.json files "
                                                          "as <build>/stats.json")
        if what in ("plan", "stage2"):
                s.add_argument("--m2-min", type=_count, default=M2_MIN,
                               help="minutes a run from the 1.7B model is given (default: %(default)s, ADR 0015's estimate)")
                s.add_argument("--m2-batch", type=_count, default=M2_BATCH,
                               help="M2's batch, its gate's and its control's (default: %(default)s: ADR 0016)")
                s.add_argument("--m2-accum", type=_count, default=M2_ACCUM,
                               help="batches M2 and its control add up before one optimizer step (default: %(default)s)")
    made["plan"].add_argument("--context-ten", type=_context,
                              help="S3: the file of each call's ten or fewer context units, by its path under %s on the "
                                   "Pi. Not made here: which words a call gets is not this tool's to decide. Without it "
                                   "the steps that need it are printed as comment lines" % LABEL)
    made["plan"].add_argument("--context-given", type=_context,
                              help="S3's second arm: a second ten-unit file, in which a box area was given for the calls "
                                   "that have one (`bakeoff.probes context ten --boxes`), by its path under %s on the Pi. "
                                   "Needs --context-ten" % LABEL)
    made["plan"].add_argument("--context-roster", type=_context, default=ROSTER,
                              help="S3's control: the whole roster as one list for every call (default: %(default)s; "
                                   "made by `bakeoff.probes context roster`)")
    made["stage2"].add_argument("--arm", action="append", default=[], choices=[arm for arm in ARMS if arm != "a0"],
                                help="an arm to give seeds 2 and 3; once or twice")
    a = p.parse_args(argv)
    if a.what == "stage2" and not (1 <= len(a.arm) <= 2 and len(set(a.arm)) == len(a.arm)):
        made["stage2"].error("stage 2 is for one or two arms, each named once (ADR 0015 section 4)")
    if a.what == "plan" and a.context_given and not a.context_ten:
        made["plan"].error("--context-given is S3's second arm, read against the first: it needs --context-ten")
    if a.what == "plan" and a.context_given and a.context_given == a.context_ten:
        made["plan"].error("--context-given names the file --context-ten names: one file twice is one arm run twice")
    try:
        if a.what == "builds":
            lines = list(builds(a.run))
        elif a.what == "first":
            lines = list(first(a.run, {"a0": load_build(a.run, a.stats, "a0")}))
        else:
            stats, m2 = load_builds(a.run, a.stats), {"batch": a.m2_batch, "accum": a.m2_accum}
            lines = list(plan(a.run, stats, a.m2_min, m2, a.context_ten, a.context_roster, a.context_given) if a.what == "plan"
                         else stage2(a.run, stats, a.arm, a.m2_min, m2))
    except PlanError as e:
        print("recipe_plan: %s" % e, file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
