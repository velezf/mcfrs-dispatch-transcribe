"""infra/aws/recipe_plan.py: the run plan of ADR 0015 section 4 for `mcfrs-asr-3`, as dataset
builds for the Pi and plan files for train-run.sh. It replaced ADR 0013's plan (a fold per
day, eight arms of three seeds); those arms' numbers stay in the ADRs.

Stage 0's steps serve a model as it is (`train-job.sh --serve-only`); a probe that only reads a
run another step made is a comment line with the command for the Pi, never a step.

The builds' stats here are invented, or come from builds of an invented corpus. Nothing is
launched and no model is loaded: the driver and the job run with a fake `ssh`.
"""
import contextlib
import importlib.util
import io
import json
import math
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import time
import unittest

from bakeoff import cli, corpus, labels, probes
from bakeoff.tests.helpers import add_transmission, utc
from bakeoff.tests.test_run_job import FAKE_SSH

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / "infra/aws/recipe_plan.py"
RUN = "mcfrs-asr-3"
P25, STOCK_SMALL, STOCK_LARGE = "qwen3-asr-p25-0.6b", "qwen3-asr-0.6b", "qwen3-asr-1.7b"
DAYS = {"test": ["2026-12-06", "2026-12-11"], "dev": ["2026-12-04", "2026-12-09"]}
HELD_OUT = ("dev.jsonl", "dev.manifest.json", "test.jsonl", "test.manifest.json", "splits.json")
LINES = {"a0": 1800, "l1": 400, "l2": 2400, "l3": 2000, "ls": 1400}       # invented: about ADR 0015's "1,800 calls"; ls is a0's silver
DEV_CALLS = 160                                               # invented: the calls each build's dev manifest names
TEN = "context/ten.json"                                      # a path under corpus/label on the Pi; the file is Frank's to make
AGAIN = "a0-s1-again"                                         # that checkpoint served a second time (Frank, 2026-12-21)
A0_CHECKPOINT = "a0-s1/checkpoint-300"                        # where a0-s1 leaves its last step, with these stats
FOLDER = "corpus/label/train-runs/%s" % RUN
# The 14 lines of stage 0 that were once to fill, by the names they had.
ONCE_TO_FILL = ["s3-units", "s3-roster", "s4-language", "s5-windows-06b", "s5-windows-17b", "probe-cut-b0", "probe-nospeech-b0",
                "probe-short-b0", "probe-cut-s3", "probe-nospeech-s3", "s3-units-a0", "probe-cut-a0", "probe-nospeech-a0",
                "probe-short-a0"]


def module():
    spec = importlib.util.spec_from_file_location("recipe_plan", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stats(arm, lines=None, **change):
    """What `bakeoff dataset` records for one of the four builds, with invented counts."""
    lines = LINES[arm] if lines is None else lines
    options = {"max_train_seconds": 60, "gold_repeat": 1, "silver": arm != "l1", "gold": arm != "ls", "failed_drafts": arm == "l2",
               "train_share": 1, "share_draw": 1, "short_empties": arm == "l3"}
    out = {"style": 3, "days": DAYS, "options": options,
           "splits": {"train": {"clips": lines, "lines": lines,
                                "tiers": {"silver": lines} if arm == "ls" else {"gold": 400, "silver": lines - 400},
                                "checks_failed": 600 if arm == "l2" else 0},
                      "dev": {"clips": 150, "lines": 150, "calls_to_score": DEV_CALLS},
                      "test": {"clips": 140, "lines": 140, "calls_to_score": 150}},
           "sha256": dict({name: "held-out " + name for name in HELD_OUT}, **{"train.jsonl": "train of " + arm})}
    for key, value in change.items():
        where = out["options"] if key in options else out
        where[key] = value
    return out


class PlanCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)
        self.stats = self.root / "stats"
        for arm in LINES:
            self.write(arm, stats(arm))

    def write(self, arm, value):
        folder = self.stats / ("%s-%s" % (RUN, arm))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "stats.json").write_text(json.dumps(value))

    def tool(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)

    def text(self, what="plan", *more):
        p = self.tool(what, "--run", RUN, "--stats", str(self.stats), *more)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout

    def steps(self, what="plan", *more):
        """{step name: its words} for the lines train-run.sh would run, in order."""
        lines = [line.split() for line in self.text(what, *more).splitlines()]
        named = [w[0] for w in lines if w and not w[0].startswith("#")]
        self.assertEqual(len(named), len(set(named)), named)            # train-job.sh refuses a folder the Pi holds
        return {w[0]: w[1:] for w in lines if w and not w[0].startswith("#")}

    def comments(self, *more):
        return [line for line in self.text("plan", *more).splitlines() if line.startswith("#")]

    def commands(self, text, *more):
        """The comment lines of a plan that hold a command containing `text`, each less its "#"."""
        return [line.lstrip("# ") for line in self.comments(*more) if text in line and line.startswith("#   ")]


def option(words, name):
    return words[words.index(name) + 1]


def settings(words):
    return {k: option(words, k) for k in ("--build", "--start", "--freeze", "--weights", "--lr", "--batch", "--accum",
                                           "--steps", "--save-steps", "--seed")}


def serves(words):
    return "--serve-only" in words


def served(words):
    """What a step that only serves states: its entry, model, corpus and context file."""
    return {k: option(words, k) if k in words else None for k in ("--engine", "--model", "--corpus", "--context")}


def trains(words):
    return not serves(words) and "--gates-only" not in words and option(words, "--steps") != "1"


def passes(words):
    lines_a_step = int(option(words, "--batch")) * int(option(words, "--accum"))
    return int(option(words, "--steps")) * lines_a_step / LINES[option(words, "--build").rsplit("-", 1)[1]]


class StepsFromPasses(unittest.TestCase):
    """ADR 0015 F6 and action 22: a run is stated as passes over its own training lines."""

    def setUp(self):
        self.plan = module()

    def test_the_reference_is_the_passes_that_300_steps_of_8_give_on_the_whole_build(self):
        self.assertEqual((self.plan.REFERENCE_STEPS, self.plan.RECIPE["batch"]), (300, 8))
        self.assertAlmostEqual(self.plan.passes_of(300, 1800, 8), 4 / 3)             # "about 1.3 with 1,800 calls"
        self.assertEqual(self.plan.steps_from_passes(4 / 3, 1800, 8), (300, 50))    # and back, with its evaluations

    def test_a_subset_gets_the_same_passes_so_fewer_steps(self):
        whole = self.plan.passes_of(300, 1800, 8)
        for lines in (400, 900, 1750, 2400, 3300):
            steps, _ = self.plan.steps_from_passes(whole, lines, 8)
            self.assertAlmostEqual(steps, 300 * lines / 1800, delta=3, msg=lines)
            self.assertAlmostEqual(self.plan.passes_of(steps, lines, 8), whole, delta=0.06, msg=lines)

    def test_an_evaluation_falls_at_each_sixth_of_the_run_and_on_its_last_step(self):
        # train-job.sh refuses a --save-steps that does not divide --steps: the last step would not be evaluated
        for asked, lines in ((4 / 3, 1800), (2.5, 1800), (4 / 3, 401), (1, 3457)):
            steps, save = self.plan.steps_from_passes(asked, lines, 8)
            self.assertEqual((steps % save, steps // save), (0, self.plan.EVALS), (asked, lines))
        self.assertEqual(self.plan.EVALS, 6)

    def test_about_two_and_a_half_passes_on_1800_lines(self):
        steps, save = self.plan.steps_from_passes(2.5, 1800, 8)
        self.assertEqual((steps, save), (564, 94))                                  # 562.5, to the next multiple of 6
        self.assertAlmostEqual(self.plan.passes_of(steps, 1800, 8), 2.5, delta=0.01)

    def test_another_batch_size_changes_the_steps_and_not_the_passes(self):
        self.assertEqual(self.plan.steps_from_passes(4 / 3, 1800, 4)[0], 600)

    def test_the_lines_are_read_from_the_builds_stats_not_its_calls(self):
        # the trainer reads train.jsonl line by line: a gold call written twice is two samples in each pass
        self.assertEqual(self.plan.training_lines({"splits": {"train": {"clips": 1500, "lines": 1800}}}), 1800)

    def test_what_cannot_be_stated_as_passes_is_refused(self):
        for passes_, lines, batch in ((0, 1800, 8), (-1, 1800, 8), (1.3, 0, 8), (1.3, 1800, 0)):
            with self.assertRaises(self.plan.PlanError, msg=(passes_, lines, batch)):
                self.plan.steps_from_passes(passes_, lines, batch)
        with self.assertRaises(self.plan.PlanError):                                # 2 steps asked, 6 given: not these passes
            self.plan.steps_from_passes(4 / 3, 12, 8)
        with self.assertRaises(self.plan.PlanError):
            self.plan.training_lines({"splits": {"train": {"clips": 5}}})


class Builds(PlanCase):
    def commands(self):
        p = self.tool("builds", "--run", RUN)
        self.assertEqual(p.returncode, 0, p.stderr)
        return [line for line in p.stdout.splitlines() if line and not line.startswith("#")]

    def test_one_build_for_the_reference_and_one_for_each_label_arm_all_holding_out_the_same_days(self):
        made = {}
        for line in self.commands():
            words = shlex.split(line)
            self.assertEqual(words[:3], ["python3", "-m", "bakeoff"])
            a = cli.parse_args(words[3:])
            made[pathlib.Path(a.out).name] = a
            self.assertEqual((a.cmd, a.corpus, a.splits, a.audio_prefix),
                             ("dataset", "corpus/label", "config/splits.json", "/home/ubuntu/job/label/"))
            self.assertEqual((a.fold_day, a.train_share, a.gold_repeat), (None, 1, 1))      # F5: no fold; F4: no share
        self.assertEqual(sorted(made), ["%s-%s" % (RUN, arm) for arm in ("a0", "l1", "l2", "l3", "ls")])
        flags = {name.rsplit("-", 1)[1]: (a.no_silver, a.failed_drafts, a.short_empties, a.no_gold) for name, a in made.items()}
        self.assertEqual(flags, {"a0": (False, False, False, False),    # the reference: checked silver and gold, short empties out
                                 "l1": (True, False, False, False),     # gold only
                                 "l2": (False, True, False, False),     # every draft without a marker, plus gold
                                 "l3": (False, False, True, False),     # the reference with the short empties kept (action 6)
                                 "ls": (False, False, False, True)})    # silver only (ADR 0017)

    def test_every_build_a_plan_names_is_one_of_them(self):
        made = {pathlib.Path(shlex.split(line)[-1]).name for line in self.commands()}
        named = {option(w, "--build") for w in self.steps().values()}
        self.assertEqual(named, made)

    def test_the_commands_build_stats_the_plan_takes(self):
        spool, corp = self.root / "spool", self.root / "label"
        spool.mkdir()
        calls = [(utc(2026, 12, 2, 15, n, 0), 9.0 + n) for n in range(8)]              # eight training calls
        calls += [(utc(2026, 12, 2, 16, 0, 0), 3.0), (utc(2026, 12, 4, 15, 0, 0), 9.5), (utc(2026, 12, 6, 15, 0, 0), 10.5)]
        for start, seconds in calls:
            add_transmission(spool, start, 4005, seconds)
        corpus.select(spool, corp, {4005})
        ids = [c["id"] for c in corpus.load_manifest(corp)]
        for n, clip in enumerate(ids[:8]):
            if n < 3:
                labels.add_label(corp, clip, "Engine %d." % (701 + n), tier="gold", by="frank")
            else:
                labels.add_label(corp, clip, "Truck %d." % (701 + n), tier="silver", model="opus", checks=n < 6)
        labels.add_label(corp, ids[8], "", tier="gold", by="frank", fields={"no_speech": True})      # short, no speech
        for clip in ids[9:]:
            labels.add_label(corp, clip, "Medic 708.", tier="gold", by="frank")
        splits = self.root / "splits.json"
        splits.write_text(json.dumps({"test": ["2026-12-06"], "dev": ["2026-12-04"]}))
        for line in self.commands():
            words = shlex.split(line)[3:]
            words[words.index("--corpus") + 1] = str(corp)
            words[words.index("--splits") + 1] = str(splits)
            words[-1] = str(corp / "datasets" / pathlib.Path(words[-1]).name)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(words), 0, line)
        plan = module()
        built = plan.load_builds(RUN, corp / "datasets")                # taken: as `builds` says, and of one snapshot
        self.assertEqual({build: plan.training_lines(s) for build, s in built.items()}, {"a0": 6, "l1": 3, "l2": 8, "l3": 7, "ls": 3})
        self.assertEqual(built["l2"]["splits"]["train"]["checks_failed"], 2)
        steps = {arm: plan.recipe(built, arm)["steps"] for arm in ("a0", "l1", "l2", "l3", "m1", "m2")}
        self.assertEqual(steps, {"a0": 300, "l1": 150, "l2": 402, "l3": 348, "m1": 300, "m2": 300})
        with self.assertRaises(plan.PlanError):                         # 2.5 passes over six lines are two steps
            plan.recipe(built, "t1")


class Plan(PlanCase):
    STAGE_1 = ["a0-s1", "l1-s1", "l2-s1", "l3-s1", "lg-s1", "ls-s1", "m1-s1", "t1-s1", "a1-s1", "a0-s2", "a0-s3", "m2-s1"]

    def test_gold_alone_and_silver_alone_train_the_references_steps_and_l1_keeps_its_passes(self):
        # Frank, 2026-12-21 (ADR 0017): what the human-corrected labels and the machine's add, each alone, at the
        # reference's optimizer steps and with everything else the reference's.
        s = self.steps()
        ref = settings(s["a0-s1"])
        self.assertEqual(settings(s["lg-s1"]), dict(ref, **{"--build": RUN + "-l1"}))
        self.assertEqual(settings(s["ls-s1"]), dict(ref, **{"--build": RUN + "-ls"}))
        self.assertEqual(option(s["l1-s1"], "--steps"), "66")              # gold alone at the reference's passes stays
        head = self.text()
        self.assertIn("lg 300 steps, 6.00", head)                         # 300 steps of 8 over 400 lines
        self.assertIn("ls 300 steps, 1.71", head)                         # and over 1,400

    RETAINED = ["a0-s1", "lg-s1", "ls-s1", "m1-s1", "t1-s1", "a0-s2", "a0-s3"]      # in the plan's order

    def test_seven_arms_ask_to_keep_every_checkpoint_each_only_if_enough_time_is_left(self):
        # Frank, 2026-12-21 (ADR 0017): for learning curves read afterwards, in his order of priority: a0-s1, m1-s1,
        # t1, lg, ls, a0-s2, a0-s3. Secondary to the session: the driver keeps them only with this much time left.
        s = self.steps()
        asked = {name: int(option(w, "--retain-if-left")) for name, w in s.items() if "--retain-if-left" in w}
        self.assertEqual(list(asked), self.RETAINED)
        self.assertEqual(sorted(asked.values(), reverse=True), list(asked.values()))     # less is asked as less remains
        plan = module()
        # the last of them: itself and what follows it (the repeats on A0, M2), the contingency, and its own archive
        after = self.A0_MIN + 30
        own = 300 * 4.5 / 300 + 2 + (DEV_CALLS - 49) * self.CALL
        self.assertEqual(asked["a0-s3"], math.ceil(own + after + plan.CONTINGENCY_MIN + plan.RETAIN_MIN))
        # an arm of lower priority that comes earlier leaves room for those of higher priority still to come
        gap = asked["ls-s1"] - asked["m1-s1"]                             # ls is followed by m1: one run, and two reserves
        self.assertAlmostEqual(gap, own + 2 * plan.RETAIN_MIN, delta=1)
        self.assertEqual((plan.CONTINGENCY_MIN, plan.RETAIN_MIN), (45, 7))

    def test_the_head_says_what_keeping_checkpoints_costs_and_that_it_is_not_in_the_estimate(self):
        head = "\n".join(self.comments()[:12])
        self.assertIn("7 arms may keep every checkpoint", head)
        self.assertIn("about 7 minutes each", head)
        self.assertIn("45 minutes", head)

    def test_stage_1_is_twelve_runs_a0_with_three_seeds_and_nine_arms_with_seed_1(self):
        trained = [name for name, w in self.steps().items() if trains(w)]
        self.assertEqual(trained, self.STAGE_1)
        for name in trained:
            self.assertEqual(option(self.steps()[name], "--seed"), name[-1], name)

    def test_the_reference_is_adr_0013s_recipe_stated_whole(self):
        ref = settings(self.steps()["a0-s1"])
        self.assertEqual(ref, {"--build": RUN + "-a0", "--start": P25, "--freeze": "none", "--weights": "fp32", "--lr": "2e-5",
                               "--batch": "8", "--accum": "1", "--steps": "300", "--save-steps": "50", "--seed": "1"})

    def test_every_arm_differs_from_a0_of_its_seed_in_one_thing(self):
        s = self.steps()
        ref = settings(s["a0-s1"])
        for arm, changed in (("l1", "--build"), ("l2", "--build"), ("l3", "--build"), ("m1", "--start"), ("t1", "--steps")):
            other = settings(s[arm + "-s1"])
            differs = {k for k in ref if ref[k] != other[k]} - {"--steps", "--save-steps"}       # steps follow from passes
            self.assertEqual(differs, {changed} - {"--steps"}, arm)
        self.assertEqual((option(s["m1-s1"], "--start"), option(s["m2-s1"], "--start")), (STOCK_SMALL, STOCK_LARGE))
        for seed in ("2", "3"):
            self.assertEqual(settings(s["a0-s" + seed]), dict(ref, **{"--seed": seed}))

    def test_m2_trains_at_batch_4_with_accumulation_2_and_a1_is_the_reference_trained_that_way(self):
        # Frank, 2026-12-19 (ADR 0016): Qwen/Qwen3-ASR-1.7B passes its gate at no batch on this card; it runs at
        # batch 4 (39.3 GB of 44.4). So M2 differs from A0 in its start and in how a step's 8 lines are put
        # through, and A1 is A0 with that second difference alone: read against A0 it says what accumulation
        # does, and M2 read against A1 differs in the start alone.
        s = self.steps()
        a0, a1, m2 = (settings(s[name]) for name in ("a0-s1", "a1-s1", "m2-s1"))
        self.assertEqual({k for k in a0 if a0[k] != a1[k]}, {"--batch", "--accum"})
        self.assertEqual({k for k in a1 if a1[k] != m2[k]}, {"--start"})
        self.assertEqual((a1["--batch"], a1["--accum"], a1["--steps"], a1["--save-steps"]), ("4", "2", "300", "50"))
        self.assertEqual(m2["--start"], STOCK_LARGE)
        self.assertNotIn("--needs", s["a1-s1"])                         # a 0.6B model at batch 4: the reference's gate covers it
        self.assertNotIn("--optional", s["a1-s1"])
        said = self.text()
        self.assertIn("m2 and a1 depart from the recipe held fixed: batch 4, accumulation 2", said)
        self.assertIn("a1 is a0 trained that way", said)

    def test_every_arm_trains_the_references_passes_over_its_own_lines_and_t1_about_two_and_a_half(self):
        s = self.steps()
        whole = passes(s["a0-s1"])
        self.assertAlmostEqual(whole, 4 / 3)
        for arm in ("l1", "l2", "l3", "m1", "m2", "a1"):
            self.assertAlmostEqual(passes(s[arm + "-s1"]), whole, delta=0.05, msg=arm)
        self.assertEqual({arm: option(s[arm + "-s1"], "--steps") for arm in ("l1", "l2", "l3", "m1", "m2", "t1")},
                         {"l1": "66", "l2": "402", "l3": "336", "m1": "300", "m2": "300", "t1": "564"})
        self.assertAlmostEqual(passes(s["t1-s1"]), 2.5, delta=0.02)
        for name in self.STAGE_1:
            steps, save = int(option(s[name], "--steps")), int(option(s[name], "--save-steps"))
            self.assertEqual((steps % save, steps // save), (0, 6), name)

    STAGE_0 = ["b0-1", "b0-2", "b0-plain", "b0-saved", "s1-stock-06b", "s2-stock-17b", "s3-units", "s3-roster", "s4-language",
               "s5-windows-06b", "s5-windows-17b", "probe-cut50-b0", "probe-cut75-b0", "probe-noise-b0",
               "probe-cut50-s3-units", "probe-cut75-s3-units", "probe-cut50-s3-roster", "probe-cut75-s3-roster",
               "probe-noise-s3-roster"]
    AFTER_A0 = ["s3-units-a0", "probe-cut50-a0", "probe-cut75-a0", "probe-noise-a0"]
    NEED_TEN = ["s3-units", "probe-cut50-s3-units", "probe-cut75-s3-units", "s3-units-a0"]

    def test_the_gates_come_first_then_stage_0_then_stage_1_then_what_is_repeated_on_a0_and_m2_last(self):
        names = list(self.steps("plan", "--context-ten", TEN))
        self.assertEqual(names[:2], ["gates-ref", "gates-m2"])
        self.assertEqual(names[2:2 + len(self.STAGE_0)], self.STAGE_0)
        self.assertEqual(names[2 + len(self.STAGE_0):],                 # a0-s1 is served again before any other arm trains
                         self.STAGE_1[:1] + [AGAIN] + self.STAGE_1[1:-1] + self.AFTER_A0 + ["m2-s1"])
        without = list(self.steps())                                    # the same, less the steps the ten-unit file is for
        self.assertEqual(without, [n for n in names if n not in self.NEED_TEN])

    def test_the_gates_are_the_references_and_the_1_7b_models_own(self):
        s = self.steps()
        for name, start, batch in (("gates-ref", P25, "8"), ("gates-m2", STOCK_LARGE, "4")):       # each at its arm's batch
            w = s[name]
            self.assertIn("--gates-only", w)
            self.assertEqual({k: option(w, k) for k in ("--build", "--start", "--freeze", "--weights", "--batch")},
                             {"--build": RUN + "-a0", "--start": start, "--freeze": "none", "--weights": "fp32", "--batch": batch})
        self.assertNotIn("--optional", s["gates-ref"])                  # the session stops if the reference's gate fails
        self.assertIn("--optional", s["gates-m2"])                      # M2's gate failing costs M2 and nothing else

    def test_m2_trains_only_if_the_1_7b_models_gate_passed_and_is_given_its_time(self):
        s = self.steps()
        self.assertEqual([name for name, w in s.items() if "--needs" in w and option(w, "--needs") == "gates-m2"], ["m2-s1"])
        self.assertEqual([name for name, w in s.items() if "--takes" in w], ["m2-s1"])
        self.assertEqual(option(s["m2-s1"], "--takes"), "30")           # ADR 0015: "25 to 30, if its gate passes"
        self.assertEqual(option(self.steps("plan", "--m2-min", "45")["m2-s1"], "--takes"), "45")

    def test_m2_failing_while_it_trains_costs_m2_alone_and_the_instance_is_still_ended(self):
        # Frank, 2026-12-18: whatever the 1.7B model does, the session fails safe. train-run.sh ends the
        # instance after an optional step that failed, and leaves it up until its cap after another.
        self.assertIn("--optional", self.steps()["m2-s1"])
        self.assertEqual(list(self.steps())[-1], "m2-s1")               # and nothing waits behind it
        for name, w in self.steps("stage2", "--arm", "m2", "--arm", "l2").items():
            self.assertEqual("--optional" in w, name in ("gates-m2-2", "m2-s2", "m2-s3"), name)
        self.assertTrue(any("m2-s1 is optional" in c and "ended" in c for c in self.comments()))

    def test_m2s_gate_is_run_at_m2s_batch_with_the_margin_frank_waived_for_this_arm(self):
        # 2026-12-19: 38.0 GB is in use whatever the batch, over four fifths of the card. At batch 4 three steps
        # on the longest calls peaked at 39.3 GB of 44.4, which is 88 %: the arm's gate allows nine tenths.
        s = self.steps()
        self.assertEqual((option(s["gates-m2"], "--batch"), option(s["gates-m2"], "--memory-share")), ("4", "0.9"))
        self.assertEqual(option(s["gates-ref"], "--batch"), "8")
        self.assertNotIn("--memory-share", s["gates-ref"])              # every other arm keeps the gate's own margin
        self.assertEqual([name for name, w in s.items() if "--memory-share" in w], ["gates-m2"])
        later = self.steps("stage2", "--arm", "m2", "--arm", "l2")
        self.assertEqual((option(later["gates-m2-2"], "--batch"), option(later["gates-m2-2"], "--memory-share")), ("4", "0.9"))

    def test_another_batch_for_m2_can_be_stated_and_its_control_follows(self):
        s = self.steps("plan", "--m2-batch", "2", "--m2-accum", "4")
        for name in ("m2-s1", "a1-s1"):
            self.assertEqual({k: option(s[name], k) for k in ("--batch", "--accum", "--steps", "--save-steps")},
                             {"--batch": "2", "--accum": "4", "--steps": "300", "--save-steps": "50"}, name)   # 8 lines a step still
        self.assertEqual(option(s["gates-m2"], "--batch"), "2")
        self.assertEqual(settings(s["m1-s1"]), settings(self.steps()["m1-s1"]))                       # no other arm moves
        self.assertIn("m2 and a1 depart from the recipe held fixed: batch 2, accumulation 4", self.text("plan", "--m2-batch", "2", "--m2-accum", "4"))
        whole = self.steps("plan", "--m2-batch", "8", "--m2-accum", "1")                              # the recipe itself: no control
        self.assertNotIn("a1-s1", whole)
        self.assertNotIn("depart", self.text("plan", "--m2-batch", "8", "--m2-accum", "1"))
        self.assertEqual(settings(whole["m2-s1"]), dict(settings(whole["a0-s1"]), **{"--start": STOCK_LARGE}))
        alone = self.steps("plan", "--m2-batch", "4", "--m2-accum", "1")
        self.assertEqual((option(alone["m2-s1"], "--accum"), option(alone["m2-s1"], "--steps")), ("1", "600"))   # the same passes
        for bad in (["--m2-batch", "0"], ["--m2-accum", "two"]):
            self.assertEqual(self.tool("plan", "--run", RUN, "--stats", str(self.stats), *bad).returncode, 2, bad)

    def test_stage_0_serves_the_starting_model_twice_the_same_way_and_each_stock_model_once_and_trains_nothing(self):
        # ADR 0015 section 4: "B0: qwen3-asr-p25-0.6B as it is, transcribed twice"; S1 and S2 "as they are"
        s = self.steps()
        self.assertEqual(served(s["b0-1"]), {"--engine": "run1", "--model": P25, "--corpus": "calls", "--context": None})
        self.assertEqual(served(s["b0-2"]), dict(served(s["b0-1"]), **{"--engine": "run2"}))      # the same entry twice over
        self.assertEqual(served(s["s1-stock-06b"]), {"--engine": "s1-qwen3-asr-0.6b", "--model": None, "--corpus": "calls",
                                                     "--context": None})
        self.assertEqual(served(s["s2-stock-17b"])["--engine"], "s2-qwen3-asr-1.7b")
        for name in ("b0-1", "b0-2", "s1-stock-06b", "s2-stock-17b"):
            self.assertTrue(serves(s[name]), name)
            self.assertEqual(option(s[name], "--build"), RUN + "-a0", name)
            for training in ("--steps", "--lr", "--freeze", "--weights", "--seed", "--start", "--keep-weights"):
                self.assertNotIn(training, s[name], name)
        for name in ("b0-1", "b0-2"):                                   # everything is read against them: a failure stops the session
            self.assertNotIn("--optional", s[name])
        entries = {e["name"]: e for e in json.loads((REPO / "infra/aws/engines-stage0.json").read_text())["engines"]}
        one, two = entries["STAGE0_NAME-run1"], entries["STAGE0_NAME-run2"]
        self.assertEqual({k: v for k, v in one.items() if k not in ("name", "port", "notes")},
                         {k: v for k, v in two.items() if k not in ("name", "port", "notes")})

    def test_the_stock_1_7b_model_is_served_without_waiting_on_m2s_gate(self):
        # stage 0 trains nothing: whether the 1.7B model can be trained at the recipe's batch must not decide S2
        w = self.steps()["s2-stock-17b"]
        self.assertTrue(serves(w))
        self.assertIn("--optional", w)                                  # if it fails all the same, it costs S2 and what needs it
        self.assertNotIn("--needs", w)

    def test_one_run_of_the_starting_model_is_still_saved_and_served_the_way_an_arm_is(self):
        # an arm is served from a checkpoint the trainer wrote; b0-saved shows what that route alone changes
        w = self.steps()["b0-saved"]
        self.assertEqual(dict(settings(w)), dict(settings(self.steps()["a0-s1"]), **{"--steps": "1", "--save-steps": "1"}))
        self.assertIn("--optional", w)
        check = self.commands("b0-saved/transcripts")
        self.assertEqual(len(check), 1, check)
        self.assertTrue(check[0].startswith("diff -rq -x out -x results.json %s/b0-1/transcripts %s/b0-saved/transcripts" % (FOLDER, FOLDER)))

    def test_that_token_scores_change_no_transcript_is_shown_by_the_first_runs_of_the_session(self):
        # ADR 0015 section 4: token scores are saved with every transcript. Unproven until a GPU has run both ways.
        s = self.steps()
        self.assertEqual(served(s["b0-plain"]), dict(served(s["b0-1"]), **{"--engine": "plain"}))
        self.assertIn("--optional", s["b0-plain"])
        self.assertEqual(list(s)[2:5], ["b0-1", "b0-2", "b0-plain"])    # right after the two it is read against
        self.assertEqual([n for n, w in s.items() if serves(w) and option(w, "--engine") == "plain"], ["b0-plain"])
        check = self.commands("b0-plain/transcripts")
        self.assertEqual(len(check), 1, check)
        self.assertTrue(check[0].startswith("diff -rq -x out -x results.json %s/b0-1/transcripts %s/b0-plain/transcripts" % (FOLDER, FOLDER)))
        text = self.text()
        self.assertLess(text.index("b0-plain/transcripts"), text.index("\na0-s1 "))
        self.assertIn("--token-scores", text)
        # B0 twice stays two identical runs: the run without scores is a third, so the noise floor is not mixed with it
        self.assertEqual((option(s["b0-1"], "--engine"), option(s["b0-2"], "--engine")), ("run1", "run2"))

    def test_a0s_first_checkpoint_stays_on_the_instance_for_what_stage_0_repeats_on_it(self):
        s = self.steps("plan", "--context-ten", TEN)
        self.assertEqual([name for name, w in s.items() if "--keep-weights" in w], ["a0-s1"])
        self.assertEqual("a0-s1/checkpoint-%s" % option(s["a0-s1"], "--steps"), A0_CHECKPOINT)
        for name in self.AFTER_A0:
            self.assertEqual(option(s[name], "--model"), A0_CHECKPOINT, name)
            self.assertEqual(option(s[name], "--needs"), "a0-s1", name)
            self.assertIn("--optional", s[name], name)
        self.assertEqual([n for n, w in s.items() if serves(w) and served(w)["--model"] == A0_CHECKPOINT], [AGAIN] + self.AFTER_A0)

    def test_no_line_of_stage_0_is_left_to_fill_and_each_of_the_fourteen_is_a_step_or_a_reading(self):
        text = self.text("plan", "--context-ten", TEN)
        self.assertNotIn("TO-FILL", text)
        self.assertNotIn("NOT WHOLE", text)
        s = self.steps("plan", "--context-ten", TEN)
        became = {"s3-units": ["s3-units"], "s3-roster": ["s3-roster"], "s4-language": ["s4-language"],
                  "s5-windows-06b": ["s5-windows-06b"], "s5-windows-17b": ["s5-windows-17b"],
                  "probe-cut-b0": ["probe-cut50-b0", "probe-cut75-b0"], "probe-nospeech-b0": ["probe-noise-b0"], "probe-short-b0": [],
                  "probe-cut-s3": ["probe-cut50-s3-units", "probe-cut75-s3-units", "probe-cut50-s3-roster", "probe-cut75-s3-roster"],
                  "probe-nospeech-s3": ["probe-noise-s3-roster"], "s3-units-a0": ["s3-units-a0"],
                  "probe-cut-a0": ["probe-cut50-a0", "probe-cut75-a0"], "probe-nospeech-a0": ["probe-noise-a0"], "probe-short-a0": []}
        self.assertEqual(sorted(became), sorted(ONCE_TO_FILL))
        after_a0 = text.index("\na0-s3 ")
        for name, steps in became.items():
            for step in steps:
                self.assertTrue(serves(s[step]), step)
                self.assertEqual(text.index("\n%s " % step) > after_a0, name.endswith("-a0"), step)   # what needs A0's checkpoint is after it
            said = [line for line in text.splitlines() if line.startswith("# %s: " % name)]
            self.assertEqual(len(said), 1, name)                        # each is named once, with what it became
            self.assertEqual(text.index(said[0]) > after_a0, name.endswith("-a0"), name)
        self.assertLess(text.index("\nprobe-noise-a0 "), text.index("\nm2-s1 "))

    def test_every_step_of_stage_0_serves_an_entry_of_the_template_with_what_that_entry_needs(self):
        entries = {e["name"]: e for e in json.loads((REPO / "infra/aws/engines-stage0.json").read_text())["engines"]}
        s = self.steps("plan", "--context-ten", TEN)
        for name, w in s.items():
            if not serves(w):
                continue
            got = served(w)
            entry = entries.get("STAGE0_NAME-" + got["--engine"]) or entries[got["--engine"]]
            own_model = "STAGE0_MODEL" not in entry["server"]
            self.assertEqual(got["--model"] is None, own_model, name)   # an entry that names its model is given none
            self.assertEqual(got["--context"] is not None, "--context-file" in entry.get("client", []), name)
            self.assertRegex(got["--corpus"], r"^(calls|cut50|cut75|noise)$", name)
        for name in ("s5-windows-06b", "s5-windows-17b"):
            self.assertIn("--encoder-windows", entries[option(s[name], "--engine")]["server"])
        self.assertNotIn("--language", entries["STAGE0_NAME-" + option(s["s4-language"], "--engine")]["server"])   # S4: not forced

    def test_what_fails_in_stage_0_costs_itself_and_what_is_read_against_it_and_nothing_else(self):
        s = self.steps("plan", "--context-ten", TEN)
        stage0 = self.STAGE_0 + self.AFTER_A0
        self.assertEqual([n for n in stage0 if "--optional" not in s[n]], ["b0-1", "b0-2"])
        needs = {n: option(s[n], "--needs") for n in stage0 if "--needs" in s[n]}
        self.assertEqual(needs, {"s5-windows-06b": "s1-stock-06b", "s5-windows-17b": "s2-stock-17b",     # S5 is read against S1 and S2
                                 "probe-cut50-s3-units": "s3-units", "probe-cut75-s3-units": "s3-units",
                                 "probe-cut50-s3-roster": "s3-roster", "probe-cut75-s3-roster": "s3-roster",
                                 "probe-noise-s3-roster": "s3-roster",
                                 **{n: "a0-s1" for n in self.AFTER_A0}})
        for n in stage0:                                                # the 1.7B model's training gate decides M2 alone
            self.assertNotEqual(needs.get(n), "gates-m2", n)
            self.assertNotIn("--takes", s[n], n)
        self.assertEqual([n for n, w in s.items() if "--needs" in w and option(w, "--needs") == "gates-m2"], ["m2-s1"])

    def test_s3_gives_each_call_its_own_words_and_once_the_whole_roster(self):
        s = self.steps("plan", "--context-ten", "context/first-due-v2.json", "--context-roster", "context/roster-words.json")
        self.assertEqual(served(s["s3-units"]), {"--engine": "context-ten", "--model": P25, "--corpus": "calls",
                                                 "--context": "context/first-due-v2.json"})
        self.assertEqual(served(s["s3-roster"]), {"--engine": "context-roster", "--model": P25, "--corpus": "calls",
                                                  "--context": "context/roster-words.json"})
        self.assertEqual(served(s["s3-units-a0"]), dict(served(s["s3-units"]), **{"--model": A0_CHECKPOINT}))
        for cut in ("cut50", "cut75"):                                  # R9: the first two probes again with the context in place
            self.assertEqual(served(s["probe-%s-s3-units" % cut]), dict(served(s["s3-units"]), **{"--corpus": cut}))
            self.assertEqual(served(s["probe-%s-s3-roster" % cut]), dict(served(s["s3-roster"]), **{"--corpus": cut}))
        self.assertEqual(served(s["probe-noise-s3-roster"]), dict(served(s["s3-roster"]), **{"--corpus": "noise"}))
        self.assertEqual(option(self.steps()["s3-roster"], "--context"), "context/roster.json")       # where it is unless stated

    def test_without_the_ten_unit_file_its_steps_are_comment_lines_that_say_what_is_missing_and_the_rest_runs(self):
        # the file is made by `bakeoff.probes context ten` (Frank, 2026-12-18), never by the plan
        s, text = self.steps(), self.text()
        for name in self.NEED_TEN:
            self.assertNotIn(name, s)
            line = next(l for l in text.splitlines() if l.startswith("#") and (" %s --optional " % name) in l)
            self.assertIn("--engine context-ten", line)
            self.assertIn("--context CONTEXT-TEN", line)
        missing = [l for l in text.splitlines()[:12] if "--context-ten" in l]
        self.assertEqual(len(missing), 1, text.splitlines()[:12])       # said at the top, with the steps it leaves out
        for name in self.NEED_TEN:
            self.assertIn(name, missing[0])
        self.assertIn("`bakeoff.probes context ten` makes it", missing[0])
        self.assertIn("s3-roster", s)                                   # the control and every other step still run
        self.assertEqual(len(s), 34)
        self.assertEqual(len(self.steps("plan", "--context-ten", TEN)), 38)
        self.assertEqual([l for l in self.text("plan", "--context-ten", TEN).splitlines()[:12] if "--context-ten" in l], [])

    GIVEN = "context/ten-given.json"
    WITH_GIVEN = ["s3-given", "probe-cut50-s3-given", "probe-cut75-s3-given", "s3-given-a0"]

    def test_a_second_ten_unit_file_is_a_second_arm_of_s3_served_as_the_first_is(self):
        # Frank, 2026-12-18: two arms. The first reads each call's box area from a transcript; in the second a
        # box was given for the calls that have one (`context ten --boxes`), which says what knowing it is worth.
        s = self.steps("plan", "--context-ten", TEN, "--context-given", self.GIVEN)
        for name in self.WITH_GIVEN:
            first = s[name.replace("given", "units")]
            self.assertEqual(served(s[name]), dict(served(first), **{"--context": self.GIVEN}), name)
            self.assertIn("--optional", s[name])
        for cut in ("cut50", "cut75"):
            self.assertEqual(option(s["probe-%s-s3-given" % cut], "--needs"), "s3-given")
        self.assertEqual(option(s["s3-given-a0"], "--needs"), "a0-s1")
        self.assertNotIn("--needs", s["s3-given"])                       # it does not wait on the first arm
        names = list(s)
        for name in self.WITH_GIVEN:                                    # each right after the first arm's own step
            self.assertEqual(names[names.index(name) - 1], name.replace("given", "units"), name)
        self.assertEqual(len(s), 42)

    def test_without_a_second_file_the_plan_is_as_it_was_and_says_nothing_of_one(self):
        text = self.text("plan", "--context-ten", TEN)
        self.assertEqual(len(self.steps("plan", "--context-ten", TEN)), 38)
        self.assertNotIn("s3-given", text)
        self.assertNotIn("--boxes", text)

    def test_the_second_arm_is_read_against_the_first_so_it_needs_the_first(self):
        p = self.tool("plan", "--run", RUN, "--stats", str(self.stats), "--context-given", self.GIVEN)
        self.assertEqual((p.returncode, p.stdout), (2, ""))
        self.assertIn("--context-ten", p.stderr)
        same = self.tool("plan", "--run", RUN, "--stats", str(self.stats), "--context-ten", TEN, "--context-given", TEN)
        self.assertEqual((same.returncode, same.stdout), (2, ""))       # one file twice is one arm run twice
        bad = self.tool("plan", "--run", RUN, "--stats", str(self.stats), "--context-ten", TEN, "--context-given", "../x.json")
        self.assertEqual(bad.returncode, 2)

    def test_the_second_file_is_made_and_checked_before_the_launch_and_its_runs_are_read_and_scored(self):
        text = self.text("plan", "--context-ten", TEN, "--context-given", self.GIVEN)
        before = text.split("\ngates-ref ")[0]
        manifest = "--manifest corpus/label/datasets/%s-a0/dev.manifest.json" % RUN
        self.assertIn("uv run python -m bakeoff.probes context ten --labels corpus/label %s --engine ENGINE --box-areas "
                      "BOX-AREAS --boxes BOXES --form FORM --out corpus/label/%s" % (manifest, self.GIVEN), before)
        self.assertIn("python3 -m bakeoff.probes context check corpus/label/%s %s --at-most 10" % (self.GIVEN, manifest), before)
        readings = self.commands("bakeoff.probes read", "--context-ten", TEN, "--context-given", self.GIVEN)
        for name in ("probe-cut50-s3-given", "probe-cut75-s3-given"):
            self.assertEqual(len([r for r in readings if r.startswith("python3 -m bakeoff.probes read cut ")
                                  and ("%s/%s/transcripts" % (FOLDER, name)) in r]), 1, name)
        self.assertEqual(len([r for r in readings if "read no-speech" in r and "/s3-given/transcripts" in r]), 1)
        score = text.splitlines()[-1]
        for name in ("s3-units", "s3-given", "s3-units-a0", "s3-given-a0"):
            self.assertIn("--system %s=%s/%s/transcripts" % (name, FOLDER, name), score)

    def test_the_estimate_counts_the_second_arms_steps(self):
        minutes = lambda *more: int(re.search(r"about (\d+) minutes", self.text("plan", *more).splitlines()[0]).group(1))
        m = module()
        added = 2 * m.serve_minutes(DEV_CALLS) + m.serve_minutes(DEV_CALLS, share=0.5) + m.serve_minutes(DEV_CALLS, share=0.75)
        self.assertAlmostEqual(minutes("--context-ten", TEN, "--context-given", self.GIVEN) - minutes("--context-ten", TEN),
                               added, delta=1)

    def test_a_noise_clip_gets_no_words_from_the_ten_unit_file_until_someone_decides_what_it_gets(self):
        for more in ((), ("--context-ten", TEN)):
            s, text = self.steps("plan", *more), self.text("plan", *more)
            self.assertNotIn("probe-noise-s3-units", s)
            line = next(l for l in text.splitlines() if l.startswith("#") and "probe-noise-s3-units" in l)
            self.assertIn("not decided", line)

    def test_a_context_path_the_job_would_refuse_is_refused_here(self):
        for bad in ("../ten.json", "/home/x/ten.json", "context/ten.txt", "context/te n.json", ""):
            for which in ("--context-ten", "--context-roster"):
                p = self.tool("plan", "--run", RUN, "--stats", str(self.stats), which, bad)
                self.assertEqual((p.returncode, p.stdout), (2, ""), (which, bad))

    def test_the_probes_that_only_read_a_run_are_commands_for_the_pi_and_never_steps(self):
        s, text = self.steps("plan", "--context-ten", TEN), self.text("plan", "--context-ten", TEN)
        manifest = "--manifest corpus/label/datasets/%s-a0/dev.manifest.json" % RUN
        readings = {     # (the item, the reading, the run it reads): ADR 0015 section 4, "The probes"
            ("probe-nospeech-b0", "no-speech", "b0-1"), ("probe-short-b0", "short-speech", "b0-1"), ("probe-units-b0", "wrong-units", "b0-1"),
            ("probe-nospeech-a0", "no-speech", "a0-s1"), ("probe-short-a0", "short-speech", "a0-s1"),
            ("probe-units-a0", "wrong-units", "a0-s1"),
            ("probe-nospeech-s3", "no-speech", "s3-units"), ("probe-nospeech-s3", "no-speech", "s3-roster"),
            ("s4-language", "no-speech", "s4-language"), ("s4-language", "short-speech", "s4-language")}
        for item, kind, run in readings:
            if item != run:
                self.assertNotIn(item, s)                               # no engine run: the transcripts are already there
            found = [c for c in self.commands("probes read %s " % kind, "--context-ten", TEN)
                     if "--run %s/%s/transcripts" % (FOLDER, run) in c]
            self.assertEqual(len(found), 1, (item, kind, run, found))
            self.assertIn("--labels corpus/label %s " % manifest, found[0])
            self.assertTrue(found[0].startswith("uv run python -m bakeoff.probes" if kind == "wrong-units" else "python3 -m bakeoff.probes"))
            self.assertIn("--json %s/" % FOLDER, found[0])
            self.assertIn(run, s)                                       # the run it reads is a step of this plan
            self.assertLess(text.index("\n%s " % run), text.index(found[0]))
        for name in ("probe-nospeech-b0", "probe-short-b0", "probe-units-b0"):
            said = next(l for l in text.splitlines() if l.startswith("# %s: " % name))
            self.assertIn("no engine run", said)

    def test_each_probe_that_ran_on_a_side_corpus_is_read_with_that_corpus(self):
        with_ten = ("--context-ten", TEN)
        s = self.steps("plan", *with_ten)
        cuts = [n for n, w in s.items() if serves(w) and served(w)["--corpus"].startswith("cut")]
        self.assertEqual(len(cuts), 8)
        for name in cuts:
            (read,) = [c for c in self.commands("probes read cut ", *with_ten) if "--run %s/%s/transcripts" % (FOLDER, name) in c]
            self.assertIn("--labels corpus/label --side %s/%s " % (FOLDER, name), read)       # the cut corpus's manifest came back there
        noise = [n for n, w in s.items() if serves(w) and served(w)["--corpus"] == "noise"]
        self.assertEqual(noise, ["probe-noise-b0", "probe-noise-s3-roster", "probe-noise-a0"])
        for name in noise:
            (read,) = [c for c in self.commands("probes read no-speech --every-clip", *with_ten) if "/%s/transcripts" % name in c]
            self.assertIn("--manifest %s/%s/manifest.json " % (FOLDER, name), read)

    def test_every_reading_and_context_command_in_the_plan_is_one_the_probes_tool_takes(self):
        lines = [c for c in self.commands("-m bakeoff.probes ", "--context-ten", TEN)]
        self.assertGreater(len(lines), 20)
        seen = set()
        here = os.getcwd()
        self.addCleanup(os.chdir, here)
        os.chdir(self.root)                                             # the paths are the Pi's: nothing of them is here
        for line in lines:
            words = shlex.split(line)
            argv = words[words.index("bakeoff.probes") + 1:]
            seen.add(" ".join(argv[:2]))
            argv = [w if w != "FORM" else "words" for w in argv]        # the form is the reader's to state
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                try:
                    code = probes.main(argv)
                except SystemExit:
                    self.fail("the probes tool does not take: %s" % line)
            if argv[:2] == ["context", "roster"] and code == 0:         # where the matching code is installed it is made
                self.assertTrue((self.root / "corpus/label/context/roster.json").is_file())
                continue
            self.assertEqual(code, 2, line)                             # taken, then refused for want of the files
            self.assertRegex(err.getvalue(), r"cannot read|no manifest|needs the matching code|is not a|No such file", line)
        self.assertEqual(seen, {"read cut", "read no-speech", "read short-speech", "read wrong-units", "context roster", "context ten",
                                "context check"})

    def test_the_context_files_are_made_and_checked_on_the_pi_before_the_launch(self):
        before = self.text("plan", "--context-ten", TEN).split("\ngates-ref ")[0]
        self.assertIn("uv run python -m bakeoff.probes context roster --form FORM --out corpus/label/context/roster.json", before)
        manifest = "--manifest corpus/label/datasets/%s-a0/dev.manifest.json" % RUN
        self.assertIn("python3 -m bakeoff.probes context check corpus/label/context/roster.json %s" % manifest, before)
        self.assertIn("python3 -m bakeoff.probes context check corpus/label/%s %s --at-most 10" % (TEN, manifest), before)
        self.assertIn("uv run python -m bakeoff.probes context ten --labels corpus/label %s --engine ENGINE --box-areas "
                      "BOX-AREAS --form FORM --out corpus/label/%s" % (manifest, TEN), before)    # made as the control is, once
        self.assertNotIn("context ten --labels", self.text().split("\ngates-ref ")[0])          # named, but no command to run
        self.assertNotIn("--at-most", self.text().split("\ngates-ref ")[0])                # no ten-unit file, nothing of it to check

    def test_the_arms_adr_0015_left_out_are_gone(self):
        s = self.steps()
        for name, w in s.items():
            self.assertNotRegex(name, r"^(ref|base|frozen|bf16|lr5e-6|steps150|steps600|half|quarter)-|-f\d{4}", name)
            if serves(w):                                               # nothing trained: none of a recipe's options
                continue
            if "--gates-only" in w or option(w, "--steps") != "1":      # whatever trains, and each gate
                self.assertEqual((option(w, "--freeze"), option(w, "--weights")), ("none", "fp32"), name)
            if "--gates-only" not in w:
                self.assertEqual(option(w, "--lr"), "2e-5", name)
        self.assertEqual({option(w, "--build").rsplit("-", 1)[1] for w in s.values()}, {"a0", "l1", "l2", "l3", "ls"})
        self.assertNotIn("--fold-day", self.tool("builds", "--run", RUN).stdout)
        self.assertEqual(self.tool("plan", "--run", RUN, "--stats", str(self.stats), "--fold", "2026-12-04").returncode, 2)
        self.assertEqual(self.tool("builds", "--run", RUN, "--fold", "2026-12-04").returncode, 2)

    # The estimate, by hand, for DEV_CALLS calls. Measured on 2026-12-15 with 49 calls: 1.5 minutes to load a 0.6B
    # checkpoint and transcribe them, 3 for the one-step baseline. Guessed: 0.5 of the 1.5 is the load (1.0 for the
    # 1.7B model, at twice the time a call), 0.5 around a step, a cut call takes its share of a whole one.
    CALL = (1.5 - 0.5) / 49
    SMALL = 0.5 + 0.5 + DEV_CALLS * CALL                       # a 0.6B model over the dev calls
    LARGE = 0.5 + 1.0 + DEV_CALLS * CALL * 2
    CUTS = (0.5 + 0.5 + DEV_CALLS * CALL * 0.5) + (0.5 + 0.5 + DEV_CALLS * CALL * 0.75)
    NOISE = 0.5 + 0.5 + 12 * CALL
    SAVED = 3 + (DEV_CALLS - 49) * CALL
    # without the ten-unit file, 16 steps: b0-1, b0-2, b0-plain, S1, s3-roster, S4 and S5 on the 0.6B model; b0-saved; S2 and
    # S5 on the 1.7B model; the two cuts on B0 and with the roster; the noise clips on B0 and with the roster
    STAGE_0_MIN = 7 * SMALL + SAVED + 2 * LARGE + 2 * CUTS + 2 * NOISE
    TEN_MIN = SMALL + CUTS                                                  # s3-units and its two cut probes
    A0_MIN = SMALL + CUTS + NOISE                                                   # and s3-units-a0 with the file
    STAGE_1_MIN = (3 * 300 + 66 + 402 + 336 + 2 * 300 + 300 + 564 + 300) * 4.5 / 300 + 11 * 2     # lg, ls and a1 are 300 steps each

    def test_the_estimate_is_at_the_top_by_stage_with_its_cost(self):
        head = self.text().splitlines()
        # 12 + 2 x 6; stage 0 by its steps; eleven runs at 4.5 minutes per 300 steps, 2 minutes around each; M2's 30
        total = 24 + self.STAGE_0_MIN + self.STAGE_1_MIN + self.A0_MIN + 30
        self.assertEqual((round(self.STAGE_0_MIN), round(self.A0_MIN), round(total)), (66, 12, 205))
        self.assertRegex(head[0], r"^# mcfrs-asr-3, ADR 0015 section 4: 34 steps for one g6e.xlarge session, about 205 minutes")
        self.assertIn("2026-12-15", head[0])
        self.assertIn("setup and gates 24", head[1])
        self.assertIn("stage 1 without M2 74", head[1])
        self.assertIn("what is repeated on A0 12", head[1])               # a0-s1 served again, the cuts and the noise
        self.assertIn("M2 30", head[1])
        self.assertIn("$%.2f at $1.861 an hour" % (total / 60 * 1.861), head[2])
        self.assertIn("Frank", head[2])
        longer = self.text("plan", "--m2-min", "45").splitlines()
        self.assertIn("about 220 minutes", longer[0])

    def test_stage_0_is_the_sum_of_its_steps_beside_the_adrs_45_and_says_what_is_measured_and_what_is_guessed(self):
        head = self.text().splitlines()
        self.assertIn("stage 0 66 by its steps, against the 45 ADR 0015 gives all of it", head[1])       # well over, and said
        said = "\n".join(l for l in head[:14] if l.startswith("#"))
        for piece in ("measured", "guess", "1.5 minutes", "49 calls", "1.7B"):
            self.assertIn(piece, said)
        by_step = next(l for l in head[:14] if "b0-1 " in l and "s2-stock-17b " in l)
        minutes = dict(re.findall(r"([a-z0-9-]+) (\d+\.\d)", by_step))
        s = self.steps()
        self.assertEqual(sorted(minutes), sorted(n for n in s if n in Plan.STAGE_0 + Plan.AFTER_A0 or n == "b0-saved"))
        self.assertEqual(minutes["b0-1"], "%.1f" % self.SMALL)
        self.assertEqual(minutes["s2-stock-17b"], "%.1f" % self.LARGE)
        self.assertEqual(minutes["probe-noise-b0"], "%.1f" % self.NOISE)
        self.assertEqual(minutes["b0-saved"], "%.1f" % self.SAVED)
        self.assertAlmostEqual(sum(float(m) for n, m in minutes.items() if n in Plan.STAGE_0), self.STAGE_0_MIN, delta=0.5)
        with_ten = self.text("plan", "--context-ten", TEN).splitlines()
        self.assertIn("stage 0 %d by its steps" % round(self.STAGE_0_MIN + self.TEN_MIN), with_ten[1])
        self.assertIn("what is repeated on A0 %d" % round(self.A0_MIN + self.SMALL), with_ten[1])
        self.assertRegex(with_ten[0], "38 steps .* about %d minutes" % round(
            24 + self.STAGE_0_MIN + self.TEN_MIN + self.STAGE_1_MIN + self.A0_MIN + self.SMALL + 30))

    def test_the_estimate_grows_with_the_calls_a_build_scores(self):
        for arm in LINES:
            more = stats(arm)
            more["splits"]["dev"]["calls_to_score"] = 2 * DEV_CALLS
            self.write(arm, more)
        head = self.text().splitlines()
        twice = self.STAGE_0_MIN + DEV_CALLS * self.CALL * (7 + 1 + 2 * 2 + 2 * 1.25)     # every step's calls, not its load
        self.assertIn("stage 0 %d by its steps" % round(twice), head[1])

    def test_the_noise_clips_counted_are_the_ones_the_probes_tool_makes(self):
        self.assertEqual(module().NOISE_CLIPS, len(probes.NOISE_KINDS) * len(probes.NOISE_SECONDS))
        self.assertEqual(module().CUTS, (50, 75))                       # "audio cut at half and at three quarters"

    def test_it_says_the_timings_were_taken_with_fewer_calls_to_score(self):
        # the rehearsal scored 49 calls after each run; one build of every dev day scores more, and that takes longer
        for text in (self.text(), self.text("stage2", "--arm", "l1")):
            low = next(line for line in text.splitlines()[:5] if "to score" in line)
            self.assertIn("160 dev calls to score", low)
            self.assertIn("49", low)
            self.assertIn("low", low)

    def test_the_head_states_each_builds_lines_and_each_arms_passes(self):
        text = self.text()
        for piece in ("a0 %s-a0 1800 lines" % RUN, "l1 %s-l1 400 lines" % RUN, "l2 %s-l2 2400 lines (600 drafts that failed" % RUN,
                      "300 steps of 8 on 1800 lines, 1.33 passes", "l1 66 steps, 1.32", "t1 564 steps, 2.51"):
            self.assertIn(piece, text)

    def test_it_ends_with_one_scoring_command_for_every_arm_and_baseline(self):
        text = self.text()
        score = [line for line in text.splitlines() if "mcfrs_transcribe.score" in line][-1]
        self.assertTrue(score.startswith("#"))
        self.assertEqual(text.splitlines()[-1], score)
        for piece in ("--corpus corpus/label", "--splits config/splits.json", "--days dev",
                      "--json corpus/label/train-runs/%s/score.json" % RUN):
            self.assertIn(piece, score)
        systems = re.findall(r"--system (\S+)", score)
        # every run that transcribed the dev calls whole: a cut or a noise corpus has no gold to be scored against
        runs = [name for name, w in self.steps().items() if "--gates-only" not in w
                and not (serves(w) and served(w)["--corpus"] != "calls")]
        self.assertEqual(len(runs), 34 - 2 - 9)                         # less the gates; the six cuts and three noise runs
        self.assertEqual(systems[0], "a0-s1=corpus/label/train-runs/%s/a0-s1/transcripts" % RUN)    # the one all are compared with
        self.assertEqual(sorted(systems), sorted("%s=corpus/label/train-runs/%s/%s/transcripts" % (n, RUN, n) for n in runs))
        self.assertNotIn("probe-", score)

    def test_s5_is_measured_and_decides_nothing_about_how_this_session_trains(self):
        # Frank, 2026-12-21: no implicit decision through the order of the steps. Nothing trains with the encoder's
        # windows, so the plan says outright that M1 and M2 train without them whatever S5 shows.
        text = self.text()
        said = next(line for line in text.splitlines() if line.startswith("# S5 is measured here"))
        for piece in ("deferred", "M1 and M2 train with full attention whatever S5 shows", "ADR 0015"):
            self.assertIn(piece, said)
        self.assertNotIn("decided before stage 1 starts", text)
        self.assertLess(text.index(said), text.index("\na0-s1 "))

    def test_the_trained_reference_is_served_a_second_time_right_after_it_is_trained(self):
        # Frank, 2026-12-21: an identical checkpoint transcribed again under identical conditions comes before
        # any other arm, so the cap cuts an arm sooner than this control (ADR 0016, Q4).
        s = self.steps()
        names = list(s)
        self.assertEqual(names[names.index("a0-s1") + 1], "a0-s1-again")
        again = s["a0-s1-again"]
        self.assertEqual(served(again), {"--engine": "run1", "--model": A0_CHECKPOINT, "--corpus": "calls", "--context": None})
        self.assertEqual(option(again, "--needs"), "a0-s1")
        self.assertIn("--optional", again)
        text = self.text()
        self.assertIn("diff -rq -x out -x results.json %s/a0-s1/transcripts %s/a0-s1-again/transcripts" % (FOLDER, FOLDER), text)

    def test_it_says_the_stop_the_driver_does_not_check(self):
        text = self.text()
        stop = next(line for line in text.splitlines() if "--system b0-1=" in line and "a0-s1" not in line)
        self.assertTrue(stop.startswith("#"))
        self.assertIn("--system b0-2=corpus/label/train-runs/%s/b0-2/transcripts" % RUN, stop)
        self.assertIn("more than 1 point", text)
        self.assertLess(text.index(stop), text.index("\na0-s1 "))


class Refused(PlanCase):
    def refused(self, *more, what="plan"):
        p = self.tool(what, "--run", RUN, "--stats", str(self.stats), *more)
        self.assertEqual((p.returncode, p.stdout), (1, ""), p.stderr)
        return p.stderr

    def test_a_build_that_is_not_there(self):
        (self.stats / (RUN + "-l2") / "stats.json").unlink()
        self.assertIn(RUN + "-l2", self.refused())
        self.assertIn("builds", self.refused())                         # it says how the builds are made

    def test_a_build_made_with_other_options_than_its_arms(self):
        for arm, change in (("l1", {"silver": True}), ("a0", {"short_empties": True}), ("l2", {"failed_drafts": False}),
                            ("l3", {"short_empties": False}), ("a0", {"gold_repeat": 2}), ("l2", {"train_share": 0.5}),
                            ("l3", {"max_train_seconds": 30})):
            self.write(arm, stats(arm, **change))
            self.assertIn("%s-%s" % (RUN, arm), self.refused(), (arm, change))
            self.write(arm, stats(arm))

    def test_the_silver_only_build_must_leave_the_gold_out_and_hold_the_references_silver(self):
        self.write("ls", stats("ls", gold=True))
        self.assertIn(RUN + "-ls", self.refused())
        without = stats("ls")
        del without["options"]["gold"]
        self.write("ls", without)
        self.assertIn("gold", self.refused())
        self.write("ls", stats("ls", 1399))                              # a call that was silver in the reference is not here
        said = self.refused()
        self.assertIn(RUN + "-ls", said)
        self.assertIn("snapshot", said)

    def test_a_build_from_before_the_gold_option_is_one_with_gold_and_a_reference_without_gold_is_refused(self):
        for arm in ("a0", "l1", "l2", "l3"):                             # the four made on 2026-12-21, before the option
            old = stats(arm)
            del old["options"]["gold"]
            self.write(arm, old)
        self.text()
        self.write("a0", stats("a0", gold=False))
        self.assertIn(RUN + "-a0", self.refused())

    def test_stats_from_before_the_option_existed(self):
        old = stats("a0")
        del old["options"]["failed_drafts"]
        self.write("a0", old)
        self.assertIn("failed_drafts", self.refused())

    def test_builds_that_are_not_of_one_snapshot(self):
        other = stats("l2")
        other["sha256"]["dev.manifest.json"] = "a call corrected in between"
        self.write("l2", other)
        self.assertIn("dev.manifest.json", self.refused())
        self.write("l2", stats("l2", days={"test": DAYS["test"], "dev": ["2026-12-04"]}))
        self.assertIn("days", self.refused())

    def test_an_arm_whose_build_does_not_differ_from_the_references_as_it_should(self):
        for arm, lines in (("l1", 1800), ("l1", 1900), ("l2", 1800), ("l2", 1700), ("l3", 1800), ("l3", 1500)):
            self.write(arm, stats(arm, lines))
            self.assertIn(arm, self.refused(), (arm, lines))
            self.write(arm, stats(arm))

    def test_a_build_with_nothing_to_score_or_to_train_on(self):
        nothing = stats("a0")
        nothing["splits"]["dev"]["calls_to_score"] = 0
        self.write("a0", nothing)
        self.assertIn("score", self.refused())

    def test_a_run_name_train_run_would_not_take(self):
        self.assertEqual(self.tool("plan", "--run", "asr 3", "--stats", str(self.stats)).returncode, 2)
        self.assertEqual(self.tool("builds", "--run", "label-9").returncode, 2)

    def test_an_estimate_for_m2_that_is_not_minutes(self):
        self.assertEqual(self.tool("plan", "--run", RUN, "--stats", str(self.stats), "--m2-min", "soon").returncode, 2)
        self.assertEqual(self.tool("plan", "--run", RUN, "--stats", str(self.stats), "--m2-min", "0").returncode, 2)


class Stage2(PlanCase):
    """Seeds 2 and 3 for at most two arms, named once stage 1 is read: a list made later."""

    def test_seeds_2_and_3_of_the_named_arms_as_their_seed_1_ran(self):
        first, later = self.steps(), self.steps("stage2", "--arm", "l2", "--arm", "t1")
        self.assertEqual([n for n in later if n[:2] in ("l2", "t1")], ["l2-s2", "l2-s3", "t1-s2", "t1-s3"])
        for name in ("l2-s2", "l2-s3", "t1-s2", "t1-s3"):
            self.assertEqual(settings(later[name]), dict(settings(first[name[:2] + "-s1"]), **{"--seed": name[-1]}), name)

    def test_the_sessions_own_gate_and_baseline_come_first(self):
        later = self.steps("stage2", "--arm", "l1")
        self.assertEqual(list(later), ["gates-ref-2", "b0-3", "l1-s2", "l1-s3"])
        self.assertEqual(later["b0-3"], self.steps()["b0-1"])           # served as b0-1 was, or the sessions cannot be compared
        self.assertTrue(serves(later["b0-3"]))
        self.assertEqual(later["gates-ref-2"], self.steps()["gates-ref"])

    def test_no_step_has_a_name_the_first_session_used(self):
        # train-job.sh refuses a step whose folder the Pi already holds for this run
        for arms in (["l1", "t1"], ["m2", "m1"]):
            later = self.steps("stage2", *[x for a in arms for x in ("--arm", a)])
            self.assertEqual(set(later) & set(self.steps()), set(), arms)

    def test_m2_brings_its_gate_and_still_needs_it(self):
        later = self.steps("stage2", "--arm", "m2", "--arm", "m1")
        self.assertEqual(list(later), ["gates-ref-2", "gates-m2-2", "b0-3", "m2-s2", "m2-s3", "m1-s2", "m1-s3"])
        self.assertIn("--optional", later["gates-m2-2"])
        for name in ("m2-s2", "m2-s3"):
            self.assertEqual((option(later[name], "--needs"), option(later[name], "--takes")), ("gates-m2-2", "30"))

    def test_the_estimate_and_the_scoring_command_are_its_own(self):
        text = self.text("stage2", "--arm", "l2", "--arm", "t1")
        # setup 12, a gate 6, the starting model served over the dev calls (Plan.SMALL, about 4), two runs of 402 steps
        # and two of 564, 2 minutes around each
        minutes = 12 + 6 + Plan.SMALL + 2 * (402 * 4.5 / 300 + 2) + 2 * (564 * 4.5 / 300 + 2)
        self.assertEqual(round(minutes), 59)
        self.assertRegex(text.splitlines()[0], r"^# mcfrs-asr-3, stage 2 .*: 6 steps .* about 59 minutes ")
        score = text.splitlines()[-1]
        self.assertIn("mcfrs_transcribe.score", score)
        systems = [s.split("=")[0] for s in re.findall(r"--system (\S+)", score)]
        self.assertEqual(systems[0], "a0")
        self.assertEqual(sorted(systems), ["a0", "b0-1", "b0-2", "b0-3", "l2", "t1"])     # the baselines of both sessions
        for arm in ("a0", "l2", "t1"):                                  # three seeds under one name, stage 1's with them
            self.assertIn("--system %s=%s" % (arm, ",".join("corpus/label/train-runs/%s/%s-s%d/transcripts" % (RUN, arm, n)
                                                               for n in (1, 2, 3))), score)
        self.assertNotIn("TO-FILL", text)

    def test_more_than_two_arms_the_reference_or_no_arm_is_refused(self):
        for arms in (["l1", "l2", "m1"], ["a0"], ["l1", "l1"], ["frozen"], []):
            p = self.tool("stage2", "--run", RUN, "--stats", str(self.stats), *[x for a in arms for x in ("--arm", a)])
            self.assertEqual((p.returncode, p.stdout), (2, ""), arms)

    def test_the_first_plan_takes_no_arm(self):
        self.assertEqual(self.tool("plan", "--run", RUN, "--stats", str(self.stats), "--arm", "l1").returncode, 2)


class FirstSession(PlanCase):
    """`first`: a short session before the run, for what only a GPU can show, and the 1.7B
    model's gate at batch 8, 4 and 2 (Frank, 2026-12-18: M2 trains at the largest that fits)."""
    NAMES = ["gates-ref", "b0-1", "b0-2", "b0-plain", "probe-noise-b0", "gates-m2-b8", "gates-m2-b4", "gates-m2-b2"]

    def test_it_is_the_references_gate_b0_twice_the_run_without_scores_the_noise_probe_and_the_ladder(self):
        self.assertEqual(list(self.steps("first")), self.NAMES)

    def test_what_it_shares_with_the_plan_is_written_as_the_plan_writes_it(self):
        first, plan = self.steps("first"), self.steps()
        for name in self.NAMES[:5]:
            self.assertEqual(first[name], plan[name], name)

    def test_only_the_references_gate_and_b0s_pair_stop_it(self):
        for name, w in self.steps("first").items():
            self.assertEqual("--optional" in w, name not in ("gates-ref", "b0-1", "b0-2"), name)

    def test_the_ladder_is_the_1_7b_models_gate_at_batch_8_4_and_2_and_no_rung_waits_on_another(self):
        s = self.steps("first")
        for batch in (8, 4, 2):
            w = s["gates-m2-b%d" % batch]
            self.assertIn("--gates-only", w)
            self.assertEqual({k: option(w, k) for k in ("--build", "--start", "--freeze", "--weights", "--batch")},
                             {"--build": RUN + "-a0", "--start": STOCK_LARGE, "--freeze": "none", "--weights": "fp32",
                              "--batch": str(batch)})
            self.assertNotIn("--needs", w)                               # every rung leaves the memory it reached
        self.assertEqual(list(s)[-3:], ["gates-m2-b8", "gates-m2-b4", "gates-m2-b2"])     # last: nothing waits behind them

    def test_it_says_how_the_ladder_is_read_and_what_m2_then_trains_at(self):
        text = self.text("first")
        for said in ("M2 trains at the largest batch whose gate passed",
                     "--m2-batch 4 --m2-accum 2",                        # 8 lines an optimizer step still
                     "--m2-batch 2 --m2-accum 4",
                     "write it into ADR 0015 before the run",
                     "grep -H 'longest batch' %s/gates-m2-b*/gates.log" % FOLDER,
                     "A rung that failed is the folder whose name ends in .failed",
                     "a run name of its own",                            # the run's own plan has steps of these names
                     "If none passes, M2 is left out"):
            self.assertIn(said, text)

    def test_it_reads_b0s_pair_the_run_without_scores_and_the_noise_clips_as_the_plan_does(self):
        mine = [line for line in self.text("first").splitlines() if line.startswith("#   ")]
        theirs = self.comments()
        for text in ("--system b0-1=", "diff -rq -x out -x results.json %s/b0-1/transcripts %s/b0-plain/transcripts" % (FOLDER, FOLDER),
                     "bakeoff.probes read no-speech --every-clip"):
            found = [line for line in mine if text in line]
            self.assertEqual(len(found), 1, text)
            if text.startswith("--system"):
                self.assertNotIn("a0-s1", found[0])                      # only B0's pair: nothing is trained here
            else:
                self.assertIn(found[0], theirs, text)

    def test_the_estimate_is_at_the_top_with_its_cost_and_says_what_is_guessed(self):
        head = self.text("first").splitlines()[:5]
        self.assertRegex(head[0], r"^# mcfrs-asr-3, a first session before ADR 0015 section 4's run: 8 steps for one g6e.xlarge "
                                  r"session, about \d+ minutes")
        self.assertRegex(head[1], r"about \$\d+\.\d\d at \$1\.861 an hour\. Every launch is Frank's to approve, with a cap above this estimate")
        self.assertIn("guess", " ".join(head))
        m = module()
        minutes = int(re.search(r"about (\d+) minutes", head[0]).group(1))
        serve = m.serve_minutes(DEV_CALLS)
        self.assertEqual(minutes, round(m.SETUP_MIN + m.GATES_MIN + 3 * serve + m.serve_minutes(m.NOISE_CLIPS)
                                        + 3 * m.GATES_MIN * m.SLOWER_LARGE))

    def test_it_needs_the_reference_build_and_no_other(self):
        for arm in ("l1", "l2", "l3"):
            (self.stats / ("%s-%s" % (RUN, arm)) / "stats.json").unlink()
        self.assertEqual(list(self.steps("first")), self.NAMES)
        (self.stats / (RUN + "-a0") / "stats.json").unlink()
        p = self.tool("first", "--run", RUN, "--stats", str(self.stats))
        self.assertEqual(p.returncode, 1)
        self.assertIn("build %s-a0: no readable stats.json" % RUN, p.stderr)

    def test_it_takes_none_of_the_plans_other_options(self):
        for more in (["--m2-batch", "4"], ["--context-ten", TEN], ["--arm", "l1"]):
            self.assertEqual(self.tool("first", "--run", RUN, "--stats", str(self.stats), *more).returncode, 2, more)


class TheDriverAndTheJob(PlanCase):
    """The plan through the two scripts that run it, with a fake ssh: nothing is launched."""

    def setUp(self):
        super().setUp()
        (self.root / "bin").mkdir()
        for name, body in (("ssh", FAKE_SSH), ("fake-job", '#!/bin/bash\necho "$*" >> "$FAKE_JOBS"\necho "=== JOB OK"\n'),
                           ("fake-python", "#!/bin/bash\nexit 0\n"), ("notify", "#!/bin/bash\nexit 0\n"),
                           ("aws", '#!/bin/bash\necho "$*" >> "$FAKE_JOBS.aws"\nexit 1\n')):       # never the real one
            (self.root / "bin" / name).write_text(body)
            (self.root / "bin" / name).chmod(0o755)
        self.jobs = self.root / "jobs.txt"
        self.env = dict(os.environ, PATH="%s:%s" % (self.root / "bin", os.environ["PATH"]), FAKE_LOG=str(self.root / "ssh.jsonl"),
                        FAKE_JOBS=str(self.jobs), TRAIN_JOB=str(self.root / "bin/fake-job"), PYTHON=str(self.root / "bin/fake-python"),
                        TRAIN_RUN_NOTIFY=str(self.root / "bin/notify"), TRAIN_RUN_SSH_PAUSE="0", TRAIN_RUN_PULL_PAUSE="1",
                        STEP_POLL="0")

    def drive(self, plan_text):
        plan = self.root / "run.plan"
        plan.write_text(plan_text)
        if self.jobs.exists():
            self.jobs.unlink()
        p = subprocess.run(["bash", str(REPO / "infra/aws/train-run.sh"), "--id", "i-0abc", "--ip", "203.0.113.9", "--cap-epoch",
                            str(int(time.time()) + 60 * 400), "--run", RUN, "--commit", "abc1234", "--build", RUN + "-a0",
                            "--plan", str(plan), "--out", str(self.root / "out"), "--no-keep"],
                           input="", capture_output=True, text=True, env=self.env, timeout=120)
        return p.returncode, p.stdout + p.stderr, self.jobs.read_text().splitlines() if self.jobs.exists() else []

    def test_the_driver_takes_the_plan_as_written_with_or_without_the_ten_unit_file(self):
        # train-run.sh checks every line before anything runs: exit 2 and no job for a plan it cannot run
        for more in ((), ("--context-ten", TEN)):
            text = self.text("plan", *more)
            self.assertNotIn("TO-FILL", text)
            code, out, jobs = self.drive(text)
            self.assertEqual(code, 0, out)
            self.assertEqual([j.split("--arm ")[1].split()[0] for j in jobs], list(self.steps("plan", *more)), more)
            self.assertNotIn("plan:", out)

    def test_a_line_that_is_no_step_still_stops_the_driver_before_anything_runs(self):
        code, out, jobs = self.drive(self.text() + "TO-FILL s9: a step nobody wrote\n")
        self.assertEqual((code, jobs), (2, []), out)
        self.assertFalse((self.root / "out").exists())

    def test_the_driver_runs_every_step_and_the_job_takes_each_as_written(self):
        steps = self.steps("plan", "--context-ten", TEN)
        code, out, jobs = self.drive(self.text("plan", "--context-ten", TEN))
        self.assertEqual(code, 0, out)
        names = list(steps)
        self.assertEqual([j.split("--arm ")[1].split()[0] for j in jobs], names)
        sums = lambda name: "%s/%s 55 abc" % (RUN, name)
        for name, job in zip(names, jobs):
            for word in ("--optional", "--needs", "--takes"):
                self.assertNotIn(word, job, name)
            log = self.root / ("job-%s.jsonl" % name)
            p = subprocess.run(["bash", str(REPO / "infra/aws/train-job.sh")] + job.split(), input="", capture_output=True, text=True,
                               timeout=60, env=dict(self.env, FAKE_LOG=str(log), FAKE_SUM_PI=sums(name), FAKE_SUM_INSTANCE=sums(name)))
            self.assertEqual(p.returncode, 0, (name, p.stdout[-600:], p.stderr[-300:]))
            self.assertIn("GATES OK" if name.startswith("gates-") else "JOB OK", p.stdout, name)
            cmds = [json.loads(line)["cmd"] for line in log.read_text().splitlines()]
            used = [c for c in cmds if "rehearsal_gates.py" in c or "train_qwen.py" in c]
            served_by = [c for c in cmds if "bakeoff.machine_run" in c]
            if serves(steps[name]):                                     # a model as it is: one server, nothing trained
                self.assertEqual((len(used), len(served_by)), (0, 1), name)
                self.assertIn("infra/aws/engines-stage0.json", served_by[0], name)
                self.assertIn("--engine %s" % (option(steps[name], "--engine") if "--model" not in steps[name]
                                               else "%s-%s" % (name, option(steps[name], "--engine"))), served_by[0], name)
                self.assertEqual("--context" in steps[name], any("bakeoff.probes context check" in c for c in cmds), name)
                self.assertEqual([c for c in cmds if "~/train" in c and "rm -rf" in c], [], name)     # A0's checkpoint stays
            else:
                self.assertEqual(len(used), 1, name)
                self.assertIn("/models/%s " % option(steps[name], "--start"), used[0], name)          # the start it states
                self.assertEqual(len(served_by), 0 if name.startswith("gates-") else 1, name)
        self.assertFalse(pathlib.Path(str(self.jobs) + ".aws").exists())

    def test_the_driver_takes_a_stage_2_plan_as_written(self):
        more = ("stage2", "--arm", "m2", "--arm", "l2", "--m2-batch", "4", "--m2-accum", "2")
        code, out, jobs = self.drive(self.text(*more))
        self.assertEqual(code, 0, out)
        self.assertEqual([j.split("--arm ")[1].split()[0] for j in jobs], list(self.steps(*more)))
        self.assertIn("--batch 4 --accum 2 --steps 300", jobs[3])


if __name__ == "__main__":
    unittest.main()

    def failing(self, *names):
        """A job that fails for the named steps, as train-job.sh does: exit 1."""
        cases = "".join('    *"--arm %s "*) echo "JOB FAILED: it ran out of memory"; exit 1 ;;\n' % name for name in names)
        job = self.root / "bin/failing-job"
        job.write_text('#!/bin/bash\necho "$*" >> "$FAKE_JOBS"\ncase "$* " in\n%s  esac\necho "=== JOB OK"\n' % cases)
        job.chmod(0o755)
        self.env["TRAIN_JOB"] = str(job)

    def test_the_driver_takes_a_plan_with_the_second_arm_of_s3_as_written(self):
        more = ("plan", "--context-ten", TEN, "--context-given", Plan.GIVEN)
        code, out, jobs = self.drive(self.text(*more))
        self.assertEqual(code, 0, out)
        self.assertEqual([j.split("--arm ")[1].split()[0] for j in jobs], list(self.steps(*more)))
        given = [j for j in jobs if "--context %s" % Plan.GIVEN in j]
        self.assertEqual(len(given), 4)

    def test_the_driver_takes_the_first_session_as_written(self):
        code, out, jobs = self.drive(self.text("first"))
        self.assertEqual(code, 0, out)
        self.assertEqual([j.split("--arm ")[1].split()[0] for j in jobs], FirstSession.NAMES)

    def test_every_rung_of_the_ladder_failing_costs_nothing_else_and_the_instance_is_ended(self):
        self.failing("gates-m2-b8", "gates-m2-b4", "gates-m2-b2")
        code, out, jobs = self.drive(self.text("first"))
        self.assertEqual(code, 0, out)
        self.assertEqual([j.split("--arm ")[1].split()[0] for j in jobs], FirstSession.NAMES)       # each rung was still tried
        done = (self.root / "out/DONE").read_text()
        self.assertIn("FINISHED", done)
        self.assertIn("failed and passed over: gates-m2-b8 gates-m2-b4 gates-m2-b2", done)
        self.assertIn("instance ended", done)

    def test_m2_failing_while_it_trains_ends_the_run_as_finished_with_the_instance_ended(self):
        self.failing("m2-s1")
        code, out, jobs = self.drive(self.text())
        self.assertEqual(code, 0, out)
        self.assertEqual(jobs[-1].split("--arm ")[1].split()[0], "m2-s1")
        done = (self.root / "out/DONE").read_text()
        self.assertIn("failed and passed over: m2-s1", done)
        self.assertIn("instance ended", done)

    def test_the_1_7b_models_gate_failing_in_the_run_leaves_m2_out_and_runs_the_rest(self):
        self.failing("gates-m2")
        code, out, jobs = self.drive(self.text())
        self.assertEqual(code, 0, out)
        ran = [j.split("--arm ")[1].split()[0] for j in jobs]
        self.assertEqual(ran, [name for name in self.steps() if name != "m2-s1"])
        self.assertIn("not run: m2-s1 (needs gates-m2)", (self.root / "out/DONE").read_text())
