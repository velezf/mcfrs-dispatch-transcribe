"""infra/aws/recipe_plan.py: the run plan of ADR 0015 section 4 for `mcfrs-asr-3`, as dataset
builds for the Pi and plan files for train-run.sh. It replaced ADR 0013's plan (a fold per
day, eight arms of three seeds); those arms' numbers stay in the ADRs.

The builds' stats here are invented, or come from builds of an invented corpus. Nothing is
launched and no model is loaded: the driver and the job run with a fake `ssh`.
"""
import contextlib
import importlib.util
import io
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import time
import unittest

from bakeoff import cli, corpus, labels
from bakeoff.tests.helpers import add_transmission, utc
from bakeoff.tests.test_run_job import FAKE_SSH

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / "infra/aws/recipe_plan.py"
RUN = "mcfrs-asr-3"
P25, STOCK_SMALL, STOCK_LARGE = "qwen3-asr-p25-0.6b", "qwen3-asr-0.6b", "qwen3-asr-1.7b"
DAYS = {"test": ["2026-12-06", "2026-12-11"], "dev": ["2026-12-04", "2026-12-09"]}
HELD_OUT = ("dev.jsonl", "dev.manifest.json", "test.jsonl", "test.manifest.json", "splits.json")
LINES = {"a0": 1800, "l1": 400, "l2": 2400, "l3": 2000}       # invented: about ADR 0015's "1,800 calls"


def module():
    spec = importlib.util.spec_from_file_location("recipe_plan", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stats(arm, lines=None, **change):
    """What `bakeoff dataset` records for one of the four builds, with invented counts."""
    lines = LINES[arm] if lines is None else lines
    options = {"max_train_seconds": 60, "gold_repeat": 1, "silver": arm != "l1", "failed_drafts": arm == "l2",
               "train_share": 1, "share_draw": 1, "short_empties": arm == "l3"}
    out = {"style": 3, "days": DAYS, "options": options,
           "splits": {"train": {"clips": lines, "lines": lines, "tiers": {"gold": 400, "silver": lines - 400},
                                "checks_failed": 600 if arm == "l2" else 0},
                      "dev": {"clips": 150, "lines": 150, "calls_to_score": 160},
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
        lines = (line.split() for line in self.text(what, *more).splitlines())
        return {w[0]: w[1:] for w in lines if w and w[0] != "#" and not w[0].startswith("TO-FILL")}


def option(words, name):
    return words[words.index(name) + 1]


def settings(words):
    return {k: option(words, k) for k in ("--build", "--start", "--freeze", "--weights", "--lr", "--batch", "--accum",
                                           "--steps", "--save-steps", "--seed")}


def passes(words):
    return int(option(words, "--steps")) * int(option(words, "--batch")) / LINES[option(words, "--build").rsplit("-", 1)[1]]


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
        self.assertEqual(sorted(made), ["%s-%s" % (RUN, arm) for arm in ("a0", "l1", "l2", "l3")])
        flags = {name.rsplit("-", 1)[1]: (a.no_silver, a.failed_drafts, a.short_empties) for name, a in made.items()}
        self.assertEqual(flags, {"a0": (False, False, False),       # the reference: checked silver and gold, short empties out
                                 "l1": (True, False, False),        # gold only
                                 "l2": (False, True, False),        # every draft without a marker, plus gold
                                 "l3": (False, False, True)})       # the reference with the short empties kept (action 6)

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
        self.assertEqual({build: plan.training_lines(s) for build, s in built.items()}, {"a0": 6, "l1": 3, "l2": 8, "l3": 7})
        self.assertEqual(built["l2"]["splits"]["train"]["checks_failed"], 2)
        steps = {arm: plan.recipe(built, arm)["steps"] for arm in ("a0", "l1", "l2", "l3", "m1", "m2")}
        self.assertEqual(steps, {"a0": 300, "l1": 150, "l2": 402, "l3": 348, "m1": 300, "m2": 300})
        with self.assertRaises(plan.PlanError):                         # 2.5 passes over six lines are two steps
            plan.recipe(built, "t1")


class Plan(PlanCase):
    STAGE_1 = ["a0-s1", "l1-s1", "l2-s1", "l3-s1", "m1-s1", "t1-s1", "a0-s2", "a0-s3", "m2-s1"]

    def test_stage_1_is_nine_runs_a0_with_three_seeds_and_six_arms_with_seed_1(self):
        trained = [name for name, w in self.steps().items() if "--gates-only" not in w and option(w, "--steps") != "1"]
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
        for arm, changed in (("l1", "--build"), ("l2", "--build"), ("l3", "--build"), ("m1", "--start"), ("m2", "--start"),
                             ("t1", "--steps")):
            other = settings(s[arm + "-s1"])
            differs = {k for k in ref if ref[k] != other[k]} - {"--steps", "--save-steps"}       # steps follow from passes
            self.assertEqual(differs, {changed} - {"--steps"}, arm)
        self.assertEqual((option(s["m1-s1"], "--start"), option(s["m2-s1"], "--start")), (STOCK_SMALL, STOCK_LARGE))
        for seed in ("2", "3"):
            self.assertEqual(settings(s["a0-s" + seed]), dict(ref, **{"--seed": seed}))

    def test_every_arm_trains_the_references_passes_over_its_own_lines_and_t1_about_two_and_a_half(self):
        s = self.steps()
        whole = passes(s["a0-s1"])
        self.assertAlmostEqual(whole, 4 / 3)
        for arm in ("l1", "l2", "l3", "m1", "m2"):
            self.assertAlmostEqual(passes(s[arm + "-s1"]), whole, delta=0.05, msg=arm)
        self.assertEqual({arm: option(s[arm + "-s1"], "--steps") for arm in ("l1", "l2", "l3", "m1", "m2", "t1")},
                         {"l1": "66", "l2": "402", "l3": "336", "m1": "300", "m2": "300", "t1": "564"})
        self.assertAlmostEqual(passes(s["t1-s1"]), 2.5, delta=0.02)
        for name in self.STAGE_1:
            steps, save = int(option(s[name], "--steps")), int(option(s[name], "--save-steps"))
            self.assertEqual((steps % save, steps // save), (0, 6), name)

    def test_the_gates_come_first_then_stage_0_then_seed_1_of_every_arm_and_m2_last(self):
        names = list(self.steps())
        self.assertEqual(names[:2], ["gates-ref", "gates-m2"])
        self.assertEqual(names[2:6], ["b0-1", "b0-2", "s1-stock-06b", "s2-stock-17b"])
        self.assertEqual(names[6:], self.STAGE_1)

    def test_the_gates_are_the_references_and_the_1_7b_models_own(self):
        s = self.steps()
        for name, start in (("gates-ref", P25), ("gates-m2", STOCK_LARGE)):
            w = s[name]
            self.assertIn("--gates-only", w)
            self.assertEqual({k: option(w, k) for k in ("--build", "--start", "--freeze", "--weights", "--batch")},
                             {"--build": RUN + "-a0", "--start": start, "--freeze": "none", "--weights": "fp32", "--batch": "8"})
        self.assertNotIn("--optional", s["gates-ref"])                  # the session stops if the reference's gate fails
        self.assertIn("--optional", s["gates-m2"])                      # M2's gate failing costs M2 and nothing else

    def test_m2_trains_only_if_the_1_7b_models_gate_passed_and_is_given_its_time(self):
        s = self.steps()
        self.assertEqual([name for name, w in s.items() if "--needs" in w], ["m2-s1"])
        self.assertEqual(option(s["m2-s1"], "--needs"), "gates-m2")
        self.assertEqual(option(s["m2-s1"], "--takes"), "30")           # ADR 0015: "25 to 30, if its gate passes"
        self.assertEqual(option(self.steps("plan", "--m2-min", "45")["m2-s1"], "--takes"), "45")

    def test_m2s_batch_is_the_references_unless_stated_and_its_gate_is_run_at_that_batch(self):
        # ADR 0015 leaves open what happens if the 1.7B model does not fit at batch 8: stated here, never guessed
        s = self.steps("plan", "--m2-batch", "4", "--m2-accum", "2")
        self.assertEqual({k: option(s["m2-s1"], k) for k in ("--batch", "--accum", "--steps", "--save-steps")},
                         {"--batch": "4", "--accum": "2", "--steps": "300", "--save-steps": "50"})    # 8 lines a step still
        self.assertEqual(option(s["gates-m2"], "--batch"), "4")
        self.assertEqual(option(s["gates-ref"], "--batch"), "8")
        self.assertEqual(settings(s["m1-s1"]), settings(self.steps()["m1-s1"]))                       # no other arm moves
        text = self.text("plan", "--m2-batch", "4", "--m2-accum", "2")
        self.assertIn("m2 departs from the recipe held fixed: batch 4, accumulation 2", text)
        self.assertNotIn("departs", self.text())
        alone = self.steps("plan", "--m2-batch", "4")
        self.assertEqual((option(alone["m2-s1"], "--accum"), option(alone["m2-s1"], "--steps")), ("1", "600"))   # the same passes
        for bad in (["--m2-batch", "0"], ["--m2-accum", "two"]):
            self.assertEqual(self.tool("plan", "--run", RUN, "--stats", str(self.stats), *bad).returncode, 2, bad)

    def test_stage_0_transcribes_the_starting_model_twice_and_each_stock_model_once(self):
        s = self.steps()
        for name, start in (("b0-1", P25), ("b0-2", P25), ("s1-stock-06b", STOCK_SMALL)):
            self.assertEqual(dict(settings(s[name])), dict(settings(s["a0-s1"]), **{"--start": start, "--steps": "1",
                                                                                   "--save-steps": "1"}), name)

    def test_the_stock_1_7b_model_is_transcribed_without_waiting_on_m2s_gate(self):
        # stage 0 trains nothing: whether the 1.7B model can be trained at the recipe's batch must not decide S2.
        # One step at rate 0 on one call with bfloat16 weights is the lightest way the job saves a model untouched.
        w = self.steps()["s2-stock-17b"]
        self.assertEqual(settings(w), dict(settings(self.steps()["b0-1"]), **{"--start": STOCK_LARGE, "--weights": "bf16",
                                                                             "--batch": "1"}))
        self.assertIn("--optional", w)                                  # if it fails all the same, it costs S2 alone
        self.assertNotIn("--needs", w)

    def test_a0s_first_checkpoint_stays_on_the_instance_for_what_stage_0_repeats_on_it(self):
        s = self.steps()
        self.assertEqual([name for name, w in s.items() if "--keep-weights" in w], ["a0-s1"])

    def test_what_stage_0_still_lacks_is_named_line_by_line(self):
        lacking = [line.split()[1].rstrip(":") for line in self.text().splitlines() if line.startswith("TO-FILL ")]
        self.assertEqual(lacking, ["s3-units", "s3-roster", "s4-language", "s5-windows-06b", "s5-windows-17b",
                                   "probe-cut-b0", "probe-nospeech-b0", "probe-short-b0", "probe-cut-s3", "probe-nospeech-s3",
                                   "s3-units-a0", "probe-cut-a0", "probe-nospeech-a0", "probe-short-a0"])
        text = self.text()
        after_a0 = text.index("\na0-s3 ")
        for name in lacking:                                            # what needs A0's checkpoint comes after stage 1's A0
            self.assertEqual(text.index("TO-FILL %s:" % name) > after_a0, name.endswith("-a0"), name)
        self.assertLess(text.index("TO-FILL probe-short-a0"), text.index("\nm2-s1 "))
        self.assertIn("NOT WHOLE: 14 lines", text)

    def test_the_arms_adr_0015_left_out_are_gone(self):
        s = self.steps()
        for name, w in s.items():
            self.assertNotRegex(name, r"^(ref|base|frozen|bf16|lr5e-6|steps150|steps600|half|quarter)-|-f\d{4}", name)
            if "--gates-only" in w or option(w, "--steps") != "1":      # whatever trains, and each gate
                self.assertEqual((option(w, "--freeze"), option(w, "--weights")), ("none", "fp32"), name)
            if "--gates-only" not in w:
                self.assertEqual(option(w, "--lr"), "2e-5", name)
        self.assertEqual({option(w, "--build").rsplit("-", 1)[1] for w in s.values()}, {"a0", "l1", "l2", "l3"})
        self.assertNotIn("--fold-day", self.tool("builds", "--run", RUN).stdout)
        self.assertEqual(self.tool("plan", "--run", RUN, "--stats", str(self.stats), "--fold", "2026-12-04").returncode, 2)
        self.assertEqual(self.tool("builds", "--run", RUN, "--fold", "2026-12-04").returncode, 2)

    def test_the_estimate_is_at_the_top_by_stage_with_its_cost(self):
        head = self.text().splitlines()
        # 12 + 2 x 6; the ADR's 45; 2,268 steps in eight runs at 4.5 minutes per 300, 2 minutes around each; M2's 30
        self.assertRegex(head[0], r"^# mcfrs-asr-3, ADR 0015 section 4: 15 steps for one g6e.xlarge session, about 154 minutes ")
        self.assertIn("2026-12-15", head[0])
        self.assertIn("setup and gates 24", head[1])
        self.assertIn("stage 0 45", head[1])
        self.assertIn("stage 1 without M2 55", head[1])
        self.assertIn("M2 30", head[1])
        self.assertIn("$4.76 at $1.861 an hour", head[2])
        self.assertIn("Frank", head[2])
        longer = self.text("plan", "--m2-min", "45").splitlines()
        self.assertIn("about 169 minutes", longer[0])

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
        runs = [name for name, w in self.steps().items() if "--gates-only" not in w]
        self.assertEqual(systems[0], "a0-s1=corpus/label/train-runs/%s/a0-s1/transcripts" % RUN)    # the one all are compared with
        self.assertEqual(sorted(systems), sorted("%s=corpus/label/train-runs/%s/%s/transcripts" % (n, RUN, n) for n in runs))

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
        self.assertEqual(settings(later["b0-3"]), settings(self.steps()["b0-1"]))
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
        # setup 12, a gate 6, a baseline 3, two runs of 402 steps and two of 564, 2 minutes around each
        self.assertRegex(text.splitlines()[0], r"^# mcfrs-asr-3, stage 2 .*: 6 steps .* about 58 minutes ")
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

    def test_the_driver_refuses_the_plan_while_a_line_of_stage_0_is_still_to_fill(self):
        code, out, jobs = self.drive(self.text())
        self.assertEqual((code, jobs), (2, []), out)
        self.assertIn("TO-FILL", out)
        self.assertFalse((self.root / "out").exists())

    def test_with_those_lines_out_the_driver_runs_every_step_and_the_job_takes_each_as_written(self):
        whole = "".join(line + "\n" for line in self.text().splitlines() if not line.startswith("TO-FILL"))
        code, out, jobs = self.drive(whole)
        self.assertEqual(code, 0, out)
        names = list(self.steps())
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
            self.assertEqual(len(used), 1, name)
            self.assertIn("/models/%s " % option(self.steps()[name], "--start"), used[0], name)      # the start it states
        self.assertFalse(pathlib.Path(str(self.jobs) + ".aws").exists())

    def test_the_driver_takes_a_stage_2_plan_as_written(self):
        more = ("stage2", "--arm", "m2", "--arm", "l2", "--m2-batch", "4", "--m2-accum", "2")
        code, out, jobs = self.drive(self.text(*more))
        self.assertEqual(code, 0, out)
        self.assertEqual([j.split("--arm ")[1].split()[0] for j in jobs], list(self.steps(*more)))
        self.assertIn("--batch 4 --accum 2 --steps 300", jobs[3])


if __name__ == "__main__":
    unittest.main()
