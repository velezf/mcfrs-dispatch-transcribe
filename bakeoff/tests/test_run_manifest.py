"""infra/aws/run_manifest.py: one machine-readable record of what a session was set to run (Frank, 2026-12-21)."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / "infra/aws/run_manifest.py"
RUN = "mcfrs-asr-3"
PLAN = """# a comment line
gates-ref --gates-only --build mcfrs-asr-3-a0 --start qwen3-asr-p25-0.6b --freeze none --weights fp32 --batch 8
gates-m2 --optional --gates-only --build mcfrs-asr-3-a0 --start qwen3-asr-1.7b --freeze none --weights fp32 --batch 4 --memory-share 0.9
b0-1 --serve-only --build mcfrs-asr-3-a0 --engine run1 --model qwen3-asr-p25-0.6b --corpus calls
s1-stock-06b --optional --serve-only --build mcfrs-asr-3-a0 --engine s1-qwen3-asr-0.6b --corpus calls
s3-units --optional --serve-only --build mcfrs-asr-3-a0 --engine context-ten --model qwen3-asr-p25-0.6b --corpus calls --context context/ten.json
a0-s1 --keep-weights --build mcfrs-asr-3-a0 --start qwen3-asr-p25-0.6b --freeze none --weights fp32 --lr 2e-5 --batch 8 --accum 1 --steps 300 --save-steps 50 --seed 1
a0-s1-again --optional --needs a0-s1 --serve-only --build mcfrs-asr-3-a0 --engine run1 --model a0-s1/checkpoint-300 --corpus calls
l1-s1 --build mcfrs-asr-3-l1 --start qwen3-asr-p25-0.6b --freeze none --weights fp32 --lr 2e-5 --batch 8 --accum 1 --steps 30 --save-steps 5 --seed 1
m2-s1 --optional --needs gates-m2 --takes 30 --build mcfrs-asr-3-a0 --start qwen3-asr-1.7b --freeze none --weights fp32 --lr 2e-5 --batch 4 --accum 2 --steps 300 --save-steps 50 --seed 1
"""


def stats(lines, gold):
    return {"style": 3, "days": {"dev": ["2026-12-04"], "test": ["2026-12-06"]}, "options": {"silver": lines != gold},
            "sha256": {"train.jsonl": "train %d" % lines, "dev.manifest.json": "the dev calls"},
            "splits": {"train": {"clips": lines, "lines": lines, "seconds": lines * 12.0, "tiers": {"gold": gold, "silver": lines - gold},
                                 "shift_days": {"2026-12-05": lines}},
                       "dev": {"clips": 227, "lines": 227, "calls_to_score": 281}, "test": {"clips": 213, "lines": 213}}}


class ManifestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)
        for name, (lines, gold) in {"a0": (2120, 230), "l1": (230, 230)}.items():
            folder = self.root / "datasets" / ("%s-%s" % (RUN, name))
            folder.mkdir(parents=True)
            (folder / "stats.json").write_text(json.dumps(stats(lines, gold)))
        self.plan = self.root / "plan.txt"
        self.plan.write_text(PLAN)
        self.out = self.root / "manifest.json"

    def tool(self, *more):
        return subprocess.run([sys.executable, str(TOOL), "--plan", str(self.plan), "--builds", str(self.root / "datasets"),
                               "--commit", "abc1234", "--out", str(self.out), *[str(m) for m in more]], capture_output=True, text=True)

    def made(self, *more, code=0):
        p = self.tool(*more)
        self.assertEqual(p.returncode, code, p.stderr)
        m = json.loads(self.out.read_text())
        return m, {s["name"]: s for s in m["steps"]}, p.stdout

    def test_every_step_of_the_plan_is_in_it_by_its_kind_and_no_comment_line(self):
        m, steps, said = self.made()
        self.assertEqual([s["name"] for s in m["steps"]], ["gates-ref", "gates-m2", "b0-1", "s1-stock-06b", "s3-units", "a0-s1",
                                                           "a0-s1-again", "l1-s1", "m2-s1"])
        self.assertEqual([s["kind"] for s in m["steps"]], ["gates", "gates", "serve", "serve", "serve", "train", "serve", "train", "train"])
        self.assertIn("9 steps (3 train, 4 serve, 2 gates), 2 builds", said)
        self.assertEqual((m["commit"], m["format"]), ("abc1234", 1))

    def test_a_trained_step_states_its_configuration_seed_effective_batch_steps_and_exposure(self):
        _, steps, _ = self.made()
        a0 = steps["a0-s1"]
        self.assertEqual({k: a0[k] for k in ("learning_rate", "batch", "accumulation", "effective_batch", "optimizer_steps", "seed",
                                             "freeze", "weights", "save_steps", "warmup_steps_expected")},
                         {"learning_rate": 2e-5, "batch": 8, "accumulation": 1, "effective_batch": 8, "optimizer_steps": 300, "seed": 1,
                          "freeze": "none", "weights": "fp32", "save_steps": 50, "warmup_steps_expected": 6})
        self.assertEqual(a0["exposure"], {"training_lines": 2120, "lines_seen": 2400, "passes": 1.1321})
        m2 = steps["m2-s1"]
        self.assertEqual((m2["batch"], m2["accumulation"], m2["effective_batch"], m2["exposure"]["lines_seen"]), (4, 2, 8, 2400))
        self.assertEqual((m2["optional"], m2["needs"]), (True, "gates-m2"))
        self.assertEqual(steps["l1-s1"]["exposure"], {"training_lines": 230, "lines_seen": 240, "passes": 1.0435})

    def test_the_dataset_snapshot_is_each_builds_hashes_options_and_counts(self):
        m, steps, _ = self.made()
        self.assertEqual(sorted(m["builds"]), [RUN + "-a0", RUN + "-l1"])
        a0 = m["builds"][RUN + "-a0"]
        self.assertEqual(a0["sha256"]["train.jsonl"], "train 2120")
        self.assertEqual((a0["train_lines"], a0["train_tiers"], a0["dev_calls_to_score"]), (2120, {"gold": 230, "silver": 1890}, 281))
        self.assertEqual(a0["held_out_days"], {"dev": ["2026-12-04"], "test": ["2026-12-06"]})
        self.assertEqual(steps["l1-s1"]["build"], RUN + "-l1")

    def test_a_model_is_named_with_its_repository_and_pinned_revision_and_a_checkpoint_as_one(self):
        pins = dict(line.split("=", 1) for line in (REPO / "infra/aws/versions.env").read_text().splitlines()
                    if "=" in line and not line.startswith("#"))
        _, steps, _ = self.made()
        self.assertEqual(steps["a0-s1"]["start"], {"name": "qwen3-asr-p25-0.6b", "repository": pins["HF_QWEN_P25"],
                                                   "revision": pins["HF_QWEN_P25_REV"]})
        self.assertEqual(steps["m2-s1"]["start"]["revision"], pins["HF_QWEN_LARGE_REV"])
        self.assertEqual(steps["s1-stock-06b"]["model"]["repository"], pins["HF_QWEN_SMALL"])     # an entry that names its own model
        self.assertEqual(steps["a0-s1-again"]["model"], {"name": "a0-s1/checkpoint-300", "checkpoint_of_this_session": True})

    def test_the_decoding_configuration_is_read_from_what_the_job_serves_with(self):
        _, steps, _ = self.made()
        for name in ("b0-1", "a0-s1", "a0-s1-again"):
            d = steps[name]["decoding"]
            self.assertEqual((d["backend"], d["max_new_tokens"], d["language"], d["token_scores"]), ("qwen", 512, "English", True), name)
        self.assertEqual(steps["s3-units"]["context"], "context/ten.json")
        self.assertEqual(steps["b0-1"]["calls_to_score"], 281)

    def test_software_hardware_and_the_recipes_defaults_are_stated(self):
        m, _, _ = self.made()
        self.assertEqual(m["hardware"], {"instance_type": "g6e.xlarge", "launched": False})
        self.assertIn("QWEN3_ASR_COMMIT", m["software"])
        self.assertIn("QWEN_ASR_VERSION", m["software"])
        self.assertEqual((m["recipe_defaults_expected"]["warmup_ratio"], m["recipe_defaults_expected"]["lr_scheduler_type"]), (0.02, "linear"))
        launch = self.root / "launch.json"
        launch.write_text(json.dumps({"instance_id": "i-1", "instance_type": "g6e.xlarge", "zone": "us-east-1c", "cap_min": 420}))
        m, _, _ = self.made("--launch", launch)
        self.assertEqual((m["hardware"]["instance_id"], m["hardware"]["cap_min"]), ("i-1", 420))

    def test_with_the_results_each_step_says_what_it_left_and_whether_its_schedule_was_the_recipes(self):
        results = self.root / "train-runs" / RUN
        (results / "a0-s1" / "transcripts").mkdir(parents=True)
        (results / "a0-s1" / "transcripts" / "clip1.txt").write_text("x")
        (results / "a0-s1" / "arm.txt").write_text("run mcfrs-asr-3 arm a0-s1\n")
        rate = lambda n: 2e-5 * ((n - 1) / 6 if n - 1 < 6 else (300 - (n - 1)) / 294)
        (results / "a0-s1" / "trainer_state.json").write_text(json.dumps(
            {"max_steps": 300, "log_history": [{"step": n, "learning_rate": rate(n)} for n in range(10, 301, 10)]}))
        (results / "l1-s1").mkdir()
        (results / "l1-s1" / "trainer_state.json").write_text(json.dumps(
            {"max_steps": 30, "log_history": [{"step": n, "learning_rate": 2e-5} for n in (10, 20, 30)]}))
        (results / "gates-m2.failed").mkdir()
        _, steps, _ = self.made("--results", results, code=3)           # l1-s1's rates are not the recipe's: said loudly
        self.assertEqual((steps["a0-s1"]["observed"]["ran"], steps["a0-s1"]["observed"]["transcripts"]), (True, 1))
        self.assertTrue(steps["a0-s1"]["observed"]["schedule"].startswith("schedule ok"))
        self.assertTrue(steps["l1-s1"]["observed"]["schedule"].startswith("NOT the recipe's"))
        self.assertEqual(steps["gates-m2"]["observed"], {"ran": False, "failed": True})
        self.assertEqual(steps["b0-1"]["observed"], {"ran": False, "failed": False})

    ARM = ("run mcfrs-asr-3 arm a0-s1 commit abc1234def start qwen3-asr-p25-0.6b build mcfrs-asr-3-a0 freeze none weights fp32 "
           "steps 300 seed 1 lr 2e-5 batch 8 accum 1 save_steps 50 scored dev\n")

    def ran(self, arm_txt=None, state=None, transcripts=281):
        """a0-s1 as a session leaves it: its record, its trainer's state and a transcript for every dev call."""
        folder = self.root / "train-runs" / RUN / "a0-s1"
        (folder / "transcripts").mkdir(parents=True)
        for n in range(transcripts):
            (folder / "transcripts" / ("clip%d.txt" % n)).write_text("x")
        (folder / "arm.txt").write_text(arm_txt or self.ARM)
        rate = lambda n: 2e-5 * ((n - 1) / 6 if n - 1 < 6 else (300 - (n - 1)) / 294)
        (folder / "trainer_state.json").write_text(json.dumps(dict(
            {"max_steps": 300, "global_step": 300, "train_batch_size": 8, "save_steps": 50,
             "log_history": [{"step": n, "learning_rate": rate(n)} for n in range(10, 301, 10)]}, **(state or {}))))
        return folder.parent

    def test_a_trained_step_that_ran_as_the_plan_states_has_no_discrepancy(self):
        # Frank, 2026-12-21: the effective configuration is verified, and anything unexpected is said prominently
        # before a comparison that depends on it is read.
        m, steps, said = self.made("--results", self.ran())
        self.assertEqual(m["discrepancies"], [])
        self.assertEqual(steps["a0-s1"]["observed"]["discrepancies"], [])
        self.assertIn("no discrepancy in the 1 step that ran", said)
        self.assertEqual(steps["a0-s1"]["observed"]["effective"],
                         {"max_steps": 300, "global_step": 300, "train_batch_size": 8, "save_steps": 50})

    def test_what_a_step_recorded_or_its_trainer_did_that_the_plan_does_not_state_is_a_discrepancy_said_loudly(self):
        cases = (({"arm_txt": self.ARM.replace("batch 8 accum 1", "batch 4 accum 1")}, "batch"),
                 ({"arm_txt": self.ARM.replace("lr 2e-5", "lr 5e-6")}, "lr"),
                 ({"arm_txt": self.ARM.replace("seed 1", "seed 2")}, "seed"),
                 ({"arm_txt": self.ARM.replace("commit abc1234def", "commit 9999999")}, "commit"),
                 ({"arm_txt": self.ARM.replace("build mcfrs-asr-3-a0", "build mcfrs-asr-3-l1")}, "build"),
                 ({"state": {"train_batch_size": 4}}, "train_batch_size"),
                 ({"state": {"global_step": 250}}, "global_step"),
                 ({"transcripts": 280}, "transcripts"))
        for how, word in cases:
            results = self.ran(**how)
            p = self.tool("--results", results)
            self.assertEqual(p.returncode, 3, (word, p.stderr))
            self.assertIn("DISCREPANCY a0-s1:", p.stderr, word)
            self.assertIn(word, p.stderr)
            m = json.loads(self.out.read_text())                         # the file is written all the same, with it
            self.assertTrue(any(word in d["what"] for d in m["discrepancies"]), word)
            import shutil
            shutil.rmtree(results)

    def test_a_word_a_step_did_not_record_or_recorded_without_a_value_is_not_held_against_it(self):
        results = self.root / "train-runs" / RUN
        (results / "s1-stock-06b" / "transcripts").mkdir(parents=True)
        for n in range(281):
            (results / "s1-stock-06b" / "transcripts" / ("clip%d.txt" % n)).write_text("x")
        (results / "s1-stock-06b" / "arm.txt").write_text(                # an entry that names its own model records none
            "run mcfrs-asr-3 serve s1-stock-06b commit abc1234 model engine s1-qwen3-asr-0.6b corpus calls build mcfrs-asr-3-a0 scored dev context none\n")
        m, steps, _ = self.made("--results", results)
        self.assertEqual(m["discrepancies"], [])

    def test_a_step_that_may_keep_its_checkpoints_says_so_with_what_each_checkpoint_will_have_seen(self):
        # Frank, 2026-12-21 (ADR 0017): optimizer steps and exposure at every checkpoint, before the run.
        self.plan.write_text(PLAN.replace("a0-s1 --keep-weights", "a0-s1 --retain-if-left 240 --keep-weights"))
        _, steps, _ = self.made()
        a0 = steps["a0-s1"]
        self.assertEqual(a0["retain_if_left_minutes"], 240)
        self.assertEqual([c["step"] for c in a0["checkpoints_planned"]], [50, 100, 150, 200, 250, 300])
        third = a0["checkpoints_planned"][2]
        self.assertEqual((third["lines_seen"], third["passes"]), (1200, 0.566))
        self.assertAlmostEqual(third["audio_seconds_expected"], 1200 * 12.0)        # lines seen at the build's mean: not a count
        self.assertNotIn("retain_if_left_minutes", steps["l1-s1"])
        self.assertEqual(len(steps["l1-s1"]["checkpoints_planned"]), 6)             # every arm is evaluated six times

    def test_with_the_results_a_kept_arm_carries_its_checkpoints_hashes_its_archive_and_its_clock(self):
        results = self.ran()
        arm = results / "a0-s1"
        (arm / "checkpoints.json").write_text(json.dumps({"format": 1, "checkpoints": [
            {"step": n, "bytes": 3150, "written": "2026-12-22T15:0%d:00Z" % k, "trainer_state": {"global_step": n, "total_flos": 1e12 * n},
             "files": {"model.safetensors": {"bytes": 3100, "sha256": "hash-%d" % n}, "trainer_state.json": {"bytes": 50, "sha256": "s"}}}
            for k, n in enumerate((50, 100, 150, 200, 250, 300))]}))
        (results / "a0-s1.archive.json").write_text(json.dumps(
            {"arm": "a0-s1", "bucket": "s3://b/checkpoints/mcfrs-asr-3/a0-s1/", "archived": [50, 100, 150, 250], "not_archived": [200],
             "at": "2026-12-22T15:20:00Z"}))
        (arm / "train.log").write_text("\n".join([
            "[train_qwen] clock train_begin step 0 2026-12-22T15:00:00.000Z",
            "[train_qwen] clock step_end step 50 2026-12-22T15:00:40.000Z",
            "[train_qwen] clock evaluate step 50 2026-12-22T15:00:50.000Z",
            "[train_qwen] clock save step 50 2026-12-22T15:00:58.000Z",
            "[train_qwen] clock step_end step 100 2026-12-22T15:01:40.000Z",
            "[train_qwen] clock evaluate step 100 2026-12-22T15:01:51.000Z",
            "[train_qwen] clock train_end step 100 2026-12-22T15:01:52.000Z"]) + "\n")
        m, steps, _ = self.made("--results", results)
        seen = steps["a0-s1"]["observed"]
        self.assertEqual([(c["step"], c["weights_sha256"], c["total_flos"]) for c in seen["checkpoints"]][:2],
                         [(50, "hash-50", 5e13), (100, "hash-100", 1e14)])
        self.assertEqual(seen["checkpoints"][0]["written"], "2026-12-22T15:00:00Z")
        self.assertEqual(seen["archive"]["not_archived"], [200])
        self.assertEqual(seen["clock"], [
            {"step": 50, "at": "2026-12-22T15:00:40.000Z", "training_seconds": 40.0, "evaluation_seconds": 10.0, "saving_seconds": 8.0},
            {"step": 100, "at": "2026-12-22T15:01:40.000Z", "training_seconds": 82.0, "evaluation_seconds": 11.0, "saving_seconds": None}])
        self.assertEqual(m["discrepancies"], [])                         # an archive that failed is no discrepancy of the run
        self.assertEqual(m["retention"], {"arms": ["a0-s1"], "archived": 4, "not_archived": [{"step": "a0-s1", "checkpoint": 200}]})

    def test_a_step_that_names_a_build_or_an_entry_that_is_not_there_is_refused_and_nothing_is_written(self):
        self.plan.write_text(PLAN.replace("mcfrs-asr-3-l1", "mcfrs-asr-3-l9"))
        p = self.tool()
        self.assertEqual(p.returncode, 1)
        self.assertIn("mcfrs-asr-3-l9", p.stderr)
        self.assertFalse(self.out.exists())
        self.plan.write_text(PLAN.replace("--engine run1", "--engine run9"))
        self.assertEqual(self.tool().returncode, 1)


if __name__ == "__main__":
    unittest.main()
