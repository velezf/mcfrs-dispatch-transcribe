"""infra/aws/train-job.sh: one command from a launched instance to a trained arm's
transcripts verified on the Pi (ADR 0013 decision 16).

Run here with the fake `ssh` of test_run_job first on PATH: it logs each call, drains
standard input, and answers the checksum listing. Nothing here trains anything.
"""
import importlib.util
import json
import os
import pathlib
import subprocess
import tempfile
import unittest

from bakeoff.tests.test_run_job import FAKE_SSH

REPO = pathlib.Path(__file__).resolve().parents[2]
JOB = REPO / "infra/aws/train-job.sh"

SUMS = "mcfrs-asr-1/frozen-s1 55 abc"
ARGS = ["--ip", "203.0.113.9", "--run", "mcfrs-asr-1", "--commit", "abc1234", "--build", "v3",
        "--arm", "frozen-s1", "--freeze", "audio", "--weights", "fp32", "--steps", "300", "--seed", "1",
        "--lr", "2e-5"]


def launcher():
    spec = importlib.util.spec_from_file_location("train_qwen", REPO / "infra/aws/train_qwen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def without(args, name):
    i = args.index(name)
    return args[:i] + args[i + 2:]


def with_value(args, name, value):
    i = args.index(name)
    return args[:i + 1] + [value] + args[i + 2:]


class TestTrainJob(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self._tmp.name)
        (root / "bin").mkdir()
        fake = root / "bin/ssh"
        fake.write_text(FAKE_SSH)
        fake.chmod(0o755)
        self.log = root / "log.jsonl"
        self.env = dict(os.environ, PATH="%s:%s" % (root / "bin", os.environ["PATH"]), FAKE_LOG=str(self.log),
                        FAKE_SUM_PI=SUMS, FAKE_SUM_INSTANCE=SUMS, STEP_POLL="0")

    def tearDown(self):
        self._tmp.cleanup()

    def job(self, *args, **env):
        p = subprocess.run(["bash", str(JOB)] + list(args), input="", capture_output=True, text=True,
                           env=dict(self.env, **env), timeout=30)
        calls = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return p.returncode, p.stdout + p.stderr, calls

    def fake_python(self, code=0):
        fake = pathlib.Path(self._tmp.name) / "bin/fake-python"
        fake.write_text('#!/bin/bash\necho "$@" >> "$FAKE_LOG.python"\nexit %d\n' % code)
        fake.chmod(0o755)
        return str(fake)

    def python_calls(self):
        log = pathlib.Path(str(self.log) + ".python")
        return log.read_text().splitlines() if log.exists() else []

    def test_sets_up_copies_trains_transcribes_copies_back_and_verifies_in_that_order(self):
        code, out, calls = self.job(*ARGS)
        self.assertEqual(code, 0, out)
        self.assertIn("JOB OK", out)
        cmds = [c["cmd"] for c in calls]
        first = lambda text: next(i for i, c in enumerate(cmds) if text in c)
        order = [first("- build"), first("setup-gpu.sh"), first("setup-train.sh"), first("git rev-parse HEAD"),
                 first("tar -cf - datasets/v3"), first("job_checks.py build"), first("train_qwen.py"),
                 first("job_checks.py trainlog"), first("weight_movement.py"), first("bakeoff.machine_run"),
                 first("job_checks.py transcripts"), first("token_ceiling.py"),
                 first("train-runs && tar"), first("- transcripts"), first("md5sum")]
        self.assertEqual(order, sorted(order), cmds)
        self.assertEqual(calls[first("- build")]["host"], "apogee-gs")           # the preflight is on the Pi
        self.assertIn("git checkout -q abc1234", cmds[first("setup-gpu.sh")])
        self.assertEqual(calls[first("tar -cf - datasets/v3")]["host"], "apogee-gs")    # the build comes from the Pi
        self.assertIn("clips", cmds[first("tar -cf - datasets/v3")])

    def test_the_arm_is_trained_as_stated(self):
        _, _, calls = self.job(*ARGS)
        train = next(c["cmd"] for c in calls if "train_qwen.py" in c["cmd"])
        for piece in ("env -u LD_LIBRARY_PATH", "--freeze audio", "--weights fp32", "--max_steps 300", "--seed 1",
                      "--lr 2e-5", "--batch_size 8", "--grad_acc 1", "--save_steps 50", "--save_total_limit 2",
                      "qwen3_asr_sft.py", "rm -rf ~/train/frozen-s1",
                      "--model_path ~/asr/models/qwen3-asr-p25-0.6b",
                      "--train_file /home/ubuntu/job/label/datasets/v3/train.jsonl",
                      "--eval_file /home/ubuntu/job/label/datasets/v3/dev.jsonl", "--output_dir ~/train/frozen-s1"):
            self.assertIn(piece, train)

    def test_every_freeze_the_launcher_knows_is_accepted_and_passed_on_by_its_name(self):
        # ADR 0015 F20: `audio` leaves the projector trainable; what `audio` was before is `audio+projector`
        self.assertEqual(set(launcher().FREEZES), {"audio", "audio+projector", "none"})
        for freeze in launcher().FREEZES:
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*with_value(ARGS, "--freeze", freeze))
            self.assertEqual(code, 0, (freeze, out))
            train = next(c["cmd"] for c in calls if "train_qwen.py" in c["cmd"])
            self.assertIn("--freeze %s --weights fp32" % freeze, train)
            self.assertIn("build v3 freeze %s weights fp32 steps 300" % freeze, train)       # arm.txt
            self.log.unlink()
            code, out, calls = self.job(*with_value(with_value(ARGS, "--freeze", freeze), "--arm", "gates-fp32"), "--gates-only")
            self.assertEqual(code, 0, (freeze, out))
            gates = next(c["cmd"] for c in calls if "rehearsal_gates.py" in c["cmd"])
            self.assertIn("--freeze %s --weights fp32" % freeze, gates)

    def test_the_log_check_is_told_the_freeze_by_its_name(self):
        # job_checks.py wants the freeze's own line, the loss setting and the attention path (ADR 0015 F18 to F20)
        for freeze in ("audio", "audio+projector", "none"):
            if self.log.exists():
                self.log.unlink()
            _, _, calls = self.job(*with_value(ARGS, "--freeze", freeze))
            check = next(c["cmd"] for c in calls if "job_checks.py trainlog" in c["cmd"])
            self.assertIn("trainlog ~/job/out/mcfrs-asr-1/frozen-s1/train.log --freeze %s --steps 300" % freeze, check)
            self.assertNotIn("grep", check)

    def test_a_step_of_a_plan_may_name_its_own_build(self):
        # train-run.sh passes its --build first and the step's own options after it
        code, out, calls = self.job(*ARGS, "--build", "v3-half")
        self.assertEqual(code, 0, out)
        train = next(c["cmd"] for c in calls if "train_qwen.py" in c["cmd"])
        self.assertIn("datasets/v3-half/train.jsonl", train)
        self.assertFalse(any("datasets/v3/" in c["cmd"] for c in calls))

    def test_batch_and_save_steps_can_be_stated(self):
        _, _, calls = self.job(*ARGS, "--batch", "4", "--save-steps", "100")
        train = next(c["cmd"] for c in calls if "train_qwen.py" in c["cmd"])
        self.assertIn("--batch_size 4", train)
        self.assertIn("--save_steps 100", train)

    def test_gradient_accumulation_can_be_stated_and_is_recorded_with_the_arm(self):
        _, _, calls = self.job(*ARGS, "--batch", "8", "--accum", "4")
        train = next(c["cmd"] for c in calls if "train_qwen.py" in c["cmd"])
        self.assertIn("--batch_size 8 --grad_acc 4", train)
        self.assertIn("batch 8 accum 4 save_steps 50 scored dev' > ", train)

    def test_an_accumulation_that_is_not_a_count_is_refused_before_any_call(self):
        for bad in ("0", "two", "1.5"):
            code, out, calls = self.job(*ARGS, "--accum", bad)
            self.assertEqual(code, 2, (bad, out))
            self.assertEqual(calls, [], bad)

    def test_the_last_checkpoint_transcribes_the_dev_calls_unless_test_is_asked(self):
        _, _, calls = self.job(*ARGS)
        cmds = " ".join(c["cmd"] for c in calls)
        self.assertIn("datasets/v3/dev.manifest.json", cmds)
        self.assertIn("checkpoint-300", cmds)
        self.assertNotIn("test.manifest.json", cmds)
        run = next(c["cmd"] for c in calls if "bakeoff.machine_run" in c["cmd"])
        self.assertIn("--prefix mcfrs-asr-1", run)
        self.log.unlink()
        _, _, calls = self.job(*ARGS, "--score", "test")
        self.assertIn("datasets/v3/test.manifest.json", " ".join(c["cmd"] for c in calls))

    def test_what_comes_back_is_transcripts_logs_and_numbers_never_weights(self):
        _, _, calls = self.job(*ARGS)
        back = [c["cmd"] for c in calls if c["host"] == "apogee-gs" and "-xf -" in c["cmd"]]
        self.assertEqual(len(back), 1, back)
        self.assertIn("corpus/label/train-runs", back[0])
        packed = next(c["cmd"] for c in calls if c["host"] != "apogee-gs" and "tar -C ~/job/out -cf -" in c["cmd"])
        members = packed.split("tar -C ~/job/out -cf - ")[1].split()
        self.assertEqual(members, ["mcfrs-asr-1/frozen-s1"])                      # the arm's folder and nothing else
        made = packed.split("tar -C ~/job/out")[0]
        for piece in ("transcripts", "trainer_state.json", "stats.json", "splits.json", "server-logs", "versions"):
            self.assertIn(piece, made)
        self.assertIn("frozen-s1/versions", made.split(" && ")[0])               # cleared first, or a rerun nests it
        train = next(c["cmd"] for c in calls if "train_qwen.py" in c["cmd"])
        self.assertIn("weights fp32 steps 300 seed 1 lr 2e-5 batch 8 accum 1 save_steps 50 scored dev' > "
                      "~/job/out/mcfrs-asr-1/frozen-s1/arm.txt", train)
        for c in calls:                                                           # weights are never packed or copied out
            if "tar" in c["cmd"] and "-cf -" in c["cmd"] and c["host"] != "apogee-gs":
                self.assertNotIn("~/train", c["cmd"].split("-cf -")[1])
                self.assertNotIn("safetensors", c["cmd"])

    def test_a_failure_at_any_step_stops_there_and_never_says_ok(self):
        steps = ["- build", "setup-gpu.sh", "setup-train.sh", "git rev-parse HEAD", "tar -cf - datasets/v3", "job_checks.py build",
                 "train_qwen.py", "job_checks.py trainlog", "weight_movement.py", "bakeoff.machine_run",
                 "job_checks.py transcripts", "token_ceiling.py",
                 "train-runs && tar", "- transcripts", "md5sum"]
        for n, failing in enumerate(steps):
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*ARGS, FAKE_FAIL=failing)
            self.assertEqual(code, 1, (failing, out))
            self.assertIn("JOB FAILED", out)
            self.assertNotIn("JOB OK", out)
            cmds = [c["cmd"] for c in calls]
            for later in steps[n + 1:]:
                if later not in failing and failing not in later:
                    self.assertEqual([c for c in cmds if later in c and "failed" not in c], [], (failing, later))

    def test_a_failure_after_training_started_sends_the_logs_home_under_another_name(self):
        for failing in ("train_qwen.py", "bakeoff.machine_run", "job_checks.py transcripts"):
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*ARGS, FAKE_FAIL=failing)
            saved = [c["cmd"] for c in calls if c["host"] == "apogee-gs" and "-xf -" in c["cmd"]]
            self.assertEqual(len(saved), 1, (failing, saved))
            self.assertIn("logs salvaged", out)
            packed = next(c["cmd"] for c in calls if "frozen-s1.failed" in c["cmd"] and c["host"] != "apogee-gs")
            self.assertIn("trainer_state.json", packed)
            self.assertNotIn("safetensors", packed)
        self.log.unlink()
        code, out, calls = self.job(*ARGS, FAKE_FAIL="setup-train.sh")                # nothing to salvage yet
        self.assertEqual([c for c in calls if "-xf -" in c["cmd"] and c["host"] == "apogee-gs"], [])

    def test_the_checkpoints_are_deleted_after_ok_unless_kept(self):
        _, out, calls = self.job(*ARGS)
        cmds = [c["cmd"] for c in calls]
        ok = next(i for i, c in enumerate(cmds) if "md5sum" in c)
        self.assertTrue(any("rm -rf ~/train/frozen-s1" in c for c in cmds[ok + 1:]), cmds[ok:])
        self.log.unlink()
        _, out, calls = self.job(*ARGS, "--keep-weights")
        cmds = [c["cmd"] for c in calls]
        ok = max(i for i, c in enumerate(cmds) if "md5sum" in c)
        self.assertFalse(any("rm -rf ~/train/frozen-s1" in c for c in cmds[ok + 1:]))

    def test_setup_only_stops_before_any_audio_reaches_the_instance(self):
        code, out, calls = self.job("--ip", "203.0.113.9", "--commit", "abc1234", "--setup-only")
        self.assertEqual(code, 0, out)
        cmds = [c["cmd"] for c in calls]
        self.assertTrue(any("setup-train.sh" in c for c in cmds))
        self.assertEqual([c for c in calls if c["host"] == "apogee-gs"], [])
        self.assertIn("SETUP OK", out)
        self.assertNotIn("JOB OK", out)

    def test_a_missing_option_value_is_refused_at_once(self):
        for args in (ARGS + ["--terminate"], ARGS[:-1]):
            code, out, calls = self.job(*args)
            self.assertEqual(code, 2, out)
            self.assertEqual(calls, [])

    def test_results_that_differ_on_the_pi_or_an_empty_listing_exit_1(self):
        for env in ({"FAKE_SUM_PI": "mcfrs-asr-1/frozen-s1 54 abc"}, {"FAKE_SUM_PI": "", "FAKE_SUM_INSTANCE": ""}):
            code, out, _ = self.job(*ARGS, **env)
            self.assertEqual(code, 1, out)
            self.assertNotIn("JOB OK", out)

    def test_a_listing_that_fails_on_either_side_exits_1(self):
        for host in ("apogee-gs", "ubuntu@203.0.113.9"):
            if self.log.exists():
                self.log.unlink()
            code, out, _ = self.job(*ARGS, FAKE_FAIL="md5sum", FAKE_FAIL_HOST=host)
            self.assertEqual(code, 1, (host, out))
            self.assertNotIn("JOB OK", out)

    def test_the_exact_pieces_a_wrong_folder_or_step_would_change(self):
        _, _, calls = self.job(*ARGS)
        transcribe = next(c["cmd"] for c in calls if "bakeoff.machine_run" in c["cmd"])
        self.assertIn("rm -rf ~/job/score/frozen-s1 && mkdir -p ~/job/score/frozen-s1", transcribe)
        self.assertIn("! curl -s -m 2 -o /dev/null http://127.0.0.1:18020/health", transcribe)
        back = next(c["cmd"] for c in calls if "tar -C ~/job/out -cf -" in c["cmd"])
        self.assertIn("cp ~/train/frozen-s1/checkpoint-300/trainer_state.json ", back)
        listings = [c for c in calls if "md5sum" in c["cmd"]]
        self.assertEqual([c["host"] for c in listings], ["ubuntu@203.0.113.9", "apogee-gs"])
        self.assertTrue(listings[0]["cmd"].startswith("cd ~/job/out && for r in mcfrs-asr-1/frozen-s1;"))
        self.assertTrue(listings[1]["cmd"].startswith(
            "cd ~/mcfrs-dispatch-transcribe/corpus/label/train-runs && for r in mcfrs-asr-1/frozen-s1;"))
        self.assertIn("LC_ALL=C sort", listings[0]["cmd"])

    def test_the_port_in_the_script_is_the_templates(self):
        template = json.loads((REPO / "infra/aws/engine-checkpoint.json").read_text())
        self.assertEqual(template["engines"][0]["port"], 18020)

    def test_every_arm_is_served_with_room_for_a_long_transcript(self):
        server = json.loads((REPO / "infra/aws/engine-checkpoint.json").read_text())["engines"][0]["server"]
        self.assertEqual(server[server.index("--max-new-tokens") + 1], "512")

    def test_transcripts_at_the_token_limit_are_counted_with_the_templates_limit(self):
        _, _, calls = self.job(*ARGS)
        cmd = next(c["cmd"] for c in calls if "token_ceiling.py" in c["cmd"])
        self.assertIn("~/asr/venv-qwen/bin/python infra/aws/token_ceiling.py ~/train/frozen-s1/checkpoint-300 "
                      "~/job/score/frozen-s1/runs/mcfrs-asr-1.frozen-s1 --limit 512 > ~/job/out/mcfrs-asr-1/frozen-s1/ceiling.txt", cmd)

    def fake_aws(self):
        """An `aws` that hands out a temporary credential and reports a bucket folder's size."""
        fake = pathlib.Path(self._tmp.name) / "bin/aws"
        fake.write_text('#!/bin/bash\necho "$@" >> "$FAKE_LOG.aws"\n'
                        'case "$1 $2" in\n'
                        '  "sts get-session-token") [ "${FAKE_STS_RC:-0}" = 0 ] || exit 1; printf "AKIAFAKEKEY\\tFAKESECRET\\tFAKETOKEN\\n" ;;\n'
                        '  "s3 ls") echo "Total Objects: 12"; echo "   Total Size: ${FAKE_S3_BYTES:-0}" ;;\n'
                        'esac\n')
        fake.chmod(0o755)

    def aws_calls(self):
        log = pathlib.Path(str(self.log) + ".aws")
        return log.read_text().splitlines() if log.exists() else []

    def test_keep_in_s3_uploads_the_last_checkpoint_with_a_short_lived_credential(self):
        self.fake_aws()
        code, out, calls = self.job(*ARGS, "--keep-in-s3", FAKE_BYTES="3100", FAKE_S3_BYTES="3100")
        self.assertEqual(code, 0, out)
        sts = [c for c in self.aws_calls() if c.startswith("sts get-session-token")]
        self.assertEqual(len(sts), 1, self.aws_calls())
        self.assertIn("--profile mcfrs-transcribe", sts[0])
        self.assertIn("--duration-seconds 3600", sts[0])
        cmds = [c["cmd"] for c in calls]
        up = next(c for c in cmds if "aws s3 cp" in c)
        self.assertIn("aws s3 cp --recursive --only-show-errors ~/train/frozen-s1/checkpoint-300 "
                      "s3://mcfrs-transcribe-labels/checkpoints/mcfrs-asr-1/frozen-s1/checkpoint-300/", up)
        self.assertIn("read -r", up)                                   # the credential arrives on standard input
        for c in cmds:                                                 # and is in no command line
            for secret in ("AKIAFAKEKEY", "FAKESECRET", "FAKETOKEN"):
                self.assertNotIn(secret, c)
        for secret in ("AKIAFAKEKEY", "FAKESECRET", "FAKETOKEN"):
            self.assertNotIn(secret, out)
        ok, upload = out.index("JOB OK"), cmds.index(up)
        delete = max(i for i, c in enumerate(cmds) if "rm -rf ~/train/frozen-s1" in c)
        self.assertGreater(delete, upload)                             # deleted only after it is kept
        self.assertIn("checkpoint kept: 3100 bytes in s3://mcfrs-transcribe-labels/checkpoints/mcfrs-asr-1/frozen-s1/", out)
        self.assertLess(ok, out.index("checkpoint kept"))

    def test_a_checkpoint_that_did_not_arrive_whole_is_left_on_the_instance_which_stays_up(self):
        self.fake_aws()
        for env in ({"FAKE_BYTES": "3100", "FAKE_S3_BYTES": "2000"}, {"FAKE_BYTES": "0", "FAKE_S3_BYTES": "0"},
                    {"FAKE_BYTES": "3100", "FAKE_S3_BYTES": "3100", "FAKE_STS_RC": "1"},
                    {"FAKE_BYTES": "3100", "FAKE_S3_BYTES": "3100", "FAKE_FAIL": "aws s3 cp"}):
            for log in (self.log, pathlib.Path(str(self.log) + ".python")):
                if log.exists():
                    log.unlink()
            code, out, calls = self.job(*ARGS, "--keep-in-s3", "--terminate", "i-0abc", PYTHON=self.fake_python(), **env)
            self.assertEqual(code, 4, (env, out))
            self.assertIn("JOB OK", out)                               # the transcripts are safe on the Pi
            self.assertIn("CHECKPOINT NOT KEPT", out)
            cmds = [c["cmd"] for c in calls]
            last_verify = max(i for i, c in enumerate(cmds) if "md5sum" in c)
            self.assertFalse(any("rm -rf ~/train/frozen-s1" in c for c in cmds[last_verify + 1:]), env)
            self.assertEqual(self.python_calls(), [], env)             # not terminated

    def kept_all(self, *more, **env):
        self.fake_aws()
        return self.job(*ARGS, "--keep-in-s3", "--keep-checkpoints", *more, **dict({"FAKE_BYTES": "3100", "FAKE_S3_BYTES": "3100"}, **env))

    def test_keep_checkpoints_saves_every_evaluation_records_them_and_archives_the_earlier_ones_one_at_a_time(self):
        # Frank, 2026-12-21 (ADR 0017): chosen arms keep all six checkpoints for learning curves read afterwards.
        code, out, calls = self.kept_all()
        self.assertEqual(code, 0, out)
        cmds = [c["cmd"] for c in calls]
        train = next(c for c in cmds if "train_qwen.py" in c)
        self.assertIn("--save_total_limit 6 --keep_checkpoints", train)
        self.assertIn("--save_steps 50", train)
        room = next(i for i, c in enumerate(cmds) if "-ge 35 ]" in c)             # 15 GB as ever, and 6 checkpoints of 3.2 GB
        self.assertLess(room, cmds.index(train))
        record = next(i for i, c in enumerate(cmds) if "checkpoint_record.py ~/train/frozen-s1 --out ~/job/out/mcfrs-asr-1/frozen-s1/checkpoints.json" in c)
        self.assertLess(record, next(i for i, c in enumerate(cmds) if "train-runs && tar" in c))    # it goes home with the results
        ups = [c for c in cmds if "aws s3 cp" in c]
        self.assertEqual([c.split("frozen-s1/checkpoint-")[1].split()[0] for c in ups], ["300", "50", "100", "150", "200", "250"])
        for n in (50, 100, 150, 200, 250):
            up = next(i for i, c in enumerate(cmds) if "aws s3 cp" in c and "checkpoint-%d " % n in c)
            gone = next(i for i, c in enumerate(cmds) if c.endswith("rm -rf ~/train/frozen-s1/checkpoint-%d" % n))
            check = next(i for i, c in enumerate(cmds) if "checkpoint-%d -type f" % n in c and "wc -c" in c)
            self.assertLess(up, check)
            self.assertLess(check, gone)                               # deleted only once it is verified in the bucket
            self.assertIn("checkpoint-%d archived: 3100 bytes in s3://mcfrs-transcribe-labels/checkpoints/mcfrs-asr-1/frozen-s1/checkpoint-%d/" % (n, n), out)
        self.assertIn("checkpoints archived: 50 100 150 200 250", out)
        self.assertLess(out.index("checkpoint kept"), out.index("checkpoint-50 archived"))    # the last checkpoint first, as ever
        note = next(c for c in calls if "frozen-s1.archive.json" in c["cmd"])
        self.assertEqual(note["host"], "apogee-gs")
        for secret in ("AKIAFAKEKEY", "FAKESECRET", "FAKETOKEN"):
            self.assertNotIn(secret, out + " ".join(cmds))

    def test_an_archive_that_fails_is_reported_and_the_arm_stands(self):
        for env, word in (({"FAKE_FAIL": "checkpoint-100 s3://"}, "checkpoint-100"),):
            code, out, calls = self.kept_all(**env)
            self.assertEqual(code, 0, out)                             # the arm's results and its last checkpoint are safe
            self.assertIn("JOB OK", out)
            self.assertIn("CHECKPOINT NOT ARCHIVED: checkpoint-100 of frozen-s1", out)
            self.assertIn("checkpoints archived: 50 150 200 250; NOT ARCHIVED: 100", out)
            cmds = [c["cmd"] for c in calls]
            self.assertFalse(any(c.endswith("rm -rf ~/train/frozen-s1/checkpoint-100") for c in cmds))    # not verified: not deleted by itself

    def test_an_archive_whose_size_in_the_bucket_is_not_the_instances_is_not_verified_and_nothing_of_it_is_deleted(self):
        self.fake_aws()
        fake = pathlib.Path(self._tmp.name) / "bin/aws"                   # the last checkpoint arrives whole, the earlier ones short
        fake.write_text(fake.read_text().replace('echo "   Total Size: ${FAKE_S3_BYTES:-0}"',
                                                 'case "$*" in *checkpoint-300/*) echo "   Total Size: 3100" ;; *) echo "   Total Size: 2000" ;; esac'))
        code, out, calls = self.job(*ARGS, "--keep-in-s3", "--keep-checkpoints", FAKE_BYTES="3100")
        self.assertEqual(code, 0, out)
        self.assertIn("checkpoints archived: none; NOT ARCHIVED: 50 100 150 200 250", out)
        self.assertFalse(any("rm -rf ~/train/frozen-s1/checkpoint-" in c["cmd"] for c in calls))

    def test_without_the_room_for_them_an_arm_keeps_its_last_step_only_and_still_runs(self):
        code, out, calls = self.kept_all(FAKE_FAIL="-ge 35 ]")
        self.assertEqual(code, 0, out)
        self.assertIn("CHECKPOINTS NOT RETAINED", out)
        cmds = [c["cmd"] for c in calls]
        train = next(c for c in cmds if "train_qwen.py" in c)
        self.assertIn("--save_total_limit 2", train)
        self.assertNotIn("--keep_checkpoints", train)
        self.assertEqual(len([c for c in cmds if "aws s3 cp" in c]), 1)                # the last checkpoint, as ever
        self.assertFalse(any("checkpoint_record.py" in c for c in cmds))

    def test_the_1_7b_model_is_not_retained_and_a_kept_arm_gives_up_what_was_not_archived_when_the_disk_is_short(self):
        code, out, calls = self.kept_all("--start", "qwen3-asr-1.7b")
        self.assertEqual(code, 0, out)
        self.assertIn("CHECKPOINTS NOT RETAINED", out)
        self.log.unlink()
        code, out, calls = self.kept_all("--keep-weights", FAKE_FAIL="checkpoint-100 s3://")
        self.assertEqual(code, 0, out)
        guard = next(c["cmd"] for c in calls if "-ge 36 ]" in c["cmd"])               # this arm's folder stays on the instance
        self.assertIn("rm -rf checkpoint-100", guard)
        self.assertFalse(any(c["cmd"].endswith("rm -rf ~/train/frozen-s1") for c in calls))

    def test_keep_checkpoints_is_for_a_trained_arm_whose_last_checkpoint_is_kept(self):
        self.fake_aws()
        for args in ((*ARGS, "--keep-checkpoints"),                                    # nowhere to archive them
                     (*with_value(ARGS, "--arm", "gates-fp32"), "--gates-only", "--keep-in-s3", "--keep-checkpoints")):
            code, out, calls = self.job(*args)
            self.assertEqual(code, 2, args)
            self.assertEqual(calls, [])

    PI_IN = "111 22\n333 44"            # the build's checksum, then the audio's

    def test_audio_from_s3_pulls_the_clips_on_the_instance_and_copies_only_the_build(self):
        self.fake_aws()
        code, out, calls = self.job(*ARGS, "--no-setup", "--audio-from-s3", FAKE_INPUTS_PI=self.PI_IN,
                                    FAKE_INPUTS_INSTANCE="", FAKE_INPUTS_AFTER_SYNC="999 0\n333 44")
        self.assertEqual(code, 0, out)
        self.assertIn("JOB OK", out)
        cmds = [c["cmd"] for c in calls]
        sync = [c for c in cmds if "aws s3 sync" in c]
        self.assertEqual(len(sync), 1, cmds)
        self.assertIn("aws s3 sync --only-show-errors s3://mcfrs-transcribe-raw-data/clips/label/ /home/ubuntu/job/label/clips/", sync[0])
        self.assertIn("read -r", sync[0])                              # the credential arrives on standard input
        self.assertNotIn("--delete", sync[0])
        for c in cmds:
            for secret in ("AKIAFAKEKEY", "FAKESECRET", "FAKETOKEN"):
                self.assertNotIn(secret, c)
        self.assertNotIn("FAKESECRET", out)
        copies = [c for c in cmds if "tar -cf - datasets/v3" in c]
        self.assertEqual(len(copies), 1)
        self.assertNotIn("clips", copies[0])                           # the 670 MB did not pass through the Mac
        self.assertLess(cmds.index(sync[0]), cmds.index(copies[0]))
        self.assertEqual(len([c for c in self.aws_calls() if c.startswith("sts get-session-token")]), 1)

    def test_a_bucket_that_is_behind_or_cannot_be_read_falls_back_to_the_pi(self):
        self.fake_aws()
        for env in ({"FAKE_INPUTS_AFTER_SYNC": "999 0\n888 40"},              # the bucket lacks today's clips
                    {"FAKE_INPUTS_AFTER_SYNC": "999 0\n333 44", "FAKE_STS_RC": "1"},
                    {"FAKE_INPUTS_AFTER_SYNC": "999 0\n333 44", "FAKE_FAIL": "aws s3 sync"}):
            for log in (self.log, pathlib.Path(str(self.log) + ".aws")):
                if log.exists():
                    log.unlink()
            code, out, calls = self.job(*ARGS, "--no-setup", "--audio-from-s3", FAKE_INPUTS_PI=self.PI_IN,
                                        FAKE_INPUTS_INSTANCE="", **env)
            self.assertEqual(code, 0, (env, out))
            copies = [c["cmd"] for c in calls if "tar -cf - datasets/v3" in c["cmd"]]
            self.assertEqual(len(copies), 1, env)
            self.assertIn("clips", copies[0], env)
            self.assertIn("from the Pi", out)

    def test_audio_already_on_the_instance_is_not_pulled_again(self):
        self.fake_aws()
        code, out, calls = self.job(*ARGS, "--no-setup", "--audio-from-s3", FAKE_INPUTS_PI=self.PI_IN,
                                    FAKE_INPUTS_INSTANCE="999 0\n333 44")
        self.assertEqual(code, 0, out)
        self.assertEqual([c for c in calls if "aws s3 sync" in c["cmd"]], [])
        self.assertEqual(self.aws_calls(), [])

    def test_without_keep_in_s3_aws_is_never_called(self):
        self.fake_aws()
        code, out, _ = self.job(*ARGS)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.aws_calls(), [])

    def test_gates_only_asks_only_for_what_the_gates_use(self):
        # 2026-12-14: the gates were refused (exit 2) because --save-steps did not divide --steps 1.
        args = without(without(without(with_value(ARGS, "--arm", "gates-fp32"), "--steps"), "--seed"), "--lr")
        code, out, calls = self.job(*args, "--gates-only")
        self.assertEqual(code, 0, out)
        self.assertIn("GATES OK", out)
        self.assertEqual([c for c in calls if "train_qwen.py" in c["cmd"]], [])
        for missing in ("--freeze", "--weights"):                                # what the gates do use
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*without(args, missing), "--gates-only")
            self.assertEqual((code, calls), (2, []), missing)

    def test_inputs_already_on_the_instance_are_not_copied_again(self):
        # 2026-12-14: 6 to 8 minutes of every arm were the same 670 MB copied again.
        same = "111 22\n333 44"
        code, out, calls = self.job(*ARGS, "--no-setup", FAKE_INPUTS_PI=same, FAKE_INPUTS_INSTANCE=same)
        self.assertEqual(code, 0, out)
        cmds = [c["cmd"] for c in calls]
        self.assertEqual([c for c in cmds if "tar -cf - datasets/v3" in c], [])
        self.assertIn("already on the instance", out)
        self.assertTrue(any("job_checks.py build" in c for c in cmds))            # still checked there
        self.assertIn("JOB OK", out)

    def test_another_build_with_the_same_audio_copies_the_build_alone(self):
        # A fold is another build over the same clips: the 670 MB of audio is not sent again.
        code, out, calls = self.job(*ARGS, "--no-setup", FAKE_INPUTS_PI="111 22\n333 44", FAKE_INPUTS_INSTANCE="999 22\n333 44")
        self.assertEqual(code, 0, out)
        copies = [c["cmd"] for c in calls if "tar -cf - datasets/v3" in c["cmd"]]
        self.assertEqual(len(copies), 1)
        self.assertNotIn("clips", copies[0])
        self.assertIn("audio is already on the instance", out)

    def test_inputs_that_differ_or_cannot_be_listed_are_copied(self):
        for pi, there in (("111 22\n333 44", "111 22\n999 44"), ("111 22\n333 44", ""), ("", "")):
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*ARGS, "--no-setup", FAKE_INPUTS_PI=pi, FAKE_INPUTS_INSTANCE=there)
            self.assertEqual(code, 0, out)
            self.assertEqual(len([c for c in calls if "tar -cf - datasets/v3" in c["cmd"]]), 1, (pi, there))

    def test_gates_only_runs_the_three_gates_on_the_real_model_and_trains_nothing(self):
        code, out, calls = self.job(*with_value(ARGS, "--arm", "gates-fp32"), "--gates-only")
        self.assertEqual(code, 0, out)
        self.assertIn("GATES OK", out)
        self.assertNotIn("JOB OK", out)
        cmds = [c["cmd"] for c in calls]
        gates = next(c for c in cmds if "rehearsal_gates.py" in c)
        for piece in ("env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python", "--freeze audio", "--weights fp32", "--batch 8",
                      "--model ~/asr/models/qwen3-asr-p25-0.6b", "--train /home/ubuntu/job/label/datasets/v3/train.jsonl",
                      "--json ~/job/out/mcfrs-asr-1/gates-fp32/gates.json", "> ~/job/out/mcfrs-asr-1/gates-fp32/gates.log"):
            self.assertIn(piece, gates)
        self.assertEqual([c for c in cmds if "train_qwen.py" in c or "bakeoff.machine_run" in c], [])
        self.assertTrue(any("train-runs && tar" in c for c in cmds))             # the numbers come home
        self.assertTrue(any("md5sum" in c for c in cmds))

    def test_the_launchers_own_tests_run_on_the_machine_before_its_gates_and_a_failure_stops_there(self):
        # Frank, 2026-12-21: the two tests that need the training environment are a preflight, not an errand.
        # They had never run on a GPU (docs/RESUME.md); a session's first step is a gate, so they run there.
        code, out, calls = self.job(*with_value(ARGS, "--arm", "gates-fp32"), "--gates-only")
        self.assertEqual(code, 0, out)
        cmds = [c["cmd"] for c in calls]
        pre = next(c for c in cmds if "bakeoff.tests.test_weight_movement" in c)
        for piece in ("env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python -m unittest", "bakeoff.tests.test_gate_tools",
                      "> ~/job/out/mcfrs-asr-1/gates-fp32/preflight.log"):
            self.assertIn(piece, pre)
        self.assertLess(cmds.index(pre), cmds.index(next(c for c in cmds if "rehearsal_gates.py" in c)))
        self.assertIn("preflight", out)
        self.log.unlink()                                               # the fake's log is one file for the whole test
        code, out, calls = self.job(*with_value(ARGS, "--arm", "gates-fp32"), "--gates-only", FAKE_FAIL="bakeoff.tests.test_weight_movement")
        self.assertNotEqual(code, 0)
        self.assertNotIn("GATES OK", out)
        self.assertEqual([c for c in calls if "rehearsal_gates.py" in c["cmd"]], [])      # no gate after a failed preflight

    def test_a_gate_may_be_given_another_share_of_the_card_and_only_a_gate(self):
        # ADR 0016: the 1.7B model's fixed part is over four fifths of the card; its gate states nine tenths
        code, out, calls = self.job(*with_value(ARGS, "--arm", "gates-m2"), "--gates-only", "--memory-share", "0.9")
        self.assertEqual(code, 0, out)
        gates = next(c["cmd"] for c in calls if "rehearsal_gates.py" in c["cmd"])
        self.assertIn("--batch 8 --memory-share 0.9 --json", gates)
        self.assertIn("memory share 0.9", next(c["cmd"] for c in calls if "arm.txt" in c["cmd"]))
        self.log.unlink()
        plain = self.job(*with_value(ARGS, "--arm", "gates-plain"), "--gates-only")[2]
        self.assertNotIn("--memory-share", next(c["cmd"] for c in plain if "rehearsal_gates.py" in c["cmd"]))
        for bad in ("1.5", "0", "nine", "0.9; rm -rf ~"):
            self.log.unlink(missing_ok=True)
            code, _, calls = self.job(*with_value(ARGS, "--arm", "gates-bad"), "--gates-only", "--memory-share", bad)
            self.assertEqual((code, calls), (2, []), bad)
        code, _, calls = self.job(*ARGS, "--memory-share", "0.9")       # an arm that trains: the gate's option is not its own
        self.assertEqual((code, calls), (2, []))

    def test_a_gate_that_fails_is_a_failed_job_with_its_log_sent_home(self):
        code, out, calls = self.job(*with_value(ARGS, "--arm", "gates-fp32"), "--gates-only", FAKE_FAIL="rehearsal_gates.py")
        self.assertEqual(code, 1, out)
        self.assertNotIn("GATES OK", out)
        self.assertIn("logs salvaged", out)
        self.assertEqual([c for c in calls if "train_qwen.py" in c["cmd"]], [])

    def test_the_checkpoint_is_compared_with_the_starting_model_before_it_is_deleted(self):
        _, _, calls = self.job(*ARGS)
        move = next(c["cmd"] for c in calls if "weight_movement.py" in c["cmd"])
        self.assertIn("weight_movement.py ~/asr/models/qwen3-asr-p25-0.6b ~/train/frozen-s1/checkpoint-300 "
                      "--json ~/job/out/mcfrs-asr-1/frozen-s1/weights.json", move)
        self.assertIn("~/asr/venv-train/bin/python", move)

    def test_no_setup_skips_both_setup_scripts(self):
        code, out, calls = self.job(*ARGS, "--no-setup")
        self.assertEqual(code, 0, out)
        self.assertEqual([c for c in calls if "setup-" in c["cmd"]], [])

    def test_refused_before_any_call(self):
        bad = [without(ARGS, "--freeze"), without(ARGS, "--steps"), without(ARGS, "--seed"), without(ARGS, "--lr"),
               without(ARGS, "--weights"), with_value(ARGS, "--weights", "fp16"), with_value(ARGS, "--lr", "2e-5; x"),
               with_value(ARGS, "--commit", "main"), with_value(ARGS, "--ip", "host name"),
               without(ARGS, "--build"), with_value(ARGS, "--freeze", "some"),
               with_value(ARGS, "--run", "label-9"),               # not a training run name
               with_value(ARGS, "--arm", "Frozen S1"),             # becomes a folder and an engine name
               with_value(ARGS, "--steps", "320"),                 # no checkpoint is saved at step 320
               ARGS + ["--score", "train"]]
        for args in bad:
            code, out, calls = self.job(*args)
            self.assertEqual(code, 2, (args, out))
            self.assertEqual(calls, [], args)
            if self.log.exists():
                self.log.unlink()

    def test_terminate_ends_the_instance_only_after_the_results_are_verified(self):
        code, out, _ = self.job(*ARGS, "--terminate", "i-0abc", PYTHON=self.fake_python())
        self.assertEqual(code, 0, out)
        self.assertEqual(self.python_calls(), ["-m bakeoff.aws terminate i-0abc"])
        self.assertLess(out.index("JOB OK"), out.index("terminate i-0abc"))

    def test_a_failed_job_leaves_the_instance_up_for_its_logs(self):
        for env in ({"FAKE_FAIL": "train_qwen.py"}, {"FAKE_SUM_PI": "other"}):
            code, out, _ = self.job(*ARGS, "--terminate", "i-0abc", PYTHON=self.fake_python(), **env)
            self.assertEqual(code, 1, out)
            self.assertEqual(self.python_calls(), [])

    def test_a_terminate_that_fails_exits_3_and_says_the_results_are_safe(self):
        code, out, _ = self.job(*ARGS, "--terminate", "i-0abc", PYTHON=self.fake_python(1))
        self.assertEqual(code, 3, out)
        self.assertIn("JOB OK", out)
        self.assertIn("STILL ALIVE", out)

    def test_it_prints_the_command_that_scores_the_arm_on_its_own_held_out_days(self):
        _, out, _ = self.job(*ARGS)
        self.assertIn("mcfrs_transcribe.score", out)
        self.assertIn("--days arms", out)
        self.assertIn("--splits config/splits.json", out)
        self.assertIn("--system frozen-s1=corpus/label/train-runs/mcfrs-asr-1/frozen-s1", out)
        self.assertNotIn("frozen-s1/transcripts", out)             # the arm folder, so its own splits are read

    # The starting model (ADR 0015 section 4, arms M1 and M2): stock Qwen/Qwen3-ASR-0.6B and Qwen/Qwen3-ASR-1.7B.
    STOCK = ("qwen3-asr-0.6b", "qwen3-asr-1.7b")

    def test_the_starting_model_is_recorded_with_the_arm_and_is_qwen3_asr_p25_06b_unless_stated(self):
        code, out, calls = self.job(*ARGS)
        self.assertEqual(code, 0, out)
        train = next(c["cmd"] for c in calls if "train_qwen.py" in c["cmd"])
        self.assertIn("echo 'run mcfrs-asr-1 arm frozen-s1 commit abc1234 start qwen3-asr-p25-0.6b build v3 freeze audio ", train)
        self.assertIn("from qwen3-asr-p25-0.6b", out)

    def test_a_stated_starting_model_is_trained_from_recorded_and_what_the_weights_are_compared_with(self):
        for start in self.STOCK:
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*ARGS, "--start", start)
            self.assertEqual(code, 0, (start, out))
            cmds = [c["cmd"] for c in calls]
            train = next(c for c in cmds if "train_qwen.py" in c)
            self.assertIn("--model_path ~/asr/models/%s " % start, train)
            self.assertIn("commit abc1234 start %s build v3 freeze audio " % start, train)          # arm.txt
            move = next(c for c in cmds if "weight_movement.py" in c)
            self.assertIn("weight_movement.py ~/asr/models/%s ~/train/frozen-s1/checkpoint-300 " % start, move)
            self.assertEqual([c for c in cmds if "qwen3-asr-p25-0.6b" in c], [], start)
            self.assertIn("from %s" % start, out)

    def test_the_gates_run_on_the_stated_starting_model_and_record_it(self):
        # ADR 0015 section 4, M2: "memory gate first". The same three gates, on the model the arm starts from.
        args = with_value(with_value(ARGS, "--arm", "gates-m2"), "--freeze", "none")
        code, out, calls = self.job(*args, "--gates-only", "--start", "qwen3-asr-1.7b")
        self.assertEqual(code, 0, out)
        gates = next(c["cmd"] for c in calls if "rehearsal_gates.py" in c["cmd"])
        self.assertIn("--model ~/asr/models/qwen3-asr-1.7b ", gates)
        self.assertIn("echo 'run mcfrs-asr-1 gates gates-m2 commit abc1234 start qwen3-asr-1.7b build v3 freeze none ", gates)
        self.assertNotIn("qwen3-asr-p25-0.6b", gates)

    def test_a_starting_model_that_setup_does_not_fetch_is_refused_before_any_call(self):
        for bad in ("qwen3-asr-9b", "Qwen/Qwen3-ASR-1.7B", "../qwen3-asr-1.7b", "parakeet-tdt-0.6b-v3.nemo", ""):
            code, out, calls = self.job(*ARGS, "--start", bad)
            self.assertEqual((code, calls), (2, []), (bad, out))

    def test_the_starting_models_taken_are_the_qwen_models_setup_fetches(self):
        import re
        fetched = re.findall(r'^fetch "\$HF_QWEN_\w+" "\$HF_QWEN_\w+_REV" "\$ASR/models/([^"]+)"$',
                             (REPO / "infra/aws/setup-gpu.sh").read_text(), re.M)
        self.assertEqual(sorted(fetched), sorted(self.STOCK + ("qwen3-asr-p25-0.6b",)))
        taken = re.search(r"^STARTS='([^']+)'", JOB.read_text(), re.M).group(1).split()
        self.assertEqual(sorted(taken), sorted(fetched))                # the job's list is setup's, no more and no fewer
        for start in fetched:
            if self.log.exists():
                self.log.unlink()
            code, out, _ = self.job(*ARGS, "--start", start)
            self.assertEqual(code, 0, (start, out))

    # Token scores with every transcript (ADR 0015 section 4, "Held fixed in every arm"; H5).

    def test_every_arm_is_served_with_token_scores_kept_beside_its_transcripts(self):
        (entry,) = json.loads((REPO / "infra/aws/engine-checkpoint.json").read_text())["engines"]
        self.assertIn("--token-scores", entry["server"])
        self.assertEqual(entry["client"], ["--scores", "{out}.scores.json"])
        # nothing else about the way an arm is served moved: its name, its port, English, 512 new tokens
        self.assertEqual((entry["name"], entry["port"]), ("ARM_NAME", 18020))
        self.assertEqual([a for a in entry["server"] if a != "--token-scores"],
                         ["env", "-u", "LD_LIBRARY_PATH", "{asr}/venv-qwen/bin/python", "-m", "bakeoff.serve", "--backend", "qwen",
                          "--model", "CHECKPOINT_DIR", "--port", "{port}", "--language", "English", "--max-new-tokens", "512"])

    def test_the_token_scores_are_counted_against_the_transcripts_before_anything_comes_back(self):
        code, out, calls = self.job(*ARGS)
        self.assertEqual(code, 0, out)
        cmds = [c["cmd"] for c in calls]
        first = lambda text: next(i for i, c in enumerate(cmds) if text in c)
        self.assertLess(first("job_checks.py transcripts"), first("*.scores.json"))
        self.assertLess(first("*.scores.json"), first("train-runs && tar"))
        self.assertIn("~/job/score/frozen-s1/runs/mcfrs-asr-1.frozen-s1/out", cmds[first("*.scores.json")])
        self.assertEqual(calls[first("*.scores.json")]["host"], "ubuntu@203.0.113.9")

    def test_a_transcript_without_its_token_scores_fails_the_job_and_nothing_is_called_ok(self):
        code, out, calls = self.job(*ARGS, FAKE_FAIL="*.scores.json")
        self.assertEqual(code, 1, out)
        self.assertIn("JOB FAILED", out)
        self.assertIn("token scores", out)
        self.assertNotIn("JOB OK", out)
        self.assertIn("logs salvaged", out)
        self.assertEqual([c for c in calls if "train-runs && tar" in c["cmd"] and "failed" not in c["cmd"]], [])


class TestRemoteFragments(unittest.TestCase):
    """The remote command strings, run here against temporary folders: the fake ssh never runs them."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = pathlib.Path(self._tmp.name)
        (self.home / "bin").mkdir()
        fake = self.home / "bin/ssh"
        fake.write_text(FAKE_SSH)
        fake.chmod(0o755)
        self.log = self.home / "log.jsonl"
        env = dict(os.environ, PATH="%s:%s" % (self.home / "bin", os.environ["PATH"]), FAKE_LOG=str(self.log),
                   FAKE_SUM_PI=SUMS, FAKE_SUM_INSTANCE=SUMS, STEP_POLL="0")
        subprocess.run(["bash", str(JOB)] + ARGS, input="", capture_output=True, text=True, env=env, timeout=30)
        self.cmds = [json.loads(line)["cmd"] for line in self.log.read_text().splitlines()]

    def sh(self, script, cwd=None):
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30, cwd=cwd,
                              env=dict(os.environ, HOME=str(self.home)))

    def test_the_spec_written_on_the_instance_is_one_machine_run_can_load(self):
        from bakeoff import machine_run
        transcribe = next(c for c in self.cmds if "bakeoff.machine_run" in c)
        sed = next(part for part in transcribe.split(" && ") if part.startswith("sed "))
        spec_path = self.home / "job/score/frozen-s1/spec.json"
        spec_path.parent.mkdir(parents=True)
        r = self.sh("cd %s && %s" % (REPO, sed))
        self.assertEqual(r.returncode, 0, r.stderr)
        (spec,) = machine_run.load_spec(spec_path, self.home / "asr")
        self.assertEqual(spec.name, "frozen-s1")
        server = " ".join(spec.server)
        self.assertIn("--model %s/train/frozen-s1/checkpoint-300" % self.home, server)
        self.assertNotIn("{", server)
        self.assertIn("runs/mcfrs-asr-1.frozen-s1 ", next(c for c in self.cmds if "cp -r" in c and "transcripts" in c))
        self.assertIn("--token-scores", spec.server)                    # ADR 0015 section 4: scores with every transcript
        self.assertEqual(spec.client, ("--scores", "{out}.scores.json"))

    def run_folder(self, scores):
        """An engine's run folder as the harness leaves it for two clips, with token scores for `scores` of them."""
        run = self.home / "job/score/frozen-s1/runs/mcfrs-asr-1.frozen-s1"
        (run / "out").mkdir(parents=True, exist_ok=True)
        (run / "results.json").write_text("{}")
        for clip in ("a", "b"):
            (run / (clip + ".txt")).write_text("medic\n")
            (run / "out" / (clip + ".stdout")).write_text("medic\n")
        for clip in scores:
            (run / "out" / (clip + ".scores.json")).write_text('{"tokens": {}}\n')
        return run

    def test_the_count_of_token_scores_tells_a_whole_run_from_one_that_lacks_some(self):
        count = next(c for c in self.cmds if "*.scores.json" in c)
        self.run_folder(["a", "b"])
        self.assertEqual(self.sh(count).returncode, 0, count)
        (self.home / "job/score/frozen-s1/runs/mcfrs-asr-1.frozen-s1/out/b.scores.json").unlink()
        self.assertNotEqual(self.sh(count).returncode, 0)                # a transcript without its scores
        import shutil
        shutil.rmtree(self.home / "job/score/frozen-s1/runs/mcfrs-asr-1.frozen-s1")
        self.assertNotEqual(self.sh(count).returncode, 0)                # nothing at all is not "every one"
        (self.home / "job/score/frozen-s1/runs/mcfrs-asr-1.frozen-s1/out").mkdir(parents=True)
        self.assertNotEqual(self.sh(count).returncode, 0)                # none of either is not a match

    def test_the_token_scores_come_back_with_the_transcripts_and_are_not_counted_as_transcripts(self):
        self.run_folder(["a", "b"])
        for folder in ("job/score/frozen-s1/logs", "asr/versions", "train/frozen-s1/checkpoint-300", "job/out/mcfrs-asr-1/frozen-s1",
                       "job/label/datasets/v3"):
            (self.home / folder).mkdir(parents=True)
        for name in ("train/frozen-s1/checkpoint-300/trainer_state.json", "job/score/frozen-s1/machine-run.mcfrs-asr-1.json",
                     "job/label/datasets/v3/stats.json", "job/label/datasets/v3/splits.json"):
            (self.home / name).write_text("{}")
        made = next(c for c in self.cmds if "tar -C ~/job/out -cf -" in c and ".failed" not in c).split(" && tar -C ~/job/out")[0]
        r = self.sh(made.replace("/home/ubuntu/job/label", str(self.home / "job/label")))
        self.assertEqual(r.returncode, 0, r.stderr)
        back = self.home / "job/out/mcfrs-asr-1/frozen-s1/transcripts"
        self.assertEqual(sorted(p.name for p in back.glob("out/*.scores.json")), ["a.scores.json", "b.scores.json"])
        self.assertEqual(sorted(p.name for p in back.glob("*.txt")), ["a.txt", "b.txt"])       # the transcript files, as before
        manifest = self.home / "m.json"
        manifest.write_text(json.dumps({"format": 1, "clips": [{"id": "a"}, {"id": "b"}]}))
        check = lambda: subprocess.run(["python3", str(REPO / "infra/aws/job_checks.py"), "transcripts", str(manifest), str(back)],
                                       capture_output=True, text=True)
        self.assertEqual(check().returncode, 0)
        (back / "b.txt").unlink()                                        # its scores are still there, and are no transcript
        self.assertEqual(check().returncode, 1)

    def test_the_listing_tells_equal_folders_from_different_ones(self):
        listing = next(c for c in self.cmds if "md5sum" in c).split(" && ", 1)[1]
        for side in ("a", "b", "c"):
            d = self.home / side / "mcfrs-asr-1/frozen-s1/transcripts"
            d.mkdir(parents=True)
            (d / "x.txt").write_text("one")
        (self.home / "c/mcfrs-asr-1/frozen-s1/stale.txt").write_text("left over")
        out = {side: self.sh(listing, cwd=self.home / side).stdout for side in ("a", "b", "c")}
        self.assertEqual(out["a"], out["b"])
        self.assertNotEqual(out["a"], out["c"])
        self.assertRegex(out["a"], r"^mcfrs-asr-1/frozen-s1 1 [0-9a-f]{12}\n$")


# ------------------------------------------------------------------ --serve-only ----

STAGE0 = REPO / "infra/aws/engines-stage0.json"
SERVE = ["--ip", "203.0.113.9", "--run", "mcfrs-asr-1", "--commit", "abc1234", "--build", "v3", "--arm", "b0-1", "--serve-only",
         "--engine", "run1", "--model", "qwen3-asr-p25-0.6b"]
SERVE_SUMS = "mcfrs-asr-1/b0-1 55 abc"
TEN = ["--engine", "context-ten", "--context", "context/ten.json"]


def serve(*change, drop=()):
    """SERVE with some options replaced (name, value pairs) or dropped."""
    args = list(SERVE)
    for name in drop:
        args = without(args, name)
    for name, value in zip(change[::2], change[1::2]):
        args = with_value(args, name, value) if name in args else args + [name, value]
    return args


def stage0_entries():
    """{the name a step gives --engine: the entry of engines-stage0.json}."""
    entries = json.loads(STAGE0.read_text())["engines"]
    return {e["name"][len("STAGE0_NAME-"):] if e["name"].startswith("STAGE0_NAME-") else e["name"]: e for e in entries}


def model_of(entry):
    return entry["server"][entry["server"].index("--model") + 1]


def inner(cmd):
    """The command a detached step runs on the instance, out of the envelope remote-step.sh sends it in."""
    return cmd.split("<<'END_OF_REMOTE_STEP'\n", 1)[1].split("\nEND_OF_REMOTE_STEP", 1)[0]


class TestServeOnly(unittest.TestCase):
    """`--serve-only`: a model served as it is over one corpus, nothing trained (ADR 0015 section 4,
    "Stage 0"). The same fake ssh; nothing here loads a model."""
    setUp, tearDown, fake_python, python_calls = (TestTrainJob.setUp, TestTrainJob.tearDown, TestTrainJob.fake_python,
                                                  TestTrainJob.python_calls)

    def job(self, *args, **env):
        return TestTrainJob.job(self, *args, **dict({"FAKE_SUM_PI": SERVE_SUMS, "FAKE_SUM_INSTANCE": SERVE_SUMS}, **env))

    STEPS = ["- build", "setup-gpu.sh", "setup-train.sh", "git rev-parse HEAD", "tar -cf - datasets/v3", "job_checks.py build",
             "/config.json ]", "ln -s", "bakeoff.machine_run", "job_checks.py transcripts", "*.scores.json", "token_ceiling.py",
             "train-runs && tar", "- transcripts", "md5sum"]

    def test_it_sets_up_makes_the_corpus_serves_checks_copies_back_and_verifies_and_trains_nothing(self):
        code, out, calls = self.job(*SERVE)
        self.assertEqual(code, 0, out)
        self.assertIn("JOB OK", out)
        cmds = [c["cmd"] for c in calls]
        first = lambda text: next(i for i, c in enumerate(cmds) if text in c)
        order = [first(text) for text in self.STEPS]
        self.assertEqual(order, sorted(order), cmds)
        self.assertEqual(calls[first("- build")]["host"], "apogee-gs")                     # the preflight is on the Pi
        self.assertIn("[ ! -e train-runs/mcfrs-asr-1/b0-1 ]", cmds[first("- build")])       # a folder the Pi holds is refused
        for never in ("train_qwen.py", "rehearsal_gates.py", "weight_movement.py", "rm -rf ~/train", "aws s3"):
            self.assertEqual([c for c in cmds if never in c], [], never)

    def test_the_step_fills_the_stage_0_template_with_its_own_name_and_the_model_and_runs_one_entry(self):
        _, _, calls = self.job(*SERVE)
        run = inner(next(c["cmd"] for c in calls if "bakeoff.machine_run" in c["cmd"]))
        self.assertIn("sed -e 's|STAGE0_NAME|b0-1|g' -e \"s|STAGE0_MODEL|{asr}/models/qwen3-asr-p25-0.6b|g\" "
                      "infra/aws/engines-stage0.json > ~/job/score/b0-1/spec.json", run)
        self.assertIn("python3 -m bakeoff.machine_run --spec ~/job/score/b0-1/spec.json --asr ~/asr --corpus ~/job/score/b0-1 "
                      "--prefix mcfrs-asr-1 --engine b0-1-run1 > ~/job/out/mcfrs-asr-1/b0-1/transcribe.log", run)
        self.assertTrue(run.startswith("! curl -s -m 2 -o /dev/null http://127.0.0.1:18031/health && "), run)
        self.assertEqual(len([c for c in calls if "bakeoff.machine_run" in c["cmd"]]), 1)   # one model load, one corpus

    def test_the_corpus_is_the_builds_held_out_calls_unless_another_is_named(self):
        _, _, calls = self.job(*SERVE)
        made = next(c["cmd"] for c in calls if "ln -s" in c["cmd"])
        self.assertIn("rm -rf ~/job/score/b0-1 ~/job/out/mcfrs-asr-1/b0-1 && mkdir -p ~/job/score/b0-1 ~/job/out/mcfrs-asr-1/b0-1", made)
        self.assertIn("cp /home/ubuntu/job/label/datasets/v3/dev.manifest.json ~/job/score/b0-1/manifest.json && "
                      "ln -s /home/ubuntu/job/label/clips ~/job/score/b0-1/clips", made)
        self.assertNotIn("bakeoff.probes", made)
        self.assertIn("echo 'run mcfrs-asr-1 serve b0-1 commit abc1234 model qwen3-asr-p25-0.6b engine run1 corpus calls build v3 "
                      "scored dev context none' > ~/job/out/mcfrs-asr-1/b0-1/arm.txt", made)
        self.log.unlink()
        _, _, calls = self.job(*SERVE, "--score", "test", "--corpus", "calls")
        self.assertIn("datasets/v3/test.manifest.json", next(c["cmd"] for c in calls if "ln -s" in c["cmd"]))

    def test_a_cut_corpus_is_made_once_on_the_instance_from_the_builds_calls(self):
        for name, at in (("cut50", "0.50"), ("cut75", "0.75")):
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*serve("--corpus", name))
            self.assertEqual(code, 0, out)
            made = next(c["cmd"] for c in calls if "ln -s" in c["cmd"])
            side = "~/job/probes/v3/dev-%s" % name
            self.assertIn("[ -f %s/manifest.json ] || " % side, made)
            self.assertIn("python3 -m bakeoff.probes cut --corpus /home/ubuntu/job/label --manifest "
                          "/home/ubuntu/job/label/datasets/v3/dev.manifest.json --at %s --out %s" % (at, side), made)
            self.assertIn("cp %s/manifest.json ~/job/score/b0-1/manifest.json && ln -s %s/clips ~/job/score/b0-1/clips" % (side, side), made)
            self.assertIn(" corpus %s build v3 " % name, made)                           # arm.txt
            on_pi = next(c["cmd"] for c in calls if "- transcripts" in c["cmd"])          # a cut keeps its clips' IDs
            self.assertIn("- transcripts datasets/v3/dev.manifest.json train-runs/mcfrs-asr-1/b0-1/transcripts", on_pi)

    def test_the_noise_corpus_is_generated_on_the_instance_and_checked_on_the_pi_by_its_own_manifest(self):
        code, out, calls = self.job(*serve("--corpus", "noise"))
        self.assertEqual(code, 0, out)
        made = next(c["cmd"] for c in calls if "ln -s" in c["cmd"])
        self.assertIn("[ -f ~/job/probes/noise/manifest.json ] || ", made)
        self.assertIn("python3 -m bakeoff.probes noise --out ~/job/probes/noise", made)
        self.assertIn("ln -s ~/job/probes/noise/clips ~/job/score/b0-1/clips", made)
        on_pi = next(c for c in calls if "- transcripts" in c["cmd"])
        self.assertEqual(on_pi["host"], "apogee-gs")
        self.assertIn("- transcripts train-runs/mcfrs-asr-1/b0-1/manifest.json train-runs/mcfrs-asr-1/b0-1/transcripts", on_pi["cmd"])

    def test_a_kept_checkpoint_is_served_from_where_its_arm_left_it_and_stays_there(self):
        code, out, calls = self.job(*serve("--model", "a0-s1/checkpoint-300", "--arm", "probe-noise-a0", "--corpus", "noise"),
                                    FAKE_SUM_PI="mcfrs-asr-1/probe-noise-a0 9 abc", FAKE_SUM_INSTANCE="mcfrs-asr-1/probe-noise-a0 9 abc")
        self.assertEqual(code, 0, out)
        cmds = [c["cmd"] for c in calls]
        run = next(c for c in cmds if "bakeoff.machine_run" in c)
        self.assertIn("-e \"s|STAGE0_MODEL|$HOME/train/a0-s1/checkpoint-300|g\"", run)
        self.assertIn("--engine probe-noise-a0-run1 ", run)
        self.assertIn("token_ceiling.py ~/train/a0-s1/checkpoint-300 ~/job/score/probe-noise-a0/runs/mcfrs-asr-1.probe-noise-a0-run1 "
                      "--limit 512", next(c for c in cmds if "token_ceiling.py" in c))
        self.assertEqual([c for c in cmds if "rm -rf ~/train" in c], [])
        self.assertIn(" model a0-s1/checkpoint-300 engine run1 corpus noise ", next(c for c in cmds if "arm.txt" in c))

    def test_a_model_that_is_not_on_the_instance_fails_before_anything_is_made_and_says_which(self):
        # a checkpoint is there only if its arm ran in this session with --keep-weights
        for model, folder in (("a0-s1/checkpoint-300", "~/train/a0-s1/checkpoint-300"),
                              ("qwen3-asr-p25-0.6b", "~/asr/models/qwen3-asr-p25-0.6b")):
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*serve("--model", model))
            asked = next(c for c in calls if "/config.json ]" in c["cmd"])
            self.assertEqual((asked["cmd"], asked["host"]), ("[ -f %s/config.json ]" % folder, "ubuntu@203.0.113.9"))
            self.log.unlink()
            code, out, calls = self.job(*serve("--model", model), FAKE_FAIL="/config.json ]")
            self.assertEqual(code, 1, out)
            self.assertIn("JOB FAILED: the model to serve, %s, is not on the instance" % folder, out)
            self.assertEqual([c for c in calls if "rm -rf" in c["cmd"] or "bakeoff.machine_run" in c["cmd"]], [])

    def test_an_entry_that_names_its_own_model_takes_none_and_records_which(self):
        for engine, model in (("s1-qwen3-asr-0.6b", "qwen3-asr-0.6b"), ("s5-qwen3-asr-1.7b-windows", "qwen3-asr-1.7b")):
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*serve("--engine", engine, drop=["--model"]))
            self.assertEqual(code, 0, (engine, out))
            cmds = [c["cmd"] for c in calls]
            self.assertIn("--engine %s > " % engine, next(c for c in cmds if "bakeoff.machine_run" in c))
            self.assertIn(" model %s engine %s corpus calls " % (model, engine), next(c for c in cmds if "arm.txt" in c))
            self.assertIn("token_ceiling.py ~/asr/models/%s ~/job/score/b0-1/runs/mcfrs-asr-1.%s " % (model, engine),
                          next(c for c in cmds if "token_ceiling.py" in c))
            self.log.unlink()
            code, out, calls = self.job(*serve("--engine", engine))                       # --model with it: which would be served?
            self.assertEqual((code, calls), (2, []), engine)

    def test_what_the_script_knows_of_each_entry_is_what_the_template_says(self):
        import re
        known = {name: fields for name, fields in re.findall(r"^    ([a-z0-9.-]+)\) (ENTRY_[^;]*) ;;$", JOB.read_text(), re.M)}
        entries = stage0_entries()
        self.assertEqual(sorted(known), sorted(entries))
        for name, e in entries.items():
            fields = dict(f.split("=") for f in known[name].split())
            self.assertEqual(int(fields["ENTRY_PORT"]), e["port"], name)
            model = model_of(e)
            self.assertEqual(fields.get("ENTRY_MODEL"), None if model == "STAGE0_MODEL" else model.replace("{asr}/models/", ""), name)
            client = e.get("client", [])
            wants = client[client.index("--context-file") + 1] if "--context-file" in client else None
            self.assertEqual("{corpus}/context/%s.json" % fields["ENTRY_CONTEXT"] if "ENTRY_CONTEXT" in fields else None, wants, name)
            self.assertEqual(fields.get("ENTRY_SCORES", "1") == "1", "--scores" in client, name)
            self.assertEqual("--scores" in client, "--token-scores" in e["server"], name)
            self.assertNotIn("--host", e["server"], name)                                 # bakeoff.serve stays on 127.0.0.1
            if self.log.exists():
                self.log.unlink()
            args = serve("--engine", name, drop=[] if model == "STAGE0_MODEL" else ["--model"])
            code, out, calls = self.job(*(args + (["--context", "context/x.json"] if wants else [])))
            self.assertEqual(code, 0, (name, out))
            run = next(c["cmd"] for c in calls if "bakeoff.machine_run" in c["cmd"])
            self.assertIn("http://127.0.0.1:%d/health" % e["port"], run, name)
            self.assertEqual(any("*.scores.json" in c["cmd"] for c in calls), "--scores" in client, name)

    def test_the_one_entry_without_token_scores_is_not_asked_for_any(self):
        code, out, calls = self.job(*serve("--engine", "plain"))
        self.assertEqual(code, 0, out)
        self.assertEqual([c for c in calls if "scores.json" in c["cmd"]], [])
        self.assertIn("--engine b0-1-plain ", next(c["cmd"] for c in calls if "bakeoff.machine_run" in c["cmd"]))

    def test_context_words_come_from_the_pi_to_the_instance_and_are_checked_before_the_model_loads(self):
        for engine, name in (("context-ten", "ten"), ("context-roster", "roster")):
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*serve("--engine", engine, "--context", "context/%s-v1.json" % name))
            self.assertEqual(code, 0, (engine, out))
            cmds = [c["cmd"] for c in calls]
            first = lambda text: next(i for i, c in enumerate(cmds) if text in c)
            there = first("[ -s context/%s-v1.json ]" % name)
            self.assertEqual(calls[there]["host"], "apogee-gs")
            self.assertLess(there, first("git rev-parse HEAD"))                           # asked before anything is set up
            sent = first("cat context/%s-v1.json" % name)
            self.assertEqual(calls[sent]["host"], "apogee-gs")
            got = first("cat > ~/job/score/b0-1/context/%s.json" % name)                  # where the entry reads it
            self.assertEqual(calls[got]["host"], "ubuntu@203.0.113.9")
            check = first("python3 -m bakeoff.probes context check ~/job/score/b0-1/context/%s.json "
                          "--manifest ~/job/score/b0-1/manifest.json" % name)
            self.assertLess(first("ln -s"), sent)
            self.assertLess(got, check)
            self.assertLess(check, first("bakeoff.machine_run"))
            self.assertIn(" context context/%s-v1.json' > " % name, cmds[first("arm.txt")])
            self.assertIn("--engine b0-1-%s " % engine, cmds[first("bakeoff.machine_run")])
            packed = next(c for c in cmds if "tar -C ~/job/out -cf -" in c and ".failed" not in c)
            self.assertIn("context.json", cmds[check] + packed)                           # the words that were sent come back

    def test_a_context_file_that_is_missing_or_does_not_cover_the_corpus_fails_before_any_model_loads(self):
        for failing in ("[ -s context/ten.json ]", "cat context/ten.json", "bakeoff.probes context check"):
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*serve(*TEN), FAKE_FAIL=failing)
            self.assertEqual(code, 1, (failing, out))
            self.assertIn("JOB FAILED", out)
            self.assertIn("context", out)
            self.assertEqual([c for c in calls if "bakeoff.machine_run" in c["cmd"]], [], failing)

    def test_what_comes_back_is_the_steps_own_folder_with_transcripts_scores_logs_and_the_corpus_manifest(self):
        _, _, calls = self.job(*SERVE)
        back = [c["cmd"] for c in calls if c["host"] == "apogee-gs" and "-xf -" in c["cmd"]]
        self.assertEqual(len(back), 1, back)
        self.assertIn("corpus/label/train-runs", back[0])
        packed = next(c["cmd"] for c in calls if c["host"] != "apogee-gs" and "tar -C ~/job/out -cf -" in c["cmd"])
        self.assertEqual(packed.split("tar -C ~/job/out -cf - ")[1].split(), ["mcfrs-asr-1/b0-1"])
        made = packed.split("tar -C ~/job/out")[0]
        self.assertIn("cp -r ~/job/score/b0-1/runs/mcfrs-asr-1.b0-1-run1 ~/job/out/mcfrs-asr-1/b0-1/transcripts", made)
        for piece in ("server-logs", "versions", "~/job/score/b0-1/manifest.json", "spec.json", "machine-run.mcfrs-asr-1.json",
                      "stats.json", "splits.json"):
            self.assertIn(piece, made)
        self.assertNotIn("~/train", packed)
        self.assertNotIn("clips", packed)                                                # audio never comes back
        listings = [c for c in calls if "md5sum" in c["cmd"]]
        self.assertEqual([c["host"] for c in listings], ["ubuntu@203.0.113.9", "apogee-gs"])
        self.assertTrue(listings[0]["cmd"].startswith("cd ~/job/out && for r in mcfrs-asr-1/b0-1;"))

    def test_a_failure_at_any_step_stops_there_and_never_says_ok(self):
        for n, failing in enumerate(self.STEPS):
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*SERVE, FAKE_FAIL=failing)
            self.assertEqual(code, 1, (failing, out))
            self.assertIn("JOB FAILED", out)
            self.assertNotIn("JOB OK", out)
            cmds = [c["cmd"] for c in calls]
            for later in self.STEPS[n + 1:]:
                if later not in failing and failing not in later:
                    self.assertEqual([c for c in cmds if later in c and "failed" not in c], [], (failing, later))

    def test_a_failure_once_serving_started_sends_the_logs_home_under_another_name(self):
        for failing in ("ln -s", "bakeoff.machine_run", "job_checks.py transcripts", "*.scores.json"):
            if self.log.exists():
                self.log.unlink()
            code, out, calls = self.job(*SERVE, FAKE_FAIL=failing)
            self.assertIn("logs salvaged", out, failing)
            packed = next(c["cmd"] for c in calls if "b0-1.failed" in c["cmd"] and c["host"] != "apogee-gs")
            self.assertIn("runs/mcfrs-asr-1.b0-1-run1/results.json", packed)             # the engine's own run folder
            self.assertNotIn(".txt", packed)

    def test_results_that_differ_on_the_pi_or_a_listing_that_fails_exit_1(self):
        for env in ({"FAKE_SUM_PI": "mcfrs-asr-1/b0-1 54 abc"}, {"FAKE_SUM_PI": "", "FAKE_SUM_INSTANCE": ""},
                    {"FAKE_FAIL": "md5sum", "FAKE_FAIL_HOST": "apogee-gs"}):
            code, out, _ = self.job(*SERVE, **env)
            self.assertEqual(code, 1, (env, out))
            self.assertNotIn("JOB OK", out)

    def test_refused_before_any_call(self):
        bad = [serve(drop=["--engine"]), serve("--engine", "run9"), serve("--engine", "b0-run1"), serve("--engine", "STAGE0_NAME-run1"),
               serve(drop=["--model"]),                                  # an entry that serves --model, and none given
               serve("--model", "Qwen/Qwen3-ASR-1.7B"), serve("--model", "../qwen3-asr-1.7b"), serve("--model", "qwen3-asr-9b"),
               serve("--model", "a0-s1/checkpoint-"), serve("--model", "a0-s1/checkpoint-300/x"), serve("--model", "A0/checkpoint-3"),
               serve("--corpus", "cut00"), serve("--corpus", "cut5"), serve("--corpus", "cut100"), serve("--corpus", "test"),
               serve("--engine", "context-ten"),                         # context words, and no file of them
               serve("--context", "context/ten.json"),                   # a file of them, and an entry that sends none
               serve(*TEN[:2], "--context", "../ten.json"), serve(*TEN[:2], "--context", "/home/x/ten.json"),
               serve(*TEN[:2], "--context", "context/ten.txt"), serve(*TEN[:2], "--context", "context/te n.json"),
               SERVE + ["--steps", "300"], SERVE + ["--freeze", "none"], SERVE + ["--weights", "fp32"], SERVE + ["--seed", "1"],
               SERVE + ["--lr", "2e-5"], SERVE + ["--keep-weights"], SERVE + ["--keep-in-s3"], SERVE + ["--gates-only"],
               SERVE + ["--setup-only"], serve("--arm", "B0 1"), serve("--run", "label-9"), serve(drop=["--build"]),
               serve("--score", "train"),
               ARGS + ["--engine", "run1"], ARGS + ["--model", "qwen3-asr-0.6b"], ARGS + ["--corpus", "noise"],     # a training step
               ARGS + ["--context", "context/ten.json"]]
        for args in bad:
            code, out, calls = self.job(*args)
            self.assertEqual(code, 2, (args, out))
            self.assertEqual(calls, [], args)
            if self.log.exists():
                self.log.unlink()

    def test_terminate_ends_the_instance_only_after_the_results_are_verified(self):
        code, out, _ = self.job(*SERVE, "--terminate", "i-0abc", PYTHON=self.fake_python())
        self.assertEqual(code, 0, out)
        self.assertEqual(self.python_calls(), ["-m bakeoff.aws terminate i-0abc"])
        self.assertLess(out.index("JOB OK"), out.index("terminate i-0abc"))
        pathlib.Path(str(self.log) + ".python").unlink()
        code, out, _ = self.job(*SERVE, "--terminate", "i-0abc", PYTHON=self.fake_python(), FAKE_FAIL="bakeoff.machine_run")
        self.assertEqual((code, self.python_calls()), (1, []), out)

    def test_no_setup_and_inputs_already_there_are_as_for_any_step(self):
        same = "111 22\n333 44"
        code, out, calls = self.job(*SERVE, "--no-setup", FAKE_INPUTS_PI=same, FAKE_INPUTS_INSTANCE=same)
        self.assertEqual(code, 0, out)
        cmds = [c["cmd"] for c in calls]
        self.assertEqual([c for c in cmds if "setup-" in c or "tar -cf - datasets/v3" in c], [])
        self.assertTrue(any("job_checks.py build" in c for c in cmds))


class ServeHome(unittest.TestCase):
    """A stand-in for the instance's home folder: the checkout, and a build of two generated calls."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = pathlib.Path(self._tmp.name).resolve()
        (self.home / "bin").mkdir()
        fake = self.home / "bin/ssh"
        fake.write_text(FAKE_SSH)
        fake.chmod(0o755)
        (self.home / "mcfrs-dispatch-transcribe").symlink_to(REPO)       # the instance's checkout
        from bakeoff import corpus
        from bakeoff.tests.helpers import add_transmission, utc
        self.label = self.home / "job/label"
        for n, seconds in enumerate((20.0, 12.0)):
            add_transmission(self.home / "spool", utc(2026, 12, 4, 15, n, 0), 4005, seconds)
        self.ids = [c["id"] for c in corpus.select(self.home / "spool", self.label, {4005}).selected]
        build = self.label / "datasets/v3"
        build.mkdir(parents=True)
        (build / "dev.manifest.json").write_text((self.label / "manifest.json").read_text())

    def cmds(self, *args):
        log = self.home / "log.jsonl"
        if log.exists():
            log.unlink()
        env = dict(os.environ, PATH="%s:%s" % (self.home / "bin", os.environ["PATH"]), FAKE_LOG=str(log),
                   FAKE_SUM_PI=SERVE_SUMS, FAKE_SUM_INSTANCE=SERVE_SUMS, STEP_POLL="0")
        p = subprocess.run(["bash", str(JOB)] + list(args), input="", capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return [json.loads(line)["cmd"] for line in log.read_text().splitlines()]

    def sh(self, script):
        return subprocess.run(["bash", "-c", script.replace("/home/ubuntu/job/label", str(self.label))], capture_output=True,
                              text=True, timeout=60, env=dict(os.environ, HOME=str(self.home)))

    def frames(self, path):
        import wave
        with wave.open(str(path), "rb") as w:
            return w.getnframes()


class TestServeFragments(ServeHome):
    """The serve step's remote commands, run here against temporary folders with generated audio."""

    def test_the_spec_written_on_the_instance_holds_the_steps_entry_with_the_model_filled_in(self):
        from bakeoff import machine_run
        for model, folder in (("qwen3-asr-p25-0.6b", self.home / "asr/models/qwen3-asr-p25-0.6b"),
                              ("a0-s1/checkpoint-300", self.home / "train/a0-s1/checkpoint-300")):
            run = inner(next(c for c in self.cmds(*serve("--model", model)) if "bakeoff.machine_run" in c))
            sed = next(part for part in run.split(" && ") if part.startswith("sed "))
            (self.home / "job/score/b0-1").mkdir(parents=True, exist_ok=True)
            r = self.sh("cd %s && %s" % (REPO, sed))
            self.assertEqual(r.returncode, 0, r.stderr)
            spec = {s.name: s for s in machine_run.load_spec(self.home / "job/score/b0-1/spec.json", self.home / "asr")}
            self.assertEqual(len(spec), len(stage0_entries()))
            entry = spec["b0-1-run1"]                                     # the name the step asks machine_run for
            self.assertEqual(entry.server[entry.server.index("--model") + 1], str(folder))
            self.assertNotIn("STAGE0", " ".join(" ".join(s.server) for s in spec.values()))
            self.assertEqual(spec["s1-qwen3-asr-0.6b"].server[spec["s1-qwen3-asr-0.6b"].server.index("--model") + 1],
                             str(self.home / "asr/models/qwen3-asr-0.6b"))

    def test_the_calls_corpus_is_the_builds_manifest_over_the_instances_audio(self):
        r = self.sh(inner(next(c for c in self.cmds(*SERVE) if "ln -s" in c)))
        self.assertEqual(r.returncode, 0, r.stderr)
        from bakeoff import corpus
        side = self.home / "job/score/b0-1"
        self.assertEqual([c["id"] for c in corpus.load_manifest(side)], self.ids)
        for c in corpus.load_manifest(side):
            self.assertEqual(self.frames(side / c["wav"]), self.frames(self.label / c["wav"]))
        self.assertIn("serve b0-1", (self.home / "job/out/mcfrs-asr-1/b0-1/arm.txt").read_text())

    def test_a_cut_corpus_holds_the_first_share_of_each_call_and_a_second_step_does_not_make_it_again(self):
        from bakeoff import corpus
        r = self.sh(inner(next(c for c in self.cmds(*serve("--corpus", "cut75")) if "ln -s" in c)))
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        side = self.home / "job/score/b0-1"
        clips = corpus.load_manifest(side)
        self.assertEqual([c["id"] for c in clips], self.ids)             # the IDs of the calls, so one context file serves both
        self.assertEqual(json.loads((side / "manifest.json").read_text())["probe"], {"kind": "cut", "at": 0.75})
        for c in clips:
            self.assertEqual(self.frames(side / c["wav"]), int(self.frames(self.label / c["wav"]) * 0.75))
        kept = self.home / "job/probes/v3/dev-cut75"
        stamp = (kept / "manifest.json").stat().st_mtime_ns
        r = self.sh(inner(next(c for c in self.cmds(*serve("--corpus", "cut75", "--arm", "probe-cut75-s3", *TEN)) if "ln -s" in c)))
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertEqual((kept / "manifest.json").stat().st_mtime_ns, stamp)
        self.assertEqual(len(corpus.load_manifest(self.home / "job/score/probe-cut75-s3")), 2)
        self.assertEqual(self.frames(self.home / "job/score/probe-cut75-s3/clips" / (self.ids[0] + ".wav")),
                         int(20.0 * 8000 * 0.75))
        for c in corpus.load_manifest(self.label):                       # the calls themselves are untouched
            self.assertEqual(self.frames(self.label / c["wav"]), int(c["duration_s"] * 8000))

    def test_a_cut_that_stopped_half_way_is_made_again(self):
        half = self.home / "job/probes/v3/dev-cut50"
        (half / "clips").mkdir(parents=True)                             # clips written, no manifest: the step died
        (half / "clips/stale.wav").write_text("x")
        r = self.sh(inner(next(c for c in self.cmds(*serve("--corpus", "cut50")) if "ln -s" in c)))
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertFalse((half / "clips/stale.wav").exists())
        self.assertTrue((half / "manifest.json").is_file())

    def test_the_noise_corpus_is_generated_once_and_its_manifest_is_the_steps(self):
        from bakeoff import corpus, probes
        r = self.sh(inner(next(c for c in self.cmds(*serve("--corpus", "noise")) if "ln -s" in c)))
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        side = self.home / "job/score/b0-1"
        clips = corpus.load_manifest(side)
        self.assertEqual(len(clips), len(probes.NOISE_KINDS) * len(probes.NOISE_SECONDS))
        self.assertTrue(all((side / c["wav"]).is_file() for c in clips))

    def test_the_context_check_on_the_instance_passes_a_file_that_covers_the_corpus_and_fails_one_that_does_not(self):
        cmds = self.cmds(*serve(*TEN))
        self.assertEqual(self.sh(inner(next(c for c in cmds if "ln -s" in c))).returncode, 0)
        check = next(c for c in cmds if "bakeoff.probes context check" in c)
        context = self.home / "job/score/b0-1/context"
        context.mkdir()
        (context / "ten.json").write_text(json.dumps({c: ["Medic 799"] for c in self.ids}))
        r = self.sh(check)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        out = self.home / "job/out/mcfrs-asr-1/b0-1"
        self.assertIn("2 clips", (out / "context.txt").read_text())
        self.assertEqual(json.loads((out / "context.json").read_text()), {c: ["Medic 799"] for c in self.ids})
        (context / "ten.json").write_text(json.dumps({self.ids[0]: ["Medic 799"]}))
        self.assertNotEqual(self.sh(check).returncode, 0)
        self.assertIn("1 of 2 clips", (out / "context.txt").read_text())

    def test_what_is_packed_for_the_pi_holds_the_transcripts_their_scores_and_the_manifest_and_no_audio(self):
        cmds = self.cmds(*SERVE)
        self.assertEqual(self.sh(inner(next(c for c in cmds if "ln -s" in c))).returncode, 0)
        side = self.home / "job/score/b0-1"
        run = side / "runs/mcfrs-asr-1.b0-1-run1"
        (run / "out").mkdir(parents=True)
        for clip in self.ids:
            (run / (clip + ".txt")).write_text("medic\n")
            (run / "out" / (clip + ".scores.json")).write_text("{}\n")
        for folder in (side / "logs", self.home / "asr/versions"):
            folder.mkdir(parents=True)
        for path in (side / "spec.json", side / "machine-run.mcfrs-asr-1.json", self.label / "datasets/v3/stats.json",
                     self.label / "datasets/v3/splits.json"):
            path.write_text("{}")
        self.assertEqual(self.sh(next(c for c in cmds if "*.scores.json" in c)).returncode, 0)
        packed = next(c for c in cmds if "tar -C ~/job/out -cf -" in c and ".failed" not in c)
        r = self.sh(packed.replace("tar -C ~/job/out -cf - mcfrs-asr-1/b0-1", "tar -C ~/job/out -cf ~/back.tar mcfrs-asr-1/b0-1"))
        self.assertEqual(r.returncode, 0, r.stderr)
        import tarfile
        with tarfile.open(self.home / "back.tar") as tar:
            names = tar.getnames()
        got = sorted(n[len("mcfrs-asr-1/b0-1/"):] for n in names if "." in n.rsplit("/", 1)[-1])
        self.assertEqual(got, sorted(["arm.txt", "machine.txt", "manifest.json", "spec.json", "machine-run.mcfrs-asr-1.json", "stats.json", "splits.json"]
                                     + ["transcripts/%s.txt" % c for c in self.ids]
                                     + ["transcripts/out/%s.scores.json" % c for c in self.ids]))
        self.assertEqual([n for n in names if n.endswith(".wav")], [])
        manifest = self.home / "job/out/mcfrs-asr-1/b0-1/manifest.json"
        check = subprocess.run(["python3", str(REPO / "infra/aws/job_checks.py"), "transcripts", str(manifest),
                                str(self.home / "job/out/mcfrs-asr-1/b0-1/transcripts")], capture_output=True, text=True)
        self.assertEqual(check.returncode, 0, check.stderr)


# A stand-in for ~/asr/venv-qwen/bin/python on the instance: started as the template's entries start
# bakeoff.serve, it answers the way that server does for the options it was given, and loads nothing.
STAND_IN_PYTHON = r"""#!PYTHON
import argparse, http.server, json, os, sys
assert sys.argv[1:3] == ["-m", "bakeoff.serve"], sys.argv
p = argparse.ArgumentParser()
p.add_argument("--backend", required=True)
p.add_argument("--model", required=True)
p.add_argument("--port", type=int, required=True)
p.add_argument("--language")
p.add_argument("--max-new-tokens", type=int)
p.add_argument("--token-scores", action="store_true")
p.add_argument("--encoder-windows", action="store_true")
a = p.parse_args(sys.argv[3:])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(b"{}")
    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        context = raw.split(b'name="context"\r\n\r\n')[1].split(b"\r\n")[0].decode() if b'name="context"' in raw else ""
        reply = {"text": "served %s language %s%s" % (os.path.basename(a.model), a.language, " heard " + context if context else "")}
        if a.token_scores:
            reply.update(language=a.language or "", tokens={"id": [5], "piece": ["served"], "logprob": [-0.1], "entropy": [0.3]})
        if context:
            reply["context_chars"] = len(context)
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, format, *args):
        pass
http.server.HTTPServer(("127.0.0.1", a.port), H).serve_forever()
"""


@unittest.skipUnless(__import__("shutil").which("curl"), "the step asks the port with curl")
class TestServeStepOnOneMachine(ServeHome):
    """A serve step's own commands for the instance, run here in their order against the real
    template, the real harness and client, and a stand-in for the server: what the fake ssh
    cannot show, that the pieces the script names fit each other."""

    def setUp(self):
        super().setUp()
        import sys
        fake = self.home / "asr/venv-qwen/bin/python"
        fake.parent.mkdir(parents=True)
        fake.write_text(STAND_IN_PYTHON.replace("PYTHON", sys.executable, 1))
        fake.chmod(0o755)
        for model in ("asr/models/qwen3-asr-p25-0.6b", "asr/models/qwen3-asr-0.6b", "train/a0-s1/checkpoint-300"):
            (self.home / model).mkdir(parents=True)
            (self.home / model / "config.json").write_text("{}")

    def step(self, *args, context=None, name="b0-1"):
        """Run the step's commands for the instance up to the checks; return (its folder there, the commands)."""
        cmds = self.cmds(*args)
        pick = lambda text: next(c for c in cmds if text in c)
        self.assertEqual(self.sh(pick("/config.json ]")).returncode, 0)
        r = self.sh(inner(pick("ln -s")))
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        side = self.home / "job/score" / name
        if context is not None:                                          # what the copy from the Pi leaves there
            sent = pick("cat > ~/job/score/%s/context/" % name)
            target = self.home / sent.split("cat > ~/")[1]
            target.parent.mkdir(parents=True)
            target.write_text(json.dumps(context))
            r = self.sh(pick("bakeoff.probes context check"))
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        return side, cmds

    def transcribe(self, cmds):
        return self.sh(inner(next(c for c in cmds if "bakeoff.machine_run" in c)).replace("~/mcfrs-dispatch-transcribe", str(REPO)))

    def checks(self, cmds):
        """(one transcript per clip?, one file of token scores per transcript?) as the step asks them."""
        transcripts = self.sh(next(c for c in cmds if "job_checks.py transcripts" in c))
        scores = [c for c in cmds if "*.scores.json" in c]
        return transcripts.returncode == 0, self.sh(scores[0]).returncode == 0 if scores else None

    def test_the_model_as_it_is_leaves_a_transcript_and_its_token_scores_for_every_call(self):
        side, cmds = self.step(*SERVE)
        r = self.transcribe(cmds)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout + (self.home / "job/out/mcfrs-asr-1/b0-1/transcribe.log").read_text())
        run = side / "runs/mcfrs-asr-1.b0-1-run1"                         # where the step looks, and what it copies back
        for clip in self.ids:
            self.assertEqual((run / (clip + ".txt")).read_text(), "served qwen3-asr-p25-0.6b language English\n")
            scores = json.loads((run / "out" / (clip + ".scores.json")).read_text())
            self.assertEqual(scores["tokens"]["piece"], ["served"])
            self.assertNotIn("text", scores)
        self.assertEqual(self.checks(cmds), (True, True))
        summary = json.loads((side / "machine-run.mcfrs-asr-1.json").read_text())
        self.assertEqual([(e["name"], e["status"]) for e in summary["engines"]], [("b0-1-run1", "ok")])     # one entry, one load
        (run / "out" / (self.ids[0] + ".scores.json")).unlink()
        self.assertEqual(self.checks(cmds), (True, False))                # a transcript without its scores is caught

    def test_the_plain_entry_leaves_the_same_transcripts_and_no_token_scores(self):
        side, cmds = self.step(*serve("--engine", "plain"))
        self.assertEqual(self.transcribe(cmds).returncode, 0)
        run = side / "runs/mcfrs-asr-1.b0-1-plain"
        self.assertEqual([(run / (c + ".txt")).read_text() for c in self.ids], ["served qwen3-asr-p25-0.6b language English\n"] * 2)
        self.assertEqual(list(run.glob("out/*.scores.json")), [])
        self.assertEqual(self.checks(cmds), (True, None))                 # and it is asked for none

    def test_each_call_gets_its_own_context_words_and_the_server_says_it_used_them(self):
        words = {self.ids[0]: ["Medic 799", "Paramedic Engine 799"], self.ids[1]: []}
        side, cmds = self.step(*serve(*TEN), context=words)
        self.assertEqual(self.transcribe(cmds).returncode, 0, (self.home / "job/out/mcfrs-asr-1/b0-1/transcribe.log").read_text())
        run = side / "runs/mcfrs-asr-1.b0-1-context-ten"
        self.assertEqual((run / (self.ids[0] + ".txt")).read_text(),
                         "served qwen3-asr-p25-0.6b language English heard Medic 799, Paramedic Engine 799\n")
        self.assertEqual((run / (self.ids[1] + ".txt")).read_text(), "served qwen3-asr-p25-0.6b language English\n")   # none, on purpose
        self.assertEqual(self.checks(cmds), (True, True))

    def test_a_context_file_that_lost_a_call_after_the_check_fails_that_call_and_so_the_step(self):
        side, cmds = self.step(*serve(*TEN), context={c: ["Medic 799"] for c in self.ids})
        (side / "context/ten.json").write_text(json.dumps({self.ids[0]: ["Medic 799"]}))
        self.transcribe(cmds)                                             # the harness records a failed clip and goes on
        run = side / "runs/mcfrs-asr-1.b0-1-context-ten"
        self.assertEqual(sorted(p.name for p in run.glob("*.txt")), [self.ids[0] + ".txt"])      # no transcript without its words
        self.assertEqual(self.checks(cmds)[0], False)                     # which the count of transcripts catches

    def test_a_kept_checkpoint_and_an_entry_with_its_own_model_are_what_the_server_is_started_on(self):
        side, cmds = self.step(*serve("--model", "a0-s1/checkpoint-300", "--corpus", "noise"))
        self.assertEqual(self.transcribe(cmds).returncode, 0, (self.home / "job/out/mcfrs-asr-1/b0-1/transcribe.log").read_text())
        run = side / "runs/mcfrs-asr-1.b0-1-run1"
        texts = {p.read_text() for p in run.glob("*.txt")}
        self.assertEqual(texts, {"served checkpoint-300 language English\n"})
        self.assertEqual(len(list(run.glob("*.txt"))), 12)                # every noise clip
        self.assertEqual(self.checks(cmds), (True, True))
        side, cmds = self.step(*serve("--engine", "s1-qwen3-asr-0.6b", drop=["--model"]))
        self.assertEqual(self.transcribe(cmds).returncode, 0)
        self.assertEqual({p.read_text() for p in (side / "runs/mcfrs-asr-1.s1-qwen3-asr-0.6b").glob("*.txt")},
                         {"served qwen3-asr-0.6b language English\n"})

    def test_the_language_is_not_forced_in_the_entry_that_leaves_it_open(self):
        side, cmds = self.step(*serve("--engine", "language-open"))
        self.assertEqual(self.transcribe(cmds).returncode, 0)
        self.assertEqual({p.read_text() for p in (side / "runs/mcfrs-asr-1.b0-1-language-open").glob("*.txt")},
                         {"served qwen3-asr-p25-0.6b language None\n"})


if __name__ == "__main__":
    unittest.main()
