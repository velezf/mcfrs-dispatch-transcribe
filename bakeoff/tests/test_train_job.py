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

    def test_the_log_must_show_the_freeze_by_name_the_loss_setting_and_the_attention_path(self):
        # job_checks.py knows a freeze as frozen or not; the launcher's own lines say the rest (ADR 0015 F18 to F20)
        for freeze, known_as, says in (("audio", "audio", "[train_qwen] frozen audio ("),
                                       ("audio+projector", "audio", "[train_qwen] frozen audio+projector ("),
                                       ("none", "none", "[train_qwen] nothing frozen:")):
            if self.log.exists():
                self.log.unlink()
            _, _, calls = self.job(*with_value(ARGS, "--freeze", freeze))
            check = next(c["cmd"] for c in calls if "job_checks.py trainlog" in c["cmd"])
            self.assertIn("trainlog ~/job/out/mcfrs-asr-1/frozen-s1/train.log --freeze %s --steps 300" % known_as, check)
            for line in (says, "[train_qwen] accepts_loss_kwargs False", "[train_qwen] attention path: "):
                self.assertIn("grep -qF '%s' ~/job/out/mcfrs-asr-1/frozen-s1/train.log" % line, check)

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

    LOG = ("[train_qwen] padding side right, checked on every batch\n[train_qwen] weights fp32\n"
           "[train_qwen] accepts_loss_kwargs False: the trainer divides the loss over accumulated batches itself (ADR 0015 F19)\n"
           "[train_qwen] attention path: audio_tower reports sdpa; the rest reports sdpa; flash_attn not installed; "
           "the encoder's 8-second windows not applied (ADR 0015 F18: only flash_attention_2 applies them)\n"
           "FROZEN\n")
    AUDIO = "[train_qwen] frozen audio (the encoder in audio_tower; its projector proj1, proj2 trains): 7 parameters; training 9"
    WHOLE = "[train_qwen] frozen audio+projector (all of audio_tower): 11 parameters; training 5"

    def log_check(self, text):
        """The checks on the training log that the job adds to job_checks.py's, run on `text`."""
        check = next(c for c in self.cmds if "job_checks.py trainlog" in c)
        greps = [part for part in check.split(" && ") if part.startswith("grep ")]
        self.assertEqual(len(greps), 3, check)
        log = self.home / "job/out/mcfrs-asr-1/frozen-s1/train.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(text)
        return self.sh(" && ".join(greps)).returncode

    def test_the_log_of_the_stated_freeze_passes(self):                     # ARGS state --freeze audio
        self.assertEqual(self.log_check(self.LOG.replace("FROZEN", self.AUDIO)), 0)

    def test_a_log_of_the_other_freeze_or_of_a_launcher_before_adr_0015_fails(self):
        before = "[train_qwen] frozen audio_tower: 186376192 parameters; training 596049920"       # the whole audio part
        for frozen in (self.WHOLE, before, "[train_qwen] nothing frozen: training 16"):
            self.assertEqual(self.log_check(self.LOG.replace("FROZEN", frozen)), 1, frozen)

    def test_a_log_without_the_loss_setting_or_the_attention_path_fails(self):
        whole = self.LOG.replace("FROZEN", self.AUDIO)
        for missing in ("accepts_loss_kwargs False", "attention path: "):
            cut = "".join(line for line in whole.splitlines(True) if missing not in line)
            self.assertEqual(self.log_check(cut), 1, missing)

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


if __name__ == "__main__":
    unittest.main()
