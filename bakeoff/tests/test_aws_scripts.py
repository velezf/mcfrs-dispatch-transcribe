"""Frank's emergency stop scripts, infra/aws/stop-all.sh and status.sh (ADR 0007).

They run the real scripts with a fake `aws` first on PATH. The fake keeps instances
and volumes in JSON files, answers the scripts' queries the way the real CLI's
`--output text` would, and logs every call.
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
STOP = REPO / "infra/aws/stop-all.sh"
STATUS = REPO / "infra/aws/status.sh"

FAKE_AWS = r'''#!PYTHON
import json, os, sys
state = os.environ["FAKE_STATE"]
args = sys.argv[1:]
with open(os.path.join(state, "log.jsonl"), "a") as f:
    f.write(json.dumps(args) + "\n")
def load(name):
    with open(os.path.join(state, name)) as f:
        return json.load(f)
def save(name, data):
    with open(os.path.join(state, name), "w") as f:
        json.dump(data, f)
cmd = " ".join(a for a in args[:3] if not a.startswith("--"))
fail = os.environ.get("FAKE_FAIL", "")
if fail and fail in cmd:
    sys.stderr.write("An error occurred (UnauthorizedOperation) when calling %s\n" % cmd)
    sys.exit(254)
if cmd.startswith("sts get-caller-identity"):
    print("arn:aws:iam::000000000000:user/test")
elif cmd.startswith("ec2 describe-instances"):
    for i in load("instances.json"):
        print("\t".join([i["id"], i["type"], i["state"], i["launch"], i["name"]]))
elif cmd.startswith("ec2 describe-volumes"):
    for v in load("volumes.json"):
        print("\t".join([v["id"], v["state"], str(v["size"])]))
elif cmd.startswith("ec2 describe-images"):
    if os.path.exists(os.path.join(state, "images.json")):
        for i in load("images.json"):
            print("\t".join([i["id"], i["name"], i["state"], i["created"]]))
elif cmd.startswith("ec2 terminate-instances"):
    ids = args[args.index("--instance-ids") + 1:]
    ids = [a for a in ids if a.startswith("i-")]
    save("instances.json", [i for i in load("instances.json") if i["id"] not in ids])
    save("volumes.json", [v for v in load("volumes.json") if v.get("attached_to") not in ids])
elif cmd.startswith("ec2 wait instance-terminated"):
    pass
elif cmd.startswith("ec2 delete-volume"):
    vid = args[args.index("--volume-id") + 1]
    save("volumes.json", [v for v in load("volumes.json") if v["id"] != vid])
else:
    sys.stderr.write("fake aws: unexpected call %r\n" % args)
    sys.exit(99)
'''.replace("PYTHON", sys.executable)


def gpu(iid, state="running"):
    return {"id": iid, "type": "g6.xlarge", "state": state, "launch": "2026-12-04T10:00:00+00:00",
            "name": "mcfrs-bakeoff-g6.xlarge"}


class ScriptCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self._tmp.name)
        self.state, bin_dir = root / "state", root / "bin"
        self.state.mkdir()
        bin_dir.mkdir()
        fake = bin_dir / "aws"
        fake.write_text(FAKE_AWS)
        fake.chmod(0o755)
        self.env = dict(os.environ, PATH="%s:%s" % (bin_dir, os.environ["PATH"]), FAKE_STATE=str(self.state))
        self.env.pop("AWS_PROFILE", None)
        self.world([], [])

    def tearDown(self):
        self._tmp.cleanup()

    def world(self, instances, volumes):
        (self.state / "instances.json").write_text(json.dumps(instances))
        (self.state / "volumes.json").write_text(json.dumps(volumes))

    def run_script(self, script, *args, stdin="", **env):
        p = subprocess.run(["bash", str(script)] + list(args), input=stdin, capture_output=True, text=True,
                           env=dict(self.env, **env), timeout=30)
        return p.returncode, p.stdout + p.stderr

    def calls(self, prefix=""):
        log = self.state / "log.jsonl"
        if not log.exists():
            return []
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        return [c for c in calls if " ".join(a for a in c[:3] if not a.startswith("--")).startswith(prefix)]

    def left(self):
        return (json.loads((self.state / "instances.json").read_text()),
                json.loads((self.state / "volumes.json").read_text()))


class TestStatus(ScriptCase):
    def test_nothing_alive_exits_0(self):
        code, out = self.run_script(STATUS)
        self.assertEqual(code, 0, out)
        self.assertIn("Nothing tagged Project=mcfrs is alive", out)

    def test_lists_what_is_alive_exits_1_and_changes_nothing(self):
        self.world([gpu("i-0aaa")], [{"id": "vol-1", "state": "in-use", "size": 125, "attached_to": "i-0aaa"}])
        code, out = self.run_script(STATUS)
        self.assertEqual(code, 1, out)
        self.assertIn("i-0aaa", out)
        self.assertIn("vol-1", out)
        self.assertEqual(self.calls("ec2 terminate-instances") + self.calls("ec2 delete-volume"), [])

    def test_an_image_kept_on_purpose_is_listed_but_is_not_alive(self):
        # ADR 0012: an image costs storage every month, so the check always shows it.
        (self.state / "images.json").write_text(json.dumps([
            {"id": "ami-0abc", "name": "mcfrs-gpu-2026-12-13", "state": "available", "created": "2026-12-13T15:00:00.000Z"}]))
        code, out = self.run_script(STATUS)
        self.assertEqual(code, 0, out)
        self.assertIn("Nothing tagged Project=mcfrs is alive", out)
        self.assertIn("ami-0abc", out)
        self.assertIn("kept on purpose", out)
        [call] = self.calls("ec2 describe-images")
        self.assertEqual(call[call.index("--owners") + 1], "self")

    def test_no_image_is_said_plainly(self):
        code, out = self.run_script(STATUS)
        self.assertEqual(code, 0, out)
        self.assertIn("No image is kept", out)

    def test_images_that_cannot_be_listed_exit_3(self):
        code, out = self.run_script(STATUS, FAKE_FAIL="ec2 describe-images")
        self.assertEqual(code, 3, out)

    def test_every_call_names_the_region_and_describes_filter_on_the_project_tag(self):
        self.run_script(STATUS)
        calls = self.calls()
        self.assertTrue(calls)
        for c in calls:
            self.assertEqual(c[c.index("--region") + 1], "us-east-1", c)
        for c in self.calls("ec2 describe"):
            self.assertIn("Name=tag:Project,Values=mcfrs", c)

    def test_credentials_aws_refuses_are_not_reported_as_nothing_alive(self):
        self.world([gpu("i-0aaa")], [])
        for refused in ("sts get-caller-identity", "ec2 describe-instances", "ec2 describe-volumes"):
            with self.subTest(refused=refused):
                code, out = self.run_script(STATUS, FAKE_FAIL=refused)
                self.assertEqual(code, 3, out)
                self.assertNotIn("Nothing tagged", out)
                self.assertIn("UnauthorizedOperation", out)
                self.assertIn("could not ask AWS", out)


class TestStopAll(ScriptCase):
    def setUp(self):
        super().setUp()
        self.world([gpu("i-0aaa"), gpu("i-0bbb", "stopped")],
                   [{"id": "vol-1", "state": "in-use", "size": 125, "attached_to": "i-0aaa"},
                    {"id": "vol-9", "state": "available", "size": 125}])

    def test_answer_other_than_yes_changes_nothing(self):
        code, out = self.run_script(STOP, stdin="no\n")
        self.assertNotEqual(code, 0)
        self.assertIn("Nothing changed", out)
        self.assertEqual(self.calls("ec2 terminate-instances"), [])
        self.assertEqual(len(self.left()[0]), 2)

    def test_yes_terminates_waits_deletes_leftover_volumes_and_ends_clean(self):
        code, out = self.run_script(STOP, stdin="yes\n")
        self.assertEqual(code, 0, out)
        [term] = self.calls("ec2 terminate-instances")
        self.assertIn("i-0aaa", term)
        self.assertIn("i-0bbb", term)
        [wait] = self.calls("ec2 wait instance-terminated")
        self.assertIn("i-0aaa", wait)
        self.assertEqual([c[c.index("--volume-id") + 1] for c in self.calls("ec2 delete-volume")], ["vol-9"])
        self.assertEqual(self.left(), ([], []))
        self.assertIn("Nothing tagged Project=mcfrs is alive", out)

    def test_flag_yes_needs_no_answer(self):
        code, out = self.run_script(STOP, "--yes")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.left(), ([], []))

    def test_only_available_volumes_are_deleted_directly(self):
        self.world([], [{"id": "vol-2", "state": "in-use", "size": 60, "attached_to": "i-other"},
                        {"id": "vol-3", "state": "available", "size": 60}])
        code, out = self.run_script(STOP, "--yes")
        self.assertEqual([c[c.index("--volume-id") + 1] for c in self.calls("ec2 delete-volume")], ["vol-3"])
        self.assertEqual(code, 1, out)              # vol-2 is still there, so not clean
        self.assertIn("vol-2", out)

    def test_nothing_alive_does_nothing_and_exits_0(self):
        self.world([], [])
        code, out = self.run_script(STOP, "--yes")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.calls("ec2 terminate-instances") + self.calls("ec2 delete-volume"), [])

    def test_a_refused_terminate_exits_nonzero(self):
        code, out = self.run_script(STOP, "--yes", FAKE_FAIL="terminate-instances")
        self.assertNotEqual(code, 0)
        self.assertIn("UnauthorizedOperation", out)

    def test_a_refused_listing_stops_before_anything_is_terminated(self):
        code, out = self.run_script(STOP, "--yes", FAKE_FAIL="ec2 describe-volumes")
        self.assertEqual(code, 3, out)
        self.assertNotIn("Nothing tagged", out)
        self.assertEqual(self.calls("ec2 terminate-instances"), [])

    def test_profile_flag_is_passed_to_aws(self):
        self.run_script(STOP, "--yes", "--profile", "mcfrs-transcribe")
        self.assertTrue(self.calls("ec2 terminate-instances"))
        for c in self.calls():
            self.assertEqual(c[c.index("--profile") + 1], "mcfrs-transcribe", c)

    def test_unknown_argument_exits_2(self):
        code, _ = self.run_script(STOP, "--force")
        self.assertEqual(code, 2)
        self.assertEqual(self.calls(), [])


if __name__ == "__main__":
    unittest.main()
