"""infra/status.sh: one command for where everything stands. It must say so, and exit
non-zero, when a part could not be asked: a status that passes without having looked is the
failure this repository has had before (~/code/CLAUDE.md, "a check that looked like it was
checking")."""
import os
import pathlib
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "infra/status.sh"


class TestStatusAll(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.bin = pathlib.Path(self._tmp.name)
        self.fake("ssh", 'echo "PI SAYS: gold: train 1, dev 2, test 3"; exit ${FAKE_SSH_RC:-0}')
        self.fake("aws-status", 'echo "Nothing tagged Project=mcfrs is alive in us-east-1."; exit ${FAKE_AWS_RC:-0}')

    def fake(self, name, body):
        f = self.bin / name
        f.write_text("#!/bin/bash\n" + body + "\n")
        f.chmod(0o755)

    def run_status(self, **env):
        return subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, timeout=60, cwd=REPO,
                              env=dict(os.environ, PATH="%s:%s" % (self.bin, os.environ["PATH"]),
                                       STATUS_AWS=str(self.bin / "aws-status"), STATUS_NO_FETCH="1", **env))

    def test_it_reports_the_checkout_aws_and_the_pi_and_exits_0_when_all_answered(self):
        r = self.run_status()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for piece in ("== this checkout", "== AWS", "Nothing tagged", "== the Pi", "PI SAYS: gold"):
            self.assertIn(piece, r.stdout)
        self.assertIn("ALL PARTS ANSWERED", r.stdout)

    def test_a_pi_that_cannot_be_reached_is_said_and_fails(self):
        r = self.run_status(FAKE_SSH_RC="255")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("COULD NOT ASK: the Pi", r.stdout)
        self.assertNotIn("ALL PARTS ANSWERED", r.stdout)
        self.assertIn("== AWS", r.stdout)                      # the other parts are still reported

    def test_aws_that_could_not_be_asked_or_has_something_alive_fails(self):
        for rc in ("1", "3"):
            r = self.run_status(FAKE_AWS_RC=rc)
            self.assertNotEqual(r.returncode, 0, rc)
            self.assertIn("AWS", r.stdout.split("NOT ALL")[1] if "NOT ALL" in r.stdout else "")
            self.assertNotIn("ALL PARTS ANSWERED", r.stdout)


if __name__ == "__main__":
    unittest.main()
