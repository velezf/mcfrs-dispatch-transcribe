"""infra/aws/remote-step.sh: a long step on an instance outlives the SSH connection.

On 2026-12-15 a dropped connection failed a labeling job whose engines were still running,
and the instance idled. Here `bk` (the scripts' ssh to the instance) is a shell function
that runs the remote command for real in a temporary home, and fails as ssh does, with
255, when a line of the drops file says so.
"""
import os
import pathlib
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
LIB = REPO / "infra/aws/remote-step.sh"

BK = r'''
set -uo pipefail
bk() {   # the n-th call does what the n-th word of $DROPS says: ok, drop (never arrives), lost (runs, reply lost)
  n=$(( $(cat "$HOME/n" 2>/dev/null || echo 0) + 1 )); echo $n > "$HOME/n"
  set -- "$1" $DROPS; how=$(shift $n 2>/dev/null && echo "${1:-ok}")
  [ "$how" = drop ] && return 255
  bash -c "$CMD_PREFIX$(printf '%s' "$REMOTE")"; rc=$?
  [ "$how" = lost ] && return 255
  return $rc
}
'''.replace('set -- "$1" $DROPS;', 'REMOTE=$1; set -- "$1" $DROPS;')


class RemoteStep(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = pathlib.Path(self._tmp.name)

    def sh(self, body, drops="", tries="20"):
        env = dict(os.environ, HOME=str(self.home), DROPS=drops, CMD_PREFIX="", STEP_POLL="0.1", STEP_TRIES=tries)
        p = subprocess.run(["bash", "-c", BK + '. "%s"\n' % LIB + body], capture_output=True, text=True, env=env,
                           timeout=30, stdin=subprocess.DEVNULL)
        return p.returncode, p.stdout + p.stderr

    def ran(self):
        f = self.home / "ran"
        return len(f.read_text().split()) if f.exists() else 0

    def test_a_step_returns_its_own_exit_status(self):
        self.assertEqual(self.sh('long "echo x >> ~/ran"; echo "rc $?"')[1].strip(), "rc 0")
        self.assertIn("rc 7", self.sh('long "echo x >> ~/ran; exit 7"; echo "rc $?"')[1])
        self.assertEqual(self.ran(), 2)

    def test_a_connection_lost_while_it_runs_changes_nothing(self):
        code, out = self.sh('long "sleep 0.6; echo x >> ~/ran"; echo "rc $?"', drops="ok ok drop drop drop ok lost")
        self.assertIn("rc 0", out)
        self.assertEqual(self.ran(), 1)

    def test_a_step_that_failed_while_out_of_reach_is_still_a_failure(self):
        self.assertIn("rc 3", self.sh('long "exit 3"; echo "rc $?"', drops="ok drop drop")[1])

    def test_a_start_whose_reply_was_lost_is_not_started_twice(self):
        _, out = self.sh('long "echo x >> ~/ran; sleep 0.3"; echo "rc $?"', drops="lost lost ok")
        self.assertIn("rc 0", out)
        self.assertEqual(self.ran(), 1)

    def test_a_start_that_never_arrived_is_sent_again(self):
        _, out = self.sh('long "echo x >> ~/ran"; echo "rc $?"', drops="drop drop ok")
        self.assertIn("rc 0", out)
        self.assertEqual(self.ran(), 1)

    def test_an_instance_out_of_reach_for_good_fails_and_says_so(self):
        _, out = self.sh('long "sleep 0.1"; echo "rc $?"', drops="ok " + "drop " * 50, tries="5")
        self.assertNotIn("rc 0", out)
        self.assertIn("out of reach", out)

    def test_a_step_killed_without_a_status_fails(self):
        _, out = self.sh('long "kill -9 \\$PPID \\$\\$"; echo "rc $?"')
        self.assertNotIn("rc 0", out)
        self.assertIn("without an exit status", out)

    def test_quotes_dollars_and_lines_reach_the_step_as_written(self):
        self.sh("""long "echo 'a \\"b\\"' \\$HOME | sed -e 's|b|c|' > ~/said" """)
        self.assertEqual((self.home / "said").read_text(), 'a "c" %s\n' % self.home)

    def test_two_steps_do_not_share_a_status(self):
        _, out = self.sh('long "exit 4"; echo "rc $?"; long "true"; echo "rc $?"')
        self.assertEqual([x for x in out.split("\n") if x.startswith("rc")], ["rc 4", "rc 0"])

    def test_again_retries_a_copy_and_gives_up_in_the_end(self):
        _, out = self.sh('copy() { echo x >> ~/ran; [ $(wc -l < ~/ran) -ge 3 ]; }; again copy; echo "rc $?"')
        self.assertIn("rc 0", out)
        self.assertEqual(self.ran(), 3)
        _, out = self.sh('never() { echo x >> ~/tried; false; }; again never; echo "rc $?"')
        self.assertIn("rc 1", out)
        self.assertEqual(len((self.home / "tried").read_text().split()), 3)

    def test_ask_repeats_only_a_lost_connection(self):
        _, out = self.sh('ask "echo x >> ~/ran; exit 1"; echo "rc $?"')
        self.assertIn("rc 1", out)
        self.assertEqual(self.ran(), 1)                                   # an answer of no is an answer
        (self.home / "n").unlink()
        _, out = self.sh('ask "echo there"; echo "rc $?"', drops="drop drop ok")
        self.assertIn("there\nrc 0", out)


class LongStepsUseIt(unittest.TestCase):
    """No step that takes minutes may hang on one connection again."""

    def test_every_long_command_goes_through_long(self):
        for name, works in (("run-job.sh", ("setup-$KIND.sh", "bakeoff.machine_run")),
                            ("train-job.sh", ("setup-gpu.sh >", "setup-train.sh >", "rehearsal_gates.py --script",
                                              "train_qwen.py --script", "weight_movement.py $START",
                                              "bakeoff.machine_run --spec", "token_ceiling.py ~"))):
            lines = (REPO / "infra/aws" / name).read_text().splitlines()
            for work in works:
                hits = [x for x in lines if work in x and not x.lstrip().startswith("#")]
                self.assertTrue(hits, (name, work))
                for x in hits:
                    self.assertTrue(x.lstrip().startswith("long "), (name, x[:90]))


if __name__ == "__main__":
    unittest.main()
