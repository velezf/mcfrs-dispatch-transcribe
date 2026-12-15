"""infra/aws/apt-wait.sh: the setup scripts wait for the package lock instead of failing on it.

2026-12-14: in the first minutes after a launch from the kept image, Ubuntu's automatic
update held /var/lib/dpkg/lock-frontend and setup-gpu.sh failed at its first package step.
Run here with a fake `sudo` and a fake `fuser` first on PATH; the fake says the lock is held
for its first FAKE_HELD calls.
"""
import os
import pathlib
import re
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
WAIT = REPO / "infra/aws/apt-wait.sh"

FAKE_FUSER = r'''#!/bin/bash
n=$(cat "$FAKE_COUNT" 2>/dev/null || echo 0); n=$((n + 1)); echo $n > "$FAKE_COUNT"
echo "$@" > "$FAKE_COUNT.args"
[ "$n" -le "${FAKE_HELD:-0}" ]      # exit 0: a process holds one of the files
'''


class TestAptWait(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name, text in (("fuser", FAKE_FUSER), ("sudo", '#!/bin/bash\nexec "$@"\n')):
            (self.bin / name).write_text(text)
            (self.bin / name).chmod(0o755)
        self.count = self.root / "count"

    def tearDown(self):
        self._tmp.cleanup()

    def wait(self, path=None, **env):
        env = dict(os.environ, PATH=path or "%s:%s" % (self.bin, os.environ["PATH"]), FAKE_COUNT=str(self.count),
                   APT_WAIT_PAUSE="0", **env)
        p = subprocess.run(["bash", str(WAIT)], capture_output=True, text=True, env=env, timeout=30)
        return p.returncode, p.stdout + p.stderr

    def test_a_free_lock_returns_at_once(self):
        code, out = self.wait()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.count.read_text().strip(), "1")

    def test_it_asks_about_the_three_lock_files(self):
        self.wait()
        asked = (self.root / "count.args").read_text()
        for lock in ("/var/lib/dpkg/lock-frontend", "/var/lib/dpkg/lock", "/var/lib/apt/lists/lock"):
            self.assertIn(lock, asked)

    def test_a_held_lock_is_waited_for_and_the_wait_is_said(self):
        code, out = self.wait(FAKE_HELD="3")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.count.read_text().strip(), "4")
        self.assertIn("package lock", out)

    def test_a_lock_never_released_exits_1_and_says_so(self):
        code, out = self.wait(FAKE_HELD="99", APT_WAIT_TRIES="5")
        self.assertEqual(code, 1, out)
        self.assertEqual(self.count.read_text().strip(), "5")
        self.assertIn("still held", out)

    def test_without_fuser_it_fails_instead_of_reporting_a_free_lock(self):
        (self.bin / "fuser").unlink()
        code, out = self.wait(path="%s:/bin" % self.bin)        # /bin has bash and seq, not fuser
        self.assertEqual(code, 1, out)
        self.assertIn("fuser", out)

    def test_every_setup_script_waits_before_its_first_package_command(self):
        for name in ("setup-gpu.sh", "setup-train.sh", "setup-arm.sh"):
            with self.subTest(script=name):
                lines = (REPO / "infra/aws" / name).read_text().splitlines()
                code = [(i, l) for i, l in enumerate(lines) if not l.lstrip().startswith("#")]
                apt = [i for i, l in code if "apt-get" in l]
                waits = [i for i, l in code if "apt-wait.sh" in l and re.search(r"\|\|\s*(exit|\{)", l)]
                self.assertTrue(apt and waits, name)
                self.assertLess(min(waits), min(apt), name)
