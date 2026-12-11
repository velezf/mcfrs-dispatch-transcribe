"""The check to run on the Pi after a reboot, infra/pi/after-reboot.sh.

They run the real script with fake `systemctl`, `vcgencmd` and `sdr-mode` first on
PATH, a temporary spool, and a temporary copy of the Pi 5's power folder. The fakes
answer from JSON files and log every call, so the tests can also hold the script to
this repo's rule: it reads, and never switches anything.
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "infra/pi/after-reboot.sh"

FAKE = r'''#!PYTHON
import json, os, sys
state = os.environ["FAKE_STATE"]
name = os.path.basename(sys.argv[0])
args = sys.argv[1:]
with open(os.path.join(state, "log.jsonl"), "a") as f:
    f.write(json.dumps([name] + args) + "\n")
with open(os.path.join(state, "world.json")) as f:
    world = json.load(f)
if name == "vcgencmd":
    if world.get("throttled") is None:
        sys.stderr.write("VCHI initialization failed\n")
        sys.exit(255)
    print("throttled=" + world["throttled"])
elif name == "systemctl":
    scope = "user" if "--user" in args else "system"
    rest = [a for a in args if a != "--user"]
    if rest[:1] != ["is-active"] or len(rest) != 2:
        sys.stderr.write("fake systemctl: unexpected call %r\n" % args)
        sys.exit(99)
    if scope in world.get("no_bus", []):
        sys.stderr.write("Failed to connect to bus: No medium found\n")
        sys.exit(1)
    unit_state = world["units"].get(scope + ":" + rest[1], "inactive")
    print(unit_state)
    sys.exit(0 if unit_state == "active" else 3)
else:
    sys.exit(0)
'''.replace("PYTHON", sys.executable)

GOOD_UNITS = {
    "system:mcfrs-scanner.service": "active",
    "system:mcfrs-calltap.service": "active",
    "user:mcfrs-transcribe-archive.timer": "active",
    "user:mcfrs-label-page.service": "active",
}


class AfterReboot(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self._tmp.name)
        self.state, bin_dir = root / "state", root / "bin"
        self.spool, self.power = root / "calls", root / "power"
        for d in (self.state, bin_dir, self.spool, self.power):
            d.mkdir()
        for name in ("systemctl", "vcgencmd", "sdr-mode"):
            fake = bin_dir / name
            fake.write_text(FAKE)
            fake.chmod(0o755)
        self.env = dict(os.environ, PATH="%s:%s" % (bin_dir, os.environ["PATH"]), FAKE_STATE=str(self.state),
                        AFTER_REBOOT_POWER_DIR=str(self.power))
        self.world()
        self.supply(5000, reset=0)
        self.call(age_min=1)

    def tearDown(self):
        self._tmp.cleanup()

    def world(self, throttled: "str | None" = "0x0", no_bus=()):
        (self.state / "world.json").write_text(json.dumps(
            {"throttled": throttled, "no_bus": list(no_bus), "units": GOOD_UNITS}))

    def units(self, **changed):
        """Good units, with the named ones changed; keys are 'scope:unit'."""
        merged = dict(GOOD_UNITS, **changed)
        (self.state / "world.json").write_text(json.dumps({"throttled": "0x0", "no_bus": [], "units": merged}))

    def supply(self, milliamps, reset):
        (self.power / "max_current").write_bytes(milliamps.to_bytes(4, "big"))
        (self.power / "power_reset").write_bytes(reset.to_bytes(4, "big"))

    def call(self, age_min):
        day = self.spool / "2026-12-10"
        day.mkdir(exist_ok=True)
        f = day / ("call_%d.wav" % age_min)
        f.write_bytes(b"RIFF")
        t = time.time() - age_min * 60
        os.utime(f, (t, t))

    def run_script(self, *args, **env):
        p = subprocess.run(["bash", str(SCRIPT), "--spool", str(self.spool)] + list(args), capture_output=True,
                           text=True, env=dict(self.env, **env), timeout=30)
        return p.returncode, p.stdout + p.stderr

    def calls(self):
        log = self.state / "log.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    # --- everything as it should be ---

    def test_all_good_exits_zero_and_says_what_it_saw(self):
        rc, out = self.run_script()
        self.assertEqual(rc, 0, out)
        self.assertIn("5000 mA", out)
        self.assertIn("mcfrs-scanner.service", out)
        self.assertIn("mcfrs-transcribe-archive.timer", out)

    def test_it_only_reads(self):
        self.units(**{"system:mcfrs-scanner.service": "inactive"})
        self.run_script()
        calls = self.calls()
        self.assertTrue(calls)
        self.assertEqual([c for c in calls if c[0] == "sdr-mode"], [])
        for c in calls:
            if c[0] == "systemctl":
                self.assertIn("is-active", c)

    # --- the scanner ---

    def test_scanner_off_fails_and_names_the_switch(self):
        self.units(**{"system:mcfrs-scanner.service": "inactive"})
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("mcfrs-scanner.service", out)
        self.assertIn("sdr-mode scanner", out)

    def test_recorder_off_fails(self):
        self.units(**{"system:mcfrs-calltap.service": "failed"})
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("mcfrs-calltap.service", out)

    def test_scanner_on_but_nothing_recorded_lately_fails(self):
        for f in self.spool.rglob("*.wav"):
            f.unlink()
        self.call(age_min=90)
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("no recording", out)

    def test_max_age_is_a_setting(self):
        for f in self.spool.rglob("*.wav"):
            f.unlink()
        self.call(age_min=90)
        rc, out = self.run_script("--max-age", "120")
        self.assertEqual(rc, 0, out)

    # --- this repo's units ---

    def test_archive_timer_not_armed_fails(self):
        self.units(**{"user:mcfrs-transcribe-archive.timer": "inactive"})
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("mcfrs-transcribe-archive.timer", out)

    def test_label_page_down_fails(self):
        self.units(**{"user:mcfrs-label-page.service": "failed"})
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("mcfrs-label-page.service", out)

    # --- power ---

    def test_three_amp_supply_fails(self):
        self.supply(3000, reset=0)
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("3000 mA", out)

    def test_boot_after_an_under_voltage_reset_fails(self):
        self.supply(5000, reset=2)
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("under-voltage", out)

    def test_throttled_fails(self):
        self.world(throttled="0x50005")
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        self.assertIn("0x50005", out)

    def test_every_problem_is_listed_not_just_the_first(self):
        self.supply(3000, reset=0)
        self.units(**{"system:mcfrs-scanner.service": "inactive", "user:mcfrs-label-page.service": "failed"})
        rc, out = self.run_script()
        self.assertEqual(rc, 1, out)
        for text in ("3000 mA", "mcfrs-scanner.service", "mcfrs-label-page.service"):
            self.assertIn(text, out)

    # --- an answer that was not given is never "all good" ---

    def test_no_user_bus_is_unknown(self):
        self.world(no_bus=["user"])
        rc, out = self.run_script()
        self.assertEqual(rc, 3, out)

    def test_missing_spool_is_unknown(self):
        p = subprocess.run(["bash", str(SCRIPT), "--spool", str(self.spool / "nowhere")], capture_output=True,
                           text=True, env=self.env, timeout=30)
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)

    def test_not_a_pi5_is_unknown(self):
        (self.power / "max_current").unlink()
        rc, out = self.run_script()
        self.assertEqual(rc, 3, out)

    def test_vcgencmd_refused_is_unknown(self):
        self.world(throttled=None)
        rc, out = self.run_script()
        self.assertEqual(rc, 3, out)

    def test_unknown_outranks_a_problem(self):
        self.supply(3000, reset=0)
        self.world(no_bus=["user"])
        rc, out = self.run_script()
        self.assertEqual(rc, 3, out)

    # --- arguments ---

    def test_bad_argument_is_two(self):
        rc, out = self.run_script("--fix")
        self.assertEqual(rc, 2, out)

    def test_default_spool_is_the_one_the_archive_unit_reads(self):
        unit = (REPO / "systemd/mcfrs-transcribe-archive.service").read_text()
        p = subprocess.run(["bash", str(SCRIPT), "--print-spool"], capture_output=True, text=True, env=self.env,
                           timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(len(p.stdout.strip().splitlines()), 1)     # one spool, however many talkgroups the unit archives
        self.assertTrue(p.stdout.strip().startswith("/"))
        self.assertIn(" archive %s " % p.stdout.strip(), unit)


if __name__ == "__main__":
    unittest.main()
