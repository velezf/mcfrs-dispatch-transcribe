"""The archive's systemd user units (systemd/): they must call a command the CLI accepts."""
import configparser
import pathlib
import shlex
import unittest

from bakeoff import cli

REPO = pathlib.Path(__file__).resolve().parents[2]
SERVICE = REPO / "systemd" / "mcfrs-transcribe-archive.service"
TIMER = REPO / "systemd" / "mcfrs-transcribe-archive.timer"


def unit(path):
    p = configparser.ConfigParser(interpolation=None, strict=False)
    p.optionxform = str
    p.read_string(path.read_text())
    return p


class Units(unittest.TestCase):
    def test_the_service_runs_the_archive_command_privately(self):
        s = unit(SERVICE)["Service"]
        self.assertEqual(s["Type"], "oneshot")
        self.assertEqual(s["UMask"], "0027")
        self.assertEqual(s["WorkingDirectory"], "%h/mcfrs-dispatch-transcribe")
        # One archive run per talkgroup (ADR 0009 decision 3 and "As built"); configparser keeps
        # only the last of repeated keys, so the lines are read from the file.
        runs = [line.split("=", 1)[1] for line in SERVICE.read_text().splitlines() if line.startswith("ExecStart=")]
        dests = []
        for run in runs:
            argv = shlex.split(run)
            self.assertEqual(argv[:3], ["/usr/bin/python3", "-m", "bakeoff"])
            a = cli.parse_args(argv[3:])                    # every line is a command the CLI accepts
            self.assertEqual(a.cmd, "archive")
            dests.append(a.dest)
        self.assertEqual(dests, ["corpus/archive/7A2", "corpus/archive/7A3", "corpus/archive/7A4"])

    def test_the_timer_runs_daily_and_catches_up_after_downtime(self):
        t = unit(TIMER)
        self.assertEqual(t["Timer"]["OnCalendar"], "daily")
        self.assertEqual(t["Timer"]["Persistent"], "true")
        self.assertEqual(t["Install"]["WantedBy"], "timers.target")


class LabelPageUnit(unittest.TestCase):
    """systemd/mcfrs-label-page.service keeps the correction page up across reboots."""

    def test_it_serves_the_labeling_corpus_with_the_repos_splits_and_restarts(self):
        u = unit(REPO / "systemd" / "mcfrs-label-page.service")
        s = u["Service"]
        self.assertEqual(s["UMask"], "0027")
        self.assertEqual(s["WorkingDirectory"], "%h/mcfrs-dispatch-transcribe")
        self.assertEqual(s["Restart"], "on-failure")
        argv = shlex.split(s["ExecStart"])
        self.assertEqual(argv[:4], ["/usr/bin/python3", "-u", "-m", "bakeoff"])
        a = cli.parse_args(argv[4:])
        self.assertEqual((a.cmd, a.corpus, a.splits), ("label", "corpus/label", "config/splits.json"))
        self.assertTrue((REPO / a.splits).is_file())
        self.assertEqual(u["Install"]["WantedBy"], "default.target")


if __name__ == "__main__":
    unittest.main()
