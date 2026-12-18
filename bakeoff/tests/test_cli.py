"""The CLI end to end: select, run, report. Synthetic spool and a fake engine."""
import contextlib
import io
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest

from bakeoff import cli
from bakeoff.tests import helpers
from bakeoff.tests.helpers import RADIO_ID, RADIO_ID_2, add_transmission, utc

REPO = pathlib.Path(__file__).resolve().parents[2]
DISPATCH = 4005


def main(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(list(argv))
    return rc, out.getvalue(), err.getvalue()


class CliCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.spool = self.root / "spool"
        self.corpus = self.root / "corpus"
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0)
        add_transmission(self.spool, utc(2026, 12, 2, 0, 50, 0), DISPATCH, 3.0, srcaddr=RADIO_ID_2)
        add_transmission(self.spool, utc(2026, 12, 2, 0, 55, 0), 4000, 3.0)

    def tearDown(self):
        self._tmp.cleanup()

    def config(self, body, name="fake"):
        script = self.root / (name + ".py")
        script.write_text(textwrap.dedent(body))
        cfg = self.root / (name + ".json")
        cfg.write_text(json.dumps({"engines": [
            {"name": name, "command": [sys.executable, str(script), "{wav}"], "timeout_s": 20}]}))
        return cfg


class Select(CliCase):
    def test_select_prints_counts_and_writes_the_manifest(self):
        rc, out, _ = main("select", str(self.spool), "--corpus", str(self.corpus),
                          "--tg", str(DISPATCH), "--min-s", "1", "--max-s", "10")
        self.assertEqual(rc, 0)
        self.assertIn("selected 2 clips", out)
        self.assertIn("talkgroup 1", out)
        self.assertNotIn(str(RADIO_ID), out)
        self.assertEqual(len(json.loads((self.corpus / "manifest.json").read_text())["clips"]), 2)

    def test_the_corpus_is_created_private_whatever_the_callers_umask(self):
        # Real calls: folders 0750, files 0640 (the recorder's spool modes,
        # mcfrs-scanner ADR 0004 decision 5), even where the home folder is readable.
        old = os.umask(0o002)
        try:
            rc, _, _ = main("select", str(self.spool), "--corpus", str(self.corpus), "--tg", str(DISPATCH))
        finally:
            os.umask(old)
        self.assertEqual(rc, 0)
        for path in [self.corpus, *self.corpus.rglob("*")]:
            mode = stat.S_IMODE(path.stat().st_mode)
            self.assertEqual(mode, 0o750 if path.is_dir() else 0o640, "%s is %o" % (path, mode))

    def test_comma_separated_talkgroups(self):
        rc, out, _ = main("select", str(self.spool), "--corpus", str(self.corpus), "--tg", "4005,4000")
        self.assertEqual(rc, 0)
        self.assertIn("selected 3 clips", out)

    def test_talkgroups_are_required(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                cli.main(["select", str(self.spool), "--corpus", str(self.corpus)])
        self.assertEqual(cm.exception.code, 2)

    def test_bad_source_exits_2(self):
        rc, _, err = main("select", str(self.root / "nope"), "--corpus", str(self.corpus), "--tg", "4005")
        self.assertEqual(rc, 2)
        self.assertIn("not found", err)


class Archive(CliCase):
    def setUp(self):
        super().setUp()
        self.dest = self.root / "archive" / "7A2"

    def test_archive_prints_counts_only(self):
        rc, out, _ = main("archive", str(self.spool), str(self.dest), "--tg", str(DISPATCH))
        self.assertEqual(rc, 0)
        self.assertIn("archived 2 new transmissions", out)
        self.assertIn("other talkgroups 1", out)
        self.assertNotIn(str(RADIO_ID), out)
        self.assertEqual(len(list(self.dest.rglob("*.json"))), 2)
        rc, out, _ = main("archive", str(self.spool), str(self.dest), "--tg", str(DISPATCH))
        self.assertIn("archived 0 new transmissions", out)
        self.assertIn("already archived 2", out)

    def test_the_archive_is_created_private_whatever_the_callers_umask(self):
        old = os.umask(0o002)
        try:
            rc, _, _ = main("archive", str(self.spool), str(self.dest), "--tg", str(DISPATCH))
        finally:
            os.umask(old)
        self.assertEqual(rc, 0)
        self.assertTrue(self.dest.is_dir())
        for path in [self.dest.parent, self.dest, *self.dest.rglob("*")]:
            mode = stat.S_IMODE(path.stat().st_mode)
            self.assertEqual(mode, 0o750 if path.is_dir() else 0o640, "%s is %o" % (path, mode))

    def test_talkgroups_are_required(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                cli.main(["archive", str(self.spool), str(self.dest)])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("--tg", err.getvalue())

    def test_missing_spool_exits_2(self):
        rc, _, err = main("archive", str(self.root / "nope"), str(self.dest), "--tg", str(DISPATCH))
        self.assertEqual(rc, 2)
        self.assertIn("not found", err)


class Run(CliCase):
    def setUp(self):
        super().setUp()
        main("select", str(self.spool), "--corpus", str(self.corpus), "--tg", str(DISPATCH))

    def test_run_records_every_clip(self):
        cfg = self.config("print('engine seven oh eight')\n")
        rc, out, _ = main("run", "--config", str(cfg), "--corpus", str(self.corpus))
        self.assertEqual(rc, 0)
        self.assertIn("fake: ok 2 of 2", out)
        res = json.loads((self.corpus / "runs" / "fake" / "results.json").read_text())
        self.assertEqual([c["status"] for c in res["clips"]], ["ok", "ok"])

    def test_engine_with_no_ok_clip_exits_1(self):
        cfg = self.config("import sys\nsys.exit(4)\n")
        rc, out, _ = main("run", "--config", str(cfg), "--corpus", str(self.corpus))
        self.assertEqual(rc, 1)
        self.assertIn("fake: ok 0 of 2", out)

    def test_unknown_engine_name_exits_2(self):
        cfg = self.config("print('x')\n")
        rc, _, err = main("run", "--config", str(cfg), "--corpus", str(self.corpus), "--engine", "other")
        self.assertEqual(rc, 2)
        self.assertIn("other", err)

    def test_bad_config_exits_2(self):
        bad = self.root / "bad.json"
        bad.write_text('{"engines": [{"name": "x", "command": ["x", "{nope}"]}]}')
        rc, _, err = main("run", "--config", str(bad), "--corpus", str(self.corpus))
        self.assertEqual(rc, 2)
        self.assertIn("nope", err)

    def test_run_without_a_manifest_exits_2(self):
        cfg = self.config("print('x')\n")
        rc, _, err = main("run", "--config", str(cfg), "--corpus", str(self.root / "empty"))
        self.assertEqual(rc, 2)
        self.assertIn("select", err)


@unittest.skipUnless(shutil.which("git"), "git not installed")
class Privacy(CliCase):
    def test_run_and_report_refuse_a_committable_corpus(self):
        repo = self.root / "repo"
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        tracked = repo / "out"
        tracked.mkdir()
        (tracked / "manifest.json").write_text(json.dumps({"format": 1, "clips": []}))
        cfg = self.config("print('x')\n")
        for argv in (("run", "--config", str(cfg), "--corpus", str(tracked)),
                     ("report", "--corpus", str(tracked))):
            rc, _, err = main(*argv)
            self.assertEqual(rc, 2, argv)
            self.assertIn("not gitignored", err)
        self.assertFalse((tracked / "runs").exists())
        self.assertFalse((tracked / "report.md").exists())


class EndToEnd(CliCase):
    def test_select_run_match_report_and_no_radio_id_anywhere(self):
        self.assertEqual(main("select", str(self.spool), "--corpus", str(self.corpus),
                              "--tg", str(DISPATCH))[0], 0)
        cfg = self.config("""
            import sys, wave
            with wave.open(sys.argv[1]) as w:
                print("engine seven oh eight" if w.getnframes() < 20000 else "medic seven oh nine")
        """)
        self.assertEqual(main("run", "--config", str(cfg), "--corpus", str(self.corpus))[0], 0)
        clips = [c["id"] for c in json.loads((self.corpus / "manifest.json").read_text())["clips"]]
        # Frank types the references; the matching step writes fields for every transcript.
        refs = self.corpus / "refs"
        (refs / (clips[0] + ".txt")).write_text("Engine 708\n")
        (refs / (clips[1] + ".txt")).write_text("Medic 708\n")
        for d, cid, unit in ((refs, clips[0], "E708"), (refs, clips[1], "M708"),
                             (self.corpus / "runs" / "fake", clips[0], "E708"),
                             (self.corpus / "runs" / "fake", clips[1], "M709")):
            (d / (cid + ".fields.json")).write_text(json.dumps(
                {"units": [{"matched": True, "value": unit}], "call_type": None, "address": None}))
        rc, out, _ = main("report", "--corpus", str(self.corpus))
        self.assertEqual(rc, 0)
        text = (self.corpus / "report.md").read_text()
        self.assertIn("| fake |", text)
        self.assertIn("50.0 % (1/2)", text)        # units recall
        self.assertIn("25.0 %", text)              # WER: 709 for 708, 1 of 4 words
        self.assertIn(str(self.corpus / "report.md"), out)
        self.assertEqual(helpers.tree_contains(self.corpus, str(RADIO_ID)), [])
        self.assertEqual(helpers.tree_contains(self.corpus, str(RADIO_ID_2)), [])


class ModuleEntry(unittest.TestCase):
    def test_python_dash_m_bakeoff(self):
        p = subprocess.run([sys.executable, "-m", "bakeoff", "--help"], cwd=REPO,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        for word in ("select", "run", "report", "archive"):
            self.assertIn(word, p.stdout)


if __name__ == "__main__":
    unittest.main()


class SealedDaysOnTheCommandLine(unittest.TestCase):
    """`select` reads the sealed days from the repo's config/sealed-days.json unless told another file."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.spool, self.corpus = self.root / "spool", self.root / "corpus"
        self.spool.mkdir()
        add_transmission(self.spool, utc(2027, 1, 22, 12, 30, 0), DISPATCH, 3.0)     # shift day 2027-01-22
        add_transmission(self.spool, utc(2027, 2, 3, 12, 30, 0), DISPATCH, 3.0)      # shift day 2027-02-03

    def tearDown(self):
        self._tmp.cleanup()

    def select(self, *more):
        return main("select", str(self.spool), "--corpus", str(self.corpus), "--tg", str(DISPATCH), *more)

    def test_the_repos_sealed_days_are_left_out_without_being_asked(self):
        rc, out, _ = self.select()
        self.assertEqual(rc, 0)
        self.assertIn("selected 1 clips", out)
        self.assertIn("sealed day 1", out)

    def test_another_file_can_be_named(self):
        other = self.root / "sealed.json"
        other.write_text(json.dumps({"sealed": ["2027-02-03"]}))
        rc, out, _ = self.select("--sealed", str(other))
        self.assertEqual(rc, 0)
        self.assertEqual([c["id"] for c in json.loads((self.corpus / "manifest.json").read_text())["clips"]],
                         ["20270122T123000000Z_4005"])

    def test_a_file_that_is_missing_or_not_a_list_of_days_stops_the_selection(self):
        bad = self.root / "bad.json"
        for text in (None, "not json", json.dumps({"sealed": ["Jan 22"]}), json.dumps(["2027-01-22"])):
            if text is None:
                path = self.root / "missing.json"
            else:
                bad.write_text(text)
                path = bad
            rc, _, err = self.select("--sealed", str(path))
            self.assertEqual(rc, 2, text)
            self.assertIn("sealed", err)
            self.assertFalse((self.corpus / "manifest.json").exists())

    def test_every_sealed_day_in_the_repo_is_a_test_day(self):
        from bakeoff import dataset
        repo = pathlib.Path(__file__).resolve().parents[2]
        sealed = dataset.load_sealed(repo / "config" / "sealed-days.json")
        self.assertEqual(sealed, ["2027-01-%02d" % d for d in range(22, 29)])
        self.assertLessEqual(set(sealed), set(dataset.load_splits(repo / "config" / "splits.json")["test"]))
