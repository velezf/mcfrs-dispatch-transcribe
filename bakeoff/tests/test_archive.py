"""The archive: chosen talkgroups copied out of the recorder's spool before its 7-day prune.

ADR 0009 decision 3. Synthetic spool only (bakeoff/tests/helpers.py), never real calls.
"""
import pathlib
import subprocess
import tempfile
import unittest

from bakeoff import archive, corpus
from bakeoff.tests.helpers import add_transmission, utc

DISPATCH, OPS = 4005, 4000      # invented for the test; real IDs: mcfrs-scanner/config/mcfrs.tsv


def snapshot(root):
    """{relative path: bytes} for every file under root."""
    root = pathlib.Path(root)
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


class ArchiveCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.spool = self.root / "spool"
        self.dest = self.root / "archive" / "7A2"
        self.spool.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def run_archive(self, dest=None):
        return archive.archive(self.spool, self.dest if dest is None else dest, talkgroups={DISPATCH})


class Copies(ArchiveCase):
    def test_copies_the_talkgroups_ready_transmissions_unchanged_by_day(self):
        a_wav, a_json = add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0)
        b_wav, b_json = add_transmission(self.spool, utc(2026, 12, 3, 1, 0, 0), DISPATCH, 3.0)
        add_transmission(self.spool, utc(2026, 12, 2, 0, 50, 0), OPS, 3.0)
        result = self.run_archive()
        self.assertEqual(result.counts[archive.COPIED], 2)
        self.assertEqual(result.counts[archive.TALKGROUP], 1)
        expected = {
            "2026-12-02/" + a_wav.name: a_wav.read_bytes(), "2026-12-02/" + a_json.name: a_json.read_bytes(),
            "2026-12-03/" + b_wav.name: b_wav.read_bytes(), "2026-12-03/" + b_json.name: b_json.read_bytes(),
        }
        self.assertEqual(snapshot(self.dest), expected)

    def test_a_second_run_copies_nothing_new(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0)
        add_transmission(self.spool, utc(2026, 12, 3, 1, 0, 0), DISPATCH, 3.0)
        self.run_archive()
        before = snapshot(self.dest)
        result = self.run_archive()
        self.assertEqual(result.counts[archive.COPIED], 0)
        self.assertEqual(result.counts[archive.ALREADY], 2)
        self.assertEqual(snapshot(self.dest), before)

    def test_keeps_what_the_recorder_has_since_pruned(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0)
        self.run_archive()
        kept = snapshot(self.dest)
        for p in sorted(self.spool.rglob("*"), reverse=True):
            p.unlink() if p.is_file() else p.rmdir()
        add_transmission(self.spool, utc(2026, 12, 9, 2, 0, 0), DISPATCH, 2.0)
        result = self.run_archive()
        self.assertEqual(result.counts[archive.COPIED], 1)
        after = snapshot(self.dest)
        self.assertEqual({k: v for k, v in after.items() if k.startswith("2026-12-02/")}, kept)
        self.assertEqual(len(after), 4)

    def test_the_spool_is_left_as_it_was(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0)
        add_transmission(self.spool, utc(2026, 12, 2, 0, 50, 0), OPS, 3.0)
        before = snapshot(self.spool)
        self.run_archive()
        self.assertEqual(snapshot(self.spool), before)

    def test_leaves_no_temporary_files(self):
        wav, _ = add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0)
        self.run_archive()
        self.assertTrue((self.dest / "2026-12-02" / wav.name).is_file())
        self.assertEqual([p.name for p in self.dest.rglob(".*")], [])


class NotYet(ArchiveCase):
    def test_a_transmission_still_being_recorded_waits_for_its_json(self):
        # The JSON is the recorder's ready marker (mcfrs-scanner ADR 0004 decision 3).
        start = utc(2026, 12, 2, 0, 45, 12)
        add_transmission(self.spool, start, DISPATCH, 2.0, sidecar=False)
        result = self.run_archive()
        self.assertEqual(result.counts[archive.COPIED], 0)
        self.assertEqual(result.counts[archive.NOT_READY], 1)
        self.assertEqual(snapshot(self.dest) if self.dest.exists() else {}, {})
        add_transmission(self.spool, start, DISPATCH, 2.0)          # the recorder finishes it
        result = self.run_archive()
        self.assertEqual(result.counts[archive.COPIED], 1)
        self.assertEqual(result.counts[archive.NOT_READY], 0)

    def test_an_interrupted_copy_is_finished_by_the_next_run(self):
        # The archive keeps the spool's rule: a WAV without its JSON is not there yet.
        wav, js = add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0)
        day = self.dest / "2026-12-02"
        day.mkdir(parents=True)
        (day / wav.name).write_bytes(b"partial")
        result = self.run_archive()
        self.assertEqual(result.counts[archive.COPIED], 1)
        self.assertEqual((day / wav.name).read_bytes(), wav.read_bytes())
        self.assertEqual((day / js.name).read_bytes(), js.read_bytes())

    def test_a_bad_sidecar_and_a_json_without_wav_are_counted_not_copied(self):
        _, bad = add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0)
        bad.write_text("{not json")
        add_transmission(self.spool, utc(2026, 12, 2, 0, 50, 0), DISPATCH, 2.0, wav=False)
        result = self.run_archive()
        self.assertEqual(result.counts[archive.BAD_SIDECAR], 1)
        self.assertEqual(result.counts[archive.NO_WAV], 1)
        self.assertEqual(result.counts[archive.COPIED], 0)
        self.assertEqual(snapshot(self.dest) if self.dest.exists() else {}, {})


class Refuses(ArchiveCase):
    def test_a_missing_spool(self):
        with self.assertRaises(archive.ArchiveError):
            archive.archive(self.root / "no-spool", self.dest, talkgroups={DISPATCH})

    def test_no_talkgroups(self):
        with self.assertRaises(archive.ArchiveError):
            archive.archive(self.spool, self.dest, talkgroups=set())

    def test_a_destination_git_could_commit_and_writes_nothing(self):
        repo = self.root / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        (repo / ".gitignore").write_text("corpus/\n")
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0)
        with self.assertRaises(corpus.PrivacyError):
            self.run_archive(dest=repo / "archive" / "7A2")
        self.assertFalse((repo / "archive").exists())
        self.run_archive(dest=repo / "corpus" / "archive" / "7A2")      # gitignored: allowed


if __name__ == "__main__":
    unittest.main()


class StopDate(ArchiveCase):
    """Collecting ends on a stated date (ADR 0009 "As built", 2026-12-11): the archive takes
    the shift days before it and nothing from that shift day on. A shift day starts at
    07:00 Eastern (bakeoff/dataset.py), which in January is 12:00 UTC."""

    def run_until(self, until="2027-01-29"):
        return archive.archive(self.spool, self.dest, talkgroups={DISPATCH}, until=until)

    def test_the_last_shift_ends_at_seven_on_the_stop_date_and_nothing_after_is_copied(self):
        last, _ = add_transmission(self.spool, utc(2027, 1, 29, 11, 59, 50), DISPATCH, 2.0)   # 06:59:50 Eastern
        first_out, _ = add_transmission(self.spool, utc(2027, 1, 29, 12, 0, 0), DISPATCH, 2.0)  # 07:00:00 Eastern
        add_transmission(self.spool, utc(2027, 2, 3, 1, 0, 0), DISPATCH, 2.0)
        result = self.run_until()
        self.assertEqual(result.counts[archive.COPIED], 1)
        self.assertEqual(result.counts[archive.AFTER_STOP], 2)
        copied = {pathlib.Path(p).name for p in snapshot(self.dest)}
        self.assertIn(last.name, copied)
        self.assertNotIn(first_out.name, copied)

    def test_before_the_stop_date_everything_is_copied_as_without_one(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0)
        add_transmission(self.spool, utc(2027, 1, 28, 20, 0, 0), DISPATCH, 2.0)
        result = self.run_until()
        self.assertEqual(result.counts[archive.COPIED], 2)
        self.assertEqual(result.counts[archive.AFTER_STOP], 0)

    def test_without_a_stop_date_nothing_is_held_back(self):
        add_transmission(self.spool, utc(2027, 2, 3, 1, 0, 0), DISPATCH, 2.0)
        self.assertEqual(self.run_archive().counts[archive.COPIED], 1)

    def test_what_was_archived_before_stays_and_is_counted_as_archived(self):
        add_transmission(self.spool, utc(2027, 2, 3, 1, 0, 0), DISPATCH, 2.0)
        self.run_archive()                                   # copied before anyone set a date
        before = snapshot(self.dest)
        result = self.run_until()
        self.assertEqual(result.counts[archive.ALREADY], 1)
        self.assertEqual(snapshot(self.dest), before)        # the archive never deletes

    def test_a_stop_date_that_is_not_a_date_is_refused_before_anything_is_copied(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0)
        for bad in ("2027-1-29", "29 Jan 2027", "2027-02-30", ""):
            with self.assertRaises(archive.ArchiveError):
                self.run_until(bad)
        self.assertFalse(self.dest.exists() and any(self.dest.rglob("*.wav")))

    def test_with_a_stop_date_a_sidecar_without_a_start_time_is_a_bad_sidecar(self):
        _, json_path = add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0)
        meta = __import__("json").loads(json_path.read_text())
        del meta["start"]
        json_path.write_text(__import__("json").dumps(meta))
        result = self.run_until()
        self.assertEqual(result.counts[archive.BAD_SIDECAR], 1)
        self.assertEqual(result.counts[archive.COPIED], 0)

    def test_the_command_line_takes_the_date_and_reports_what_it_held_back(self):
        add_transmission(self.spool, utc(2027, 1, 28, 20, 0, 0), DISPATCH, 2.0)
        add_transmission(self.spool, utc(2027, 2, 3, 1, 0, 0), DISPATCH, 2.0)
        done = subprocess.run(["python3", "-m", "bakeoff", "archive", str(self.spool), str(self.dest),
                               "--tg", str(DISPATCH), "--until", "2027-01-29"],
                              capture_output=True, text=True, cwd=pathlib.Path(__file__).resolve().parents[2])
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("archived 1 new", done.stdout)
        self.assertIn("after the stop date 1", done.stdout)

    def test_the_timers_unit_carries_the_stop_date_the_decision_records(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        unit = (root / "systemd" / "mcfrs-transcribe-archive.service").read_text()
        self.assertIn("--until 2027-01-29", unit)
        self.assertIn("2027-01-29", (root / "docs" / "adr" / "0009-train-qwen3-asr-mcfrs.md").read_text())


class TacticalTalkgroups(unittest.TestCase):
    """Frank, 2026-12-11: keep the box alarm tactical talkgroups 7A3 and 7A4 as well, for
    the fireground round. IDs: mcfrs-scanner/config/mcfrs.tsv."""

    def setUp(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        unit = (root / "systemd" / "mcfrs-transcribe-archive.service").read_text()
        self.runs = [line.split() for line in unit.splitlines() if line.startswith("ExecStart=")]

    def archived(self):
        """{destination: talkgroup IDs} over the unit's archive runs."""
        return {run[run.index("archive") + 2]: run[run.index("--tg") + 1] for run in self.runs}

    def test_the_timer_archives_dispatch_and_both_tactical_talkgroups_each_to_its_own_folder(self):
        self.assertEqual(self.archived(), {"corpus/archive/7A2": "4005", "corpus/archive/7A3": "4010",
                                           "corpus/archive/7A4": "4015"})

    def test_every_archive_run_reads_the_same_spool(self):
        self.assertEqual(len({run[run.index("archive") + 1] for run in self.runs}), 1)

    def test_dispatch_stops_in_january_and_the_tactical_talkgroups_run_on_to_the_end_of_april(self):
        stops = {run[run.index("--tg") + 1]: run[run.index("--until") + 1] for run in self.runs}
        self.assertEqual(stops, {"4005": "2027-01-29", "4010": "2027-04-30", "4015": "2027-04-30"})

    def test_no_archive_run_has_its_failure_ignored(self):
        # "ExecStart=-..." would let the unit report success after a failed copy.
        self.assertTrue(self.runs and all(run[0].startswith("ExecStart=/") for run in self.runs))
