"""Corpus selection from a copied recorder spool, and the privacy guard on the corpus path."""
import json
import pathlib
import shutil
import subprocess
import tempfile
import unittest

from bakeoff import corpus
from bakeoff.tests import helpers
from bakeoff.tests.helpers import RADIO_ID, RADIO_ID_2, add_transmission, utc

DISPATCH, OPS = 4005, 4000      # invented for the test; real IDs: mcfrs-scanner/config/mcfrs.tsv


class SpoolCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.spool = self.root / "spool"
        self.out = self.root / "corpus"
        self.spool.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def manifest(self):
        return json.loads((self.out / "manifest.json").read_text())


class SealedDays(SpoolCase):
    """ADR 0015 action 19: a held-out week is used for nothing until the final model is frozen.
    Its calls stay in the archive and never enter a corpus, so no engine, merge or page sees them."""

    def populate(self):
        add_transmission(self.spool, utc(2027, 1, 22, 11, 30, 0), DISPATCH, 3.0)     # 06:30 EST: still shift day Jan 21
        add_transmission(self.spool, utc(2027, 1, 22, 12, 30, 0), DISPATCH, 3.0)     # 07:30 EST: shift day Jan 22
        add_transmission(self.spool, utc(2027, 1, 23, 11, 30, 0), DISPATCH, 3.0)     # 06:30 EST on the 23rd: Jan 22 too
        add_transmission(self.spool, utc(2027, 1, 23, 12, 30, 0), DISPATCH, 3.0)     # shift day Jan 23

    def test_calls_of_a_sealed_shift_day_are_left_out_and_counted(self):
        self.populate()
        result = corpus.select(self.spool, self.out, talkgroups={DISPATCH}, sealed={"2027-01-22"})
        self.assertEqual([c["id"] for c in self.manifest()["clips"]],
                         ["20270122T113000000Z_4005", "20270123T123000000Z_4005"])
        self.assertEqual(result.skipped["sealed day"], 2)
        self.assertEqual(sorted(p.name for p in (self.out / "clips").iterdir()),
                         ["20270122T113000000Z_4005.wav", "20270123T123000000Z_4005.wav"])

    def test_the_manifest_says_which_days_were_sealed(self):
        self.populate()
        corpus.select(self.spool, self.out, talkgroups={DISPATCH}, sealed={"2027-01-23", "2027-01-22"})
        self.assertEqual(self.manifest()["selection"]["sealed"], ["2027-01-22", "2027-01-23"])

    def test_with_no_sealed_day_nothing_changes(self):
        self.populate()
        result = corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        self.assertEqual(len(result.selected), 4)
        self.assertNotIn("sealed", self.manifest()["selection"])
        self.assertNotIn("sealed day", result.skipped)

    def test_a_clip_selected_before_its_day_was_sealed_leaves_the_manifest(self):
        self.populate()
        corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        corpus.select(self.spool, self.out, talkgroups={DISPATCH}, sealed={"2027-01-22", "2027-01-23"})
        self.assertEqual([c["id"] for c in self.manifest()["clips"]], ["20270122T113000000Z_4005"])


class Select(SpoolCase):
    def populate(self):
        self.keep_wav, _ = add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12, 345000), DISPATCH, 3.0)
        add_transmission(self.spool, utc(2026, 12, 2, 0, 46, 0), DISPATCH, 0.5)      # too short
        add_transmission(self.spool, utc(2026, 12, 2, 0, 47, 0), DISPATCH, 12.0)     # too long
        add_transmission(self.spool, utc(2026, 12, 2, 0, 48, 0), OPS, 3.0)           # other talkgroup
        add_transmission(self.spool, utc(2026, 12, 3, 1, 0, 0), DISPATCH, 4.0)       # next day folder
        add_transmission(self.spool, utc(2026, 12, 3, 1, 5, 0), DISPATCH, 4.0, sidecar=False)  # not ready

    def test_selects_ready_clips_by_talkgroup_and_duration(self):
        self.populate()
        result = corpus.select(self.spool, self.out, talkgroups={DISPATCH}, min_s=1.0, max_s=10.0)
        clips = self.manifest()["clips"]
        self.assertEqual([c["id"] for c in clips],
                         ["20261202T004512345Z_4005", "20261203T010000000Z_4005"])
        self.assertEqual(len(result.selected), 2)
        first = clips[0]
        self.assertEqual(first["tgid"], DISPATCH)
        self.assertEqual(first["tag"], "Test TG")
        self.assertEqual(first["start"], "2026-12-02T00:45:12.345Z")
        self.assertAlmostEqual(first["duration_s"], 3.0)
        self.assertEqual(first["samples"], 24000)
        self.assertEqual(first["rate"], 8000)
        self.assertEqual(first["end_reason"], "drain")
        self.assertEqual(first["wav"], "clips/20261202T004512345Z_4005.wav")
        self.assertEqual(first["reference"], "refs/20261202T004512345Z_4005.txt")

    def test_copies_audio_unchanged_and_creates_empty_references(self):
        self.populate()
        corpus.select(self.spool, self.out, talkgroups={DISPATCH}, min_s=1.0, max_s=10.0)
        copied = self.out / "clips" / "20261202T004512345Z_4005.wav"
        self.assertEqual(copied.read_bytes(), self.keep_wav.read_bytes())
        ref = self.out / "refs" / "20261202T004512345Z_4005.txt"
        self.assertTrue(ref.is_file())
        self.assertEqual(ref.read_text(), "")

    def test_counts_what_was_left_out(self):
        self.populate()
        result = corpus.select(self.spool, self.out, talkgroups={DISPATCH}, min_s=1.0, max_s=10.0)
        self.assertEqual(result.skipped["not ready (no JSON)"], 1)
        self.assertEqual(result.skipped["talkgroup"], 1)
        self.assertEqual(result.skipped["duration"], 2)

    def test_no_duration_bounds_keeps_all_lengths(self):
        self.populate()
        corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        self.assertEqual(len(self.manifest()["clips"]), 4)

    def test_accepts_a_single_day_folder(self):
        self.populate()
        corpus.select(self.spool / "2026-12-03", self.out, talkgroups={DISPATCH})
        self.assertEqual([c["id"] for c in self.manifest()["clips"]], ["20261203T010000000Z_4005"])

    def test_manifest_records_the_selection(self):
        self.populate()
        corpus.select(self.spool, self.out, talkgroups={DISPATCH, OPS}, min_s=1.0, max_s=10.0)
        sel = self.manifest()["selection"]
        self.assertEqual(sel, {"talkgroups": [OPS, DISPATCH], "min_s": 1.0, "max_s": 10.0})


class Privacy(SpoolCase):
    def test_nothing_written_contains_a_radio_id(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 3.0)
        corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        self.assertEqual(helpers.tree_contains(self.out, str(RADIO_ID)), [])
        self.assertEqual(helpers.tree_contains(self.out, str(RADIO_ID_2)), [])
        clip = self.manifest()["clips"][0]
        self.assertNotIn("srcaddr", clip)
        self.assertNotIn("srcaddrs", clip)

    def test_unknown_sidecar_fields_are_not_copied(self):
        _, js = add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 3.0)
        meta = json.loads(js.read_text())
        meta["radio_alias"] = "SECRET-ALIAS"
        js.write_text(json.dumps(meta))
        corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        self.assertEqual(helpers.tree_contains(self.out, "SECRET-ALIAS"), [])


class References(SpoolCase):
    def test_reselect_never_overwrites_a_reference_with_text(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 3.0)
        corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        ref = self.out / "refs" / "20261202T004512000Z_4005.txt"
        ref.write_text("engine seven oh eight respond\n")
        corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        self.assertEqual(ref.read_text(), "engine seven oh eight respond\n")

    def test_reselect_keeps_references_of_clips_no_longer_selected(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 3.0)
        corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        ref = self.out / "refs" / "20261202T004512000Z_4005.txt"
        ref.write_text("typed by ear\n")
        corpus.select(self.spool, self.out, talkgroups={OPS})
        self.assertEqual(self.manifest()["clips"], [])
        self.assertEqual(ref.read_text(), "typed by ear\n")


class EdgeCases(SpoolCase):
    def test_same_start_and_talkgroup_get_distinct_ids(self):
        t = utc(2026, 12, 2, 0, 45, 12)
        add_transmission(self.spool, t, DISPATCH, 3.0, srcaddr=RADIO_ID)
        add_transmission(self.spool, t, DISPATCH, 2.0, srcaddr=RADIO_ID_2)
        corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        ids = [c["id"] for c in self.manifest()["clips"]]
        self.assertEqual(ids, ["20261202T004512000Z_4005", "20261202T004512000Z_4005-1"])

    def test_hidden_temporary_files_ignored(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 3.0)
        day = self.spool / "2026-12-02"
        (day / ".20261202T004600Z_4005_1.wav.tmp").write_bytes(b"partial")
        (day / ".20261202T004600Z_4005_1.json.tmp").write_text("{")
        result = corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        self.assertEqual(len(result.selected), 1)
        self.assertEqual(sum(result.skipped.values()), 0)


class Failures(SpoolCase):
    def test_unreadable_sidecar_skipped(self):
        _, js = add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 3.0)
        js.write_text("{not json")
        result = corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        self.assertEqual(result.selected, [])
        self.assertEqual(result.skipped["bad sidecar"], 1)

    def test_unsupported_sidecar_version_skipped(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 3.0, version=2)
        result = corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        self.assertEqual(result.skipped["unsupported sidecar version"], 1)

    def test_json_without_wav_skipped(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 3.0, wav=False)
        result = corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        self.assertEqual(result.skipped["JSON without WAV"], 1)

    def test_wav_not_matching_sidecar_skipped(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 3.0, samples=99)
        result = corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        self.assertEqual(result.skipped["WAV unreadable or not as the sidecar says"], 1)

    def test_missing_source_directory(self):
        with self.assertRaises(corpus.SelectionError):
            corpus.select(self.root / "nope", self.out, talkgroups={DISPATCH})

    def test_min_above_max_rejected(self):
        with self.assertRaises(corpus.SelectionError):
            corpus.select(self.spool, self.out, talkgroups={DISPATCH}, min_s=5.0, max_s=1.0)

    def test_empty_talkgroup_set_rejected(self):
        with self.assertRaises(corpus.SelectionError):
            corpus.select(self.spool, self.out, talkgroups=set())


@unittest.skipUnless(shutil.which("git"), "git not installed")
class PrivateLocation(SpoolCase):
    def git_repo(self, ignore):
        repo = self.root / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        (repo / ".gitignore").write_text(ignore)
        return repo

    def test_corpus_outside_any_repository_allowed(self):
        corpus.check_private(self.out)          # no exception

    def test_gitignored_corpus_inside_a_repository_allowed(self):
        repo = self.git_repo("corpus/\n")
        corpus.check_private(repo / "corpus")

    def test_tracked_location_inside_a_repository_refused(self):
        repo = self.git_repo("corpus/\n")
        with self.assertRaises(corpus.PrivacyError):
            corpus.check_private(repo / "bakeoff" / "out")

    def test_select_refuses_a_tracked_location_and_writes_nothing(self):
        repo = self.git_repo("corpus/\n")
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 3.0)
        with self.assertRaises(corpus.PrivacyError):
            corpus.select(self.spool, repo / "out", talkgroups={DISPATCH})
        self.assertFalse((repo / "out").exists())


class LoadManifest(SpoolCase):
    def test_round_trip(self):
        add_transmission(self.spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 3.0)
        corpus.select(self.spool, self.out, talkgroups={DISPATCH})
        clips = corpus.load_manifest(self.out)
        self.assertEqual([c["id"] for c in clips], ["20261202T004512000Z_4005"])

    def test_missing_manifest(self):
        with self.assertRaises(corpus.SelectionError):
            corpus.load_manifest(self.out)


if __name__ == "__main__":
    unittest.main()
