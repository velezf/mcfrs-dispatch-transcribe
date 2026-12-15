"""The free checks a merged transcript must pass before it trains (ADR 0009 decision 4).
Transcripts here are invented."""

from __future__ import annotations

import json

from bakeoff import labels
from mcfrs_transcribe import silver_checks

# 2026-12-02 15:00:00 UTC is 10:00 Eastern; with 9 s the transmission ends at 10:00.
A, B, C, D = ("20261202T150000000Z_4005", "20261202T150100000Z_4005", "20261202T150200000Z_4005",
              "20261202T150300000Z_4005")
CLIP = {"id": A, "start": "2026-12-02T15:00:00.000Z", "duration_s": 9.0}
GOOD = "12 Main Street, chest pain, ALS1, Paramedic Engine 708, Medic 708, 7 Alpha 1, box area 0812, 1000"


def test_a_dispatch_with_listed_units_and_the_clock_time_passes():
    assert silver_checks.failures(GOOD, CLIP) == []


def test_the_time_may_be_two_minutes_off_the_clock_but_not_three():
    assert silver_checks.failures(GOOD.replace("1000", "0958"), CLIP) == []
    assert silver_checks.failures(GOOD.replace("1000", "1002"), CLIP) == []
    assert silver_checks.failures(GOOD.replace("1000", "1003"), CLIP) == ["time"]


def test_the_time_check_wraps_at_midnight():
    clip = {"id": A, "start": "2026-12-02T04:59:30.000Z", "duration_s": 20.0}     # ends 23:59 Eastern
    assert silver_checks.failures(GOOD.replace("1000", "0001"), clip) == []


def test_a_transcript_that_does_not_end_with_a_time_fails():
    assert silver_checks.failures("Medic 708, you can return", CLIP) == ["time"]
    assert silver_checks.failures(GOOD.replace(", box area 0812, 1000", ""), CLIP) == ["time"]


def test_a_dispatch_read_to_the_box_area_with_the_time_left_out_passes():
    assert silver_checks.failures(GOOD.replace(", 1000", "."), CLIP) == []
    assert silver_checks.failures(GOOD.replace("0812, 1000", "14"), CLIP) == []


def test_an_end_that_is_not_a_whole_box_area_is_no_end():
    for end in ("box area", "box area 8", "box area 08121000", "box area 26 dash 1", "box area 26, 5", "box 0812", "7 Alpha 1"):
        assert silver_checks.failures(GOOD.replace("box area 0812, 1000", end), CLIP) == ["time"], end


def test_a_wrong_time_after_the_box_area_still_fails():
    assert silver_checks.failures(GOOD.replace("1000", "1130"), CLIP) == ["time"]


def test_a_marker_fails():
    assert silver_checks.failures(GOOD.replace("Main", "[?]"), CLIP) == ["marker"]


def test_a_unit_the_roster_lacks_fails_whether_spelled_or_said_as_letters():
    assert silver_checks.failures(GOOD.replace("Medic 708", "Medic 799"), CLIP) == ["unit"]
    assert silver_checks.failures(GOOD.replace("Paramedic Engine 708", "PE 799"), CLIP) == ["unit"]
    assert silver_checks.failures(GOOD.replace("Paramedic Engine 708", "PE 708"), CLIP) == []


def test_a_unit_letter_is_part_of_the_unit():
    assert silver_checks.failures(GOOD.replace("Medic 708", "Ambulance 701 Bravo"), CLIP) == []


def test_every_failure_is_named_once_in_a_fixed_order():
    text = GOOD.replace("Main", "[?]").replace("Medic 708", "Medic 799").replace("1000", "1130")
    assert silver_checks.failures(text, CLIP) == ["marker", "unit", "time"]


def corpus(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    clips = [{"id": c, "wav": f"clips/{c}.wav", "tgid": 4005, "tag": "7A2",
              "start": "2026-12-02T15:%02d:00.000Z" % i, "duration_s": 9.0} for i, c in enumerate((A, B, C, D))]
    (d / "manifest.json").write_text(json.dumps({"format": 1, "selection": {}, "clips": clips}))
    labels.add_label(d, A, GOOD, "silver", model="m", checks=False)
    labels.add_label(d, B, GOOD.replace("1000", "1130"), "silver", model="m", checks=False)
    labels.add_label(d, C, GOOD.replace("1000", "1002"), "silver", model="m", checks=False)
    labels.add_label(d, C, GOOD.replace("1000", "1002"), "gold", by="frank")
    labels.add_label(d, D, GOOD.replace("1000", "1003"), "silver", model="m", checks=False)
    return d


def test_check_corpus_counts_without_writing_by_default(tmp_path):
    d = corpus(tmp_path)
    s = silver_checks.check_corpus(d)
    assert (s.passed, s.failed, s.written) == (2, 1, 0)
    assert s.reasons == {"time": 1}
    assert labels.current(d, A)["checks"] is False


def test_check_corpus_marks_the_passing_silvers_and_only_those(tmp_path):
    d = corpus(tmp_path)
    s = silver_checks.check_corpus(d, write=True)
    assert s.written == 2
    a = labels.current(d, A)
    assert (a["tier"], a["checks"], a["text"], a["model"]) == ("silver", True, GOOD, "m")
    assert labels.current(d, D)["checks"] is True
    assert labels.current(d, B)["checks"] is False
    assert labels.current(d, C)["tier"] == "gold"
    again = silver_checks.check_corpus(d, write=True)
    assert (again.passed, again.written) == (0, 0)          # checked silvers are not looked at again


def test_clips_named_in_skip_are_left_alone(tmp_path):
    d = corpus(tmp_path)
    s = silver_checks.check_corpus(d, write=True, skip={A})
    assert s.written == 1
    assert labels.current(d, A)["checks"] is False


def test_a_transcript_that_names_no_unit_fails_the_unit_check():
    # Nothing to check is not a pass: a garbled unit ("Medicaid 22") is no unit at all.
    text = "12 Main Street, chest pain, ALS1, respond 7 Alpha 1, box area 0812, 1000"
    assert silver_checks.failures(text, CLIP) == ["unit"]


def test_recheck_takes_the_mark_off_a_checked_silver_that_no_longer_passes(tmp_path):
    d = corpus(tmp_path)
    no_unit = "12 Main Street, chest pain, respond 7 Alpha 1, box area 0812, 1000"
    labels.add_label(d, A, no_unit, "silver", model="m", checks=True)
    labels.add_label(d, D, GOOD.replace("1000", "1003"), "silver", model="m", checks=True)
    s = silver_checks.check_corpus(d, write=True, recheck=True)
    assert s.unmarked == 1
    a = labels.current(d, A)
    assert (a["checks"], a["text"]) == (False, no_unit)
    assert labels.current(d, D)["checks"] is True
    assert labels.current(d, C)["tier"] == "gold"


def test_recheck_without_write_only_counts(tmp_path):
    d = corpus(tmp_path)
    labels.add_label(d, A, "Main Street, respond, box area 0812, 1000", "silver", model="m", checks=True)
    s = silver_checks.check_corpus(d, recheck=True)
    assert (s.would_unmark, s.unmarked) == (1, 0)
    assert labels.current(d, A)["checks"] is True


def test_recheck_leaves_skipped_clips_alone(tmp_path):
    d = corpus(tmp_path)
    labels.add_label(d, A, "Main Street, respond, box area 0812, 1000", "silver", model="m", checks=True)
    s = silver_checks.check_corpus(d, write=True, recheck=True, skip={A})
    assert s.unmarked == 0
    assert labels.current(d, A)["checks"] is True
