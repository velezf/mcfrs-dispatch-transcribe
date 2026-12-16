"""Streets a transcript names, against the county's list (ADR 0010 decision 3). Streets here are invented."""

from __future__ import annotations

import json

from mcfrs_api.services.streets import Street, StreetIndex, save_snapshot

from bakeoff import labels
from mcfrs_transcribe import street_check
from mcfrs_transcribe.street_check import flags, named

INDEX = StreetIndex([
    Street("sample rock lane", ((100, 298),)), Street("sourplum road", ()), Street("north example world boulevard", ((3000, 3100),)),
    Street("3rd street", ((8600, 8699),)), Street("east west highway", ((2000, 2099),)),
])


def test_the_address_and_the_cross_street_are_found():
    text = "Example Towers, 250 Sample Rock Lane, unit 4, cross street Sourplum Road, chest pain, ALS 1, Medic 708."
    assert named(text) == [(250, "Sample Rock Lane"), (None, "Sourplum Road")]


def test_streets_joined_by_small_words_are_told_apart():
    assert named("Sample Rock Lane at Sourplum Road, collision") == [(None, "Sample Rock Lane"), (None, "Sourplum Road")]
    assert named("between Sample Rock Lane and 3rd Street") == [(None, "Sample Rock Lane"), (None, "3rd Street")]
    assert named("In front of 250 Sample Rock Lane, one down") == [(250, "Sample Rock Lane")]


def test_a_direction_belongs_to_the_street():
    assert named("3050 North Example World Boulevard, apartment 5") == [(3050, "North Example World Boulevard")]


def test_what_is_not_a_street_is_not_taken_for_one():
    for text in ("collision in the center lane", "Center Lane", "the right lane", "Medic 708 on the way", "Interstate 270", "7 Alpha 1, box area 1402"):
        assert named(text) == [], text


def test_streets_on_the_list_raise_nothing():
    assert flags("250 Sample Rock Lane, cross street Sourplum Road, 8650 3rd Street", INDEX) == []


def test_words_before_the_street_do_not_hide_it():
    assert flags("Outside Sample Rock Lane, one down", INDEX) == []


def test_a_misspelled_street_is_flagged_with_the_lists_spelling():
    assert flags("cross street Sour Plum Road, chest pain", INDEX) == [
        {"street": "Sour Plum Road", "number": None, "status": "not_found", "suggestions": ["sourplum road"]}]


def test_a_number_the_street_does_not_have_is_flagged():
    assert flags("9999 Sample Rock Lane", INDEX) == [
        {"street": "Sample Rock Lane", "number": 9999, "status": "number_not_on_street", "suggestions": []}]


def test_a_call_into_another_county_is_left_alone():
    assert flags("12 Faraway Road, mutual aid to Example County, structure fire", INDEX) == []


def corpus_with(tmp_path, *texts):
    c = tmp_path / "corpus"
    c.mkdir()
    ids = ["20261202T15%02d00000Z_4005" % n for n in range(len(texts))]
    (c / "manifest.json").write_text(json.dumps({"format": 1, "clips": [
        {"id": i, "wav": "clips/%s.wav" % i, "reference": "refs/%s.txt" % i, "start": "2026-12-02T15:00:00.000Z", "duration_s": 9.0} for i in ids]}))
    for i, (tier, text) in zip(ids, texts):
        who = {"by": "frank"} if tier == "gold" else {"model": "m", "checks": True}
        labels.add_label(c, i, text, tier, **who)
    save_snapshot(INDEX.streets, tmp_path / "streets.json")
    return c, ids


def test_the_corpus_run_writes_one_hint_per_flagged_draft_and_changes_no_label(tmp_path, capsys):
    c, ids = corpus_with(tmp_path, ("silver", "250 Sample Rock Lane"), ("silver", "12 Sour Plum Road"), ("gold", "Sour Plum Road"))
    before = [labels.history(c, i) for i in ids]
    out = tmp_path / "hints.jsonl"
    assert street_check.main(["--corpus", str(c), "--streets", str(tmp_path / "streets.json"), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["id"], r["rev"]) for r in rows] == [(ids[1], 1)]
    assert "Sour Plum Road" in rows[0]["note"] and "Sourplum Road" in rows[0]["note"]
    assert [labels.history(c, i) for i in ids] == before
    said = capsys.readouterr().out
    assert "Sour" not in said and "1 of 2 drafts" in said           # counts only, never a transcript


def test_a_number_alone_is_counted_and_not_put_before_a_person(tmp_path, capsys):
    # measured 2026-12-16: the street was right in all 16 such drafts that had gold
    c, _ = corpus_with(tmp_path, ("silver", "9999 Sample Rock Lane"))
    out = tmp_path / "hints.jsonl"
    assert street_check.main(["--corpus", str(c), "--streets", str(tmp_path / "streets.json"), "--out", str(out)]) == 0
    assert out.read_text() == ""
    said = capsys.readouterr().out
    assert "0 of 1 drafts" in said and "number_not_on_street 1" in said


def test_without_the_list_nothing_is_called_checked(tmp_path):
    c, _ = corpus_with(tmp_path, ("silver", "12 Sour Plum Road"))
    assert street_check.main(["--corpus", str(c), "--streets", str(tmp_path / "none.json")]) == 2
