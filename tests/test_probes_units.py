"""The wrong-units probe with the scorer's own unit reader and the pinned roster
(ADR 0013 decision 12; `bakeoff/probes.py`). The rest of the probes need neither and are
tested in `bakeoff/tests/test_probes.py`."""

from __future__ import annotations

import json

from bakeoff import labels, probes
from mcfrs_transcribe import score, silver_checks


def _corpus(tmp_path, gold):
    """A label corpus of one long call per gold text, without audio: the reading needs none."""
    root = tmp_path / "label"
    root.mkdir()
    clips = []
    for n, (text, fields) in enumerate(gold):
        clip = "20261204T15%02d00000Z_4005" % n
        clips.append({"id": clip, "wav": "clips/%s.wav" % clip, "start": "2026-12-04T15:%02d:00.000Z" % n,
                      "duration_s": 20.0})
        labels.add_label(root, clip, text, "gold", fields, by="test")
    (root / "manifest.json").write_text(json.dumps({"format": 1, "clips": clips}))
    return root, [c["id"] for c in clips]


def _run(tmp_path, texts):
    folder = tmp_path / "run"
    folder.mkdir()
    for clip, text in texts.items():
        (folder / (clip + ".txt")).write_text(text + "\n")
    return folder


def _units():
    """Two units on the roster and one written the same way that is not."""
    on = sorted(silver_checks.roster())
    prefix = "".join(ch for ch in on[0] if ch.isalpha())
    absent = next("%s%03d" % (prefix, n) for n in range(999, 99, -1) if "%s%03d" % (prefix, n) not in on)
    return on[0], on[1], absent


def test_a_wrong_unit_on_the_roster_and_one_off_it_are_told_apart(tmp_path, capsys):
    right, other, absent = _units()
    assert score.units("%s respond" % right) == {right} and score.units("%s respond" % absent) == {absent}
    root, (a, b, c) = _corpus(tmp_path, [("%s, respond to 100 Main Street, 1432" % right, {"quality": "clear"}),
                                          ("%s, respond to 200 Main Street, 1433" % right, {"quality": "clear"}),
                                          ("", {"no_speech": True})])
    run = _run(tmp_path, {a: "%s, respond to 100 Main Street, 1432" % other,
                          b: "%s, %s, respond to 200 Main Street, 1433" % (right, absent),
                          c: "%s respond" % other})
    assert probes.main(["read", "wrong-units", "--labels", str(root), "--run", str(run),
                        "--json", str(tmp_path / "units.json")]) == 0
    got = json.loads((tmp_path / "units.json").read_text())["wrong-units"]
    assert (got["wrong"], got["on_roster"], got["off_roster"], got["calls_with_wrong"], got["calls"]) == (3, 2, 1, 3, 3)
    out = capsys.readouterr().out
    assert "on the roster: 2 of 3" in out
    assert right not in out and other not in out and absent not in out and "Main" not in out


def test_right_units_give_no_wrong_unit(tmp_path):
    right, _, _ = _units()
    root, (a,) = _corpus(tmp_path, [("%s, respond to 100 Main Street, 1432" % right, {"quality": "clear"})])
    run = _run(tmp_path, {a: "%s respond to 100 Main Street 1432" % right})
    assert probes.main(["read", "wrong-units", "--labels", str(root), "--run", str(run),
                        "--json", str(tmp_path / "units.json")]) == 0
    assert json.loads((tmp_path / "units.json").read_text())["wrong-units"]["wrong"] == 0


def test_a_run_without_its_transcripts_is_refused(tmp_path, capsys):
    right, _, _ = _units()
    root, _ = _corpus(tmp_path, [("%s, respond to 100 Main Street, 1432" % right, {"quality": "clear"})])
    assert probes.main(["read", "wrong-units", "--labels", str(root), "--run", str(_run(tmp_path, {}))]) == 2
    assert "1 of 1" in capsys.readouterr().err


# The roster as S3's control (ADR 0015 section 4): `context roster`, from the same pinned roster.

def test_the_roster_context_is_every_unit_on_the_pinned_roster_once(tmp_path, capsys):
    out = tmp_path / "context" / "roster.json"
    assert probes.main(["context", "roster", "--form", "dispatch", "--out", str(out)]) == 0
    table = json.loads(out.read_text())
    assert list(table) == ["*"]
    assert table["*"] == sorted(silver_checks.roster()) and len(table["*"]) > 100
    assert "%d units" % len(table["*"]) in capsys.readouterr().out


def test_as_words_a_unit_is_written_as_the_style_guide_writes_it(tmp_path, capsys):
    from mcfrs_api.parsers.unit import parse_unit

    out = tmp_path / "roster.json"
    assert probes.main(["context", "roster", "--form", "words", "--out", str(out)]) == 0
    words = dict(zip(sorted(silver_checks.roster()), json.loads(out.read_text())["*"]))
    assert len(set(words.values())) == len(words) == len(silver_checks.roster())       # no two units share their words
    typed = [u for u in words if parse_unit(u).known]
    lettered = next(u for u in typed if parse_unit(u).suffix)
    plain = next(u for u in typed if not parse_unit(u).suffix)
    assert words[plain] == "%s %d" % (parse_unit(plain).type, parse_unit(plain).number)
    assert words[lettered].split()[-1][0] == lettered[-1] and words[lettered].split()[-1] != lettered[-1]   # "Bravo", not "B"
    for unit in typed:                                   # the words name the same number and letter to the checks' reader
        (read,) = silver_checks.units(words[unit])
        assert read[-len(unit.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")):] == unit.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), unit
    said = capsys.readouterr().out
    untyped = [u for u in words if not parse_unit(u).known]
    assert ("%d have no type words" % len(untyped) in said) == bool(untyped)
    for unit in untyped:                                 # as the guide writes a type said as letters: "PE 714"
        assert words[unit].split()[0] == parse_unit(unit).prefix and unit in said


def test_the_client_sends_the_roster_file_as_one_line_for_any_call(tmp_path):
    from bakeoff import client

    out = tmp_path / "roster.json"
    assert probes.main(["context", "roster", "--form", "dispatch", "--out", str(out)]) == 0
    line = client.context_for(out, "20261204T150000000Z_4005")
    assert line.split(", ") == sorted(silver_checks.roster())
    assert probes.main(["context", "roster", "--form", "dispatch", "--out", str(out)]) == 2      # made once


# Each call's own units (ADR 0015 section 4, S3): `context ten`, from the same pinned roster.

def _station():
    """A station under 10 and one of two digits, each with units on the pinned roster."""
    from mcfrs_api import reference
    by = {s.number: [a.unit for a in s.apparatus_parsed] for s in reference.stations() if s.apparatus_parsed}
    return by, min(n for n in by if n < 10), min(n for n in by if n >= 10)


def _known(tmp_path, small, large):
    """The county's box areas as a file: invented, two for each station."""
    path = tmp_path / "box-areas.json"
    path.write_text(json.dumps(["%02d04" % large, "%02d13" % large, "%02d04" % small, "%02d13" % small]))
    return str(path)


def test_each_call_gets_its_first_due_stations_units_from_the_box_its_own_transcript_names(tmp_path, capsys):
    by, small, large = _station()
    root, (a, b, c, d) = _corpus(tmp_path, [("", {"no_speech": True})] * 4)
    labels.add_transcript(root, a, "engine-one", "respond to 100 Main Street, box area %02d04, 1432" % large)
    labels.add_transcript(root, b, "engine-one", "respond to 100 Main Street, box area %d13" % small)       # three digits
    labels.add_transcript(root, c, "engine-one", "respond to 100 Main Street")
    labels.add_transcript(root, a, "engine-two", "respond to 100 Main Street, box area %02d13" % small)      # not the one named
    out = tmp_path / "context" / "ten.json"
    assert probes.main(["context", "ten", "--labels", str(root), "--engine", "engine-one", "--form", "dispatch",
                        "--box-areas", _known(tmp_path, small, large), "--out", str(out)]) == 0
    table = json.loads(out.read_text())
    assert table == {a: by[large][:10], b: by[small][:10], c: [], d: []}
    said = capsys.readouterr().out
    assert "4 calls" in said and "2 read from engine-one's transcript" in said and "2 without a box area" in said
    assert "1 have no transcript of engine-one" in said
    assert "Main" not in said and by[large][0] not in said
    assert probes.main(["context", "check", str(out), "--manifest", str(root / "manifest.json"), "--at-most", "10"]) == 0


def test_a_box_given_for_a_call_wins_and_the_units_can_be_written_as_words(tmp_path, capsys):
    from mcfrs_api.parsers.unit import parse_unit
    by, small, large = _station()
    root, (a, b) = _corpus(tmp_path, [("", {"no_speech": True})] * 2)
    labels.add_transcript(root, a, "engine-one", "box area %02d04" % large)
    labels.add_transcript(root, b, "engine-one", "box area %02d04" % large)
    boxes = tmp_path / "boxes.json"
    boxes.write_text(json.dumps({a: "%02d13" % small}))
    out = tmp_path / "ten.json"
    assert probes.main(["context", "ten", "--labels", str(root), "--engine", "engine-one", "--form", "words",
                        "--box-areas", _known(tmp_path, small, large), "--boxes", str(boxes), "--out", str(out)]) == 0
    table = json.loads(out.read_text())
    assert len(table[a]) == min(10, len(by[small])) and len(table[b]) == min(10, len(by[large]))
    first = parse_unit(by[small][0])
    assert table[a][0].endswith(str(first.number)) or str(first.number) in table[a][0]
    assert table[a][0] != by[small][0]                                  # words, not the roster's form
    assert "1 given (--boxes)" in capsys.readouterr().out


def test_the_ten_unit_file_is_made_once_and_a_boxes_file_that_is_not_one_is_refused(tmp_path, capsys):
    _, small, large = _station()
    root, (a,) = _corpus(tmp_path, [("", {"no_speech": True})])
    out = tmp_path / "ten.json"
    args = ["context", "ten", "--labels", str(root), "--engine", "engine-one", "--form", "dispatch",
            "--box-areas", _known(tmp_path, small, large), "--out", str(out)]
    assert probes.main(args) == 0
    assert probes.main(args) == 2 and "already" in capsys.readouterr().err
    bad = tmp_path / "boxes.json"
    bad.write_text("[1, 2]")
    assert probes.main(args[:-1] + [str(tmp_path / "other.json"), "--boxes", str(bad)]) == 2
    assert "clip ID" in capsys.readouterr().err


def test_the_countys_box_areas_are_a_list_of_four_digit_numbers_or_it_is_refused(tmp_path, capsys):
    root, (a,) = _corpus(tmp_path, [("", {"no_speech": True})])
    for n, bad in enumerate(('{"0513": 1}', '["513"]', "[]", "not json")):
        path = tmp_path / ("areas-%d.json" % n)
        path.write_text(bad)
        assert probes.main(["context", "ten", "--labels", str(root), "--engine", "engine-one", "--form", "dispatch",
                            "--box-areas", str(path), "--out", str(tmp_path / ("ten-%d.json" % n))]) == 2, bad
        assert "box areas" in capsys.readouterr().err
        assert not (tmp_path / ("ten-%d.json" % n)).exists()
