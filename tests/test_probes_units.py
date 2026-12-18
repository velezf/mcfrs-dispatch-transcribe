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
