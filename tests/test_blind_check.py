"""The blind check of the gold (ADR 0013 decision 2; ADR 0015 action 4 and section 4, P1).
Transcripts here are invented."""

from __future__ import annotations

import json

import pytest

from bakeoff import label_page, labels, wer
from mcfrs_transcribe import blind_check

GOLD = "12 Main Street, chest pain, ALS1, Paramedic Engine 708, Medic 708, 7 Alpha 1, box area 0812, 1000"
HEARD = "12 main street chest pain als1 paramedic engine 708 medic 708 7 alpha 1 box area 0812 1000"
MISSED = HEARD.replace("medic 708", "medic 7 oh")            # no engine wrote Medic 708
SPLITS = {"test": ["2026-12-11"], "dev": ["2026-12-04", "2026-12-09"]}
WORDS = wer.score_text(GOLD, GOLD).ref_words        # the gold's words, as the word error rate counts them


def clip_id(day, hour, n):
    return "202612%02dT%02d%02d00000Z_4005" % (day, hour, n)


def make(tmp_path, per_band=6, hard=3):
    """Gold on two dev days, a test day and a training day, by day (15:00 UTC) and at night
    (03:00 UTC the next date). The first `hard` day calls of each dev day have a unit no engine
    wrote. One dev call is silver only, one has no speech."""
    d = tmp_path / "corpus"
    (d / "clips").mkdir(parents=True)
    clips, dev = [], []
    for day in (2, 4, 9, 11):
        for hour, date in ((15, day), (3, day + 1)):
            for n in range(per_band):
                c = clip_id(date, hour, n)
                clips.append({"id": c, "wav": "clips/%s.wav" % c, "tgid": 4005, "tag": "7A2", "duration_s": 9.0,
                              "start": "2026-12-%02dT%02d:%02d:00.000Z" % (date, hour, n)})
                (d / "clips" / (c + ".wav")).write_bytes(b"RIFF" + c.encode())
                labels_dir = d
                labels.add_transcript(labels_dir, c, "one", MISSED if hour == 15 and n < hard else HEARD)
                labels.add_transcript(labels_dir, c, "two", MISSED if hour == 15 and n < hard else HEARD)
                labels.add_label(d, c, GOLD, "gold", by="frank")
                if day in (4, 9):
                    dev.append(c)
    extra = [("20261204T160000000Z_4005", "2026-12-04T16:00:00.000Z"), ("20261204T170000000Z_4005", "2026-12-04T17:00:00.000Z")]
    for c, start in extra:
        clips.append({"id": c, "wav": "clips/%s.wav" % c, "tgid": 4005, "tag": "7A2", "duration_s": 9.0, "start": start})
        (d / "clips" / (c + ".wav")).write_bytes(b"RIFF")
    labels.add_label(d, extra[0][0], GOLD, "silver", model="m", checks=True)
    labels.add_label(d, extra[1][0], "", "gold", by="frank", fields={"no_speech": True})
    (d / "manifest.json").write_text(json.dumps({"format": 1, "selection": {}, "clips": clips}))
    return d, dev, [c for c, _ in extra]


def drawn(out):
    return json.loads((out / "draw.json").read_text())


# --- the draw ---------------------------------------------------------------------------

def test_the_draw_is_a_side_corpus_of_dev_gold_with_its_audio_and_no_label(tmp_path):
    d, dev, extra = make(tmp_path)
    out = tmp_path / "blind"
    counts = blind_check.draw(d, SPLITS, out, random_n=8, hard_n=2)
    record = drawn(out)
    picked = record["random"] + record["hard"]
    assert (counts["random"], counts["hard"], len(set(picked))) == (8, 2, 10)
    assert set(picked) <= set(dev)                                 # no test or training day, no silver, no no-speech
    clips = json.loads((out / "manifest.json").read_text())["clips"]
    assert sorted(c["id"] for c in clips) == sorted(picked)
    for c in clips:
        assert (out / c["wav"]).read_bytes() == (d / c["wav"]).read_bytes()
    assert not (out / "labels").exists()
    assert record["gold_rev"] == {c: labels.current(d, c)["rev"] for c in picked}


def test_the_hard_calls_are_those_with_a_gold_unit_no_engine_wrote(tmp_path):
    d, dev, _ = make(tmp_path, hard=3)
    out = tmp_path / "blind"
    blind_check.draw(d, SPLITS, out, random_n=8, hard_n=4)
    record = drawn(out)
    hard_pool = {c for c in dev if c[9:11] == "15" and int(c[11:13]) < 3}
    assert len(record["hard"]) == 4 and set(record["hard"]) <= hard_pool
    assert not set(record["random"]) & set(record["hard"])


def test_fewer_hard_calls_than_asked_for_are_all_taken_and_counted(tmp_path):
    d, _, _ = make(tmp_path, hard=1)
    counts = blind_check.draw(d, SPLITS, tmp_path / "blind", random_n=8, hard_n=4)
    assert (counts["hard"], counts["hard_available"], counts["random"]) == (2, 2, 8)


def test_the_random_calls_take_turns_across_days_and_day_and_night(tmp_path):
    d, _, _ = make(tmp_path, hard=0)
    out = tmp_path / "blind"
    blind_check.draw(d, SPLITS, out, random_n=8, hard_n=0)
    groups = sorted((c[6:8], c[9:11]) for c in drawn(out)["random"])
    assert groups == sorted([("04", "15"), ("05", "03"), ("09", "15"), ("10", "03")] * 2)


def test_the_same_seed_draws_the_same_calls_and_another_seed_others(tmp_path):
    d, _, _ = make(tmp_path, per_band=12, hard=0)
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        blind_check.draw(d, SPLITS, tmp_path / name, random_n=8, hard_n=0, seed=seed)
    assert drawn(tmp_path / "a")["random"] == drawn(tmp_path / "b")["random"]
    assert set(drawn(tmp_path / "a")["random"]) != set(drawn(tmp_path / "c")["random"])


def test_the_manifest_order_does_not_tell_hard_from_random(tmp_path):
    d, _, _ = make(tmp_path)
    out = tmp_path / "blind"
    blind_check.draw(d, SPLITS, out, random_n=8, hard_n=4)
    record = drawn(out)
    order = [c["id"] in record["hard"] for c in json.loads((out / "manifest.json").read_text())["clips"]]
    assert order != sorted(order) and order != sorted(order, reverse=True)


def test_a_folder_that_exists_is_refused_and_so_is_a_corpus_without_dev_gold(tmp_path):
    d, _, _ = make(tmp_path)
    (tmp_path / "blind").mkdir()
    with pytest.raises(blind_check.BlindError, match="exists"):
        blind_check.draw(d, SPLITS, tmp_path / "blind")
    with pytest.raises(blind_check.BlindError, match="no gold"):
        blind_check.draw(d, {"test": [], "dev": ["2026-12-20"]}, tmp_path / "other")
    assert not (tmp_path / "other").exists()


def test_the_correction_page_opens_the_side_corpus_with_nothing_to_lean_on(tmp_path):
    d, _, _ = make(tmp_path)
    out = tmp_path / "blind"
    blind_check.draw(d, SPLITS, out, random_n=8, hard_n=2)
    listing = label_page.Store(out, "frank").listing()
    assert len(listing) == 10
    assert all((c["draft"], c["engines"], c["gold"], c["text"], c["hint"]) == (None, {}, False, "", None) for c in listing)


# --- the comparison ---------------------------------------------------------------------

def checked(tmp_path, typed, random_n=8, hard_n=2):
    """Draw, then save `typed(clip ID, group)` as the blind transcript of each call it answers."""
    d, _, _ = make(tmp_path)
    out = tmp_path / "blind"
    blind_check.draw(d, SPLITS, out, random_n=random_n, hard_n=hard_n)
    record = drawn(out)
    for group in ("random", "hard"):
        for c in record[group]:
            text = typed(c, group)
            if text is not None:
                labels.add_label(out, c, text, "gold", by="frank")
    return d, out, record


def test_before_anything_is_typed_there_is_no_verdict(tmp_path):
    d, out, _ = checked(tmp_path, lambda c, g: None)
    rep = blind_check.score(d, out)
    assert (rep["random"]["drawn"], rep["random"]["done"], rep["blind_from_here_on"]) == (8, 0, None)


def test_blind_transcripts_equal_to_the_gold_leave_the_practice_as_it_is(tmp_path):
    d, out, _ = checked(tmp_path, lambda c, g: GOLD)
    rep = blind_check.score(d, out)
    assert (rep["random"]["done"], rep["random"]["errors"], rep["random"]["words"]) == (8, 0, 8 * WORDS)
    assert (rep["random"]["unit_differences"], rep["hard"]["done"]) == (0, 2)
    assert rep["blind_from_here_on"] is False


def test_any_unit_apart_on_the_random_calls_makes_held_out_gold_blind(tmp_path):
    first = []

    def typed(c, group):
        if group == "random" and not first:
            first.append(c)
            return GOLD.replace("Medic 708", "Medic 709")
        return GOLD
    d, out, _ = checked(tmp_path, typed)
    rep = blind_check.score(d, out)
    assert (rep["random"]["errors"], rep["random"]["unit_differences"], rep["random"]["calls_with_a_unit_apart"]) == (1, 2, 1)
    assert rep["random"]["errors"] / rep["random"]["words"] < blind_check.WORDS_APART      # the words alone would pass
    assert rep["blind_from_here_on"] is True
    assert rep["random"]["apart"] == first


def test_more_than_the_share_of_words_apart_does_too_with_no_unit_involved(tmp_path):
    d, out, _ = checked(tmp_path, lambda c, g: GOLD.replace("chest pain", "chest pains").replace("Main", "Maine"))
    rep = blind_check.score(d, out)
    assert rep["random"]["unit_differences"] == 0
    assert rep["random"]["errors"] / rep["random"]["words"] > blind_check.WORDS_APART
    assert rep["blind_from_here_on"] is True


def test_the_hard_calls_are_reported_apart_and_do_not_decide(tmp_path):
    d, out, _ = checked(tmp_path, lambda c, g: GOLD.replace("Medic 708", "Medic 709") if g == "hard" else GOLD)
    rep = blind_check.score(d, out)
    assert rep["hard"]["calls_with_a_unit_apart"] == 2
    assert rep["blind_from_here_on"] is False


def test_a_verdict_waits_for_every_random_call(tmp_path):
    seen = []

    def typed(c, group):
        seen.append(c)
        return None if len(seen) == 1 else GOLD
    d, out, _ = checked(tmp_path, typed)
    rep = blind_check.score(d, out)
    assert (rep["random"]["done"], rep["blind_from_here_on"]) == (7, None)


def test_the_gold_it_is_compared_with_is_the_revision_in_force_at_the_draw(tmp_path):
    d, out, record = checked(tmp_path, lambda c, g: GOLD)
    labels.add_label(d, record["random"][0], GOLD.replace("Medic 708", "Medic 709"), "gold", by="frank")
    rep = blind_check.score(d, out)
    assert (rep["random"]["unit_differences"], rep["gold_changed_since_the_draw"]) == (0, 1)


def test_a_call_heard_blind_as_no_speech_differs_by_every_word(tmp_path):
    d, _, _ = make(tmp_path)
    out = tmp_path / "blind"
    blind_check.draw(d, SPLITS, out, random_n=8, hard_n=0)
    record = drawn(out)
    for n, c in enumerate(record["random"]):
        if n == 0:
            labels.add_label(out, c, "", "gold", by="frank", fields={"no_speech": True})
        else:
            labels.add_label(out, c, GOLD, "gold", by="frank")
    rep = blind_check.score(d, out)
    assert (rep["random"]["errors"], rep["random"]["unit_differences"]) == (WORDS, 2)


# --- the command ------------------------------------------------------------------------

def test_the_command_draws_then_scores_and_prints_no_transcript(tmp_path, capsys):
    d, _, _ = make(tmp_path)
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps(SPLITS))
    out = tmp_path / "blind"
    assert blind_check.main(["draw", "--corpus", str(d), "--splits", str(splits), "--out", str(out),
                             "--random", "8", "--hard", "2"]) == 0
    for c in drawn(out)["random"] + drawn(out)["hard"]:
        labels.add_label(out, c, GOLD.replace("Medic 708", "Medic 709"), "gold", by="frank")
    assert blind_check.main(["score", "--corpus", str(d), "--blind", str(out)]) == 0
    said = capsys.readouterr().out
    assert "blind from here on" in said
    for word in ("Main", "Medic", "chest"):
        assert word not in said


def test_the_command_says_what_is_wrong_and_exits_1(tmp_path, capsys):
    d, _, _ = make(tmp_path)
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps(SPLITS))
    (tmp_path / "blind").mkdir()
    assert blind_check.main(["draw", "--corpus", str(d), "--splits", str(splits), "--out", str(tmp_path / "blind")]) == 1
    assert "exists" in capsys.readouterr().err
    assert blind_check.main(["score", "--corpus", str(d), "--blind", str(tmp_path / "nothing")]) == 1
