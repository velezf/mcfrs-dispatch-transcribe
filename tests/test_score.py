"""The scorer against gold label records (ADR 0013 decisions 1, 3 and 4).
Transcripts here are invented."""

from __future__ import annotations

import json
import re

import pytest

from bakeoff import labels
from mcfrs_transcribe import score

GOOD = "12 Main Street, chest pain, ALS1, Paramedic Engine 708, Medic 708, 7 Alpha 1, box area 0812, 1000"
SPLITS = {"test": ["2026-12-11"], "dev": ["2026-12-04"]}


# --- one call ---------------------------------------------------------------------------

def test_a_transcript_equal_to_the_gold_is_right_on_everything():
    s = score.score_call(GOOD, {}, GOOD)
    assert (s.right, s.wrong, s.missed, s.unjudged) == (2, 0, 0, 0)
    assert (s.errors, s.words) == (0, 19)          # 708 and 7, 0812 and 1000: two words each (ADR 0015 F7)
    assert (s.box, s.time, s.false_report) == (True, True, False)


def test_a_wrong_unit_is_one_wrong_and_one_missed():
    s = score.score_call(GOOD, {}, GOOD.replace("Medic 708", "Medic 709"))
    assert (s.right, s.wrong, s.missed) == (1, 1, 1)
    assert s.errors == 1


def test_a_unit_named_twice_counts_once():
    s = score.score_call(GOOD, {}, GOOD + ", Medic 708")
    assert (s.right, s.wrong) == (2, 0)


def test_a_unit_letter_is_part_of_the_unit():
    gold = GOOD.replace("Medic 708", "Ambulance 708 Bravo")
    s = score.score_call(gold, {}, gold.replace(" Bravo", ""))
    assert (s.right, s.wrong, s.missed) == (1, 1, 1)


def test_nothing_reported_is_no_error_but_no_coverage():
    s = score.score_call(GOOD, {}, "")
    assert (s.right, s.wrong, s.missed) == (0, 0, 2)
    assert (s.box, s.time) == (False, False)
    assert s.errors == s.words == 19


def test_a_marked_gold_still_scores_its_units_but_cannot_call_an_extra_one_wrong():
    gold = GOOD.replace("Medic 708", "[?]")
    s = score.score_call(gold, {}, GOOD)
    assert (s.right, s.wrong, s.missed, s.unjudged) == (1, 0, 0, 1)
    assert s.words == 0 and s.errors == 0          # its words are not a reference
    assert (s.box, s.time) == (True, True)


def test_an_unsure_gold_is_scored_like_a_marked_one():
    s = score.score_call(GOOD, {"unsure": True}, GOOD.replace("Medic 708", "Medic 709"))
    assert (s.right, s.wrong, s.missed, s.unjudged) == (1, 0, 1, 1)
    assert s.words == 0


def test_text_written_for_a_no_speech_call_is_a_false_report():
    s = score.score_call("", {"no_speech": True}, "Medic 708 respond")
    assert (s.right, s.wrong, s.missed, s.unjudged) == (0, 1, 0, 0)
    assert s.no_speech and s.false_report
    assert (s.box, s.time) == (None, None)
    quiet = score.score_call("", {"no_speech": True}, "  ")
    assert quiet.no_speech and not quiet.false_report and quiet.wrong == 0


def test_box_area_and_time_are_judged_only_where_the_gold_has_them():
    gold = "Medic 708, you can return"
    s = score.score_call(gold, {}, gold + ", box area 0812, 1000")
    assert (s.box, s.time) == (None, None)
    s = score.score_call(GOOD, {}, GOOD.replace("box area 0812", "box area 0813").replace("1000", "1001"))
    assert (s.box, s.time) == (False, False)
    dash = GOOD.replace("box area 0812", "box area 26 dash 1")
    assert score.score_call(dash, {}, dash).box is True
    assert score.score_call(dash, {}, dash.replace(" dash 1", "")).box is False


# --- a box area or a time the gold does not have (ADR 0015 R6) -----------------------------

RETURN = "Medic 708, you can return"


def test_a_box_area_or_a_time_written_where_the_gold_has_none_is_counted():
    s = score.score_call(RETURN, {}, RETURN + ", box area 0812, 1000")
    assert (s.box, s.time) == (None, None)                       # nothing to be right about
    assert (s.false_box, s.false_time) == (True, True)
    s = score.score_call(RETURN, {}, RETURN)
    assert (s.false_box, s.false_time) == (False, False)
    s = score.score_call(RETURN, {}, "medic seven oh eight you can return, box area eight twelve, ten hundred")
    assert (s.false_box, s.false_time) == (True, True)


def test_where_the_gold_has_a_box_area_and_a_time_none_can_be_false():
    s = score.score_call(GOOD, {}, GOOD.replace("box area 0812", "box area 0813"))
    assert (s.box, s.time) == (False, True)
    assert (s.false_box, s.false_time) == (None, None)


def test_a_time_added_after_a_gold_that_stops_at_the_box_area_is_a_false_time():
    gold = "Medic 708 respond, box area 12"
    s = score.score_call(gold, {}, gold + ", 1000")
    assert (s.box, s.time) == (True, None)
    assert (s.false_box, s.false_time) == (None, True)


def test_a_box_area_of_four_digits_at_the_end_is_not_a_false_time():
    gold = "Medic 708 respond, box area 812"
    s = score.score_call(gold, {}, "Medic 708 respond, box area 0812")
    assert (s.box, s.false_time) == (False, False)               # it is counted once, as a box area
    s = score.score_call(gold, {}, "Medic 708 respond. Box area, 0812.")
    assert (s.box, s.false_time) == (False, False)
    s = score.score_call(RETURN, {}, RETURN + ", box area 0812")
    assert (s.false_box, s.false_time) == (True, False)


def test_on_a_gold_not_fully_heard_an_extra_box_area_or_time_is_unjudged_not_false():
    for gold, fields in ((RETURN + " [?]", {}), (RETURN, {"unsure": True})):
        s = score.score_call(gold, fields, RETURN + ", box area 0812, 1000")
        assert (s.false_box, s.false_time) == (None, None)
        assert (s.unjudged_box, s.unjudged_time) == (True, True)
        s = score.score_call(gold, fields, RETURN)
        assert (s.unjudged_box, s.unjudged_time) == (False, False)


def test_a_box_area_and_a_time_written_for_a_no_speech_call_are_false():
    s = score.score_call("", {"no_speech": True}, "Medic 708 respond, box area 0812, 1000")
    assert (s.box, s.time) == (None, None)
    assert (s.false_box, s.false_time) == (True, True)
    quiet = score.score_call("", {"no_speech": True}, "")
    assert (quiet.false_box, quiet.false_time) == (False, False)


def test_totals_count_false_box_areas_and_times_and_the_calls_that_could_have_one():
    scores = [score.score_call(GOOD, {}, GOOD),                                        # the gold has both
              score.score_call(RETURN, {}, RETURN + ", box area 0812, 1000"),          # both false
              score.score_call(RETURN, {}, RETURN),                                    # neither
              score.score_call("Medic 708 respond, box area 12", {}, "Medic 708 respond, box area 12, 1000"),
              score.score_call(RETURN + " [?]", {}, RETURN + ", box area 0812, 1000"),  # unjudged
              score.score_call("", {"no_speech": True}, "")]
    t = score.totals(scores)
    assert (t["false_boxes"], t["no_box_calls"], t["unjudged_boxes"]) == (1, 3, 1)
    assert (t["false_times"], t["no_time_calls"], t["unjudged_times"]) == (2, 4, 1)
    assert (t["box_right"], t["box_of"], t["time_right"], t["time_of"]) == (2, 2, 1, 1)      # as before


# --- precision with unjudged units counted wrong (ADR 0015 F8) -----------------------------

def test_precision_is_also_given_with_unjudged_units_counted_wrong():
    scores = [score.score_call(GOOD, {}, GOOD),
              score.score_call(GOOD.replace("Medic 708", "[?]"), {}, GOOD)]            # 1 right, 1 unjudged
    t = score.totals(scores)
    assert (t["right"], t["reported"], t["unjudged"]) == (3, 3, 1)
    assert t["precision"] == 1.0                                 # unjudged left out, as before
    assert t["precision_lower"] == pytest.approx(3 / 4)          # unjudged counted wrong


def test_the_lower_bound_equals_precision_when_nothing_is_unjudged():
    t = score.totals([score.score_call(GOOD, {}, GOOD.replace("Medic 708", "Medic 709"))])
    assert t["precision"] == t["precision_lower"] == pytest.approx(1 / 2)


def test_the_lower_bound_exists_when_every_reported_unit_is_unjudged_and_not_when_none_is_reported():
    t = score.totals([score.score_call("[?] respond", {}, "Medic 708 respond")])
    assert t["precision"] is None and t["precision_lower"] == 0.0
    assert score.totals([score.score_call(GOOD, {}, "")])["precision_lower"] is None


# --- totals -----------------------------------------------------------------------------

def test_totals_give_precision_coverage_and_what_they_rest_on():
    scores = [score.score_call(GOOD, {}, GOOD),
              score.score_call(GOOD, {}, GOOD.replace("Medic 708", "Medic 709")),
              score.score_call("", {"no_speech": True}, "Medic 708")]
    t = score.totals(scores)
    assert (t["calls"], t["reported"], t["gold_units"], t["right"]) == (3, 5, 4, 3)
    assert t["precision"] == pytest.approx(3 / 5)
    assert t["coverage"] == pytest.approx(3 / 4)
    assert t["wer"] == pytest.approx(1 / 38)
    assert (t["wer_calls"], t["no_speech_calls"], t["false_reports"]) == (2, 1, 1)
    assert (t["box_right"], t["box_of"], t["time_right"], t["time_of"]) == (2, 2, 2, 2)


def test_totals_with_nothing_reported_have_no_precision():
    t = score.totals([score.score_call(GOOD, {}, "")])
    assert t["precision"] is None and t["coverage"] == 0


# --- a corpus ---------------------------------------------------------------------------

def clip_id(day, n):
    return "202612%02dT15%02d00000Z_4005" % (day, n)


def corpus(tmp_path, days=(2, 4, 11), per_day=3):
    """Gold on each day (10 am Eastern), plus one silver-only clip on the first day."""
    d = tmp_path / "corpus"
    d.mkdir()
    ids = [clip_id(day, n) for day in days for n in range(per_day)] + [clip_id(days[0], 59)]
    clips = [{"id": c, "wav": f"clips/{c}.wav", "tgid": 4005, "tag": "7A2",
              "start": "2026-12-%sT15:%s:00.000Z" % (c[6:8], c[11:13]), "duration_s": 9.0} for c in ids]
    (d / "manifest.json").write_text(json.dumps({"format": 1, "selection": {}, "clips": clips}))
    for c in ids[:-1]:
        labels.add_label(d, c, GOOD, "gold", by="frank")
    labels.add_label(d, ids[-1], GOOD, "silver", model="m", checks=True)
    return d, ids[:-1]


def system(tmp_path, name, texts):
    folder = tmp_path / name
    folder.mkdir()
    for c, text in texts.items():
        (folder / (c + ".txt")).write_text(text)
    return "%s=%s" % (name, folder)


def test_gold_off_the_test_days_is_scored_by_default_and_silver_never(tmp_path):
    d, ids = corpus(tmp_path)
    rep = score.score(d, SPLITS, [system(tmp_path, "a", {c: GOOD for c in ids})], boot=50)
    assert rep["days"] == ["2026-12-02", "2026-12-04"]
    assert rep["calls"] == 6
    assert rep["stage"] == "before matching"
    pooled = rep["systems"]["a"]["pooled"]
    assert (pooled["precision"], pooled["coverage"], pooled["reported"]) == (1.0, 1.0, 12)
    assert rep["systems"]["a"]["days"]["2026-12-04"]["calls"] == 3


def test_the_test_days_are_scored_only_when_asked(tmp_path):
    d, ids = corpus(tmp_path)
    rep = score.score(d, SPLITS, [system(tmp_path, "a", {c: GOOD for c in ids})], days="test", boot=50)
    assert rep["days"] == ["2026-12-11"] and rep["calls"] == 3
    assert rep["scored"] == "test"


def test_a_trained_model_is_scored_on_the_dev_days_alone(tmp_path):
    d, ids = corpus(tmp_path)
    dev_only = {c: GOOD for c in ids if c.startswith("20261204")}
    rep = score.score(d, SPLITS, [system(tmp_path, "a", dev_only)], days="dev", boot=50)
    assert rep["days"] == ["2026-12-04"] and rep["calls"] == 3
    assert rep["scored"] == "dev"
    assert score.score(d, SPLITS, ["a=%s" % (tmp_path / "a")], days="dev", boot=50)["calls"] == 3
    with pytest.raises(score.ScoreError, match="3 of 6"):          # the default needs the training days too
        score.score(d, SPLITS, ["a=%s" % (tmp_path / "a")], boot=50)


def test_a_choice_of_days_that_is_not_one_of_the_three_is_refused(tmp_path):
    d, ids = corpus(tmp_path)
    with pytest.raises(score.ScoreError, match="days"):
        score.score(d, SPLITS, [system(tmp_path, "a", {c: GOOD for c in ids})], days="train", boot=50)


def test_a_missing_transcript_is_refused_and_an_empty_one_is_scored(tmp_path):
    d, ids = corpus(tmp_path)
    texts = {c: GOOD for c in ids}
    texts[ids[0]] = ""
    rep = score.score(d, SPLITS, [system(tmp_path, "a", texts)], boot=50)
    assert rep["systems"]["a"]["pooled"]["gold_units"] == 12
    assert rep["systems"]["a"]["pooled"]["right"] == 10
    del texts[ids[1]]
    with pytest.raises(score.ScoreError, match="1 of 6"):
        score.score(d, SPLITS, [system(tmp_path, "b", texts)], boot=50)


def test_a_system_can_be_an_engine_in_the_label_records(tmp_path):
    d, ids = corpus(tmp_path)
    for c in ids:
        labels.add_transcript(d, c, "engine-x", GOOD.replace("Medic 708", "Medic 709"))
    rep = score.score(d, SPLITS, ["engine-x"], boot=50)
    assert rep["systems"]["engine-x"]["pooled"]["precision"] == 0.5
    with pytest.raises(score.ScoreError, match="engine-y"):
        score.score(d, SPLITS, ["engine-y"], boot=50)


def test_refused_no_gold_no_system_a_name_twice_a_folder_that_is_not_there(tmp_path):
    d, ids = corpus(tmp_path)
    a = system(tmp_path, "a", {c: GOOD for c in ids})
    with pytest.raises(score.ScoreError, match="no gold"):
        score.score(d, {"test": ["2026-12-02", "2026-12-04", "2026-12-11"], "dev": []}, [a], boot=50)
    with pytest.raises(score.ScoreError, match="system"):
        score.score(d, SPLITS, [], boot=50)
    with pytest.raises(score.ScoreError, match="twice"):
        score.score(d, SPLITS, [a, a], boot=50)
    with pytest.raises(score.ScoreError, match="not a folder"):
        score.score(d, SPLITS, ["b=%s" % (tmp_path / "nowhere")], boot=50)


# --- the bootstrap ----------------------------------------------------------------------

def mixed(ids, every):
    """GOOD, with one unit wrong on every `every`-th call."""
    return {c: GOOD.replace("Medic 708", "Medic 709") if i % every == 0 else GOOD for i, c in enumerate(ids)}


def test_the_interval_holds_the_estimate_and_the_same_seed_gives_the_same_numbers(tmp_path):
    d, ids = corpus(tmp_path, per_day=20)
    a = system(tmp_path, "a", mixed(ids, 3))
    one = score.score(d, SPLITS, [a], boot=300, seed=7)
    two = score.score(d, SPLITS, [a], boot=300, seed=7)
    assert one == two
    pooled = one["systems"]["a"]["pooled"]
    lo, hi = pooled["precision_ci"]
    assert lo < pooled["precision"] < hi
    assert 0.6 < lo and hi < 1.0
    assert pooled["wer_ci"][0] < pooled["wer"] < pooled["wer_ci"][1]


def test_another_seed_draws_other_calls():
    days = ["a"] * 30
    assert score.resamples(days, boot=5, seed=7) == score.resamples(days, boot=5, seed=7)
    assert score.resamples(days, boot=5, seed=7) != score.resamples(days, boot=5, seed=8)


def test_two_systems_are_compared_call_by_call_against_the_first(tmp_path):
    d, ids = corpus(tmp_path, per_day=20)
    base = system(tmp_path, "base", mixed(ids, 2))
    same = system(tmp_path, "same", mixed(ids, 2))
    better = system(tmp_path, "better", {c: GOOD for c in ids})
    rep = score.score(d, SPLITS, [base, same, better], boot=300)
    assert rep["against"]["baseline"] == "base"
    assert rep["against"]["same"]["precision"] == {"diff": 0.0, "ci": [0.0, 0.0]}
    gain = rep["against"]["better"]["precision"]
    assert gain["diff"] == pytest.approx(0.25)
    assert 0 < gain["ci"][0] < gain["diff"] < gain["ci"][1]
    assert rep["against"]["better"]["wer"]["ci"][1] < 0          # fewer word errors
    assert "base" not in rep["against"]


def test_resampling_keeps_each_day_its_own_number_of_calls():
    days = ["a"] * 5 + ["b"] * 2
    for idx in score.resamples(days, boot=20, seed=1):
        assert sorted(days[i] for i in idx) == days


# --- the command ------------------------------------------------------------------------

def run(tmp_path, d, *systems, extra=()):
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps(SPLITS))
    argv = ["--corpus", str(d), "--splits", str(splits), "--boot", "50", *extra]
    for s in systems:
        argv += ["--system", s]
    return score.main(argv)


def test_the_command_prints_numbers_and_never_a_transcript(tmp_path, capsys):
    d, ids = corpus(tmp_path)
    out_file = tmp_path / "out.json"
    rc = run(tmp_path, d, system(tmp_path, "a", mixed(ids, 2)), system(tmp_path, "b", {c: GOOD for c in ids}),
             extra=["--json", str(out_file)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "before matching" in out and "unit precision" in out
    assert "a" in out and "b - a" in out
    assert "Main Street" not in out and "chest pain" not in out
    saved = out_file.read_text()
    assert "Main Street" not in saved
    assert json.loads(saved)["calls"] == 6


def test_the_command_says_which_days_it_scored(tmp_path, capsys):
    d, ids = corpus(tmp_path)
    a = system(tmp_path, "a", {c: GOOD for c in ids})
    assert run(tmp_path, d, a, extra=["--days", "dev"]) == 0
    assert "gold calls on the dev days: 3 calls on 1 shift days (2026-12-04)" in capsys.readouterr().out
    assert run(tmp_path, d, a, extra=["--days", "test"]) == 0
    assert "gold calls on the test days: 3 calls" in capsys.readouterr().out
    assert run(tmp_path, d, a) == 0
    assert "gold calls outside the test days: 6 calls" in capsys.readouterr().out


def test_the_command_fails_when_a_transcript_is_missing(tmp_path, capsys):
    d, ids = corpus(tmp_path)
    rc = run(tmp_path, d, system(tmp_path, "a", {c: GOOD for c in ids[1:]}))
    captured = capsys.readouterr()
    assert rc == 1
    assert "1 of 6" in captured.err and "precision" not in captured.out


# --- the same reading of units, box area and time for every system -----------------------

SPOKEN = ("twelve main street chest pain a l s one, paramedic engine seven oh eight, medic seven hundred eight, "
          "seven alpha one, box area oh eight twelve, ten hundred")


def test_units_said_as_words_are_read_like_units_written_in_the_guides_style():
    s = score.score_call(GOOD, {}, SPOKEN)
    assert (s.right, s.wrong, s.missed) == (2, 0, 0)
    assert (s.box, s.time) == (True, True)


def test_a_spoken_unit_letter_is_read():
    gold = GOOD.replace("Medic 708", "Ambulance 708 Bravo")
    s = score.score_call(gold, {}, "ambulance seven oh eight bravo, paramedic engine 708")
    assert (s.right, s.wrong, s.missed) == (2, 0, 0)


def test_a_unit_before_a_comma_is_not_run_into_the_next_number():
    s = score.score_call("Medic 708, 7 Alpha 1", {}, "medic 708, 7 alpha 1")
    assert (s.right, s.missed) == (1, 0)


def test_a_lone_small_letter_before_a_number_is_not_a_unit():
    s = score.score_call("Medic 708 respond", {}, "medic 708 respond to a 700 block, e 300")
    assert (s.right, s.wrong) == (1, 0)
    assert score.score_call("Medic 708 respond", {}, "M 708 respond, E 300").wrong == 1


def test_a_spoken_box_area_with_a_dash_and_a_wrong_spoken_time():
    gold = GOOD.replace("box area 0812", "box area 26 dash 1")
    s = score.score_call(gold, {}, "medic 708, box area twenty six dash one, ten oh one")
    assert (s.box, s.time) == (True, False)


def test_a_unit_written_in_dispatch_form_is_read():
    gold = "Paramedic Engine 708, Ambulance 708 Bravo, Medic 708 respond"
    s = score.score_call(gold, {}, "PE708, A708B and M 708 respond")
    assert (s.right, s.wrong, s.missed) == (3, 0, 0)
    assert score.score_call(gold, {}, "pe708, at 708 Main Street").right == 0      # small letters are words


def test_a_comma_between_the_unit_type_and_its_number_does_not_hide_the_unit():
    gold = "Paramedic Engine 708, Ambulance 708 Bravo respond, box area 0812, 1000"
    s = score.score_call(gold, {}, "Paramedic Engine, 708, Ambulance, 708 Bravo, respond. Box area, 0812, 1000.")
    assert (s.right, s.wrong, s.missed) == (2, 0, 0)
    assert (s.box, s.time) == (True, True)


def test_a_unit_letter_is_not_taken_from_past_a_comma():
    s = score.score_call("Ambulance 708 respond", {}, "ambulance 708, Charlie Street")
    assert (s.right, s.wrong) == (1, 0)


# --- seeds and folds ----------------------------------------------------------------------

def arm(tmp_path, name, texts, dev, seed, test=("2026-12-11",)):
    """A folder as infra/aws/train-job.sh leaves it on the Pi: transcripts/, splits.json, arm.txt."""
    folder = tmp_path / name
    (folder / "transcripts").mkdir(parents=True)
    for c, text in texts.items():
        (folder / "transcripts" / (c + ".txt")).write_text(text)
    (folder / "splits.json").write_text(json.dumps({"test": list(test), "dev": list(dev)}))
    (folder / "arm.txt").write_text("run mcfrs-asr-1 arm %s commit abc build v freeze audio steps 300 seed %d lr 2e-5\n" % (name, seed))
    return str(folder)


def on_day(ids, day):
    return [c for c in ids if c.startswith("202612%02d" % day)]


def test_seeds_of_one_arm_are_averaged_and_listed_one_by_one(tmp_path):
    d, ids = corpus(tmp_path, per_day=20)
    seeds = ",".join(system(tmp_path, "s%d" % n, mixed(ids, every)).split("=")[1] for n, every in ((1, 2), (2, 4), (3, 1000)))
    rep = score.score(d, SPLITS, ["arm=" + seeds], boot=200)
    pooled = rep["systems"]["arm"]["pooled"]
    each = [s["precision"] for s in pooled["per_seed"]]
    assert each == [pytest.approx(0.75), pytest.approx(0.875), pytest.approx(79 / 80)]
    assert pooled["seeds"] == 3
    assert pooled["precision"] == pytest.approx(sum(each) / 3)
    lo, hi = pooled["precision_ci"]
    assert lo < pooled["precision"] < hi
    alone = score.score(d, SPLITS, [system(tmp_path, "one", mixed(ids, 4))], boot=200)["systems"]["one"]["pooled"]
    assert hi - lo > alone["precision_ci"][1] - alone["precision_ci"][0]        # seeds differ, so it is wider


def test_seeds_that_agree_give_the_single_systems_numbers(tmp_path):
    d, ids = corpus(tmp_path, per_day=10)
    one = system(tmp_path, "one", mixed(ids, 3))
    twice = "two=%s,%s" % (one.split("=")[1], system(tmp_path, "copy", mixed(ids, 3)).split("=")[1])
    rep = score.score(d, SPLITS, [one, twice], boot=100)
    assert rep["systems"]["two"]["pooled"]["precision"] == pytest.approx(rep["systems"]["one"]["pooled"]["precision"])
    assert rep["against"]["two"]["precision"]["diff"] == pytest.approx(0.0)
    assert rep["against"]["two"]["precision"]["ci"] == [0.0, 0.0]


def test_arm_folders_are_scored_on_their_own_held_out_days_and_folds_are_pooled(tmp_path):
    d, ids = corpus(tmp_path, per_day=10)
    dec2, dec4 = on_day(ids, 2), on_day(ids, 4)
    folders = [arm(tmp_path, "f2-s1", {c: GOOD for c in dec2}, ["2026-12-02"], 1),
               arm(tmp_path, "f2-s2", mixed(dec2, 2), ["2026-12-02"], 2),
               arm(tmp_path, "f4-s2", mixed(dec4, 2), ["2026-12-04"], 2),
               arm(tmp_path, "f4-s1", {c: GOOD for c in dec4}, ["2026-12-04"], 1)]
    for c in ids:
        labels.add_transcript(d, c, "engine-x", GOOD)
    rep = score.score(d, SPLITS, ["engine-x", "arm=" + ",".join(folders)], days="arms", boot=100)
    assert rep["days"] == ["2026-12-02", "2026-12-04"] and rep["calls"] == 20
    assert rep["scored"] == "arms"
    pooled = rep["systems"]["arm"]["pooled"]
    assert pooled["seeds"] == 2
    assert [s["precision"] for s in pooled["per_seed"]] == [1.0, pytest.approx(0.75)]     # seed 1, then seed 2
    assert rep["systems"]["engine-x"]["pooled"]["precision"] == 1.0
    assert rep["against"]["arm"]["precision"]["diff"] == pytest.approx(-0.125)


def test_an_arm_built_before_a_test_day_was_recorded_is_still_scored(tmp_path):
    """ADR 0015 action 19 names test days ahead of time. A day with no call yet cannot have been
    trained on, so a build that does not name it is as good as one that does."""
    d, ids = corpus(tmp_path, per_day=4)
    dec2 = on_day(ids, 2)
    older = arm(tmp_path, "older", {c: GOOD for c in dec2}, ["2026-12-02"], 1)
    later = {"test": ["2026-12-11", "2027-01-22"], "dev": ["2026-12-04"]}
    rep = score.score(d, later, ["a=" + older], days="arms", boot=50)
    assert rep["calls"] == 4
    newer = arm(tmp_path, "newer", {c: GOOD for c in dec2}, ["2026-12-02"], 1, test=("2026-12-11", "2027-01-22"))
    assert score.score(d, later, ["a=" + newer], days="arms", boot=50)["calls"] == 4
    leak = arm(tmp_path, "leak", {c: GOOD for c in dec2}, ["2026-12-02"], 1, test=("2027-01-22",))
    with pytest.raises(score.ScoreError, match="test days"):               # 2026-12-11 has calls, and it trained on them
        score.score(d, later, ["a=" + leak], days="arms", boot=50)


def test_arm_folders_that_do_not_fit_together_are_refused(tmp_path):
    d, ids = corpus(tmp_path, per_day=4)
    dec2, dec4 = on_day(ids, 2), on_day(ids, 4)
    a1 = arm(tmp_path, "a1", {c: GOOD for c in dec2}, ["2026-12-02"], 1)
    a2 = arm(tmp_path, "a2", {c: GOOD for c in dec4}, ["2026-12-04"], 1)
    b1 = arm(tmp_path, "b1", {c: GOOD for c in dec2}, ["2026-12-02"], 1)
    with pytest.raises(score.ScoreError, match="same days"):               # the other arm held out fewer days
        score.score(d, SPLITS, ["a=%s,%s" % (a1, a2), "b=" + b1], days="arms", boot=50)
    extra = arm(tmp_path, "a3", {c: GOOD for c in dec2}, ["2026-12-02"], 2)
    with pytest.raises(score.ScoreError, match="seeds"):                   # two seeds on one fold, one on the other
        score.score(d, SPLITS, ["a=%s,%s,%s" % (a1, a2, extra)], days="arms", boot=50)
    twin = arm(tmp_path, "a4", {c: GOOD for c in dec2}, ["2026-12-02"], 1)
    with pytest.raises(score.ScoreError, match="seed 1 twice"):
        score.score(d, SPLITS, ["a=%s,%s" % (a1, twin)], days="arms", boot=50)
    leak = arm(tmp_path, "leak", {c: GOOD for c in dec2}, ["2026-12-02"], 1, test=[])
    with pytest.raises(score.ScoreError, match="test days"):               # its build did not hold the test days out
        score.score(d, SPLITS, ["a=" + leak], days="arms", boot=50)
    with pytest.raises(score.ScoreError, match="arm folder"):              # nothing says which days to score
        score.score(d, SPLITS, [system(tmp_path, "plain", {c: GOOD for c in ids})], days="arms", boot=50)
    with pytest.raises(score.ScoreError, match="--days arms"):             # an arm folder under another choice of days
        score.score(d, SPLITS, ["a=" + a1], days="dev", boot=50)


def test_the_report_shows_each_seed_and_says_what_three_seeds_can_tell(tmp_path, capsys):
    d, ids = corpus(tmp_path, per_day=10)
    seeds = ",".join(system(tmp_path, "s%d" % n, mixed(ids, every)).split("=")[1] for n, every in ((1, 2), (2, 4)))
    assert run(tmp_path, d, system(tmp_path, "base", mixed(ids, 3)), "arm=" + seeds) == 0
    out = capsys.readouterr().out
    assert "arm, mean of 2 seeds" in out
    assert "seed 1:" in out and "seed 2:" in out
    assert "word errors" in out.split("arm, mean of 2 seeds")[1].split("seed 1:")[0]
    assert "few seeds" in out


# --- the lower bound, false box areas and times in a report (ADR 0015 F8, R6) ---------------

def partly(tmp_path, per_day=4):
    """A corpus whose first call each day has a gold with the marker where GOOD has Medic 708."""
    d, ids = corpus(tmp_path, per_day=per_day)
    for c in ids:
        if c[11:13] == "00":
            labels.add_label(d, c, GOOD.replace("Medic 708", "[?]"), "gold", by="frank")
    return d, ids


def test_a_report_gives_the_lower_bound_with_its_interval_and_its_difference(tmp_path):
    d, ids = partly(tmp_path)
    guess = system(tmp_path, "guess", {c: GOOD for c in ids})                   # names Medic 708 on the marked calls too
    quiet = system(tmp_path, "quiet", {c: GOOD if c[11:13] != "00" else GOOD.replace("Medic 708, ", "") for c in ids})
    rep = score.score(d, SPLITS, [guess, quiet], boot=100)
    pooled = rep["systems"]["guess"]["pooled"]
    assert (pooled["precision"], pooled["unjudged"]) == (1.0, 2)
    assert pooled["precision_lower"] == pytest.approx(14 / 16)
    lo, hi = pooled["precision_lower_ci"]
    assert lo <= pooled["precision_lower"] <= hi
    assert rep["systems"]["guess"]["days"]["2026-12-04"]["precision_lower"] == pytest.approx(7 / 8)
    assert rep["systems"]["quiet"]["pooled"]["precision_lower"] == 1.0
    assert rep["against"]["quiet"]["precision"]["diff"] == 0.0                  # the present figure cannot tell them apart
    assert rep["against"]["quiet"]["precision_lower"]["diff"] == pytest.approx(2 / 16)
    lo, hi = rep["against"]["quiet"]["precision_lower"]["ci"]
    assert 0 <= lo and 0 < hi                                                   # a resample can miss the marked calls


def test_seeds_get_the_lower_bound_too(tmp_path):
    d, ids = partly(tmp_path)
    folders = ",".join(system(tmp_path, n, {c: GOOD for c in ids}).split("=")[1] for n in ("s1", "s2"))
    pooled = score.score(d, SPLITS, ["arm=" + folders], boot=50)["systems"]["arm"]["pooled"]
    assert pooled["precision_lower"] == pytest.approx(14 / 16)
    assert [s["precision_lower"] for s in pooled["per_seed"]] == [pytest.approx(14 / 16)] * 2
    assert pooled["precision_lower_ci"] is not None


def test_the_command_prints_the_lower_bound_and_the_false_box_areas_and_times(tmp_path, capsys):
    d, ids = partly(tmp_path)
    labels.add_label(d, ids[1], RETURN, "gold", by="frank")
    texts = {**{c: GOOD for c in ids}, ids[1]: RETURN + ", box area 0812, 1000"}
    assert run(tmp_path, d, system(tmp_path, "a", texts), system(tmp_path, "b", texts)) == 0
    out = capsys.readouterr().out
    assert "with the 2 unjudged units counted wrong: 86.7" in out and "lower bound" in out        # 13 of 15
    assert "box area where the gold has none: 1 of 1 call (0 more unjudged)" in out
    assert "time where the gold has none: 1 of 1 call (0 more unjudged)" in out
    assert "unit precision, lower bound +0.0" in out
    assert "Main Street" not in out


# --- the gold in force: its hash, and what changed since a report (ADR 0015 action 13) ------

def test_every_report_carries_a_hash_of_the_gold_it_scored_and_each_calls_revision(tmp_path):
    d, ids = corpus(tmp_path)
    a = system(tmp_path, "a", {c: GOOD for c in ids})
    rep = score.score(d, SPLITS, [a], days="dev", boot=20)
    dev = on_day(ids, 4)
    assert re.fullmatch(r"[0-9a-f]{64}", rep["gold"]["hash"])
    assert rep["gold"]["revisions"] == {c: 1 for c in dev}
    assert score.score(d, SPLITS, [a], days="dev", boot=20, seed=5)["gold"] == rep["gold"]
    assert score.score(d, SPLITS, [a], boot=20)["gold"]["hash"] != rep["gold"]["hash"]     # other calls


def test_the_hash_follows_the_gold_text_and_fields_and_nothing_else(tmp_path):
    d, ids = corpus(tmp_path)
    a = system(tmp_path, "a", {c: GOOD for c in ids})
    dev = on_day(ids, 4)

    def now():
        return score.score(d, SPLITS, [a], days="dev", boot=20)["gold"]

    first = now()
    labels.add_transcript(d, dev[0], "engine-x", GOOD)                        # not a label
    labels.add_label(d, ids[0], RETURN, "gold", by="frank")                   # a day that is not scored
    labels.add_label(d, dev[1], RETURN, "silver", model="m", checks=True)     # silver never replaces gold
    assert now() == first
    manifest = json.loads((d / "manifest.json").read_text())
    manifest["clips"].reverse()                                               # the order of the manifest
    (d / "manifest.json").write_text(json.dumps(manifest))
    assert now() == first
    labels.add_label(d, dev[0], GOOD, "gold", by="frank")                     # saved again, the same
    again = now()
    assert again["hash"] == first["hash"] and again["revisions"][dev[0]] == 3
    labels.add_label(d, dev[0], GOOD, "gold", fields={"quality": "rough"}, by="frank")
    fields = now()
    assert fields["hash"] != first["hash"]
    labels.add_label(d, dev[0], GOOD.replace("Medic 708", "Medic 709"), "gold", fields={"quality": "rough"}, by="frank")
    assert now()["hash"] not in (first["hash"], fields["hash"])


def test_the_hash_is_not_moved_by_which_call_holds_which_gold_being_swapped_silently(tmp_path):
    d, ids = corpus(tmp_path)
    a = system(tmp_path, "a", {c: GOOD for c in ids})
    dev = on_day(ids, 4)
    labels.add_label(d, dev[0], RETURN, "gold", by="frank")
    one = score.score(d, SPLITS, [a], days="dev", boot=20)["gold"]["hash"]
    labels.add_label(d, dev[0], GOOD, "gold", by="frank")
    labels.add_label(d, dev[1], RETURN, "gold", by="frank")                   # the same texts, on other calls
    assert score.score(d, SPLITS, [a], days="dev", boot=20)["gold"]["hash"] != one


def test_gold_changed_since_a_report_is_listed_by_call_and_revision_never_by_text(tmp_path):
    d, ids = corpus(tmp_path, days=(4, 2, 11))                               # the silver-only call is on the dev day
    a = system(tmp_path, "a", {c: GOOD for c in ids})
    before = score.score(d, SPLITS, [a], days="dev", boot=20)
    same = score.gold_changes(d, before)
    assert same == {"since": before["gold"]["hash"], "hash": before["gold"]["hash"], "days": ["2026-12-04"],
                    "changed": [], "added": [], "removed": []}
    dev = on_day(ids, 4)
    silver_only = clip_id(4, 59)
    labels.add_label(d, dev[0], GOOD.replace("Medic 708", "Medic 709"), "gold", by="frank")      # corrected
    labels.add_label(d, dev[1], GOOD, "gold", by="frank")                                        # saved again
    labels.add_label(d, silver_only, RETURN, "gold", by="frank")                                 # new gold
    labels.add_label(d, on_day(ids, 2)[0], RETURN, "gold", by="frank")                           # not a day it scored
    ch = score.gold_changes(d, before)
    assert ch["changed"] == [{"id": dev[0], "was": 1, "now": 2, "differs": True},
                             {"id": dev[1], "was": 1, "now": 2, "differs": False}]
    assert ch["added"] == [{"id": silver_only, "now": 2}]
    assert ch["removed"] == []
    assert ch["since"] == before["gold"]["hash"] != ch["hash"]
    assert "Main Street" not in json.dumps(ch) and "return" not in json.dumps(ch)
    after = score.score(d, SPLITS, [system(tmp_path, "b", {**{c: GOOD for c in ids}, silver_only: GOOD})],
                        days="dev", boot=20)
    assert ch["hash"] == after["gold"]["hash"]                               # the hash a report made now carries


def test_a_change_of_fields_alone_differs_and_a_call_gone_from_the_manifest_is_listed(tmp_path):
    d, ids = corpus(tmp_path)
    before = score.score(d, SPLITS, [system(tmp_path, "a", {c: GOOD for c in ids})], days="dev", boot=20)
    dev = on_day(ids, 4)
    labels.add_label(d, dev[0], GOOD, "gold", fields={"unsure": True}, by="frank")
    manifest = json.loads((d / "manifest.json").read_text())
    manifest["clips"] = [c for c in manifest["clips"] if c["id"] != dev[2]]
    (d / "manifest.json").write_text(json.dumps(manifest))
    ch = score.gold_changes(d, before)
    assert ch["changed"] == [{"id": dev[0], "was": 1, "now": 2, "differs": True}]
    assert ch["removed"] == [dev[2]]


def test_a_report_from_before_the_hash_cannot_be_compared(tmp_path):
    d, ids = corpus(tmp_path)
    rep = score.score(d, SPLITS, [system(tmp_path, "a", {c: GOOD for c in ids})], boot=20)
    del rep["gold"]
    with pytest.raises(score.ScoreError, match="no gold hash"):
        score.gold_changes(d, rep)


def test_the_command_prints_the_hash_and_with_since_what_changed(tmp_path, capsys):
    d, ids = corpus(tmp_path)
    a = system(tmp_path, "a", {c: GOOD for c in ids})
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    assert run(tmp_path, d, a, extra=["--days", "dev", "--json", str(first)]) == 0
    out = capsys.readouterr().out
    saved = json.loads(first.read_text())
    assert "gold in force: sha256 " + saved["gold"]["hash"] in out
    assert "gold_changes" not in saved
    assert run(tmp_path, d, a, extra=["--days", "dev", "--since", str(first)]) == 0
    assert "no gold changed" in capsys.readouterr().out
    dev = on_day(ids, 4)
    labels.add_label(d, dev[0], GOOD.replace("Medic 708", "Medic 709"), "gold", by="frank")
    assert run(tmp_path, d, a, extra=["--days", "dev", "--since", str(first), "--json", str(second)]) == 0
    out = capsys.readouterr().out
    assert "1 call with a newer gold (1 with other text or fields), 0 new gold calls, 0 no longer scored" in out
    assert "%s: revision 1 -> 2, other text or fields" % dev[0] in out
    assert "Main Street" not in out and "Medic 709" not in out
    logged = json.loads(second.read_text())
    assert logged["gold_changes"]["changed"] == [{"id": dev[0], "was": 1, "now": 2, "differs": True}]
    assert logged["gold_changes"]["since"] == saved["gold"]["hash"]
    assert logged["gold"]["hash"] == logged["gold_changes"]["hash"] != saved["gold"]["hash"]


def test_since_without_a_system_lists_the_changes_and_scores_nothing(tmp_path, capsys):
    d, ids = corpus(tmp_path)
    first, log = tmp_path / "first.json", tmp_path / "log.json"
    assert run(tmp_path, d, system(tmp_path, "a", {c: GOOD for c in ids}), extra=["--days", "dev", "--json", str(first)]) == 0
    capsys.readouterr()
    labels.add_label(d, on_day(ids, 4)[1], GOOD, "gold", by="frank")
    assert run(tmp_path, d, extra=["--since", str(first), "--json", str(log)]) == 0
    out = capsys.readouterr().out
    assert "1 call with a newer gold (0 with other text or fields)" in out
    assert "the same text and fields" in out
    assert "unit precision" not in out
    assert json.loads(log.read_text())["changed"][0]["differs"] is False


def test_since_a_file_that_is_no_report_fails(tmp_path, capsys):
    d, ids = corpus(tmp_path)
    a = system(tmp_path, "a", {c: GOOD for c in ids})
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert run(tmp_path, d, a, extra=["--since", str(bad)]) == 1
    assert "no gold hash" in capsys.readouterr().err
    bad.write_text(json.dumps({"days": ["2026-12-04"], "gold": {"hash": "0" * 64, "revisions": {ids[0]: "one"}}}))
    assert run(tmp_path, d, a, extra=["--since", str(bad)]) == 1
    assert "no gold hash" in capsys.readouterr().err
    bad.write_text("not json")
    assert run(tmp_path, d, a, extra=["--since", str(bad)]) == 1
    assert run(tmp_path, d, a, extra=["--since", str(tmp_path / "nowhere.json")]) == 1
    captured = capsys.readouterr()
    assert "precision" not in captured.out and "nowhere.json" in captured.err


# --- only the calls a list names (--calls; ADR 0015 action 13, the rehearsals' arms re-scored) --

def test_only_the_calls_a_list_names_are_scored_and_the_report_says_what_was_left_out(tmp_path):
    d, ids = corpus(tmp_path)
    dev = on_day(ids, 4)
    a = system(tmp_path, "a", {c: GOOD for c in dev[:2]})                    # it never transcribed the third
    with pytest.raises(score.ScoreError, match="1 of 3"):
        score.score(d, SPLITS, [a], days="dev", boot=20)
    elsewhere, unknown = on_day(ids, 2)[0], "20261204T159900000Z_4005"
    rep = score.score(d, SPLITS, [a], days="dev", boot=20, only=[dev[1], dev[0], elsewhere, unknown, dev[0]])
    assert rep["calls"] == 2 and rep["days"] == ["2026-12-04"]
    assert rep["only"] == {"named": 4, "left_out": 1, "not_gold": 2, "not_gold_ids": sorted([elsewhere, unknown])}
    assert rep["gold"]["revisions"] == {c: 1 for c in dev[:2]}               # the scored calls only
    assert rep["systems"]["a"]["pooled"]["gold_units"] == 4
    whole = score.score(d, SPLITS, [system(tmp_path, "b", {c: GOOD for c in dev})], days="dev", boot=20)
    assert "only" not in whole
    assert whole["gold"]["hash"] != rep["gold"]["hash"]


def test_a_list_that_names_every_gold_call_scores_what_no_list_scores(tmp_path):
    d, ids = corpus(tmp_path, days=(4, 2, 11))                               # the silver-only call is on the dev day
    dev = on_day(ids, 4)
    a = system(tmp_path, "a", {c: GOOD for c in dev})
    whole = score.score(d, SPLITS, [a], days="dev", boot=20)
    rep = score.score(d, SPLITS, [a], days="dev", boot=20, only=dev + [clip_id(4, 59)])
    assert rep["only"] == {"named": 4, "left_out": 0, "not_gold": 1, "not_gold_ids": [clip_id(4, 59)]}   # silver is not gold
    assert rep["gold"] == whole["gold"]
    assert rep["systems"] == whole["systems"]


def test_a_day_with_no_named_call_is_not_among_the_days_scored_and_its_gold_is_counted_as_left_out(tmp_path):
    d, ids = corpus(tmp_path)
    dec2 = on_day(ids, 2)
    rep = score.score(d, SPLITS, [system(tmp_path, "a", {c: GOOD for c in dec2})], boot=20, only=dec2)
    assert rep["days"] == ["2026-12-02"] and rep["calls"] == 3
    assert (rep["only"]["left_out"], rep["only"]["not_gold"]) == (3, 0)      # the dev day's three


def test_a_list_that_names_no_scored_call_is_refused(tmp_path):
    d, ids = corpus(tmp_path)
    a = system(tmp_path, "a", {c: GOOD for c in ids})
    with pytest.raises(score.ScoreError, match="names none of the 3 gold calls"):
        score.score(d, SPLITS, [a], days="dev", boot=20, only=on_day(ids, 2))
    with pytest.raises(score.ScoreError, match="names none"):
        score.score(d, SPLITS, [a], days="dev", boot=20, only=[])


def test_arm_folders_are_scored_on_the_named_calls_of_their_own_days(tmp_path):
    d, ids = corpus(tmp_path, per_day=4)
    dec2, dec4 = on_day(ids, 2), on_day(ids, 4)
    folders = [arm(tmp_path, "f2", {c: GOOD for c in dec2[:2]}, ["2026-12-02"], 1),
               arm(tmp_path, "f4", {c: GOOD for c in dec4[:3]}, ["2026-12-04"], 1)]
    rep = score.score(d, SPLITS, ["arm=" + ",".join(folders)], days="arms", boot=20, only=dec2[:2] + dec4[:3])
    assert rep["calls"] == 5 and rep["only"]["left_out"] == 3


def calls_file(tmp_path, lines, name="calls.txt"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_the_command_reads_the_list_from_a_file_and_prints_what_it_left_out(tmp_path, capsys):
    d, ids = corpus(tmp_path)
    dev = on_day(ids, 4)
    a = system(tmp_path, "a", {c: GOOD for c in dev[:2]})
    listed = calls_file(tmp_path, ["# the calls the arm transcribed", dev[0], "", "  " + dev[1] + "  ", dev[0],
                                   on_day(ids, 2)[0]])
    out_file = tmp_path / "out.json"
    assert run(tmp_path, d, a, extra=["--days", "dev", "--calls", listed, "--json", str(out_file)]) == 0
    out = capsys.readouterr().out
    assert "gold calls on the dev days: 2 calls on 1 shift days (2026-12-04)" in out
    assert ("only the calls a list names: 2 of the 3 gold calls on the dev days are scored, 1 left out; "
            "1 of the list's 3 IDs is not a gold call on the dev days") in out
    assert json.loads(out_file.read_text())["only"] == {"named": 3, "left_out": 1, "not_gold": 1,
                                                        "not_gold_ids": [on_day(ids, 2)[0]]}
    assert run(tmp_path, d, a, extra=["--days", "dev"]) == 1                 # without the list, as before
    assert "1 of 3" in capsys.readouterr().err


def test_a_list_file_that_is_not_one_clip_id_per_line_is_refused_and_never_shown(tmp_path, capsys):
    d, ids = corpus(tmp_path)
    a = system(tmp_path, "a", {c: GOOD for c in ids})
    out_file = tmp_path / "out.json"
    wrong = calls_file(tmp_path, [on_day(ids, 4)[0], GOOD])                  # a transcript, by mistake
    assert run(tmp_path, d, a, extra=["--days", "dev", "--calls", wrong, "--json", str(out_file)]) == 1
    captured = capsys.readouterr()
    assert "line 2" in captured.err and "Main Street" not in captured.err
    assert "precision" not in captured.out and not out_file.exists()
    assert run(tmp_path, d, a, extra=["--days", "dev", "--calls", str(tmp_path / "nowhere.txt")]) == 1
    assert "nowhere.txt" in capsys.readouterr().err
    assert run(tmp_path, d, a, extra=["--days", "dev", "--calls", calls_file(tmp_path, ["# nothing"], "none.txt")]) == 1
    assert "names none" in capsys.readouterr().err


def test_since_a_report_made_with_a_list_compares_the_calls_that_list_named(tmp_path):
    d, ids = corpus(tmp_path, days=(4, 2, 11))                               # the silver-only call is on the dev day
    dev, silver_only = on_day(ids, 4), clip_id(4, 59)
    a = system(tmp_path, "a", {c: GOOD for c in dev + [silver_only]})
    listed = [dev[0], dev[1], silver_only]                                   # dev[2] is gold and left out
    before = score.score(d, SPLITS, [a], days="dev", boot=20, only=listed)
    same = score.gold_changes(d, before)
    assert same == {"since": before["gold"]["hash"], "hash": before["gold"]["hash"], "days": ["2026-12-04"],
                    "changed": [], "added": [], "removed": [], "only": {"named": 3, "left_out": 1}}
    labels.add_label(d, dev[0], GOOD.replace("Medic 708", "Medic 709"), "gold", by="frank")      # corrected
    labels.add_label(d, dev[2], RETURN, "gold", by="frank")                  # left out then: not compared
    labels.add_label(d, silver_only, RETURN, "gold", by="frank")             # named then, gold only now
    ch = score.gold_changes(d, before)
    assert ch["changed"] == [{"id": dev[0], "was": 1, "now": 2, "differs": True}]
    assert ch["added"] == [{"id": silver_only, "now": 2}]                    # not dev[2]: it was gold then too
    assert ch["only"] == {"named": 3, "left_out": 1}
    after = score.score(d, SPLITS, [a], days="dev", boot=20, only=listed)
    assert ch["hash"] == after["gold"]["hash"]                               # what the same list scores now
    text = score.render_changes(ch)
    assert "of the 3 calls that report's list named" in text
    assert "1 gold call on those days is not on that list and is not compared" in text


def test_a_report_whose_record_of_its_list_is_damaged_cannot_be_compared(tmp_path):
    d, ids = corpus(tmp_path)
    dev = on_day(ids, 4)
    rep = score.score(d, SPLITS, [system(tmp_path, "a", {c: GOOD for c in dev})], days="dev", boot=20, only=dev[:2])
    rep["only"] = {"named": 2}
    with pytest.raises(score.ScoreError, match="list of calls"):
        score.gold_changes(d, rep)


def test_the_command_says_when_it_scored_other_calls_than_the_ones_compared(tmp_path, capsys):
    d, ids = corpus(tmp_path)
    dev = on_day(ids, 4)
    a = system(tmp_path, "a", {c: GOOD for c in dev})
    listed = calls_file(tmp_path, dev[:2])
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    assert run(tmp_path, d, a, extra=["--days", "dev", "--calls", listed, "--json", str(first)]) == 0
    capsys.readouterr()
    assert run(tmp_path, d, a, extra=["--days", "dev", "--calls", listed, "--since", str(first)]) == 0
    out = capsys.readouterr().out
    assert "no gold changed" in out and "other calls than the ones compared" not in out
    assert run(tmp_path, d, a, extra=["--days", "dev", "--since", str(first), "--json", str(second)]) == 0
    out = capsys.readouterr().out
    assert "no gold changed" in out                                          # the third call is not new gold
    assert "this report scored other calls than the ones compared" in out
    logged = json.loads(second.read_text())
    assert logged["gold_changes"]["only"] == {"named": 2, "left_out": 1}
    assert logged["gold_changes"]["hash"] != logged["gold"]["hash"]
