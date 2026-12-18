"""The scorer against gold label records (ADR 0013 decisions 1, 3 and 4).
Transcripts here are invented."""

from __future__ import annotations

import json

import pytest

from bakeoff import labels
from mcfrs_transcribe import score

GOOD = "12 Main Street, chest pain, ALS1, Paramedic Engine 708, Medic 708, 7 Alpha 1, box area 0812, 1000"
SPLITS = {"test": ["2026-12-11"], "dev": ["2026-12-04"]}


# --- one call ---------------------------------------------------------------------------

def test_a_transcript_equal_to_the_gold_is_right_on_everything():
    s = score.score_call(GOOD, {}, GOOD)
    assert (s.right, s.wrong, s.missed, s.unjudged) == (2, 0, 0, 0)
    assert (s.errors, s.words) == (0, 17)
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
    assert s.errors == s.words == 17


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


# --- totals -----------------------------------------------------------------------------

def test_totals_give_precision_coverage_and_what_they_rest_on():
    scores = [score.score_call(GOOD, {}, GOOD),
              score.score_call(GOOD, {}, GOOD.replace("Medic 708", "Medic 709")),
              score.score_call("", {"no_speech": True}, "Medic 708")]
    t = score.totals(scores)
    assert (t["calls"], t["reported"], t["gold_units"], t["right"]) == (3, 5, 4, 3)
    assert t["precision"] == pytest.approx(3 / 5)
    assert t["coverage"] == pytest.approx(3 / 4)
    assert t["wer"] == pytest.approx(1 / 34)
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
