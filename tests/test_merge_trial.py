"""The second merge measured on gold before its drafts are trusted. Transcripts here are
invented; no test reaches the network."""

from __future__ import annotations

import json

from bakeoff import labels
from mcfrs_transcribe import merge_trial
from tests.test_corpus_merge_batch import BatchAPI, succeeded

DEV, TRAIN, TEST = "2026-12-04", "2026-12-02", "2026-12-06"
SPLITS = {"test": [TEST], "dev": [DEV]}
ENGINES = ("whisper", "p25")
# 15:00 UTC is 10:00 Eastern; with 9 s the transmission ends at 10:00.
GOLD = "12 Main Street, chest pain, ALS1, Paramedic Engine 708, Medic 708, 7 Alpha 1, box area 0812, 1000"
UNSURE = GOLD.replace("Main", "[?]")                             # fails the marker check, one word wrong


def make(tmp_path, calls):
    """calls: {clip: (day, label kind or None)}; every clip has both engines' transcripts and
    the model's, except a clip whose name starts with "nomodel"."""
    d = tmp_path / "corpus"
    (d / "clips").mkdir(parents=True)
    run = tmp_path / "model-run"
    run.mkdir()
    clips = [{"id": c, "wav": f"clips/{c}.wav", "tgid": 4005, "tag": "7A2", "start": f"{day}T15:00:00.000Z",
              "duration_s": 9.0} for c, (day, _) in calls.items()]
    (d / "manifest.json").write_text(json.dumps({"format": 1, "selection": {}, "clips": clips}))
    for engine in ENGINES:
        (d / "runs" / engine).mkdir(parents=True)
    for c, (_, kind) in calls.items():
        for engine in ENGINES:
            (d / "runs" / engine / f"{c}.txt").write_text(f"{engine} heard {c}\n")
        if not c.startswith("nomodel"):
            (run / f"{c}.txt").write_text(f"model heard {c}\n")
        if kind == "gold":
            labels.add_label(d, c, GOLD, tier="gold", by="tester")
        elif kind == "empty":
            labels.add_label(d, c, "", tier="gold", by="tester", fields={"no_speech": True})
        elif kind == "silver":
            labels.add_label(d, c, GOLD, tier="silver", model="m", checks=False)
    return d, run


def submit(d, run, api, out, **kw):
    return merge_trial.submit(d, SPLITS, ENGINES, run, api.client, out, model="claude-test-model", **kw)


def test_only_dev_gold_with_words_and_a_transcript_from_the_model_is_measured(tmp_path):
    d, run = make(tmp_path, {"dev1": (DEV, "gold"), "dev2": (DEV, "gold"), "devsilver": (DEV, "silver"),
                             "devempty": (DEV, "empty"), "nomodel1": (DEV, "gold"), "train1": (TRAIN, "gold"),
                             "test1": (TEST, "gold")})
    calls, left = merge_trial.eligible(d, SPLITS, ENGINES, run)
    assert [c["id"] for c in calls] == ["dev1", "dev2"]
    assert left == {"not a dev day": 2, "no gold with words": 2, "no transcript from the model": 1}


def test_submit_sends_each_call_plain_and_with_the_models_transcript_once_per_pass_and_writes_no_label(tmp_path):
    d, run = make(tmp_path, {"dev1": (DEV, "gold"), "train1": (TRAIN, "gold")})
    before = labels.history(d, "dev1")
    api, out = BatchAPI(), tmp_path / "corpus" / "merge-trials" / "t.json"
    n = submit(d, run, api, out, passes=2)
    assert n == 4
    users = [r["params"]["messages"][0]["content"] for r in api.requests()]
    with_model = [u for u in users if "fine-tuned" in u]
    assert len(with_model) == 2 and all("model heard dev1" in u for u in with_model)
    assert all("model heard" not in u for u in users if "fine-tuned" not in u)
    assert all("whisper heard dev1" in u and "10:00" in u for u in users)
    assert labels.history(d, "dev1") == before
    state = json.loads(out.read_text())
    assert state["batch"] and state["passes"] == 2 and len(state["requests"]) == 4
    assert (out.stat().st_mode & 0o777) == 0o640


def test_submit_refuses_to_write_over_a_trial_that_is_there(tmp_path):
    d, run = make(tmp_path, {"dev1": (DEV, "gold")})
    api, out = BatchAPI(), tmp_path / "corpus" / "merge-trials" / "t.json"
    submit(d, run, api, out)
    try:
        submit(d, run, api, out)
    except merge_trial.TrialError as e:
        assert "already" in str(e)
    else:
        raise AssertionError("a second submit wrote over the first")
    assert len(api.created) == 1


def answer(api, out, replies):
    """replies: {(clip, arm, pass): text}."""
    state = json.loads(out.read_text())
    api.status = "ended"
    api.results = {cid: succeeded(replies[(e["clip"], e["arm"], e["pass"])]) for cid, e in state["requests"].items()}


def test_collect_scores_each_arm_and_pass_against_the_gold_and_counts_what_the_checks_pass(tmp_path):
    d, run = make(tmp_path, {"dev1": (DEV, "gold"), "dev2": (DEV, "gold")})
    api, out = BatchAPI(), tmp_path / "corpus" / "merge-trials" / "t.json"
    submit(d, run, api, out, passes=2)
    assert merge_trial.collect(out, d, api.client) is None            # still running
    replies = {}
    for p in (0, 1):
        replies[("dev1", "plain", p)] = UNSURE                        # one word wrong, fails its checks
        replies[("dev1", "with", p)] = GOLD                           # the model's transcript settles it
        replies[("dev2", "plain", p)] = GOLD
        replies[("dev2", "with", p)] = GOLD.replace("Medic 708", "Medic 709") if p else GOLD
    answer(api, out, replies)
    summary = merge_trial.collect(out, d, api.client)
    words = summary["gold_words"]
    assert summary["calls"] == 2 and words > 20
    plain0, with0, with1 = summary["plain"][0], summary["with"][0], summary["with"][1]
    assert (plain0["errors"], plain0["words"], plain0["exact"], plain0["passing"]) == (1, words, 1, 1)
    assert (with0["errors"], with0["exact"], with0["passing"], with0["errors_in_passing"]) == (0, 2, 2, 0)
    assert (with1["errors"], with1["exact"]) == (1, 1)
    assert summary["rescued"][0] == {"plain_failing": 1, "pass_with": 1, "errors": 0, "words": words // 2}
    assert summary["broken"][0] == {"plain_passing": 1, "fail_with": 0}
    saved = json.loads(out.read_text())
    assert saved["collected"] and saved["summary"] == summary


def test_a_request_that_failed_takes_its_call_out_of_every_count_and_is_said(tmp_path):
    d, run = make(tmp_path, {"dev1": (DEV, "gold"), "dev2": (DEV, "gold")})
    api, out = BatchAPI(), tmp_path / "corpus" / "merge-trials" / "t.json"
    submit(d, run, api, out, passes=1)
    answer(api, out, {(c, arm, 0): GOLD for c in ("dev1", "dev2") for arm in ("plain", "with")})
    state = json.loads(out.read_text())
    bad = next(cid for cid, e in state["requests"].items() if (e["clip"], e["arm"]) == ("dev2", "with"))
    api.results[bad] = {"type": "expired"}
    summary = merge_trial.collect(out, d, api.client)
    assert (summary["calls"], summary["incomplete"]) == (1, 1)


def test_the_command_prints_counts_and_never_a_transcript(tmp_path, monkeypatch, capsys):
    d, run = make(tmp_path, {"dev1": (DEV, "gold")})
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps(SPLITS))
    api, out = BatchAPI(), tmp_path / "corpus" / "merge-trials" / "t.json"
    monkeypatch.setattr(merge_trial, "_client", lambda: api.client)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0000-not-a-real-key")
    base = ["--corpus", str(d), "--out", str(out)]
    rc = merge_trial.main(["submit", *base, "--splits", str(splits), "--engine", "whisper", "--engine", "p25",
                           "--fine-tuned-run", str(run), "--passes", "1"])
    assert rc == 0 and "2 requests" in capsys.readouterr().out
    assert merge_trial.main(["collect", *base]) == 1                  # not finished yet
    answer(api, out, {("dev1", "plain", 0): UNSURE, ("dev1", "with", 0): GOLD})
    rc = merge_trial.main(["collect", *base])
    printed = capsys.readouterr().out
    assert rc == 0 and "1 calls" in printed and "plain" in printed and "with the model" in printed
    assert "Main Street" not in printed and "heard" not in printed
