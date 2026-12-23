"""Corpus glue for merging: engine transcripts and the merged guess become label records.
Transcripts here are invented."""

from __future__ import annotations

import json

from bakeoff import labels
from mcfrs_transcribe import corpus_merge
from mcfrs_transcribe.match import Outcome
from mcfrs_transcribe.merge import MergeResult

ENGINES = ("whisper", "p25", "parakeet")
A, B = "20261202T150000000Z_4005", "20261203T030000000Z_4005"


def make_corpus(tmp_path, runs):
    """runs: {engine: {clip: transcript}}."""
    d = tmp_path / "corpus"
    (d / "clips").mkdir(parents=True)
    clips = [{"id": c, "wav": f"clips/{c}.wav", "tgid": 4005, "tag": "7A2", "start": "2026-12-02T15:00:00.000Z",
              "duration_s": 9.0} for c in (A, B)]
    (d / "manifest.json").write_text(json.dumps({"format": 1, "selection": {}, "clips": clips}))
    for engine, by_clip in runs.items():
        (d / "runs" / engine).mkdir(parents=True)
        for clip, text in by_clip.items():
            (d / "runs" / engine / f"{clip}.txt").write_text(text + "\n")
    return d


class Recorder:
    def __init__(self, *results):
        self.results, self.calls, self.clocks = list(results), [], []

    def __call__(self, transcripts, tag, ended_at):
        self.calls.append((dict(transcripts), tag))
        self.clocks.append(ended_at)
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


def ok(text="Engine 714."):
    return MergeResult(Outcome.OK, "claude-test", text=text)


def test_each_clip_gets_its_engine_transcripts_and_a_silver_guess_that_is_not_vouched_for(tmp_path):
    d = make_corpus(tmp_path, {"whisper": {A: "engine seven fourteen"}, "p25": {A: "engine 714", B: "truck 708"}})
    merge = Recorder(ok("Engine 714."), ok("Truck 708."))
    s = corpus_merge.merge_corpus(d, ENGINES, merge)
    assert (s.written, s.skipped) == (2, 0)
    assert labels.transcripts(d, A) == {"whisper": "engine seven fourteen", "p25": "engine 714"}
    label = labels.current(d, A)
    assert (label["tier"], label["text"], label["model"], label["checks"]) == ("silver", "Engine 714.", "claude-test", False)
    assert merge.calls[0] == ({"whisper": "engine seven fourteen", "p25": "engine 714"}, "7A2")
    assert labels.current(d, B)["text"] == "Truck 708."


def set_clip(d, clip_id, **changes):
    m = json.loads((d / "manifest.json").read_text())
    for c in m["clips"]:
        if c["id"] == clip_id:
            for k, v in changes.items():
                if v is None:
                    c.pop(k, None)
                else:
                    c[k] = v
    (d / "manifest.json").write_text(json.dumps(m))


def test_the_merge_is_told_the_local_hour_and_minute_the_transmission_ended(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714", B: "truck 708"}})
    set_clip(d, A, start="2026-12-02T12:04:50.000Z", end="2026-12-02T12:05:31.250Z")    # 07:05 Eastern
    set_clip(d, B, start="2026-12-03T04:59:55.000Z", duration_s=9.0)                    # no end: 00:00 next minute
    merge = Recorder(ok())
    corpus_merge.merge_corpus(d, ENGINES, merge)
    assert merge.clocks == ["07:05", "00:00"]


def test_a_clip_with_no_usable_times_is_merged_without_a_clock(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714"}})
    set_clip(d, A, start="not a time", end=None)
    merge = Recorder(ok())
    s = corpus_merge.merge_corpus(d, ENGINES, merge)
    assert merge.clocks == [None] and s.written == 1


def test_an_empty_guess_is_stored_as_no_speech(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "", B: "truck 708"}})
    corpus_merge.merge_corpus(d, ENGINES, Recorder(ok(""), ok("Truck 708.")))
    label = labels.current(d, A)
    assert (label["text"], label["fields"]) == ("", {"no_speech": True})
    assert labels.current(d, B)["fields"] == {}


def test_a_clip_no_engine_has_transcribed_is_left_for_a_later_run(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714"}})
    merge = Recorder(ok())
    s = corpus_merge.merge_corpus(d, ENGINES, merge)
    assert (s.written, s.waiting) == (1, 1)
    assert labels.history(d, B) == [] and len(merge.calls) == 1


def test_a_clip_that_already_has_a_label_is_skipped_unless_forced(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714", B: "truck 708"}})
    labels.add_label(d, A, "Engine 714.", tier="gold", by="frank")
    merge = Recorder(ok("Truck 708."))
    s = corpus_merge.merge_corpus(d, ENGINES, merge)
    assert (s.written, s.skipped) == (1, 1) and len(merge.calls) == 1
    assert labels.current(d, A)["tier"] == "gold" and labels.transcripts(d, A) == {}
    s = corpus_merge.merge_corpus(d, ENGINES, merge, force=True)
    assert s.written == 2
    assert labels.current(d, A)["tier"] == "gold"          # gold still outranks the new silver


def test_a_rerun_adds_nothing(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714", B: "truck 708"}})
    corpus_merge.merge_corpus(d, ENGINES, Recorder(ok()))
    before = [labels.history(d, c) for c in (A, B)]
    s = corpus_merge.merge_corpus(d, ENGINES, Recorder(ok()))
    assert (s.written, s.skipped) == (0, 2)
    assert [labels.history(d, c) for c in (A, B)] == before


def test_transient_trouble_writes_no_label_so_a_rerun_retries(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714", B: "truck 708"}})
    merge = Recorder(MergeResult(Outcome.RETRY_LATER, "claude-test", error="rate limited"), ok("Truck 708."))
    s = corpus_merge.merge_corpus(d, ENGINES, merge)
    assert s.written == 1 and s.outcomes[Outcome.RETRY_LATER] == 1
    assert labels.current(d, A) is None and labels.current(d, B)["text"] == "Truck 708."


def test_a_key_error_stops_the_run(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714", B: "truck 708"}})
    merge = Recorder(MergeResult(Outcome.AUTH_FAILED, "claude-test", error="rejected"))
    s = corpus_merge.merge_corpus(d, ENGINES, merge)
    assert s.stopped is Outcome.AUTH_FAILED and len(merge.calls) == 1 and s.written == 0


def test_limit_caps_the_number_of_calls(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714", B: "truck 708"}})
    merge = Recorder(ok())
    s = corpus_merge.merge_corpus(d, ENGINES, merge, limit=1)
    assert len(merge.calls) == 1 and s.written == 1


def test_the_command_prints_counts_and_never_a_transcript(tmp_path, monkeypatch, capsys):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714", B: "truck 708"}})
    monkeypatch.setattr(corpus_merge, "_merger", lambda model: Recorder(ok("Engine 714.")))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0000-not-a-real-key")
    rc = corpus_merge.main(["--corpus", str(d), "--engine", "p25"])
    out = capsys.readouterr().out
    assert rc == 0 and "written 2" in out and "Engine" not in out and "engine 714" not in out


def test_the_command_refuses_a_corpus_that_git_could_commit(tmp_path, monkeypatch, capsys):
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    d = make_corpus(tmp_path, {"p25": {A: "engine 714"}})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0000-not-a-real-key")
    assert corpus_merge.main(["--corpus", str(d), "--engine", "p25"]) == 2
    assert not (d / "labels").exists()


# --- only the calls a list names ----------------------------------------------------------

def test_given_a_list_only_the_calls_it_names_are_merged(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714", B: "truck 708"}})
    merge = Recorder(ok("Engine 714."))
    s = corpus_merge.merge_corpus(d, ENGINES, merge, only={A})
    assert (s.written, s.skipped, len(merge.calls)) == (1, 0, 1)
    assert labels.current(d, A)["text"] == "Engine 714." and labels.current(d, B) is None


def test_a_listed_call_that_has_a_label_is_merged_again_only_when_forced(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714", B: "truck 708"}})
    for clip in (A, B):
        labels.add_label(d, clip, "Engine 740.", tier="silver", model="claude-old", checks=True)
    merge = Recorder(ok("Engine 714."))
    assert corpus_merge.merge_corpus(d, ENGINES, merge, only={A}).skipped == 1 and not merge.calls
    s = corpus_merge.merge_corpus(d, ENGINES, merge, only={A}, force=True)
    assert (s.written, len(merge.calls)) == (1, 1)
    assert (labels.current(d, A)["text"], labels.current(d, A)["checks"]) == ("Engine 714.", False)
    assert labels.current(d, B)["text"] == "Engine 740."            # not named: left as it was, forced or not


def test_names_the_corpus_does_not_have_are_counted(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714"}})
    s = corpus_merge.merge_corpus(d, ENGINES, Recorder(ok()), only={A, "20260101T000000000Z_4005"})
    assert (s.written, s.not_in_corpus) == (1, 1)


def test_the_command_reads_the_list_from_a_file_and_says_what_it_named(tmp_path, monkeypatch, capsys):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714", B: "truck 708"}})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(corpus_merge.bakeoff_corpus, "check_private", lambda path: None)
    monkeypatch.setattr(corpus_merge, "_merger", lambda model: Recorder(ok("Truck 708.")))
    names = tmp_path / "only.txt"
    names.write_text("# calls to merge again\n\n%s\nnot-a-call\n" % B)
    assert corpus_merge.main(["--corpus", str(d), "--engine", "p25", "--only", str(names)]) == 0
    assert "the list named 2, not in the corpus 1" in capsys.readouterr().out
    assert labels.current(d, A) is None and labels.current(d, B)["text"] == "Truck 708."


def test_a_list_that_cannot_be_read_or_names_nothing_stops_the_command(tmp_path, monkeypatch, capsys):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714"}})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(corpus_merge.bakeoff_corpus, "check_private", lambda path: None)
    monkeypatch.setattr(corpus_merge, "_merger", lambda model: Recorder(ok()))
    assert corpus_merge.main(["--corpus", str(d), "--engine", "p25", "--only", str(tmp_path / "missing.txt")]) == 2
    empty = tmp_path / "empty.txt"
    empty.write_text("# nothing\n")
    assert corpus_merge.main(["--corpus", str(d), "--engine", "p25", "--only", str(empty)]) == 2
    assert "--only" in capsys.readouterr().err
    assert labels.current(d, A) is None


# --- the second merge, for drafts that have not passed their checks -----------------------

MINE = "mine"
ROUTE = "fine-tuned:mine"
NO_HELD_OUT = {"test": [], "dev": []}
THAT_DAY = "2026-12-02"                                  # the shift day of both clips


def drafted(tmp_path, mine=None):
    """Both clips with a plain draft that has not passed its checks; the fine-tuned model's
    transcripts as given ({clip: text})."""
    runs = {"whisper": {A: "engine seven fourteen", B: "truck seven oh eight"},
            "p25": {A: "engine 714", B: "truck 708"}}
    if mine is not None:
        runs[MINE] = mine
    d = make_corpus(tmp_path, runs)
    corpus_merge.merge_corpus(d, ENGINES, Recorder(ok("Engine [?]."), ok("Truck [?].")))
    return d


def again(d, merge, splits=NO_HELD_OUT, **kw):
    return corpus_merge.merge_corpus(d, ENGINES, merge, fine_tuned=MINE, splits=splits, **kw)


def test_a_draft_that_has_not_passed_is_merged_again_with_the_models_transcript_and_says_so(tmp_path):
    d = drafted(tmp_path, {A: "Engine 714", B: "Truck 708"})
    merge = Recorder(ok("Engine 714."), ok("Truck 708."))
    s = again(d, merge)
    assert s.written == 2
    assert merge.calls[0][0] == {"whisper": "engine seven fourteen", "p25": "engine 714", MINE: "Engine 714"}
    label = labels.current(d, A)
    assert (label["tier"], label["text"], label["checks"], label["route"]) == ("silver", "Engine 714.", False, ROUTE)
    assert labels.transcripts(d, A)[MINE] == "Engine 714"       # what fed the draft is on the record
    assert labels.routes(d, B) == [ROUTE]


def test_only_such_drafts_are_merged_again(tmp_path):
    d = drafted(tmp_path, {A: "Engine 714", B: "Truck 708"})
    labels.add_label(d, A, "Engine 714.", tier="silver", model="claude-test", checks=True)     # it passed
    labels.add_label(d, B, "Truck 708.", tier="gold", by="tester")                              # a person's
    merge = Recorder(ok("Other."))
    s = again(d, merge)
    assert (s.written, s.skipped, merge.calls) == (0, 2, [])
    assert labels.current(d, A)["text"] == "Engine 714." and labels.current(d, B)["tier"] == "gold"


def test_a_call_without_a_draft_is_left_for_the_plain_merge(tmp_path):
    d = make_corpus(tmp_path, {"p25": {A: "engine 714"}, MINE: {A: "Engine 714"}})
    merge = Recorder(ok("Engine 714."))
    s = again(d, merge)
    assert (s.written, s.no_draft, merge.calls) == (0, 2, [])     # A, which the model transcribed, and B alike
    assert labels.current(d, A) is None


def test_a_held_out_day_is_never_merged_with_the_models_transcript(tmp_path):
    for role in ("dev", "test"):
        d = drafted(tmp_path / role, {A: "Engine 714", B: "Truck 708"})
        merge = Recorder(ok("Engine 714."))
        s = again(d, merge, splits={"test": [], "dev": [], role: [THAT_DAY]})
        assert (s.written, s.held_out, merge.calls) == (0, 2, []), role
        assert labels.current(d, A)["text"] == "Engine [?]." and labels.routes(d, A) == []


def test_a_call_whose_day_cannot_be_read_is_treated_as_held_out(tmp_path):
    d = drafted(tmp_path, {A: "Engine 714"})
    set_clip(d, A, start="not a time")
    s = again(d, Recorder(ok("Engine 714.")))
    assert s.held_out == 1 and labels.routes(d, A) == []


def test_a_draft_the_model_has_not_transcribed_or_wrote_nothing_for_waits(tmp_path):
    d = drafted(tmp_path, {B: ""})
    merge = Recorder(ok("Other."))
    s = again(d, merge)
    assert (s.written, s.waiting, merge.calls) == (0, 2, [])


def test_a_second_run_does_not_merge_the_same_draft_again(tmp_path):
    d = drafted(tmp_path, {A: "Engine 714", B: "Truck 708"})
    again(d, Recorder(ok("Engine [?] 714."), ok("Truck [?] 708.")))
    merge = Recorder(ok("Other."))
    s = again(d, merge)
    assert (s.written, s.skipped, merge.calls) == (0, 2, [])


def test_a_list_narrows_the_second_merge_too(tmp_path):
    d = drafted(tmp_path, {A: "Engine 714", B: "Truck 708"})
    s = again(d, Recorder(ok("Truck 708.")), only={B})
    assert s.written == 1 and labels.routes(d, A) == [] and labels.routes(d, B) == [ROUTE]


def test_the_command_takes_the_models_engine_and_the_splits_file_and_prints_counts(tmp_path, monkeypatch, capsys):
    d = drafted(tmp_path, {A: "Engine 714", B: "Truck 708"})
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps(NO_HELD_OUT))
    seen = {}

    def merger(model, fine_tuned=None):
        seen["fine_tuned"] = fine_tuned
        return Recorder(ok("Engine 714."))

    monkeypatch.setattr(corpus_merge, "_merger", merger)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0000-not-a-real-key")
    rc = corpus_merge.main(["--corpus", str(d), "--engine", "whisper", "--engine", "p25", "--fine-tuned", MINE,
                            "--splits", str(splits)])
    out = capsys.readouterr().out
    assert rc == 0 and seen == {"fine_tuned": MINE}
    assert "written 2" in out and "held-out 0" in out and "Engine" not in out


def test_the_command_refuses_the_second_merge_without_the_splits_or_with_force_or_a_doubled_name(tmp_path, monkeypatch, capsys):
    d = drafted(tmp_path, {A: "Engine 714"})
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps(NO_HELD_OUT))
    monkeypatch.setattr(corpus_merge, "_merger", lambda model, fine_tuned=None: Recorder(ok("Engine 714.")))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0000-not-a-real-key")
    base = ["--corpus", str(d), "--engine", "p25", "--fine-tuned", MINE]
    for args in (base, base + ["--splits", str(splits), "--force"],
                 ["--corpus", str(d), "--engine", MINE, "--fine-tuned", MINE, "--splits", str(splits)],
                 base + ["--splits", str(tmp_path / "absent.json")]):
        try:
            rc = corpus_merge.main(args)
        except SystemExit as e:
            rc = e.code
        assert rc == 2, args
    assert labels.routes(d, A) == []
