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
