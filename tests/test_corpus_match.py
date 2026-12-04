"""Bake-off glue: match every transcript in a corpus and write `<clip>.fields.json` beside it,
in the shape `bakeoff/fields.py` scores (ADR 0001 Decision 3; ADR 0005 Consequences).

Every transcript here is invented. The matcher is injected, so nothing reaches the API;
the field documents come from the real `match_transcript` over the fake API.
"""

import json

import pytest
from conftest import FIXTURES, MODEL, FakeAPI, api_error, fields, message

from bakeoff import corpus as bakeoff_corpus
from bakeoff import fields as bakeoff_fields
from mcfrs_transcribe import corpus_match
from mcfrs_transcribe.match import Outcome, Transcript, match_transcript

TALKGROUPS = {61005: "TEST 7A2 Disp"}
FIXTURE_TSV = FIXTURES / "talkgroups.tsv"
TG = 61005
TEXT = "engine seven fourteen truck seven oh ate house fire twelve oh four example rode"
REPLY = fields(
    units=[("engine seven fourteen", "E 714"), ("truck seven oh ate", "T708"), ("zebra nine", "ZQ9")],
    call_type=("house fire", "HOUSE FIRE"),
    address=("twelve oh four example rode", "1204 Example Road"),
)


def matched(reply, text=TEXT):
    api = FakeAPI(message(reply) if isinstance(reply, dict) else reply)
    return match_transcript(Transcript(text=text, tgid=TG), client=api.client, talkgroups=TALKGROUPS, model=MODEL)


# --- the document ------------------------------------------------------------------------

def test_document_has_the_shape_the_bakeoff_scorer_reads(tmp_path):
    path = tmp_path / "clip.fields.json"
    path.write_text(json.dumps(corpus_match.fields_document(matched(REPLY))))
    assert bakeoff_fields.load_fields(path) is not None      # raises FieldsError on a bad shape


def test_units_are_written_in_canonical_form_and_unknown_ones_kept_unmatched():
    doc = corpus_match.fields_document(matched(REPLY))
    assert doc["units"] == [{"matched": True, "value": "E714"}, {"matched": True, "value": "T708"},
                            {"matched": False, "value": "ZQ9"}]


def test_a_matched_call_type_is_written_as_the_countys_incident_type_so_wordings_compare_equal():
    a = corpus_match.fields_document(matched(fields(call_type=("house fire", "HOUSE FIRE"))))
    b = corpus_match.fields_document(matched(fields(call_type=("a house fire", "house  fire "))))
    assert a["call_type"] == b["call_type"] == {"matched": True, "value": "HOUSE FIRE"}


def test_an_unrecognised_call_type_is_unmatched_and_keeps_what_was_said():
    doc = corpus_match.fields_document(matched(fields(call_type=("zorbing", "ZORBING"))))
    assert doc["call_type"] == {"matched": False, "value": "ZORBING"}


def test_the_address_is_never_claimed_as_matched_until_geocoding_exists():
    doc = corpus_match.fields_document(matched(REPLY))
    assert doc["address"]["matched"] is False
    assert doc["address"]["value"] == "1204 Example Road"


def test_fields_the_transcript_lacks_are_null():
    doc = corpus_match.fields_document(matched(fields()))
    assert doc == {"units": [], "call_type": None, "address": None, "cross_street": None, "level": None,
                   "assigned_talkgroup": None, "box_area": None, "time": None}


def test_the_template_fields_are_written_with_their_checks_for_later_plausibility_checks():
    # The scorer ignores keys it does not know (bakeoff/fields.py), so these ride along.
    doc = corpus_match.fields_document(matched(fields(
        cross_street=("sample lane", "Sample Lane"), level=("A L S", "ALS"),
        assigned_talkgroup=("seven alpha two", "7A2"), box_area=("seven twelve", "712"),
        time=("fourteen thirty two", "1432"))))
    assert doc["cross_street"] == {"matched": False, "value": "Sample Lane"}
    assert doc["level"] == {"matched": True, "value": "ALS"}
    assert doc["assigned_talkgroup"] == {"matched": True, "value": "7A2"}
    assert doc["box_area"] == {"matched": False, "value": "712"}
    assert doc["time"] == {"matched": True, "value": "1432"}


# --- the corpus run ------------------------------------------------------------------------

def make_corpus(tmp_path, refs, runs):
    """A corpus as `bakeoff select` and `bakeoff run` leave it: manifest, refs/, runs/<engine>/."""
    ids = sorted(set(refs) | {c for texts in runs.values() for c in texts})
    clips = [{"id": cid, "tgid": TG, "duration_s": 9.0} for cid in ids]
    manifest = {"format": bakeoff_corpus.MANIFEST_FORMAT, "clips": clips}
    (tmp_path / bakeoff_corpus.MANIFEST).write_text(json.dumps(manifest))
    (tmp_path / "refs").mkdir()
    for cid, text in refs.items():
        (tmp_path / "refs" / (cid + ".txt")).write_text(text)
    for engine, texts in runs.items():
        (tmp_path / "runs" / engine).mkdir(parents=True)
        for cid, text in texts.items():
            (tmp_path / "runs" / engine / (cid + ".txt")).write_text(text)
    return tmp_path


class Recorder:
    """An injected matcher: records what it was asked and answers with one canned result."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, text, tgid):
        self.calls.append((text, tgid))
        return self.result


def test_every_reference_and_engine_transcript_gets_a_fields_file(tmp_path):
    c = make_corpus(tmp_path, refs={"c1": TEXT}, runs={"eng-a": {"c1": TEXT}, "eng-b": {"c1": TEXT}})
    match = Recorder(matched(REPLY))
    summary = corpus_match.match_corpus(c, match)
    for path in (c / "refs" / "c1.fields.json", c / "runs" / "eng-a" / "c1.fields.json",
                 c / "runs" / "eng-b" / "c1.fields.json"):
        assert bakeoff_fields.load_fields(path) is not None
    assert match.calls == [(TEXT, TG)] * 3
    assert summary.written == 3


def test_an_empty_reference_is_skipped_frank_left_it_out(tmp_path):
    c = make_corpus(tmp_path, refs={"c1": "  \n"}, runs={})
    match = Recorder(matched(REPLY))
    corpus_match.match_corpus(c, match)
    assert not (c / "refs" / "c1.fields.json").exists()
    assert match.calls == []


def test_an_empty_engine_transcript_is_written_as_nothing_said_without_an_api_call(tmp_path):
    c = make_corpus(tmp_path, refs={}, runs={"eng-a": {"c1": ""}})
    match = Recorder(matched(REPLY))
    corpus_match.match_corpus(c, match)
    doc = json.loads((c / "runs" / "eng-a" / "c1.fields.json").read_text())
    assert doc == {"units": [], "call_type": None, "address": None, "cross_street": None, "level": None,
                   "assigned_talkgroup": None, "box_area": None, "time": None}
    assert match.calls == []


def test_existing_fields_files_are_kept_unless_forced(tmp_path):
    c = make_corpus(tmp_path, refs={"c1": TEXT}, runs={})
    (c / "refs" / "c1.fields.json").write_text('{"units": [], "call_type": null, "address": null}')
    match = Recorder(matched(REPLY))
    corpus_match.match_corpus(c, match)
    assert match.calls == []
    corpus_match.match_corpus(c, match, force=True)
    assert match.calls == [(TEXT, TG)]


def test_transient_api_trouble_writes_nothing_so_a_rerun_retries(tmp_path):
    c = make_corpus(tmp_path, refs={"c1": TEXT}, runs={"eng-a": {"c1": TEXT}})
    summary = corpus_match.match_corpus(c, Recorder(matched(api_error(529, "overloaded_error"))))
    assert not list(c.rglob("*.fields.json"))
    assert summary.outcomes[Outcome.RETRY_LATER] == 2


@pytest.mark.parametrize("status, error_type, outcome", [
    (401, "authentication_error", Outcome.AUTH_FAILED),
    (400, "invalid_request_error", Outcome.REJECTED),
])
def test_a_key_or_request_error_stops_the_run_at_the_first_transcript(tmp_path, status, error_type, outcome):
    c = make_corpus(tmp_path, refs={"c1": TEXT, "c2": TEXT}, runs={})
    match = Recorder(matched(api_error(status, error_type)))
    summary = corpus_match.match_corpus(c, match)
    assert len(match.calls) == 1
    assert summary.stopped == outcome
    assert not list(c.rglob("*.fields.json"))


def test_only_transcript_text_and_the_manifest_talkgroup_reach_the_matcher(tmp_path):
    c = make_corpus(tmp_path, refs={"c1": TEXT}, runs={})
    match = Recorder(matched(REPLY))
    corpus_match.match_corpus(c, match)
    assert match.calls == [(TEXT, TG)]


def test_the_command_refuses_a_corpus_that_git_could_commit(tmp_path, monkeypatch, capsys):
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "not-ignored").mkdir()
    c = make_corpus(tmp_path / "not-ignored", refs={"c1": TEXT}, runs={})
    monkeypatch.setenv("MATCH_TALKGROUPS", str(FIXTURE_TSV))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0000-not-a-real-key")
    assert corpus_match.main(["--corpus", str(c)]) == 2
    assert "gitignored" in capsys.readouterr().err
    assert not list(c.rglob("*.fields.json"))


def test_fields_files_are_private_whatever_the_callers_umask(tmp_path):
    import os
    import stat
    c = make_corpus(tmp_path, refs={"c1": TEXT}, runs={"eng-a": {"c1": ""}})
    old = os.umask(0o002)
    try:
        corpus_match.match_corpus(c, Recorder(matched(REPLY)))
    finally:
        os.umask(old)
    for path in c.rglob("*.fields.json"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o640, path
