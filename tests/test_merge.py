"""Merging three engines' transcripts of one call into a best guess in the style guide's
form (ADR 0009 decision 4, silver). Transcripts here are invented; no test reaches the network."""

from __future__ import annotations

import httpx2
import pytest

from mcfrs_transcribe import merge
from mcfrs_transcribe.match import Outcome
from tests.conftest import FakeAPI, api_error, message

ENGINES = {
    "whisper": "twelve oh four example road chest pain a l s one paramedic engine seven fourteen",
    "p25": "1204 Example Rd chest pain ALS 1 paramedic engine 714 seven alpha one",
    "parakeet": "twelve oh for example road chess pain paramedic engine seven fourteen",
}
GUESS = "1204 Example Road, chest pain, ALS 1, Paramedic Engine 714, 7 Alpha 1."


def merged(reply, transcripts=ENGINES, **kw):
    api = FakeAPI(message({"text": reply}) if isinstance(reply, str) else reply)
    result = merge.merge_transcripts(transcripts, client=api.client, talkgroup_name="7A2", **kw)
    return result, api


def test_returns_the_models_best_guess_and_usage():
    result, _ = merged(GUESS)
    assert result.outcome is Outcome.OK
    assert result.text == GUESS
    assert result.model == merge.DEFAULT_MERGE_MODEL
    assert result.usage.cache_read_input_tokens == 1400


def test_the_request_names_the_model_and_carries_every_engines_transcript():
    _, api = merged(GUESS, model="claude-test-model")
    body = api.body()
    assert body["model"] == "claude-test-model"
    user = body["messages"][0]["content"]
    for name, text in ENGINES.items():
        assert name in user and text in user
    assert "7A2" in user


def test_the_clock_time_the_recording_ended_goes_in_the_request_to_the_minute():
    _, api = merged(GUESS, ended_at="07:05")
    body = api.body()
    assert "07:05" in body["messages"][0]["content"]
    assert body["system"][0]["text"] == merge.SYSTEM_PROMPT     # per call, so not in the cached prompt
    assert "recording ended" in merge.SYSTEM_PROMPT             # the prompt says what the clock is for


def test_without_a_clock_time_the_request_says_nothing_about_one():
    _, api = merged(GUESS)
    assert "ended" not in api.body()["messages"][0]["content"]


@pytest.mark.parametrize("bad", ["07:05:31", "7:05", "0705", "2026-12-02T07:05", "25:00", "07:60", ""])
def test_a_clock_time_that_is_not_hour_and_minute_is_refused_before_any_call(bad):
    api = FakeAPI(message({"text": GUESS}))
    with pytest.raises(ValueError):
        merge.merge_transcripts(ENGINES, client=api.client, ended_at=bad)
    assert api.requests == []


def test_the_system_prompt_is_the_style_guide_and_the_closed_lists_and_is_cached():
    _, api = merged(GUESS)
    system = api.body()["system"]
    assert len(system) == 1 and system[0]["cache_control"] == {"type": "ephemeral"}
    text = system[0]["text"]
    assert merge.STYLE_GUIDE.read_text() in text          # the guide itself, not a restatement
    assert "PE: " in text                                  # the unit nomenclature
    assert text == merge.SYSTEM_PROMPT                     # nothing per request: the cache can hit


def test_the_reply_is_asked_for_as_json_with_one_text_field():
    _, api = merged(GUESS)
    schema = api.body()["output_config"]["format"]["schema"]
    assert schema["required"] == ["text"] and schema["additionalProperties"] is False


def test_line_breaks_and_runs_of_spaces_in_the_guess_become_single_spaces():
    result, _ = merged("  Engine 714,\n  Truck 708.  ")
    assert result.text == "Engine 714, Truck 708."


def test_engines_that_wrote_nothing_are_left_out_and_no_transcripts_means_no_call():
    _, api = merged(GUESS, {"whisper": "engine seven fourteen", "p25": "  ", "parakeet": ""})
    user = api.body()["messages"][0]["content"]
    assert "whisper" in user and "p25" not in user and "parakeet" not in user
    result, api = merged(GUESS, {"whisper": "", "p25": " "})
    assert result.outcome is Outcome.OK and result.text == ""
    assert api.requests == []


def test_a_guess_with_a_marker_the_guide_does_not_allow_is_a_bad_reply():
    result, _ = merged("Engine [inaudible], Truck 708.")
    assert result.outcome is Outcome.BAD_REPLY
    result, _ = merged("Engine [?], Truck 708.")
    assert result.outcome is Outcome.OK


def test_a_reply_that_is_not_the_json_asked_for_is_a_bad_reply():
    for reply in (message(text="Engine 714."), message({"words": "Engine 714."}),
                  message({"text": GUESS}, stop_reason="max_tokens")):
        result, _ = merged(reply)
        assert result.outcome is Outcome.BAD_REPLY and result.text == ""


def test_a_refusal_is_reported_not_raised():
    result, _ = merged(message(blocks=[], stop_reason="refusal"))
    assert result.outcome is Outcome.REFUSED


@pytest.mark.parametrize("reply, outcome", [
    (api_error(401, "authentication_error"), Outcome.AUTH_FAILED),
    (api_error(403, "permission_error"), Outcome.AUTH_FAILED),
    (api_error(429, "rate_limit_error"), Outcome.RETRY_LATER),
    (api_error(529, "overloaded_error"), Outcome.RETRY_LATER),
    (api_error(400, "invalid_request_error"), Outcome.REJECTED),
    (httpx2.ConnectError("no route"), Outcome.RETRY_LATER),
])
def test_api_trouble_is_an_outcome_never_an_exception(reply, outcome):
    result, _ = merged(reply)
    assert result.outcome is outcome and result.text == ""


def test_the_default_model_is_the_one_the_example_env_file_states():
    from tests.conftest import FIXTURES
    example = (FIXTURES.parent.parent / "config" / "match.env.example").read_text()
    assert f"\nMERGE_MODEL={merge.DEFAULT_MERGE_MODEL}\n" in example


# --- the apparatus roster (ADR 0009 "As built", 2026-12-11) ---------------------------

def roster_section():
    """The roster as the prompt carries it: the lines after its heading."""
    head = "Apparatus roster"
    assert head in merge.SYSTEM_PROMPT
    return merge.SYSTEM_PROMPT.split(head, 1)[1]


def test_the_prompt_carries_every_unit_on_the_roster_under_its_station():
    from mcfrs_api import reference

    lines = roster_section().splitlines()
    assert len(reference.stations()) > 30                      # control: the pinned roster is there
    for station in reference.stations():
        line = next((l for l in lines if l.startswith(f"Station {station.number}:")), None)
        assert line is not None, station.number
        assert line.split(":", 1)[1].split() == [a.unit for a in station.apparatus_parsed]


def test_a_unit_only_one_source_lists_is_on_the_roster_without_its_question_mark():
    from mcfrs_api import reference

    unsure = [a.unit for s in reference.stations() for a in s.apparatus_parsed if a.uncertain]
    assert unsure                                              # control: the roster has some
    section = roster_section()
    assert "?" not in section                                  # "?" means unclear audio in the guide
    assert all(unit in section.split() for unit in unsure)


def test_the_roster_is_the_last_part_of_the_cached_prompt_and_nothing_per_request():
    _, api = merged(GUESS)
    text = api.body()["system"][0]["text"]
    assert text == merge.SYSTEM_PROMPT
    assert text.index("Incident types") < text.index("Apparatus roster")
    assert text.endswith(merge.render_roster())


def test_the_instructions_say_the_roster_settles_a_choice_and_never_adds_a_unit():
    instructions = merge.SYSTEM_PROMPT.split("The style guide:", 1)[0]
    assert "roster" in instructions
    assert "not complete" in instructions                      # mutual aid, new units
    assert "never add a unit" in instructions.lower()


# --- the same request, for the batch interface (half price, answered within a day) --------

def test_batch_params_are_exactly_the_request_the_live_merge_sends():
    _, api = merged(GUESS, ended_at="07:05", model="claude-test-model")
    params = merge.batch_params(ENGINES, talkgroup_name="7A2", ended_at="07:05", model="claude-test-model")
    assert params == api.body()


def test_batch_params_are_none_when_no_engine_wrote_anything_and_refuse_a_bad_clock():
    assert merge.batch_params({"p25": "  ", "whisper": ""}, talkgroup_name="7A2") is None
    with pytest.raises(ValueError):
        merge.batch_params(ENGINES, ended_at="07:05:31")


def test_a_batch_reply_is_judged_as_a_live_reply_is():
    import json as _json

    from anthropic.types import Message

    def reply(**kw):
        return Message.model_validate(_json.loads(message(**kw).content))

    good = merge.result_of(reply(reply={"text": " Engine 714,\n Truck 708. "}), "claude-test-model")
    assert (good.outcome, good.text, good.model) == (Outcome.OK, "Engine 714, Truck 708.", "claude-test-model")
    assert good.usage.cache_read_input_tokens == 1400
    assert merge.result_of(reply(reply={"text": "Engine [inaudible]."}), "m").outcome is Outcome.BAD_REPLY
    assert merge.result_of(reply(text="not json"), "m").outcome is Outcome.BAD_REPLY
    assert merge.result_of(reply(blocks=[], stop_reason="refusal"), "m").outcome is Outcome.REFUSED


# --- a second merge that also reads the fine-tuned model's transcript --------------------------

WITH_MODEL = {**ENGINES, "mine": "1204 Example Road, chest pain, ALS 1, Paramedic Engine 714, 7 Alpha 1"}


def test_the_request_says_which_transcript_is_the_fine_tuned_models_and_keeps_the_rule_of_support():
    _, api = merged(GUESS, transcripts=WITH_MODEL, fine_tuned="mine")
    body = api.body()
    user = body["messages"][0]["content"]
    assert 'engine "mine"' in user and "fine-tuned" in user and "usually the most reliable" in user
    assert "only what at least one transcript supports" in user
    assert user.index("fine-tuned") < user.index("<transcript")     # said before the transcripts, not among them
    assert body["system"][0]["text"] == merge.SYSTEM_PROMPT          # per call: the cached prompt is the plain merge's


def test_without_a_fine_tuned_engine_the_request_is_the_plain_merges():
    _, plain = merged(GUESS)
    _, named_absent = merged(GUESS, fine_tuned="mine")               # the model has no transcript of this call
    _, wrote_nothing = merged(GUESS, transcripts={**ENGINES, "mine": "  "}, fine_tuned="mine")
    assert "fine-tuned" not in plain.body()["messages"][0]["content"]
    assert named_absent.body() == plain.body() == wrote_nothing.body()


def test_the_batch_request_says_it_the_same_way():
    live = merged(GUESS, transcripts=WITH_MODEL, fine_tuned="mine", ended_at="07:05")[1].body()
    params = merge.batch_params(WITH_MODEL, talkgroup_name="7A2", ended_at="07:05", fine_tuned="mine")
    assert params["messages"] == live["messages"] and params["system"] == live["system"]
