"""Matching (ADR 0005): Haiku extracts the fields, code checks every one, nothing is guessed.

Every transcript and address here is invented; none is a real call. Dispatch is read in a
fixed order (Frank, 2026-12-03: address, cross street, call type with ALS or BLS
sometimes, units, talkgroup, box area, time), and speech-to-text garbles numbers
and street names, so the fixtures do too ("seven oh ate", "example rode").
"""

import base64
import socket
from pathlib import Path

import httpx2
import pytest
from conftest import FAKE_KEY, MODEL, USAGE, FakeAPI, api_error, fields, message
from mcfrs_api.parsers.call_type import classify_call_type
from mcfrs_api.parsers.incident_type import families
from mcfrs_api.parsers.unit import DEFAULT_NOMENCLATURE

from mcfrs_transcribe.match import (
    SCHEMA,
    SYSTEM_PROMPT,
    AddressField,
    Check,
    Outcome,
    TalkgroupField,
    TemplateField,
    Transcript,
    Usage,
    match_transcript,
)

# The table as `read_talkgroups` returns it (tested in test_talkgroups.py). Invented IDs.
TALKGROUPS = {61001: "TEST 7A1 Ops 1", 61005: "TEST 7A2 Disp", 61055: "TEST 7A12 Secure [ENC]"}
DISPATCH_TG = 61005
UNKNOWN_TG = 61999

TEXT = ("Engine seven fourteen, truck seven oh ate, house fire, twelve oh four example rode, "
        "cross street sample lane.")
REPLY = fields(
    units=[("Engine seven fourteen", "E714"), ("truck seven oh ate", "T708")],
    call_type=("house fire", "HOUSE FIRE"),
    address=("twelve oh four example rode", "1204 Example Road"),
)


def run(reply, text=TEXT, tgid=DISPATCH_TG, **record):
    api = FakeAPI(reply)
    result = match_transcript(Transcript(text=text, tgid=tgid, **record), client=api.client,
                              talkgroups=TALKGROUPS, model=MODEL)
    return result, api


# --- all fields valid ----------------------------------------------------------------------

def test_valid_fields_are_matched_against_the_closed_lists():
    result, _ = run(message(REPLY))

    assert result.outcome == Outcome.OK
    assert result.model == MODEL
    assert result.talkgroup == TalkgroupField(DISPATCH_TG, "TEST 7A2 Disp", Check.MATCHED)
    assert [(u.said, u.designator, u.check) for u in result.units] == [
        ("Engine seven fourteen", "E714", Check.MATCHED),
        ("truck seven oh ate", "T708", Check.MATCHED),
    ]
    assert (result.units[1].parsed.type, result.units[1].parsed.station) == ("Truck", 8)
    assert result.call_type.check == Check.MATCHED
    assert (result.call_type.said, result.call_type.info.label) == ("house fire", "Structure Fire")


def test_the_address_is_reported_unchecked_never_as_matched():
    # Geocoding to county address points is a later step; until then nothing vouches for it.
    result, _ = run(message(REPLY))

    assert result.address == AddressField("twelve oh four example rode", "1204 Example Road", Check.UNCHECKED)


def test_token_usage_is_returned_with_the_result():
    result, _ = run(message(REPLY))

    assert result.usage == Usage(**USAGE)


def test_fields_the_transcript_does_not_contain_are_absent_not_unmatched():
    result, _ = run(message(fields()), text="Engine seven fourteen, disregard.")

    assert result.outcome == Outcome.OK
    assert (result.units, result.call_type, result.address) == ((), None, None)


# --- the dispatch template (Frank, 2026-12-03; RESUME step 2) -------------------------------

TEMPLATE_TEXT = ("Twelve oh four example rode, cross street sample lane, chest pain A L S one, medic seven oh "
                 "two, engine seven fourteen, talkgroup seven alpha one, box area seven twelve, time "
                 "fourteen thirty two.")
TEMPLATE_REPLY = fields(
    address=("Twelve oh four example rode", "1204 Example Road"),
    cross_street=("sample lane", "Sample Lane"),
    call_type=("chest pain", "CHEST PAIN"),
    level=("A L S one", "ALS1"),
    units=[("medic seven oh two", "M702"), ("engine seven fourteen", "E714")],
    assigned_talkgroup=("seven alpha one", "7A1"),
    box_area=("seven twelve", "712"),
    time=("fourteen thirty two", "1432"),
)


def test_the_instructions_give_the_order_a_dispatch_is_read_in():
    # The old instructions said "units, call type, address, then cross street", the wrong
    # order; on Frank's references the matcher then misfiled 24 of 79 units (ADR 0001).
    assert ("address, cross street, call type (sometimes followed by ALS 1, ALS 2 or BLS), units, "
            "talkgroup, box area, then the time") in SYSTEM_PROMPT
    assert "units, call type, address, then cross street" not in SYSTEM_PROMPT


def test_the_instructions_say_the_talkgroup_and_the_level_are_never_units():
    # 13 of the 24 misfiled units were the talkgroup read as a unit, 2 the ALS/BLS level.
    assert "The talkgroup and the ALS or BLS level are never units." in SYSTEM_PROMPT


def test_the_instructions_tell_the_dispatch_talkgroup_from_the_assigned_one():
    # Frank, 2026-12-04: calls go out on dispatch, 7A2, which the stations and unassigned
    # units listen to; the dispatch assigns the incident a talkgroup, almost always 7A1,
    # the end stop of the APX8000's channel knob, so anyone can reach it in an emergency.
    assert "Calls go out on the dispatch talkgroup, 7A2," in SYSTEM_PROMPT
    assert "the talkgroup assigned to the incident" in SYSTEM_PROMPT
    assert "almost always 7A1 unless the incident is a major one" in SYSTEM_PROMPT
    assert "heard on" not in SYSTEM_PROMPT


def test_the_instructions_say_the_last_item_is_the_time_of_the_dispatch_as_it_is_read():
    # Frank, 2026-12-04: the time is the last item, the time of the dispatch on a 24-hour
    # clock, and it matches the time it is being read (the plausibility check compares them).
    assert "the time of the dispatch, the last item read, on a 24-hour clock" in SYSTEM_PROMPT
    assert "the same as the time the dispatch is being read" in SYSTEM_PROMPT


def test_the_schema_asks_for_every_field_of_the_template():
    template = {"address", "cross_street", "call_type", "level", "units", "assigned_talkgroup",
                "box_area", "time"}
    assert set(SCHEMA["properties"]) == template
    assert set(SCHEMA["required"]) == template
    assert SCHEMA["properties"]["level"]["properties"]["normalized"]["enum"] == ["ALS1", "ALS2", "ALS", "BLS", ""]


def test_the_template_fields_are_returned_and_checked():
    result, _ = run(message(TEMPLATE_REPLY), text=TEMPLATE_TEXT)

    assert result.outcome == Outcome.OK
    assert [u.designator for u in result.units] == ["M702", "E714"]
    assert result.cross_street == TemplateField("sample lane", "Sample Lane", Check.UNCHECKED)
    assert result.level == TemplateField("A L S one", "ALS1", Check.MATCHED)
    assert result.assigned_talkgroup == TemplateField("seven alpha one", "7A1", Check.MATCHED)  # in the table
    assert result.box_area == TemplateField("seven twelve", "712", Check.UNCHECKED)
    assert result.time == TemplateField("fourteen thirty two", "1432", Check.MATCHED)


def test_a_time_that_is_not_a_24_hour_clock_is_kept_and_unmatched():
    for said, normalized in (("twenty five seventy", "2570"), ("fourteen", "14"), ("two thirty pm", "230PM")):
        result, _ = run(message(fields(time=(said, normalized))))
        assert result.time == TemplateField(said, normalized, Check.UNMATCHED), normalized


def test_an_assigned_talkgroup_not_in_the_table_is_kept_and_unmatched():
    result, _ = run(message(fields(assigned_talkgroup=("seven alpha ninety", "7A90"))))

    assert result.assigned_talkgroup == TemplateField("seven alpha ninety", "7A90", Check.UNMATCHED)


def test_template_fields_the_transcript_lacks_are_absent():
    result, _ = run(message(fields()), text="Engine seven fourteen, disregard.")

    assert (result.cross_street, result.level, result.assigned_talkgroup, result.box_area,
            result.time) == (None, None, None, None, None)


def test_a_talkgroup_or_level_returned_as_a_unit_is_dropped_from_the_units():
    # No unit type starts with a digit, so 7A1 is never a unit; ALS and BLS are levels.
    reply = fields(units=[("engine seven fourteen", "E714"), ("seven alpha one", "7A1"),
                          ("seven alpha twelve", "7 A 12"), ("A L S", "ALS"), ("b l s", "bls"),
                          ("A L S one", "ALS1"), ("a l s two", "ALS 2")])
    result, _ = run(message(reply))

    assert [u.designator for u in result.units] == ["E714"]


# --- code checks every field and never guesses ----------------------------------------------

def test_a_unit_of_unknown_type_is_kept_as_said_and_marked_unmatched():
    reply = fields(units=[("Engine seven fourteen", "E714"), ("squirt seven oh two", "SQ702")],
                   call_type=("house fire", "HOUSE FIRE"))

    result, _ = run(message(reply))

    unknown = result.units[1]
    assert (unknown.said, unknown.designator, unknown.check) == ("squirt seven oh two", "SQ702", Check.UNMATCHED)
    assert unknown.parsed.known is False
    assert result.units[0].check == Check.MATCHED


def test_a_unit_without_a_number_is_unmatched():
    result, _ = run(message(fields(units=[("engine", "E"), ("truck", "TRUCK")])))

    assert [u.check for u in result.units] == [Check.UNMATCHED, Check.UNMATCHED]
    assert [u.designator for u in result.units] == ["E", "TRUCK"]


def test_a_spelled_out_unit_type_is_not_read_as_a_prefix():
    # "TRUCK708" is not T708: the parser finds no "TRUCK" prefix, and nothing guesses one.
    result, _ = run(message(fields(units=[("truck seven oh ate", "TRUCK708")])))

    assert result.units[0].check == Check.UNMATCHED


def test_a_known_unit_type_matches_even_when_no_home_station_follows_from_the_number():
    # Duty Chief 700 is county-wide: the parser gives it no station, but the type is known.
    result, _ = run(message(fields(units=[("duty chief seven hundred", "DC700")])))

    assert result.units[0].check == Check.MATCHED
    assert result.units[0].parsed.station is None


def test_a_call_type_no_rule_recognises_is_kept_as_said_and_marked_unmatched():
    result, _ = run(message(fields(call_type=("unknown problem", "UNKNOWN PROBLEM"))))

    assert result.call_type.check == Check.UNMATCHED
    assert (result.call_type.said, result.call_type.normalized) == ("unknown problem", "UNKNOWN PROBLEM")
    assert result.call_type.info is None


def test_a_call_type_is_matched_to_the_countys_incident_types_narrowed_by_the_level():
    # The county's CONSOLIDATED INCIDENT TYPES (mcfrs-api); the level picks the rows.
    result, _ = run(message(fields(call_type=("chest pain", "CHEST PAIN"), level=("A L S", "ALS"))))

    assert result.call_type.check == Check.MATCHED
    assert result.call_type.normalized == "CHEST PAIN"
    assert [t.description for t in result.call_type.incident_types] == ["CHEST PAIN - ALS1", "CHEST PAIN - ALS2"]


def test_the_level_keeps_the_number_of_paramedics_and_picks_that_row():
    # Frank, 2026-12-04: dispatch reads ALS 1 or ALS 2, the number of paramedics needed.
    assert "ALS1 or ALS2 (the number of paramedics needed)" in SYSTEM_PROMPT
    for level, rows in (("ALS1", ["CHEST PAIN - ALS1"]), ("ALS2", ["CHEST PAIN - ALS2"]),
                        ("BLS", ["CHEST PAIN - BLS"])):
        result, _ = run(message(fields(call_type=("chest pain", "CHEST PAIN"), level=(level, level))))
        assert result.level.check == Check.MATCHED, level
        assert [t.description for t in result.call_type.incident_types] == rows, level


def test_without_a_level_every_row_of_the_incident_type_is_kept():
    result, _ = run(message(fields(call_type=("chest pain", "chest  pain"))))

    assert result.call_type.check == Check.MATCHED
    assert result.call_type.normalized == "CHEST PAIN"               # the county's wording
    assert len(result.call_type.incident_types) == 3


def test_a_matched_incident_type_keeps_the_dashboard_category():
    result, _ = run(message(fields(call_type=("house fire", "HOUSE FIRE"))))

    assert [t.description for t in result.call_type.incident_types] == ["HOUSE FIRE (POL)"]
    assert result.call_type.info.label == "Structure Fire"


def test_a_county_incident_type_the_dashboard_has_no_rule_for_is_still_matched():
    result, _ = run(message(fields(call_type=("airborne aircraft", "AIRBORNE AIRCRAFT"))))

    assert result.call_type.check == Check.MATCHED
    assert result.call_type.info.category == classify_call_type("anything", rules=()).category


def test_a_call_type_the_county_does_not_have_is_unmatched_even_if_the_dashboard_knows_it():
    # The dashboard's rules would file "APPLIANCE FIRE" under Fire; the county's type is
    # CONFINED APPLIANCE FIRE, so nothing vouches for this wording.
    result, _ = run(message(fields(call_type=("appliance fire", "APPLIANCE FIRE"))))

    assert result.call_type.check == Check.UNMATCHED
    assert result.call_type.info is None
    assert result.call_type.incident_types == ()


def test_the_instructions_ask_for_the_house_number_and_street_alone_copied_letter_for_letter():
    # Measured on the dev calls on 2026-12-22 (docs/production-roadmap-2026-12-22.md, section 13.2):
    # "the address ... leave out the cross street" did not say what to do with a place name, "in
    # front of", an apartment or a floor, and the model settled each its own way each time. With
    # this wording the address agreed on 10 more calls of 192 and on none fewer.
    assert ('address:\n- normalized: the house number and the street name only, copied as the transcript '
            'writes them, with number words as digits ("twelve oh four" is 1204) and the street type '
            'spelled out (Road, Avenue). Leave out everything else: the name of a place or business, '
            'words such as "in front of" or "in the area of", an apartment, unit or floor, and the cross '
            'street. Copy a street name letter for letter; do not correct its spelling. If the dispatcher '
            'gave no house number, write the street name alone.\n') in SYSTEM_PROMPT
    assert "Leave out the cross street.\n" not in SYSTEM_PROMPT


def test_the_instructions_ask_for_the_cross_streets_name_alone_copied_letter_for_letter():
    assert ("cross_street:\n- normalized: the cross street's name only, copied letter for letter as the "
            'transcript writes it, without the words "cross street". Number words as digits.\n') in SYSTEM_PROMPT


def test_the_instructions_say_how_a_box_area_read_as_two_numbers_is_written():
    # "As digits, as said" did not say how to write "26 dash 1"; the box area agreed on 8 more
    # calls and 1 fewer with this. Code still has to bring a box to one form (same_box in score.py).
    assert ("box_area:\n- normalized: the box area's digits as said. When it is read as two numbers with "
            '"dash" ("twenty six dash one"), write them with a hyphen: 26-1.\n') in SYSTEM_PROMPT


def test_the_instructions_ask_for_the_incident_type_as_listed():
    assert "written exactly as it appears in the list of incident types below" in SYSTEM_PROMPT


def test_a_talkgroup_not_in_the_table_is_unmatched_and_its_name_is_not_invented():
    result, api = run(message(REPLY), tgid=UNKNOWN_TG)

    assert result.outcome == Outcome.OK
    assert result.talkgroup == TalkgroupField(UNKNOWN_TG, None, Check.UNMATCHED)
    assert api.body()["messages"] == [{"role": "user", "content": f"<transcript>\n{TEXT}\n</transcript>"}]


# --- the request ------------------------------------------------------------------------------

def test_the_request_asks_the_configured_model_for_structured_output_at_low_effort():
    _, api = run(message(REPLY))

    body = api.body()
    assert set(body) == {"model", "max_tokens", "system", "messages", "output_config"}
    assert body["model"] == MODEL
    assert body["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}
    assert body["messages"] == [
        {"role": "user", "content": f"Talkgroup: TEST 7A2 Disp\n<transcript>\n{TEXT}\n</transcript>"}
    ]


def test_the_reference_lists_come_from_mcfrs_api_and_sit_in_a_cached_system_prompt():
    _, api = run(message(REPLY))

    system = api.body()["system"]
    assert system == [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
    for unit_type in DEFAULT_NOMENCLATURE:
        assert f"{unit_type.prefix}: {unit_type.type}\n" in SYSTEM_PROMPT
    for family in families():                     # the county's incident types (mcfrs-api)
        assert f"{family}\n" in SYSTEM_PROMPT
    assert "Call types the dashboard recognises" not in SYSTEM_PROMPT


def test_the_system_prompt_is_byte_identical_across_transcripts_so_the_cache_can_hit():
    _, first = run(message(REPLY), text="Engine seven fourteen, house fire.")
    _, second = run(message(REPLY), text="Medic seven oh two, chest pain.", tgid=UNKNOWN_TG)

    assert first.requests[0].content != second.requests[0].content
    assert first.body()["system"] == second.body()["system"]
    assert first.body()["output_config"] == second.body()["output_config"]


def test_the_client_never_asks_for_brotli():
    # papercuts 2026-11-18 (ids-logger): Debian's python3-brotli breaks br-compressed replies.
    # httpx2 offers br only when a brotli package is importable, which it is not in this venv,
    # so the wire check alone could not fail here; the configured header is checked as well.
    _, api = run(message(REPLY))

    assert api.client.default_headers["Accept-Encoding"] == "gzip, deflate"
    assert api.requests[0].headers["accept-encoding"] == "gzip, deflate"


# --- what leaves the machine (ADR 0005 decision 3) ----------------------------------------------

def test_only_the_transcript_text_and_talkgroup_name_leave_the_machine():
    audio = b"RIFF\x24\x08\x00\x00WAVEfmt " + bytes(range(256)) * 8
    path = Path("/var/spool/mcfrs-calltap/2026-12-02/20261202T101500Z_61005_4718263.wav")

    result, api = run(message(REPLY), radio_id=4718263, audio_path=path, audio=audio)

    assert result.outcome == Outcome.OK
    [request] = api.requests
    sent = request.content
    wire = sent.decode() + str(request.url) + "".join(f"{k}: {v}\n" for k, v in request.headers.items())
    for secret in ("4718263", str(path), path.name, path.stem, str(DISPATCH_TG),
                   base64.b64encode(audio).decode(), base64.urlsafe_b64encode(audio).decode(), audio.hex()):
        assert secret not in wire, secret
    assert audio[12:] not in sent and b"WAVEfmt" not in sent
    # The whole outgoing payload is accounted for: the fixed system prompt and schema, and one
    # user message of exactly the transcript text and the talkgroup name.
    body = api.body()
    assert body["system"][0]["text"] == SYSTEM_PROMPT
    assert body["messages"] == [
        {"role": "user", "content": f"Talkgroup: TEST 7A2 Disp\n<transcript>\n{TEXT}\n</transcript>"}
    ]


# --- API failures (ADR 0005 decision 5) -----------------------------------------------------------

RETRY_LATER = {
    "unreachable": httpx2.ConnectError("connection refused"),
    "timed out": httpx2.ReadTimeout("read timed out"),
    "rate limited": api_error(429, "rate_limit_error"),
    "spend cap reached": api_error(429, "rate_limit_error", "enforced_spend_limit_reached"),
    "overloaded": api_error(529, "overloaded_error"),
    "server error": api_error(500, "api_error"),
    "unavailable": api_error(503, "api_error"),
    "out of credit": api_error(402, "billing_error"),
    # The SDK's own retry policy treats these as transient too.
    "request timeout": api_error(408, "timeout_error"),
    "conflict": api_error(409, "conflict_error"),
}

MUST_SURFACE = {
    "bad key": (api_error(401, "authentication_error"), Outcome.AUTH_FAILED),
    "no permission": (api_error(403, "permission_error"), Outcome.AUTH_FAILED),
    "bad request": (api_error(400, "invalid_request_error"), Outcome.REJECTED),
    "unknown model": (api_error(404, "not_found_error"), Outcome.REJECTED),
    "too large": (api_error(413, "request_too_large"), Outcome.REJECTED),
}


def assert_no_fields(result):
    assert (result.units, result.call_type, result.address) == ((), None, None)
    assert (result.cross_street, result.level, result.assigned_talkgroup, result.box_area,
            result.time) == (None, None, None, None, None)
    # The talkgroup check is code only, so it is reported whatever the API did.
    assert result.talkgroup == TalkgroupField(DISPATCH_TG, "TEST 7A2 Disp", Check.MATCHED)


@pytest.mark.parametrize("reply", RETRY_LATER.values(), ids=RETRY_LATER.keys())
def test_transient_api_trouble_means_retry_later_with_no_fallback_matching(reply):
    result, _ = run(reply)

    assert result.outcome == Outcome.RETRY_LATER
    assert_no_fields(result)
    assert result.usage == Usage()
    assert result.error and FAKE_KEY not in result.error


@pytest.mark.parametrize(("reply", "outcome"), MUST_SURFACE.values(), ids=MUST_SURFACE.keys())
def test_key_and_request_errors_are_distinct_failures_the_caller_must_surface(reply, outcome):
    result, _ = run(reply)

    assert result.outcome == outcome
    assert_no_fields(result)
    assert result.error and FAKE_KEY not in result.error


# --- malformed or refused model output ------------------------------------------------------------

BAD_REPLIES = {
    "not json": message(text="Units: E714. Call type: house fire."),
    "json of the wrong shape": message({"units": "E714", "call_type": "HOUSE FIRE", "address": ""}),
    "a field missing": message({k: v for k, v in REPLY.items() if k != "address"}),
    "a template field missing": message({k: v for k, v in REPLY.items() if k != "time"}),
    "a unit without a designator": message({**REPLY, "units": [{"said": "Engine seven fourteen"}]}),
    "a json array": message(text="[]"),
    "no text block": message(blocks=[{"type": "thinking", "thinking": "", "signature": "sig-test"}]),
    "cut off at max_tokens": message(text='{"units": [{"said": "Engine seven', stop_reason="max_tokens"),
}


@pytest.mark.parametrize("reply", BAD_REPLIES.values(), ids=BAD_REPLIES.keys())
def test_a_reply_that_is_not_the_expected_json_is_a_bad_reply_not_a_crash(reply):
    result, _ = run(reply)

    assert result.outcome == Outcome.BAD_REPLY
    assert_no_fields(result)
    assert result.error
    assert result.usage == Usage(**USAGE)          # the tokens were spent all the same


def test_a_reply_cut_off_at_max_tokens_says_so_even_when_the_text_parses():
    # The error names the cause, so a cap that is too low shows up as such in the logs.
    result, _ = run(message(REPLY, stop_reason="max_tokens"))

    assert result.outcome == Outcome.BAD_REPLY
    assert_no_fields(result)
    assert "max_tokens" in result.error


def test_a_refusal_is_reported_as_refused_with_no_fields():
    refusal = message(text="", stop_reason="refusal",
                      stop_details={"type": "refusal", "category": "general_harms", "explanation": "test"})

    result, _ = run(refusal)

    assert result.outcome == Outcome.REFUSED
    assert_no_fields(result)
    assert result.usage == Usage(**USAGE)


# --- the test harness itself ----------------------------------------------------------------------

def test_the_network_guard_refuses_real_connections():
    # Could the suite have reached the API by accident? Not while this guard holds.
    with pytest.raises(RuntimeError, match="network access is disabled"):
        socket.create_connection(("api.anthropic.com", 443))
    with pytest.raises(RuntimeError, match="network access is disabled"):
        socket.getaddrinfo("api.anthropic.com", 443)
