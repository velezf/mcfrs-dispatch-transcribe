# ADR 0005 — Matching: Claude Haiku reads the transcript, code checks every field

Status: ACCEPTED 2026-11-30 (Frank). Prompt, effort and field list are
settled on the corpus (ADR 0001), not before.

## Context

Speech-to-text (ADR 0001) returns a string of words. `mcfrs-incidents` needs
fields: units, call type, address, talkgroup. Matching is the step that pulls
those fields out of the transcript and snaps each to a closed list:

- unit types and numbering: `mcfrs-incidents/api/mcfrs_api/parsers/unit.py`
- call types: `mcfrs-incidents/api/mcfrs_api/parsers/call_type.py`
- talkgroups: `mcfrs-scanner/config/mcfrs.tsv`
- addresses: the county address points (geocoding)

Dispatch is read by a person in a structured format (ADR 0001, 2026-11-30), so
the fields arrive in a predictable order, but speech-to-text still garbles
numbers and street names ("truck seven oh ate", "example rode"). ADR 0001
already expected matching, more than the engine, to decide field accuracy.

## Options

| Option | For | Against | Verdict |
|---|---|---|---|
| **Claude Haiku via the Anthropic API** | Uses context to repair garbled words; little code; a few dollars a month (below) | Per-call cost; Anthropic sees transcript text; needs the internet | **chosen** (Frank, 2026-11-30) |
| Code only: number-word rules, slot parsing, fuzzy match to the lists | Free, deterministic, runs on the Pi | Loses any field mangled in a way the rules did not anticipate | not the primary; its list checks are kept as the validator |
| A local LLM on the Pi | No data leaves | Competes with OP25 and speech-to-text for 4 cores / 8 GB; small models extract worse | reject |
| A self-hosted LLM on AWS | No third party | Cost and upkeep far above Haiku for this volume | reject |

## Decision

1. **Haiku extracts.** Each finished transcript goes to Claude Haiku with the
   closed lists, and comes back as JSON fields (structured outputs, so the
   reply always parses). The model ID's authority will be this repo's service
   config, as `ENRICH_MODEL` is in ids-logger.
2. **Code checks every field.** Each returned unit must parse against the
   unit nomenclature, each call type must be in the table, the talkgroup must
   be in `mcfrs.tsv`, and the address must geocode to a county address point.
   A field that fails is marked unmatched, never guessed. Haiku cannot add a
   unit or address that does not exist; it can still pick the wrong real one,
   which is what the bake-off measures.
3. **What leaves the Pi:** transcript text, the talkgroup name, and the
   reference lists. **Never audio**, radio IDs or control-channel data.
4. **Key custody** follows ids-logger ADR 0014: this repo's own Console API
   key, in a root-only env file read only by the unit that matches. Not the
   ids-logger key, so each can be revoked and its usage read separately.
5. **When the API is unreachable** (or credits run out), transcripts wait on
   the Pi and are retried; nothing is matched by fallback rules in the
   meantime. Provisional; revisit when the service is written.

## Cost

Estimate, not measured. Haiku pricing per Anthropic 2026-11-30: $0.10 per
million input tokens, $0.50 per million output. A transcript is ~100–200
tokens; with a 1–5 K token prompt (instructions plus lists) one call is about
$0.0002–0.0006. At a few hundred dispatches a day (assumed, not counted) that
is roughly $2–9 a month, less if the prompt is cached. Haiku thinks by
default and thinking bills as output, so start at a low effort setting and
raise it only if the corpus shows misses. Real numbers come from the bake-off.

## Consequences

- Anthropic sees dispatch transcripts: addresses and sometimes patient
  detail. Frank accepted this 2026-11-30. Audio still never leaves the Pi
  except to Frank's own AWS account (ADR 0001 fallback).
- ADR 0001's bake-off scores fields "after matching", which now means Haiku
  plus the code checks. Running matching on both the hand-written reference
  transcripts and each engine's output separates speech-to-text errors from
  matching errors.
- Matching needs the internet. Speech-to-text does not.
- The cross-cutting privacy rule in
  `mcfrs-incidents/docs/adr/0002-system-architecture.md` gains this flow.

## Trigger to revisit

The bake-off shows Haiku misses fields that code alone gets right, the
monthly cost passes what Frank budgets, or Frank withdraws the transcript
consent.
