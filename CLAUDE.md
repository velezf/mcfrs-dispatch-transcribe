# CLAUDE.md — working memory for mcfrs-dispatch-transcribe

Dispatch radio audio in (from `mcfrs-scanner`), structured dispatch events
out (to `mcfrs-incidents`). Local speech-to-text plus matching to closed
lists. Purpose and data flow: `README.md`.

**Resume from `docs/RESUME.md` (status, next steps, gates).**

## Working agreement

Gates, TDD and commit format: `~/.claude/CLAUDE.md`. Cross-project conventions
(cite, don't restate; hollow checks; the Pi is exclusive to the main thread):
`~/code/CLAUDE.md`. Python uses `uv`.

Authorities for literal values:
- **This repo** owns the dispatch event format (not yet written).
- **Box facts** (host, RAM): `mcfrs-scanner/CLAUDE.md`. **Ports in use:** `~/code/CLAUDE.md`
  "Shared hardware: the Pis".
- **Talkgroups:** `mcfrs-scanner/config/mcfrs.tsv`.
- **Call types and unit nomenclature:** `mcfrs-incidents/api/mcfrs_api/parsers/`
  (a uv git dependency pinned in `pyproject.toml`, not a copy).
- **Matching settings** (model, talkgroup table path): `config/match.env.example`;
  the code default model is `DEFAULT_MODEL` in `mcfrs_transcribe/config.py`, kept
  equal by a test.

## Commands

```
infra/status.sh                                          # where everything stands, asked now
uv sync && uv run pytest -q                              # matching
python3 -m unittest discover -s bakeoff/tests -t .       # bake-off harness (stdlib)
```

**Measure before stating.** Gold counts, the newest call, the last backup and what is
alive on AWS change without this checkout knowing: Frank corrects calls on the Pi while a
session runs. Run `infra/status.sh` at the start of a session and before stating any of
them; do not quote a number from earlier in the conversation.

## What must never happen

- **Never commit audio or transcripts of real calls.** They contain addresses
  and patient detail. They live in `corpus/`, which is gitignored. Model
  weights go in `models/`, also gitignored.
- **Never use a cloud speech API** (Amazon Transcribe included). Frank's
  constraint, 2026-11-17 (`docs/adr/0001-speech-to-text-engine.md`). Engines
  are self-hosted: on premises (a county data center, or Frank's GPU PC for
  development) or in our own AWS account (ADR 0006); never the Mac
  (2026-11-30).
- **Audio, radio IDs and control-channel data stay on compute the deployment
  controls:** the receiver, an on-premises server, or the deploying
  organization's own AWS account. Never a speech vendor or any other outside
  service. Where the engines run is configuration
  (`docs/adr/0006-product-direction.md`, 2026-12-03). Only transcript text,
  the talkgroup name, the reference lists, the time of day a transmission
  ended (hour and minute, no date or seconds; Frank, 2026-12-08) and candidate
  places and addresses drawn from our own count of past call locations
  (Frank, 2026-12-11; ADR 0010 decision 5) go to Claude,
  for matching and merging, through the deploying account (Amazon Bedrock; the Anthropic API in
  development) (`docs/adr/0005-matching-with-claude.md`, ADR 0006).
- **Never touch `mcfrs-scanner`'s units, `sdr-mode` or the dongle from here.**
  This repo only reads the audio files the scanner writes. Hardware work on
  `apogee-gs` happens from that repo.
