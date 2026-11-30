# RESUME — mcfrs-dispatch-transcribe

## Status (2026-11-30)

Repo created; planning only. No code, no corpus. Public on GitHub
(`velezf/mcfrs-dispatch-transcribe`).

Decisions so far:
- `docs/adr/0001-speech-to-text-engine.md` (PROPOSED, updated 2026-11-30):
  self-hosted engines only, on the Pi, AWS (own model) as fallback, never the Mac;
  bake-off candidates Parakeet-TDT 0.11B, Whisper `small.en`/`base.en`,
  Qwen3-ASR-0.6B stock and the trunk-reporter P25 fine-tune; scoring method.
- `docs/adr/0002-phase2-vocoder-parameter-asr.md` (DEFERRED): no Phase II
  vocoder-parameter model for now; revisit triggers listed.
- `docs/adr/0003-control-channel-metadata.md` (PROPOSED): fuse
  control-channel grants and affiliations with dispatch transcripts to
  infer units per incident; learn radio-ID → unit names from transcripts;
  ignore encrypted talkgroups' metadata.
- `docs/adr/0004-system-context.md` (PROPOSED): this repo's role; the
  canonical system map is `mcfrs-incidents/docs/adr/0002-system-architecture.md`.
- `docs/adr/0005-matching-with-claude.md` (ACCEPTED 2026-11-30): Claude Haiku
  extracts the fields from each transcript; code checks every field against
  the closed lists; only transcript text leaves the Pi, never audio.

## Blocked on

- **`mcfrs-scanner` per-call audio tap** (its `docs/PLAN.md`, phase 7 step 2).

## Next steps

1. Not blocked: build the matching step (ADR 0005) with TDD against
   invented transcripts (never real calls) and recorded API responses as
   fixtures. Live calls need this repo's own Console API key (Frank).
2. Not blocked, needs a go-ahead (installs software on `apogee-gs`): build
   antirez `qwen-asr` with OpenBLAS, download the P25 fine-tune, confirm it
   loads, time it on a test clip.
3. Record and hand-transcribe 20–30 dispatches into
   `corpus/`, then run the bake-off (ADR 0001, Decision).
4. Write the dispatch event format (this repo is its authority) once the
   bake-off shows which fields are reliable.
5. ADR 0003 next steps: verify OP25 logs `0x28` affiliations; replay the
   fusion rules offline on a control-channel log plus hand-transcribed
   dispatches; decide on a second dongle from the measured gaps.

## Open branches

None.
