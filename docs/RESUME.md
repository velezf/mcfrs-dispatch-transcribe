# RESUME — mcfrs-dispatch-transcribe

## Status (2026-12-02)

Decisions: ADRs 0001–0005 (index below). Built on 2026-12-02:

- **Matching** (ADR 0005, "Built"): `mcfrs_transcribe/match.py`, 51 tests
  against invented transcripts and a fake API; one live check on the Pi
  passed (schema accepted, fields right, prompt cache hits, ~$0.0001 a call).
  Key in `/etc/mcfrs-dispatch-transcribe/match.env` (root:root 0600). It is a
  library function: no service, retry queue or unit yet.
- **Bake-off harness** (`bakeoff/README.md`): stdlib, runs on the Pi's
  system Python (145 tests on the Mac and the Pi). Selects clips from the
  recorder's spool without radio IDs, serves a page for typing the reference
  transcripts, runs engines with wall time and peak RSS, scores WER and
  matched fields, writes a report into `corpus/`.
- **Engines** installed on the Pi and timed on one clip (ADR 0001, "Engines
  on the Pi"): Parakeet-TDT 0.6B v3, Whisper `base.en` and `small.en`,
  Qwen3-ASR-0.6B stock and the P25 fine-tune.
- **Audio** comes from `mcfrs-scanner`'s per-call recorder (its ADR 0004,
  ACCEPTED 2026-12-02): one WAV + JSON per transmission on 7A1–7A4.

ADR index:
- `docs/adr/0001-speech-to-text-engine.md` (PROPOSED): self-hosted engines
  on the Pi, AWS (own model) as fallback, never the Mac; bake-off decides.
- `docs/adr/0002-phase2-vocoder-parameter-asr.md` (DEFERRED).
- `docs/adr/0003-control-channel-metadata.md` (PROPOSED).
- `docs/adr/0004-system-context.md` (PROPOSED).
- `docs/adr/0005-matching-with-claude.md` (ACCEPTED 2026-11-30, built
  2026-12-02).

**Corpus unit:** one dispatcher transmission on 7A2, 8 s or longer. Frank,
2026-12-02: about 95 % of 7A2 transmissions carry one dispatch; a busy
dispatcher sometimes keeps the mic open and reads a second. So no grouping
step is needed, but matching must handle two dispatches in one transcript
(next steps, matching questions).

## Next steps

1. **Corpus and engine runs (2026-12-02):** 39 7A2 transmissions selected
   into `corpus/` on the Pi; all five engines ran over them with OP25 running,
   every engine transcript is matched, and `corpus/report.md` there has the
   speed results. Accuracy waits on the references: Frank corrects one per
   clip on the page `python3 -m bakeoff refs` serves on the Pi (`bakeoff/README.md`
   step 3), which writes them straight into the Pi's corpus. Drafts come from the
   engines in rotation, and no engine is scored on its own drafts (Frank,
   2026-12-02, chosen over Parakeet-only drafts, which would inflate Parakeet).
2. **Glue (built 2026-12-02):** `uv run python -m mcfrs_transcribe.corpus_match`
   matches every reference and engine transcript in a corpus and writes
   `<clip>.fields.json` (units canonical, call type as its rule label, address
   unmatched until geocoding, so it is left unscored). The Pi's engine config
   is `corpus/engines.json` there (gitignored; each command run by hand
   first). The harness and the matcher create everything 0750/0640.
3. **Bake-off:** once the references are in, run `corpus_match` again (it
   matches only the references, since the engine fields exist), then
   `python3 -m bakeoff report`; pick per ADR 0001 and record the results there.
4. Matching open questions (stream notes, folded here): return a list of
   dispatches per transcript, since a busy dispatcher can read two in one
   transmission (today's schema has one call type and one address); check units against
   the apparatus roster as well? retry, park or drop refusals? refuse `[ENC]`
   talkgroups? add cross street? check that each "said" phrase appears in
   the transcript? make mcfrs-api's server dependencies optional upstream
   (the Pi installs fastapi and more for two parser modules)? 5-minute or
   1-hour cache? Address formatting is not yet consistent between calls.
5. Write the dispatch event format (this repo is its authority) once the
   bake-off shows which fields are reliable; then the service (retry queue,
   systemd unit reading the env file).
6. ADR 0003 next steps: verify OP25 logs `0x28` affiliations; replay the
   fusion rules offline; decide on a second dongle from the measured gaps.

## Streams (2026-12-02)

- `matching` (worktree agent): COMPLETED; integrated as `feat/matching`.
- `bakeoff` (worktree agent): COMPLETED; integrated as `feat/bakeoff-harness`.
- Engines and the live matching check: main thread, on the Pi.
