# RESUME — mcfrs-dispatch-transcribe

## Status (2026-12-03)

Decisions: ADRs 0001–0006 (index below). Direction (ADR 0006, 2026-12-03):
a fireground aid for chief officers that a county could buy, running on
premises or in the cloud; the Pi is the receiver for Frank's setup.
Built on 2026-12-02:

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
- `docs/adr/0001-speech-to-text-engine.md` (PROPOSED): self-hosted engines,
  chosen by a bake-off; Pi results recorded 2026-12-03, no pick (ADR 0006).
- `docs/adr/0002-phase2-vocoder-parameter-asr.md` (DEFERRED).
- `docs/adr/0003-control-channel-metadata.md` (PROPOSED).
- `docs/adr/0004-system-context.md` (PROPOSED).
- `docs/adr/0005-matching-with-claude.md` (ACCEPTED 2026-11-30, built
  2026-12-02).
- `docs/adr/0006-product-direction.md` (PROPOSED 2026-12-03): where it runs,
  the audio source and the Claude route are configuration; one engine,
  picked by a GPU bake-off on fireground audio.
- `docs/adr/0007-aws-bakeoff-protocol.md` (ACCEPTED 2026-12-03): the AWS
  bake-off's identity, tags, machines and run protocol.

**Corpus unit:** one dispatcher transmission on 7A2, 8 s or longer. Frank,
2026-12-02: about 95 % of 7A2 transmissions carry one dispatch; a busy
dispatcher sometimes keeps the mic open and reads a second. So no grouping
step is needed, but matching must handle two dispatches in one transcript
(next steps, matching questions).

## Next steps

1. **Bake-off on the Pi: done 2026-12-03** (ADR 0001, "Bake-off results").
   No engine is good enough yet, and the pick moves to step 3.
2. **Matcher: teach it the call template.** Frank, 2026-12-03: a dispatch
   reads address, cross street, call type (sometimes with ALS or BLS), units,
   radio talkgroup (almost always 7A1 unless a major incident), box area,
   time (24-hour clock). On his references the matcher read the talkgroup as
   a unit 13 times and the ALS/BLS level twice (24 of 79 units misfiled), and
   found no call type for 7 of 39. Found 2026-12-03: the matcher's
   instructions state the wrong order ("units, call type, address, then cross
   street", `_INSTRUCTIONS` in `mcfrs_transcribe/match.py`). Fix there and in
   `SCHEMA`: Frank's order, the talkgroup and ALS/BLS named as never units,
   and fields for cross street, level, talkgroup, box area and time.
   - **Plausibility checks** (Frank, 2026-12-03, "semi-truths"): the box
     area and the units should agree (unless a unit is already on a call or
     borders the county); the time read at the end is at or near the
     transmission time; a call type gets its plan's unit types.
   - **Sources found 2026-12-03:**
     - *MCFRS Incident Type and Response Plan Matrix*: a public Google Sheet,
       `https://docs.google.com/spreadsheets/d/1HEMQ15XzLcjDfvdDVfSCr4j0qtDXFILpcpShw3_YGWY`,
       linked from the old Quicklinks page (Wayback copy, 2025). The county's
       redesigned site no longer has Quicklinks. Its tabs:
       - 576 incident types (code, description, response plan, priority,
         response package);
       - 153 response plans (units due);
       - ProQA determinant to incident type, priority and plan (as of
         2024-08-08);
       - unit-type designations.
     - *County fire boxes*:
       `https://gis3.montgomerycountymd.gov/arcgis/rest/services/GDX/fire_box/MapServer/0`
       has 1,241 polygons with `BEAT` (box), `SECTOR` (station area) and
       `BATTALION`.

     Where a copy lives (`mcfrs-incidents` reference data, with provenance)
     is decided with that work.
   - **The check is a re-match:** run the 39 references Frank already
     corrected again, before and after. No new editing (Frank, 2026-12-03:
     not redoing transcript editing).
3. **Bake-off on a GPU** (ADR 0006, decision 5) on AWS, by ADR 0007's
   protocol: dispatch round first, then fireground. Done 2026-12-03: the IAM
   user and profile, quotas checked, the key pair and the security group
   (policy limits proven by dry-run launches), the engine servers
   (`bakeoff/serve.py`, `bakeoff/client.py`) and the launcher
   (`bakeoff/aws.py`: launch, address, terminate, sweep, ssh-ip; dry-runs
   allowed for all five machines), all merged 2026-12-03. Frank's emergency
   stop: `infra/aws/stop-all.sh` (`status.sh` lists only; `infra/aws/README.md`).
   Left: Frank's billing step (tags, budget), a setup script per image and
   the GPU and CPU engine lists. Frank expects capacity from about 05:00 on
   2026-12-04. **The fireground round has no references:** Frank will not
   correct more transcripts (2026-12-03), so ADR 0006 decision 5 ("pick by
   field accuracy on the fireground corpus") needs another yardstick, for
   example agreement with the dispatch-round winner, the plausibility checks
   above, or Frank choosing between engines only where they disagree. To
   decide before that round. Frank's PC
   (PowerSpec G526: AMD Radeon RX 7600 8 GB, Ryzen 5 8400F, 16 GB, Windows 11
   Home; where it sits: the private `home-network` repo) has no CUDA, so it
   suits only Vulkan inference tests in whisper.cpp, not the NVIDIA tools or
   fine-tuning.
4. **Configuration seams** (ADR 0006, decisions 1–4): the Claude client
   (Bedrock, Claude Platform on AWS, or the Anthropic API), the audio source
   adapter, the engine per talkgroup.
5. **Licenses** (Frank, 2026-12-03): the MCFRS repos stay public under the
   Business Source License 1.1 (production use beyond personal use by an
   individual needs a commercial license; each version becomes Apache-2.0
   four years after it is published). Done: `LICENSE` committed and pushed
   in all four MCFRS repos on 2026-12-03.
6. Matching open questions (stream notes, folded here): return a list of
   dispatches per transcript, since a busy dispatcher can read two in one
   transmission (today's schema has one call type and one address); check units against
   the apparatus roster as well? retry, park or drop refusals? refuse `[ENC]`
   talkgroups? add cross street? check that each "said" phrase appears in
   the transcript? make mcfrs-api's server dependencies optional upstream
   (the Pi installs fastapi and more for two parser modules)? 5-minute or
   1-hour cache? Address formatting is not yet consistent between calls.
7. Write the dispatch event format (this repo is its authority) once the
   bake-off shows which fields are reliable; then the service (retry queue,
   systemd unit reading the env file).
8. ADR 0003 next steps: verify OP25 logs `0x28` affiliations; replay the
   fusion rules offline; decide on a second dongle from the measured gaps.

## Streams (2026-12-02)

- `matching` (worktree agent): COMPLETED; integrated as `feat/matching`.
- `bakeoff` (worktree agent): COMPLETED; integrated as `feat/bakeoff-harness`.
- Engines and the live matching check: main thread, on the Pi.
