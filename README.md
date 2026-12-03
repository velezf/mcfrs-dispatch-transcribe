# mcfrs-dispatch-transcribe

Turns Montgomery County (MD) Fire/Rescue dispatch radio calls into
structured dispatch events: units, call type, address. It sits between two
other repos:

```
mcfrs-scanner              mcfrs-dispatch-transcribe              mcfrs-incidents
(OP25 on apogee-gs)  →  per-call audio + metadata  →  speech-to-text  →  match to
                         (talkgroup, time)             (local engine)     closed lists
                                                                          →  dispatch events  →  source adapter → dashboard
```

- **Input:** one audio file per dispatch call, with talkgroup and time,
  recorded by `mcfrs-scanner` (its PLAN.md, phase 7).
- **Transcription:** a self-hosted speech-to-text engine, on premises or in
  our own AWS account; where it runs is configuration
  (`docs/adr/0006-product-direction.md`). No cloud speech services.
  Which engine is decided by a bake-off on MCFRS audio
  (`docs/adr/0001-speech-to-text-engine.md`).
- **Matching:** Claude Haiku pulls the fields out of the raw transcript, and
  code checks each one against closed lists (unit roster, call types, county
  address points). Only transcript text goes to Claude, through the deploying
  account (Amazon Bedrock, or the Anthropic API in development), never audio
  (`docs/adr/0005-matching-with-claude.md`, ADR 0006). The matching carries most
  of the accuracy; the transcript alone is not the product.
- **Output:** structured dispatch events, consumed by an `mcfrs-incidents`
  source adapter (its `docs/adr/0001-incident-source-without-everbridge.md`).
  This repo is the authority for the event format.

Scope is **dispatch**. Fireground ops traffic is too conversational and noisy
to parse; for ops, talkgroup activity is what the scanner already shows.

Not affiliated with Montgomery County or MCFRS. Encrypted traffic is never
decoded (`mcfrs-scanner` mutes it upstream).

## Status

Matching (ADR 0005) is built as a library function,
`mcfrs_transcribe.match.match_transcript`, and passed a live check on the Pi
with invented transcripts. The bake-off harness is in `bakeoff/` (its
`README.md`). Speech-to-text engines are installed on the Pi for the
bake-off. The service and the event format are not built yet. Live status
and next steps: `docs/RESUME.md`.

## Privacy

Dispatch audio and transcripts contain real addresses and sometimes patient
detail. Recordings and reference transcripts live in the gitignored `corpus/`
and never enter the repo. Anything shown downstream goes through
`mcfrs-incidents`' server-side privacy transforms.

## License

Business Source License 1.1: see [`LICENSE`](LICENSE), which holds the
Additional Use Grant, the Change Date and the Change License. Production use
beyond that grant needs a commercial license from the Licensor.
