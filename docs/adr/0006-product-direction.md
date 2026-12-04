# ADR 0006 — Product direction: a fireground aid that runs on premises or in the cloud

Status: PROPOSED 2026-12-03 (Frank's decisions, this date). Supersedes parts
of ADR 0001 (where the engines run; its "keeps up with dispatch volume" pick
rule) and of ADR 0005 (the Anthropic API as the only route to Claude). Their
other decisions stand.
Decision 5 (the engine is picked by a bake-off) is superseded by ADR 0009
(2026-12-04): Qwen3-ASR is trained on MCFRS dispatch instead.

## Context

- **The goal grew** (Frank, 2026-12-03): transcribe a working box alarm in
  near real time as a chief officer's aid. Not only who is dispatched, but who
  is on scene, when the chief assigns a unit an activity, a division (units
  working one floor together) or a group, PAR checks: "a recorded situation
  awareness notetaker".
- **And the market** (Frank, 2026-12-03): "lets not build around limitations
  of the pi if this works out id have an eye to sell it to the county". He
  pictures it running on premises in a county data center or in the cloud.
- **The Pi cannot carry a working fire** (measured 2026-12-03 from
  `mcfrs-scanner`'s recorder, 38.4 h). The ops talkgroups (7A1, 7A3, 7A4)
  carried 2,035 transmissions, median 3.4 s and p90 9.3 s, against 298
  dispatches of 8 s or longer on 7A2. In the busiest 10 minutes on ops, 54
  transmissions kept the channel keyed 64 % of the time. That is a lower bound:
  one receiver follows one call at a time, so overlapping traffic was never
  recorded. Replaying that window through each engine at its Pi speed (ADR
  0001, "Bake-off results"), the worst lag was 10 s for Parakeet, 2.7 min for
  the Qwen3 P25 fine-tune and 20 min for Whisper `small.en`.
- **On a GPU every candidate is far faster than real time**, so the
  transmission length (seconds), not the engine, bounds the delay. Speed stops
  deciding; accuracy on fireground audio decides.
- **A county already has dispatch data.** Its CAD holds every call's address,
  units and call type. What CAD does not hold is the fireground. For a county
  the product is the fireground notetaker, and CAD is an input. Dispatch
  transcription stays for Frank's own desk display, which has no CAD feed
  (`mcfrs-incidents` ADR 0001).

## Decision

1. **Where it runs is configuration.** The same code runs on premises (a
   county data center; for development, Frank's GPU PC) or in an AWS account
   (GPU instances for testing). The Pi is the receiver for Frank's own setup,
   not where transcription has to run. No design decision may assume the
   Pi's cores or memory.
2. **The audio source is swappable.** Transcription takes transmissions
   (audio, talkgroup, start and end time, and the transmitting radio when the
   source has it) from a source adapter. The first adapter reads
   `mcfrs-scanner`'s per-call recorder (off the air, one receiver). A county
   deployment would take the radio system's own recordings (a logging
   recorder, console or system interface): every talkgroup at once, clean
   audio, and which radio is talking. Off-the-air capture stays for Frank's
   setup and for demos.
3. **Claude is reached through the deploying account.** The Claude client is
   configuration: Amazon Bedrock in the deploying AWS account is the product
   default, so transcripts (addresses, patient detail) stay inside the
   customer's account; the Anthropic API stays for development. Claude
   Platform on AWS (Anthropic-operated, AWS sign-in and billing, the same API
   as Anthropic's) is the alternative in the same account. Before switching,
   confirm the features the matcher uses on the chosen route; structured
   outputs and prompt caching are both listed for Bedrock. Price at decision
   time: Bedrock's global endpoints cost the same as the Anthropic API;
   regional endpoints, which a US-only deployment would use, cost 10 % more.
4. **One engine, chosen per talkgroup in configuration.** Channels differ by
   their word lists and their Claude step (dispatch: fill the call template
   from one transmission; fireground: keep a running record of the incident),
   not by model. One model means every corrected transcript trains the engine
   we keep. A second engine is added only when a bake-off shows it winning a
   channel by enough to pay for running two.
5. **The engine is picked by a bake-off on a GPU, on fireground audio.**
   Candidates: the five from ADR 0001 plus models the Pi could not run
   (Whisper `large-v3-turbo`, Qwen3-ASR-1.7B). Corpus: the 39 dispatch clips
   plus a 7A1 fireground corpus, references corrected on the same page
   (`bakeoff/README.md` step 3). Pick by field accuracy on the fireground
   corpus, with speed checked on the hardware class it will run on. The
   one to beat is Qwen3-ASR: the only family already trained on P25 radio
   audio, best call-type score on dispatch, a 1.7B sibling, and streaming
   supported by its maker. Whisper is the challenger (most units on
   dispatch) but is known to invent text from noise, a risk on the fireground.
6. **Engine weights must allow commercial use.** All five candidates' do
   (their Hugging Face cards, 2026-12-03): Parakeet CC-BY-4.0 (credit
   NVIDIA), Qwen3-ASR and the P25 fine-tune Apache-2.0, Whisper Apache-2.0.
   The P25 fine-tune was trained on real calls from county systems it does not
   name; a buyer may ask about that, and fine-tuning stock Qwen on MCFRS audio
   is the alternative.

## Consequences

- The GPU bake-off and any fine-tuning run on NVIDIA hardware (an AWS
  instance), the hardware class a data center would use and the one the
  speech tools and training recipes expect. Frank's PC (AMD Radeon RX 7600,
  8 GB; no CUDA) can run Vulkan inference tests in whisper.cpp only.
- ADR 0001's "Runs on `apogee-gs`" constraint and its step 4 pick rule give
  way to decisions 1 and 5; its Pi measurements stay as evidence. ADR 0005's
  "via the Anthropic API" becomes one configured route (decision 3); its
  field checks stand.
- The rule on where audio may go (`CLAUDE.md`, "What must never happen")
  widens from "the Pi, or our own AWS as a fallback" to compute the deployment
  controls: the receiver, an on-premises server, or the deploying
  organization's AWS account. Never a speech vendor.
- Capture is the bigger limit for the fireground off the air: one receiver
  drops overlapping traffic. For Frank's setup that is `mcfrs-scanner` and
  `apogee-sdr` work (ADR 0003's second-dongle question grows into several
  receivers); for a county, decision 2's source removes it.
- Who is on scene, assignments, divisions, groups and PAR checks are a Claude
  step over an incident's running transcript, designed in its own ADR. The
  transmitting radio (ADR 0003) says who is talking; it stays inside the
  deployment like all radio IDs.
- A chief's aid is decision support: every entry keeps its audio for replay
  (ADR 0001, "Personal use tolerates errors"), and accuracy evidence comes
  from the bake-off, which becomes the acceptance test a buyer will ask for.

## Trigger to revisit

The GPU bake-off results, or a county conversation that sets hosting, data
or audio-source requirements.

## Sources

1. https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
2. https://huggingface.co/Qwen/Qwen3-ASR-0.6B
3. https://huggingface.co/trunk-reporter/qwen3-asr-p25-0.6B
4. https://arxiv.org/abs/2601.21337 (Qwen3-ASR technical report: streaming)
5. https://docs.nvidia.com/nemo/speech/latest/asr/inference.html
6. https://www.promptunit.ai/blog/claude-aws-bedrock-vs-anthropic-api-cost
   (Bedrock global vs regional pricing)
