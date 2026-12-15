# ADR 0009 — Train Qwen3-ASR-0.6B-mcfrs, a speech model for MCFRS dispatch

Status: ACCEPTED 2026-12-04 (Frank). Supersedes ADR 0006 decision 5 (the engine is
picked by a bake-off): the bake-off ends, and its results in ADR 0001 are the
baseline to beat. ADR 0006's other decisions stand. Decision 6 there
(commercial use) is met: the base models are Apache-2.0.

## Context

- **Frank, 2026-12-04:**
  - "lets not run anymore bake off … we need to fork Qwen-ASR and train it";
  - not an "engine": MCFRS has fire engines;
  - "we need to be in the 99% range for this to be useful";
  - with an app that shows the best guess, "i could correct a bunch over
    several days";
  - the app should use the three engines given to the matcher "if thats
    better".
- **Where off-the-shelf engines stop** (ADR 0001, AWS dispatch round, fixed
  matcher):
  - the best is Whisper `large-v3-turbo` on CPU, with 62 % of units and 68 %
    of call types;
  - the matcher on Frank's clean references finds 59 of 62 units, so the
    errors are speech-to-text, mostly unit numbers;
  - with Opus as the matcher, the best engine reaches 72 % of units (on 28
    calls).
- **Training on radio audio already helps on our clips.** The community P25
  fine-tune of Qwen3-ASR-0.6B against stock 0.6B, on `g6.xlarge`:
  - units: 30 against 19;
  - call types: 23 against 15;
  - WER: 34 % against 47 %.
- **The P25 recipe** (its model card, source 2):
  - full fine-tuning of the text decoder, with the audio encoder frozen
    ("the challenge is vocabulary, not acoustics");
  - about 24,800 calls labeled by machine and quality-filtered;
  - sox band-pass 300–3400 Hz and MDC-1200 notches;
  - numbers normalized to digits;
  - 3 epochs at 2e-5, which took 3.4 h on two RTX 3090 Ti.
- **Qwen ships a fine-tuning script:** `finetuning/qwen3_asr_sft.py`
  (Apache-2.0, source 1). It trains on JSONL lines of audio path and
  `language English<asr_text>` text.
- **Data:**
  - the scanner keeps calls for 7 days (`mcfrs-scanner` ADR 0004,
    decision 4);
  - 7A2 dispatch is about 500 to 1,000 transmissions a day, about 75 MB;
  - the archive in decision 3 started 2026-12-04 with 2,206 transmissions
    (3.33 h);
  - the Pi has 15 GB free.

## Decision

1. **The model is Qwen3-ASR-0.6B-mcfrs.**
   - It is fine-tuned from the P25 model, at the revision pinned in
     `infra/aws/versions.env`.
   - Two baselines are measured beside it on the same test set:
     - stock Qwen3-ASR-0.6B trained on the same data;
     - the P25 model untrained, given the apparatus roster as context.
2. **The bar is 99 %,** measured on the frozen gold test set (decision 4)
   after matching:
   - Precision of at least 99 % on what the system reports for units, call
     type (incident type and level), assigned talkgroup and time.
   - A call it cannot vouch for (failed checks, disagreeing hypotheses) is
     flagged, not guessed.
   - Recall, and the share of calls flagged, are reported beside it; their
     targets are set after the first run.
   - Telling 99 % from 97 % takes a few hundred units, so the test set holds
     at least 200 gold calls.
   - Until the bar is met, everything the system shows is marked unverified.
3. **Data stays on the Pi, 7A2 dispatch only for now.**
   - Every 7A2 transmission (audio and recorder JSON) is copied from the
     scanner's spool into `corpus/archive/7A2/<UTC day>/`, before the 7-day
     prune. That path is gitignored, owned by the Pi's login user, mode
     0750, never served.
   - It was started by hand on 2026-12-04. A daily timer, written test-first
     in this repo, takes over.
   - The radio IDs in the JSON stay on the Pi. Anything sent to a GPU is the
     audio and a clip ID only.
   - Fireground talkgroups come later, by a later decision.
4. **Labels in two tiers, one style.**
   - **Style guide first:** `docs/transcript-style.md`.
     - Numbers as digits.
     - Units as spoken with digits ("Paramedic Engine 714").
     - The level as read ("ALS 1").
     - The talkgroup as read ("7 Alpha 1").
     - The time as four digits ("1432").
     - The other dispatch terms in MCFRS's wording.

     Every label, Frank's and the machine's, follows it.
   - **Gold:** Frank's corrections in the app (decision 5).
     - Whole days are set aside as the test split, and other whole days as
       the dev split, so a repeated dispatch or one dispatcher's shift
       cannot leak into training.
     - The test split is frozen before the first training run and never
       trained on.
     - The 39 bake-off references join it.
   - **Silver:** the volume.
     - Three engines transcribe each archived call: Whisper `large-v3-turbo`
       with the Pi's prompt, the P25 model and Parakeet.
     - Claude merges them into one transcript in the style, given the closed
       lists (apparatus roster, the county's 404 incident types, talkgroups;
       county streets when they exist).
     - Opus does the merging, or Sonnet if the gold check shows it as good.
     - A silver label is kept only if the matcher's checks pass.
     - Its error rate is measured against gold before it is trained on.
5. **The correction app.**
   - `bakeoff/refs_page.py` grows into it, written test-first. It runs on
     the Pi only, on 127.0.0.1:8096, reached by SSH tunnel (the port table
     row in `~/code/CLAUDE.md`).
   - For each call it shows:
     - the audio;
     - the merged best guess, ready to edit;
     - the three engines' transcripts;
     - the matched fields to confirm.
   - The queue puts first the calls where the engines disagree or a check
     fails, so Frank's time goes where it teaches the most.
   - Keyboard first. Saves go to `corpus/`.
   - Before the app relies on the merged guess, it is compared on the 39
     references with each engine alone (WER and units).
6. **Engines run in batches on a GPU in Frank's AWS account,** under ADR
   0007's protocol.
   - Machine: `g6.xlarge`, already in the policy.
   - Tags: `Workload=labeling`, `Run=mcfrs-asr-label-<n>`.
   - A time cap per batch, and the stop scripts.
   - All three engines take about 2 s per call on it.
   - If AWS is unavailable, the Pi runs Parakeet and the P25 model. Two
     engines, about 25 s per call.
7. **Training.**
   - Frank's fork of `QwenLM/Qwen3-ASR`, keeping its license and notices.
     The fine-tuning script is used as shipped, and our changes go on a
     branch:
     - freezing the audio encoder;
     - masking the prompt out of the loss, if the script does not already;
     - the shared preprocessing.
   - Recipe:
     - text decoder only, learning rate at most 2e-5 on a cosine schedule;
     - 2 to 3 epochs, stopping early on the dev split, in bf16;
     - the same sox preprocessing at training time and live.
   - Machine:
     - one `g6.xlarge` (L4, 24 GB);
     - tags `Workload=training`, `Run=mcfrs-asr-<n>`;
     - a time cap per run, and the stop scripts.
   - Each round runs train, test, error analysis, then the errors go back
     into the app's queue.
8. **Sharing.** The training audio is public: unencrypted dispatch,
   broadcast in the clear and legal to receive (Frank, 2026-12-04: "the
   radio data its training on is public"). Encrypted talkgroups are never
   decoded, so they are never in it.
   - **The weights can be published on Hugging Face,** at Frank's call, as
     the P25 model was. The license is Apache-2.0, with the base models'
     notices and the P25 model's attribution.
   - **Before a release, a memorization check:**
     - blank and noise inputs must not produce addresses or complaints from
       the training set;
     - probes for training addresses must not recall them.

     Dispatch pairs addresses with medical complaints.
   - **Audio, transcripts and labels still never go into git** (this repo's
     CLAUDE.md). Publishing a dataset would be a separate decision.
   - **Until a release,** the weights live on the Pi or in Frank's AWS
     account.
9. **Cost, estimated.**
   - Merging with Opus: about $0.015 a call with three transcripts in, so
     about $45 per 3,000 calls (Anthropic API, separate from the AWS
     budget).
   - GPU transcription: about $1 per few thousand calls.
   - Training: a few dollars a run.
   - Each AWS step stays inside the `Project=mcfrs` budget, or Frank raises
     it first.

## As built (2026-12-05)

The decisions above stand except where this section says otherwise.

- **Decision 1, the name (Frank, 2026-12-11):** the model is
  **qwen3-asr-p25-0.6B-mcfrs**, keeping the name of the model it is trained
  from, `qwen3-asr-p25-0.6B` ("the P25 model" above). This replaces
  "Qwen3-ASR-0.6B-mcfrs" in the title and in decision 1, which are left as
  accepted. Model names are written in full everywhere.

- **Decision 3, when collecting ends (Frank, 2026-12-11):** the archive
  stops on 2027-01-29, a hard stop, so audio is not collected indefinitely.
  That is eight weeks of 7A2: about 20,000 dispatch-length calls (8 s or
  longer) and 60 hours, at the rate measured from 2026-12-02 to 2026-12-10.
  - **Checkpoint at four weeks, about 2027-01-01:** train on 2,500, 5,000
    and 10,000 calls. If the dev score is flat between 5,000 and 10,000,
    collecting stops then.
  - What the weeks are for is every dispatcher crew heard several times, on
    weekdays and weekends; more audio does not teach the county's street
    names (ADR 0010).
  - After the stop, one new shift day a month may be kept as a fresh test,
    to notice new units and new dispatchers. Not decided.
- **Decision 3, tactical talkgroups (Frank, 2026-12-11):** 7A3 and 7A4, the
  box alarm tactical talkgroups, are archived too, each in its own folder,
  for the fireground round ("alot less individual
  calls there but more transmissions"). Measured in the recorder's spool
  that day, 2026-12-04 to 2026-12-11: 7A3 319 transmissions and 27 MB, 7A4
  1,112 and 77 MB, against 7A2's 7,583 and 636 MB. Nothing is labeled or
  trained from them yet; that still waits for dispatch to reach the bar.
  7A1 (12,187 transmissions, 804 MB in the same days) is not archived:
  it has no direct use in the applications planned (Frank, 2026-12-11).
  - **Tactical is a separate goal, after dispatch, with its own stop date:
    2027-04-30, a hard stop** (Frank, 2026-12-11). At that day's rate, about
    0.24 hours a day for the two together, that is near 35 hours and 25,000
    transmissions. More weeks matter here because variety comes from
    incidents, and they arrive in bursts. The dispatch stop is unchanged.
  - **The recorder follows one voice channel at a time**, so a tactical
    transmission that overlaps traffic on another talkgroup it follows can
    be missed. How often is not measured.
  - **Idea, not built:** mark which tactical transmissions belong to a box
    alarm from the 7A2 dispatch that assigns the talkgroup and the burst
    that follows, to weight training toward them and to keep an incident
    on one side of the split.
- **Decision 4, split unit:** the shift day, 07:00 to 07:00 Eastern, named
  by the date it starts, not the calendar day (Frank: dispatchers work
  24-hour shifts, 7 am to 7 am, "i think"). Results are reported per shift
  day and per band, day (07–19) and night (19–07). Authority:
  `bakeoff/dataset.py`.
- **Decision 4, silver:** a merged transcript is stored as a silver label
  with `checks: false`, a draft for the correction page. The dataset build
  leaves drafts out. The matcher's checks are not wired in yet.
- **Decision 5, order:** the page went live before the comparison on the 39
  references (Frank: "I want to start editing the golden transcripts while
  I have time"). The comparison is still owed. The queue rotates over
  shift days and bands; ordering by disagreement is not built.
- **Decision 6, Pi fallback withdrawn:** the Pi never runs speech-to-text.
  A 4-thread Parakeet job reset it by under-voltage (its supply path gives
  3 A), which also took the scanner off the air. If AWS is unavailable,
  labeling waits.
- **Decision 6, measured:** batch `mcfrs-asr-label-1` on `g6.xlarge`, 938
  calls of 8 s or longer. Seconds per call: Parakeet 0.15, Whisper
  `large-v3-turbo` with the prompt 0.28, the P25 model 1.71. About 2.1 s
  for all three, as estimated.
- **Decision 6, second batch (2026-12-12):** `mcfrs-asr-label-2` on
  `g6.xlarge`, with `--resume`: the 2,074 calls of 8 s or longer archived
  since the first batch, so each engine now has 3,012 transcripts. All
  three ended "ok". Setup took 40 minutes (mostly the whisper.cpp CUDA
  build) and the engines 75 minutes on the long calls and 51 on the short
  ones below, ending 12 minutes before the 3-hour cap. A larger update
  needs a higher cap or two launches.
- **Shorter transmissions, engines only (Frank, 2026-12-12):** the same
  batch ran the three engines on 2,789 transmissions of 2 to 8 s, kept in
  their own corpus, `corpus/label-short`, so they do not join the
  correction queue. Frank means to use them as silver labels for training,
  with the tactical round in mind, where most traffic is short. Decision
  4 already trains on silver labels that pass the matcher's checks; what
  is new is their length, and what a check means for a transmission that
  is not a whole dispatch is not decided. No merge has run on them, and
  under 2 s is left out as empty key-ups.
- **Decision 9, measured:** merging 712 calls with Opus took 261,617
  input, 7,535,096 cache-read and 362,585 output tokens. The first 172
  calls cost about $2.40 by estimate; the dollar total is on the Anthropic
  Console and was not confirmed here. The run stops on the account's
  spend limit or an empty credit balance and resumes where it stopped.

- **Decision 4, the roster in the merge (2026-12-11):** the merge prompt
  ends with the apparatus roster from the pinned `mcfrs-api`
  (`mcfrs_api.reference.stations()`), one line per station, rendered by
  `render_roster()` in `mcfrs_transcribe/merge.py`. It settles a choice
  between engine readings, as the style guide's rule on unclear audio says;
  it never adds a unit and is not a closed list (mutual aid, new units).
  Units that only one of the roster's sources lists are included. It
  applies to calls merged from now on: the existing guesses are not
  re-merged (Frank, 2026-12-08). Its effect is not measured; the check on
  the 39 references is still owed.

### Labeling update 3 (2026-12-13)

`mcfrs-asr-label-3` and `-4` on `g6.xlarge` (the second because the first's
transcripts were lost; ADR 0012, "As built"). `corpus/label` has 3,514 calls of
8 s or longer and `corpus/label-short` 3,154 transmissions of 2 to 8 s, through
2026-12-13 09:24 Eastern, each with the three engines' transcripts. The run
folders on the Pi matched the instance by count and checksum before it was
terminated. All 3,012 calls of update 2 have merged guesses (the batch of 100
read the prompt from cache 99 times, so the rest went as one batch); the calls
added in update 3 are merged in part.

**Held-out days changed** (Frank, 2026-12-13): test is 2026-12-11, dev stays
2026-12-04, and 2026-12-03 trains again (`config/splits.json`).

### The free checks on silver labels (2026-12-13)

Decision 4 keeps a silver label only if checks pass; until now none were wired
in, so no merged transcript could train. `mcfrs_transcribe/silver_checks.py`
is the first set, decided from the label alone, with no request to a service:
no `[?]`, every unit on the roster, and the text ends with the time, within
two minutes of the clock when the transmission ended.

Measured on the Pi on 124 gold calls that had a merged draft before Frank
corrected them (a one-off count; the gold was corrected from those drafts,
which favours them, and the calls include the test day):

| merged drafts | calls | word errors | exactly right | unit sets right |
|---|---|---|---|---|
| all | 124 | 7.5 % | 33 % | 86 % |
| pass the three checks | 33 | 2.6 % | 51 % | 33 of 33 |
| fail one or more | 91 | 9.4 % | 26 % | 73 of 91 |

- **Where the merge's errors come from:** of 220 wrong or missing words, 153
  were in no engine's transcript, so no merge could have written them; 3 words
  in about 3,000 were added. The limit is the engines, not the merge.
- **What the checks do not see:** the box area. It is wrong in about 1 in 5
  passing drafts, and it is the largest group of errors left. A check that the
  box area's station is among the units did not separate right from wrong
  (it fails as often on gold). The address is unchecked too (ADR 0010).
- **Checks tried and left out:** the units' numbers appearing in two engines
  (no separation); agreement between the engines below a threshold (separates,
  but passes fewer calls than the time check for the same error rate; worth
  adding as a second gate once there is more gold to set the threshold).
- **Yield:** 783 of the corpus's 2,848 unchecked merged drafts pass.
- **Marked 2026-12-13** (Frank): 807 drafts, with `--write`.

**The table above flatters the checks; a fresh merge is the fairer figure.**
The same 124 calls were merged again that day with the same prompt, so the
drafts were not the ones the gold was corrected from. Of those, 39 pass the
checks, at 4.5 % word errors; all 124 are at 7.5 %, as before. So a silver
that passes is nearer 4 to 5 % than 2.6 %: better than unfiltered, not near
gold. Whether such silvers help or hurt is a question for training, with and
without them, on the dev day.

**A dispatch that ends at the box area passes too** (Frank, 2026-12-15). Of 308 clear
gold labels, 179 would have failed these checks themselves, most of them on the time: the
dispatcher had left it out. Measured on the Pi that day on the 70 corrected calls whose
draft had failed the time check alone, each merged again so that the gold was not made
from the draft being scored:

| fresh drafts | calls | word errors (95 %) | exactly right |
|---|---|---|---|
| all | 70 | 4.6 % (3.3 to 5.9) | 31 |
| end at the box area, fail nothing else | 28 | 3.2 % (1.7 to 4.8) | 14 |
| end elsewhere, fail nothing else | 22 | 3.0 % (1.1 to 5.2) | 15 |

- 3.2 % is inside the 4 to 5 % accepted above. The calls include held-out days; nothing
  else was chosen from them.
- The last group stays out. Its errors are no worse, but several are dispatches cut off
  part-way, where nothing shows that the end was heard.
- A draft ending like "box area 26 dash 1" stays out too. In several of these calls Frank
  heard one number and no dash, so the dash is often the machine's own.
- **The prompt is not the limit.** Off the test days, 159 of the 239 gold words the drafts
  lost were in no engine's transcript (195 calls).

**A prompt variant was tried and dropped** (2026-12-13, the 124 calls): a rule to
take the reading two or more engines share, with the engines unnamed and in
shuffled order. 8.2 % word errors against 7.5 % for the current prompt; per
call 20 better, 28 worse, 76 the same. **Two fresh merges agreeing** is a weak
further signal: among drafts passing the checks, 3.7 % where a second merge
agrees (17 calls) and 5.2 % where it differs (22). Not worth a second request
per call on that evidence.

## Alternatives considered

- **More off-the-shelf testing:** ended. The best is 62 % of units, far
  from 99 %.
- **Fine-tuning Whisper `large-v3-turbo`,** the best untrained engine: much
  larger and slower to train, with no published recipe for P25 audio. It is
  the fallback if Qwen stalls.
- **LoRA instead of full decoder fine-tuning:** kept in reserve, if a small
  gold set overfits.
- **Contextual biasing without training:** measured as a baseline
  (decision 1), not chosen. It cannot reach the encoder's mishearings.
- **Volunteers at the stations labeling:** later, by its own ADR (access,
  consent, patient privacy).

## Sources

1. https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md
   (`qwen3_asr_sft.py`, Apache-2.0), read 2026-12-04
2. https://huggingface.co/AuggieActual/qwen3-asr-p25-0.6B, the model card
   at the revision pinned in `infra/aws/versions.env`, read 2026-12-04
3. https://arxiv.org/abs/2601.21337 (Qwen3-ASR technical report)
4. ADR 0001 (AWS dispatch round), ADR 0007, ADR 0008
