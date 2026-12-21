# ADR 0016 — What the first session showed, and what it leaves to research

Status: PROPOSED 2026-12-19. Frank asked for it that morning, after run `mcfrs-asr-4`: "be sure
all this is documented in a new ADR for deeper research." It decides little. It records what
was measured, what Frank decided on the day, and the questions the session opened, each with
the cheapest experiment that would settle it. It adds to ADR 0015 (section 4 and "The word
given") and changes none of its decisions.

The session's own account, with every number, is `docs/first-session-2026-12-19.md`. Nothing
here is a transcript or audio.

## Context

ADR 0015 section 4 plans a run, `mcfrs-asr-3`, whose steps had never been on a GPU. A short
session, `mcfrs-asr-4`, was made to show what only a GPU can show and to measure whether
Qwen/Qwen3-ASR-1.7B fits the card (arm M2). It ran on 2026-12-19 on one `g6e.xlarge` for 49
minutes, about $1.51.

It answered three questions cleanly, failed one gate for a reason that is read but not
proven, and showed that M2 as written cannot run on this card.

## What was measured

Each line says what it rests on. "Reading" marks an inference.

- **F1. One model served twice gives the same bytes.** 0 of 144 dev calls differ between
  `b0-1` and `b0-2`. *Rests on:* one card, one session, one model.
- **F2. Keeping token scores changes no transcript.** 0 of 144 differ between `b0-1` and
  `b0-plain`; every transcript of the first has its score file.
- **F3. The untrained model has no way to write nothing.** It wrote one and the same
  sentence, word for word, on all 12 generated clips (silence, quiet hiss, hiss, hum; 2, 8
  and 30 s) and on all 11 dev calls a person marked as without speech. That sentence is the
  one ADR 0014 describes.
- **F4. The untrained model on the dev gold of the day:** word errors 23.6 % (21.4 to 25.8)
  on 114 fully heard calls; unit precision 90.3 %, unit coverage 65.8 %; box area right on
  44 of 104. By day: 21.6 %, 20.4 %, and 37.4 % on 2026-12-15, which has 18 gold calls.
- **F5. Qwen/Qwen3-ASR-1.7B passes its gate at no batch,** float32, nothing frozen,
  2,038,052,480 parameters, on a card of 44.4 GB:

  | Batch | After the first optimizer step | Peak | |
  |---|---|---|---|
  | 8 | 38.0 GB | 43.0 GB, then out of memory at step 2 of 3 | |
  | 4 | 38.0 GB | 39.3 GB over three steps | runs; over the gate's limit of 35.6 GB |
  | 2 | 38.0 GB | 38.0 GB over three steps | runs; over the limit |

  The ten-call overfit passed at batch 4 and 2: the model learns.
- **F6. The reference gates failed on the padding check,** on one row of three: a long call
  without speech whose label is 4 tokens. Its mean loss was 1.443 alone and 1.506 in the
  batch, tolerance 0.043. The other two gates passed (29.3 GB peak; ten calls learned).
  - The row is the longest of the three, so in that batch it is not padded.
  - The two rows that are padded agree within 0.008, as in the three sessions before.
  - Every row supervises exactly its label's tokens; no row starts with padding.
  - The same three rows passed on the 1.7B model (5.046 against 5.037).
  - *Reading:* a mean over 4 tokens moves with bfloat16 arithmetic alone by more than the
    tolerance allows. *Not shown:* that nothing else is at work.
- **F7. Running out of memory ends as a failed gate with its numbers,** not a crash. The
  change of 2026-12-18 holds on the real library.
- **F8. Serving is mostly not transcribing.** A run of 144 calls took 4.1 to 4.7 minutes; the
  GPU was busy in 51 % of samples, 14 % on average.
- **F9. A first launch was refused for capacity** at 09:51 on a Saturday; the same command
  a minute later was accepted.

## Decided on the day (Frank)

1. **Going on after the failed gate was right.** The driver stopped at `gates-ref`, as built.
   The other seven steps train nothing, so Claude ran them on the same instance under the
   same cap, without asking first, and said so at once. Frank: "Good work on continuing the
   session."
   - *Proposed as the rule:* a gate guards training. When one fails, the steps that train
     stop; steps that train nothing may go on, on the instance already approved and inside
     its cap, and are reported at once. A new launch, a longer cap or a step that trains
     still needs Frank's word.
   - *Not decided:* whether the driver should do this by itself. Today a plan's first step
     cannot be optional, so a gate placed first stops everything.
2. **The padding check is fixed** so that it judges rows with enough label tokens and names
   the ones it passes over (`fix/padding-check-few-tokens`). This follows the reading of F6;
   question Q1 is the test of that reading.
3. **S3 has two arms,** and the first session's run is `mcfrs-asr-4` (ADR 0015, "The word
   given").

## M2: what the options are

M2 asks whether a larger base model is worth it. By the rule of 2026-12-18 it is left out
when no gate passes; Frank asked whether a bigger card is the answer.

| | Route | Recipe | What it needs | What it costs in meaning |
|---|---|---|---|---|
| A | Batch 4, accumulation 2, this card | float32; 8 lines a step | the gate's margin waived for this arm: 39.3 GB of 44.4 over three steps | accumulation is one more difference from A0. One more A0 run at batch 4 and accumulation 2 shows what it alone does |
| B | bfloat16 weights, batch 8, this card | the fixed part about halves | nothing new | precision is one more difference. On 2026-12-14 the precisions could not be told apart on 85 calls |
| C | A bigger card, batch 8 | untouched | see below | the card is one more difference, and a real one: see below |
| D | No M2 | | | the base-model question stays open |

- **Bigger single cards AWS offers in us-east-1** (asked of the EC2 API on 2026-12-19):
  `g7e.2xlarge`, one RTX PRO 6000 of 96 GB, in three zones; `p5.4xlarge`, one H100 of 80 GB,
  in six. On-demand prices, from third-party listings and not checked against AWS's own
  price list: about $3.36 and $6.88 an hour, against $1.86 for `g6e.xlarge` (E3, E4).
- **What a bigger card needs first:**
  - the launch policy allows `g6.xlarge`, `g6e.xlarge` and `g6f.2xlarge` only
    (`infra/aws/bakeoff-policy.json`): a new type is Frank's to add;
  - `bakeoff/aws.py` knows no such machine;
  - the kept image has never run on either card, and a 2025 card may want a newer driver;
  - the account's quota fits both (64 vCPUs of G, 16 of P; `p5.4xlarge` is exactly 16).
- **A bigger card does not make M2 comparable by itself.** On 2026-12-15 the same model
  transcribed 17 of 49 calls differently on an L40S than on an L4. An M2 trained and served
  on another card must be read against an A0 trained and served on that card, or the whole
  run moves there.
- **Batch 8's peak is not known.** It was 43.0 GB when it ran out at the second step. On 96
  GB the gate's limit would be about 76 GB.
- **Claude's recommendation:** A with its control. It keeps the card, costs two short runs,
  and answers the question M2 was written for. C is the route if the answer is close enough
  that the departure could matter; then the whole of stage 1 belongs on that card.
- **Decided (Frank, 2026-12-19): route A with its control.** He asked what a bigger card
  costs and whether it is wasted on the smaller models. In dollars little: about $12 for
  the whole run on `g7e.2xlarge` against $6.50, or about $4 for M2 alone with its controls.
  For the 0.6B models it is mostly wasted: they peak at 29.3 GB of 44.4, and the GPU was
  busy in half the samples of this session. So M2 trains at batch 4 with accumulation 2,
  its gate allows nine tenths of the card, and A1, the reference trained the same way, joins
  stage 1 (ADR 0015 section 4 and "The word given"; `recipe_plan.py`, `M2_BATCH`,
  `M2_ACCUM`, `M2_MEMORY_SHARE`, `CONTROL`).

## Questions for research

Each: why it matters, what is known, the cheapest test.

- **Q1. Is the padding check's failure arithmetic and nothing else?** (F6)
  - *Why:* section 4's run stops on this gate, and the fix removes such rows from judgment.
  - *Test:* on a GPU, the 4-token row alone twice, and alone against the batch, once with
    bfloat16 arithmetic and once in float32. If float32 makes the difference vanish and two
    runs alone differ as much as alone against the batch, it is arithmetic. A minute of GPU,
    at the start of the next session.
  - *Also:* whether the tolerance should know how many tokens it averages, in place of a
    floor on the tokens.
- **Q2. Where do the 38 GB go?** (F5) Sixteen bytes a parameter are 32.6 GB; 5.4 GB more are
  in use after the first optimizer step.
  - *Why:* it decides whether any setting of the optimizer brings batch 4 under the limit.
  - *Test:* the memory gate with the allocator's summary after each phase; the optimizer's
    per-tensor and fused paths; whether the evaluation pass adds to the peak.
- **Q3. Does accumulation change what M2 measures?** Route A is decided; A1 is the test. If
  A1 is as good as A0, accumulation is not what M2 measures. If it is not, M2 is read
  against A1 alone, and the bigger card of route C is the way to the recipe as written.
- **Q4. How far does "the same bytes" reach?** (F1)
  - Within a session on one card: yes. Across sessions: `b0-3` of section 4's stage 2.
    Across cards: no (2026-12-15).
  - *Open:* whether a trained checkpoint served twice is also the same bytes (expected, not
    shown), and whether two trainings with one seed are. If serving adds nothing, the
    differences between seeds are training alone, which is what section 4's three seeds of
    A0 measure.
- **Q5. What makes a model write nothing?** (F3; ADR 0014; ADR 0015 R2 and F16)
  - *Known:* the untrained model writes its one sentence on silence itself.
  - *In section 4 already:* S4 (the language not forced), L3 (the short empties kept), the
    no-speech and noise probes on every arm.
  - *Not in it:* a rule in front of the model, such as signal energy or a voice detector,
    as the baseline a trained model has to beat. A clip of digital silence needs no model.
- **Q6. What is a gate's right limit?** (F5) Four fifths of the card was set after
  2026-12-14, when one step fitted and the third did not. A model whose fixed part is above
  that share cannot pass whatever the batch.
  - *Test:* the peak over more steps, and over the longest batches of a real epoch, against
    the peak the gate measures. If the gate's three steps on the longest calls bound the
    run's peak, the limit can be the card less a stated margin.
- **Q7. What should a gate stop?** (decision 1) A plan where the gate is one step among
  others, and steps say which gate they need, would let the driver do by rule what was done
  by hand. `train-run.sh` has `--needs` and `--optional`; its first step cannot be optional.
- **Q8. Why is 2026-12-15 at 37.4 %?** (F4) 18 calls are too few to say. The day's random
  draw is owed (ADR 0015 actions 2 and 8); until then a score by day is not a finding.
- **Q9. How much of a serving step is the model's load?** (F8) The plan guesses half a
  minute of 4.3. If the load dominates, stage 0 is cheaper served by one process for several
  corpora than by a step each.
- **Q10. How often does S3's first arm give a call any words?** (ADR 0015, "The word
  given") On dev gold the untrained model's first transcript names a box area on 61 of 104
  calls that have one. The share that then names one station through the county's list is
  not counted yet; it needs no GPU.

- **Q11. Does gold corrected from a draft favor the family of the engine that drafted it?**
  Frank dropped the blind check on 2026-12-19 (ADR 0015, "The word given"): the lean is
  plain, and a person typing cold is not the better reference.
  - *Why it still matters:* one of the three engines whose merge drafts the held-out calls
    is qwen3-asr-p25-0.6B, the start of every arm but M1 and M2. If gold keeps that
    engine's wording where the audio leaves a choice, those arms get an edge that is not
    theirs.
  - *Tests that cost none of Frank's time:* score each arm on the held-out calls by how
    much of the gold's wording the drafting engine's own transcript already had; or draft a
    share of a new held-out day from the other two engines alone and compare arms across
    the two shares.

## Consequences

- Section 4's run cannot start until the padding check passes on the reference model: the
  fixed check has to run on a GPU first, as the run's own first step.
- M2 is in the plan by route A. Stage 1 is ten runs; with both arms of S3 and invented call
  counts the plan is 39 steps, about 217 minutes and $6.74.
- The estimate for a rung of the ladder was three times too high; the serving guesses held.

## Alternatives considered

- **Leave the instance idle after the failed gate,** as the driver left it. About $2.50 for
  nothing, and a second launch to learn the rest.
- **Loosen the padding tolerance** until the row passed. It would hide a real difference on
  a row with many tokens, which is what the check is for.
- **Decide M2 here.** It is Frank's, and Q2 and Q3 are cheap.

## Evidence

- **E1.** `docs/first-session-2026-12-19.md`; the run's folder on the Pi,
  `corpus/label/train-runs/mcfrs-asr-4/` (`gates-ref.failed`, `gates-m2-b{8,4,2}.failed`,
  `b0-1`, `b0-2`, `b0-plain`, `probe-noise-b0`, `b0.json`).
- **E2.** Counts on the Pi, 2026-12-19, printed as counts only: one distinct text on the 12
  noise clips and on the 11 dev calls without speech.
- **E3.** `aws ec2 describe-instance-types` and `describe-instance-type-offerings`,
  us-east-1, 2026-12-19; `aws service-quotas list-service-quotas`.
- **E4.** Prices, third-party listings read 2026-12-19, not checked against AWS:
  <https://instances.vantage.sh/aws/ec2/g7e.2xlarge>,
  <https://instances.vantage.sh/aws/ec2/p5.4xlarge>; the cards:
  <https://aws.amazon.com/blogs/aws/announcing-amazon-ec2-g7e-instances-accelerated-by-nvidia-rtx-pro-6000-blackwell-server-edition-gpus>,
  <https://aws.amazon.com/about-aws/whats-new/2025/08/amazon-p5-single-gpu-instances-now-available>.
- **E5.** `docs/rehearsal-2026-12-14.md` (float32 ran out at the third step; the precisions
  not told apart), `docs/rehearsal-2026-12-15.md` (17 of 49 calls differ across cards; 27.5
  GB peak for the 0.6B model).

## Taken up since, 2026-12-21

ADR 0017 prepared section 4's run as an exploratory screen. What of this ADR it answers, changes
or leaves, by its own numbers:

- **Consequences, the plan's size:** 42 steps and about 350 minutes, not 39 and 217: the builds
  score 281 dev calls where the figure here was made with invented counts, two label arms and
  a second serving of the trained reference joined, and stage 0 is 133 minutes by its steps.
- **Q4,** whether a trained checkpoint served twice gives the same bytes: `a0-s1`'s checkpoint is
  served a second time right after it is trained (`a0-s1-again`). Whether two trainings with
  one seed are the same is still not asked.
- **Q7,** what a gate should stop: unchanged. The reference gate is still the first step and
  stops the session; decision 1's rule for going on by hand stands. New in that step: the
  launcher's two tests run on the instance before any gate.
- **Q1,** whether the padding check's failure was arithmetic alone: not in that session. The
  fixed check runs there for the first time on a GPU, as the gate.
- **Q2, Q3, Q5, Q6, Q8 to Q11:** as they stood. Q3 is read from A1 in that session; Q8 can be
  read once the dev days' top-up, done on 2026-12-21, is scored by three-hour bin.
- **New since:** how much compute a result costs, by arm. ADR 0017, "Amended 2026-12-21,
  night", keeps the checkpoints and the clock for it and says what a mid-schedule checkpoint
  can and cannot show.
