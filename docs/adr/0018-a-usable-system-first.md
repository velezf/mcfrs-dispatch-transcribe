# ADR 0018 — A usable system first: the objective changes, the A0 recipe is the baseline

Status: PROPOSED 2026-12-23, with Frank's answers of 2026-12-25 to its five open points. The
decision is Frank's of 2026-12-22, quoted below; Claude wrote this record of it the next
morning for him to read. Nothing beyond his quoted words and those answers is decided here.
It changes the order of work that ADR 0015 (section 4), ADR 0016 and ADR 0017 set out, and
withdraws none of their results. Nothing here is a transcript or audio.

## Context

- **`mcfrs-asr-3` ran on 2026-12-22 as a screen** (ADR 0017): the reference recipe on three
  seeds, and eight arms on one seed each. The account is `docs/mcfrs-asr-3-2026-12-22.md`,
  the same as data `docs/results/mcfrs-asr-3.json`, and an independent review of both is
  `docs/review-mcfrs-asr-3-2026-12-22.md`. Neither names a model.
- **What the screen showed, in one line:** the reference recipe (A0) reaches 8.11 % word
  errors on the 225 full-length dev calls with speech (394 of 4,858, seed 1), its three seeds
  lie within 0.37 points, and no arm on one seed is clear of that by enough to adopt.
- **Frank, the same afternoon,** on what the screen had been for: "this was just an academic
  exercise to get us headed the right [training] direction and learn some."
- **His brief to the review session, 2026-12-22 at 16:29 Eastern,** changed the objective and
  asked for an engineering assessment with a roadmap. That document is
  `docs/production-roadmap-2026-12-22.md`. It is a proposal and decides nothing.

## Decision (Frank, 2026-12-22, in his words)

1. **The objective.** "We are changing the primary project objective from academic research
   and experimental characterization to developing a highly accurate, usable county-specific
   dispatch transcription system for my personal scanner project." And: "My objective is to
   have a reliable scanner transcription and incident dashboard system running as soon as
   practical."
2. **What is kept and what waits.** "Preserve all existing research artifacts and experimental
   results, but deprioritize publication, additional ablation studies and compute multiplier
   research."
3. **The baseline.** "Use the A0 reference recipe from mcfrs-asr-3 as our working baseline
   unless there is compelling evidence against it."
4. **What holds as before.** "Preserve the frozen test set, privacy constraints, existing AWS
   approval requirements and prohibition on cloud speech services."
5. **The claim.** "Do not represent the system as operationally validated."

## What this means for earlier decisions

Each of these is Claude's reading of the five points, for Frank to confirm or correct.

- **The recipe.** "The A0 reference recipe" is the reference recipe of ADR 0013 as
  `mcfrs-asr-3` ran it (ADR 0015 section 4, with ADR 0017's conditions). The next training
  run uses it unchanged on the corpus as it then stands. A departure needs evidence of the
  kind ADR 0013 and the screen ask for: more than one seed, and a difference clear of the
  seeds' spread.
- **The working checkpoint.** `a0-s1`'s checkpoint of step 300 was copied on 2026-12-22, on
  Frank's word, from `checkpoints/mcfrs-asr-3/` to `models/mcfrs-asr-3/a0-s1/checkpoint-300/`
  in the labels bucket, where nothing expires (ADR 0013, "Which weights are kept"). It is the
  checkpoint that serving and shadow trials use until a later run replaces it. That is not a
  choice among the three seeds, which the screen cannot tell apart: it was the first.
- **The research program** of ADR 0015 section 4 and ADR 0016 (confirming candidates on more
  seeds, further ablations, the questions about compute) is not scheduled. It is not
  withdrawn either: the results stand as recorded, and Frank said the same day that he is
  "still open to the new arms". An arm comes back when it promises practical accuracy, as one
  arm of a run that is being made anyway.
- **The test days** stay frozen and unread (ADR 0017, condition 6). A usable system does not
  need them opened; a claim of accuracy would.
- **What a result may be called.** Every number so far is from the four dev days, one
  annotator, references that are mostly corrected machine drafts. Output of the system is
  unverified until something verifies it, and no document, page or screen of this project
  calls it validated.
- **The product direction of ADR 0006** (an aid a county could run, on premises or in its own
  cloud account) is not touched by the brief; Frank confirmed on 2026-12-25 that it stands as
  the later goal. The first thing built is his own scanner and dashboard. Nothing built for it
  may break ADR 0006's rule on where audio and radio data may go, which is also the fourth
  point above.

## What it does not change

- No cloud speech service, ever (ADR 0001). Audio, radio IDs and control-channel data stay on
  compute the deployment controls (ADR 0006).
- Every launch on AWS needs Frank's word, with a cap and an estimate (ADR 0007). Every commit,
  merge and push needs his word.
- No audio and no transcript of a real call is committed.
- The Pi stays the scanner: inference does not compete with decoding on it.

## The five open points, and Frank's answers of 2026-12-25

1. **The collection stop holds.** ADR 0009 ends collecting for training on 2027-01-29, and
   that stays. Frank: around that date the work moves over to a production system. So the
   date is also the aim for the first running version of the usable system. That system
   transcribes live and needs audio after the date; what it keeps of that audio, and for how
   long, is to be set when it is designed (below, still open). Claude's reading: it is not
   the training archive, and ADR 0009's reason for the stop, that audio is not collected
   indefinitely, applies to it as well.
2. **The inference host is still to be specified** (roadmap, section 10: a small NVIDIA
   machine, a card in a desktop, or a trial on the GPU PC). Frank confirmed that the machine
   has no specification yet. Nothing is bought before one test shows the checkpoint running
   near real time on that kind of machine.
3. **Shadow transcription and the model's transcript in a label** (roadmap, sections 1, 4 and
   11). **Frank, 2026-12-23:** the working checkpoint transcribes inside the labeling session
   from update 12 on, its output kept beside the drafts; the plain merge of a new call never
   reads it; and the roadmap's second merge is followed as the reviewer set it out: a draft
   on a training day that has not passed its checks may be merged once more with the model's
   transcript beside the three engines', the route recorded with the label, never on a
   held-out day, and measured on gold before such drafts are trusted.
   **The measurement, read 2026-12-23** (`merge_trial`, 265 dev gold calls with words, 5,912
   words, each merge asked twice): the plain merge made 326 and 318 word errors (5.5 % and
   5.4 %), the merge with the model's transcript 346 and 355 (5.9 % and 6.0 %). Of the 143
   and 147 calls whose plain draft fails its checks, 34 and 38 pass with the model's
   transcript, and those drafts have 80 errors in 792 words and 95 in 903 (10.1 % and
   10.5 %), against 3.9 % and 3.4 % for plain drafts that pass. The rule stated before the
   numbers were read was that such drafts train only if they are no worse than passing plain
   drafts in both passes: they are about three times worse, so they do not train, and the
   second merge has not been run on the corpus. Two limits: the dev gold was corrected from
   plain drafts, which favors the plain merge, and this is one checkpoint (`a0-s1`).
   **As run:** labeling update 12 (2026-12-23) was the first with the checkpoint's pass, 2,746
   calls, all verified on the Pi (`docs/RESUME.md`, "Labeling update 12"). **Frank,
   2026-12-25,** on this state, the second merge not run for this checkpoint: agreed.
4. **The next training run.** Frank's first answer was that this is already written down.
   Where it is written is the roadmap's section 12, with the rule of its section 3.4; the
   roadmap is a proposal, and no ADR before this one states it. Asked whether that plan is
   the plan, **Frank confirmed it the same day.** `mcfrs-asr-5` is the recipe above,
   unchanged, on the corpus as it stands when the rule fires (half again as many train-ready
   hours as the last build had, or 300 train-ready short calls with words, whichever comes
   first), two seeds, the dev calls as before, the test days closed, and the launch on his
   word with a cap and an estimate. Two things in that section no longer hold as written:
   the data does not include drafts of the second merge (point 3), and the count that the
   rule reads is not written yet (the bucket census, roadmap section 3).
5. **ADR 0006's direction stands as the later goal.** Frank: yes, and this local prototype
   has to be in production first.

## Still open

- **The specification of the inference host,** and the one test before anything is bought
  (point 2).
- **What the running system keeps of the audio it transcribes,** and for how long (point 1).
- **The count that point 4's rule reads** is not written yet, so nothing can say today how
  far the corpus is from the next run.

## Alternatives

- **Go on with the research program first** (confirm the screen's candidates on more seeds,
  then build). It would cost GPU sessions and weeks for differences the screen puts inside
  the seeds' spread, and the review argues against it on the evidence. Frank's brief sets it
  aside.
- **Take a screened arm as the baseline.** No arm has more than one seed. The recipe that has
  three is the reference.
- **Wait for the test days before building anything.** The test days say how good a finished
  system is; they do not help build it, and opening them early would spend them.

## Evidence

- `docs/mcfrs-asr-3-2026-12-22.md` with its addendum, and `docs/results/mcfrs-asr-3.json`.
- `docs/review-mcfrs-asr-3-2026-12-22.md`, sections 9 and 11.
- `docs/production-roadmap-2026-12-22.md`: what was measured end to end on the dev days, and
  the plan in three columns. Its section 14 lists what does not change.
