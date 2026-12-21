# ADR 0015 — An independent review of the method, and a smaller bake-off that can answer its questions

Status: PROPOSED 2026-12-17, amended 2026-12-18 by a second reading, and on 2026-12-21 before the
run of section 4 ("Amended 2026-12-21, before the run"; ADR 0017 is the record of that decision
and of what was added to it the same day). Written by Claude at Frank's
request, as an outside reviewer rather than the engineer of ADRs 0009, 0013 and 0014. Nothing in
it is decided. Each item under "Follow-up actions to be taken" waits for Frank's word on its own;
"The word given, 2026-12-18" there says which have it.
Where an item would change an accepted ADR, it names the ADR and the item.

**Where the two readings disagreed, the second is what stands** (Frank, 2026-12-18). The text
below was changed in place; "What the second reading changed" lists every change.

## How this review was made

### The first reading, 2026-12-17

- **Read:**
  - ADRs 0001, 0005, 0009, 0010, 0013 and 0014, `docs/RESUME.md`, both rehearsal accounts and
    `docs/transcript-style.md`;
  - the code that carries the method: `bakeoff/dataset.py`, `wer.py`, `label_page.py`,
    `refs_page.py`, `serve.py` and `labels.py`; `mcfrs_transcribe/score.py`,
    `silver_checks.py`, `street_check.py` and `merge.py`; `infra/aws/train_qwen.py`,
    `train-job.sh`, `recipe_plan.py`, `rehearsal_gates.py` and `versions.env`.
- **Read at the source by three research streams.** Each stream was told to refute, not
  confirm, and each ended COMPLETED. None wrote to the repository.
  - *Upstream:* Qwen's fine-tuning script, the `qwen-asr` package, and the transformers,
    accelerate and torch code they run on, all at the pinned versions.
  - *Domain literature:* radio and air traffic control speech, entities, numbers, contextual
    biasing.
  - *Methods literature:* self-training, label noise, fine-tuning, precision of weights, the
    statistics of comparisons, selective prediction.

  The evidence register lists every source. Claude re-read the upstream code behind the
  findings in section 2 that rest on it, and checked every upstream issue cited, before
  relying on any of it.
- **Measured on 2026-12-17** on the Pi. These measurements use the stored transcripts of the
  rehearsals, on the dev days 2026-12-04 and 2026-12-09 only, and print aggregate counts only.
  They measure:
  - the paired noise between trained arms;
  - the share of word errors that are format alone.

  The scripts were piped over SSH and run against the Pi's checkout. Copies are kept, untracked,
  in `corpus/review-2026-12-17/` on the Mac.
- **Computed:** the sample sizes and power behind the 99 % bar, with exact binomial bounds
  (`scipy`; the same folder).

### The second reading, 2026-12-18

Another session of Claude, asked the same question a day later, with this ADR as part of what it
reviewed. It read the code first and this ADR after, so it is a second reading and a check of
the first, not a blind replication.

- **Read in full:** `docs/RESUME.md`; ADRs 0009, 0013, 0014 and this one;
  `mcfrs_transcribe/score.py` and `silver_checks.py`; `bakeoff/dataset.py`;
  `infra/aws/train_qwen.py` and `recipe_plan.py`. In part: `bakeoff/label_page.py` (the queue),
  `wer.py`, `serve.py`, `mcfrs_transcribe/merge.py`, `infra/aws/train-job.sh`,
  `docs/transcript-style.md`.
- **Not read:** ADRs 0001 to 0008 and 0010 to 0012, the two rehearsal accounts,
  `mcfrs_transcribe/match.py`.
- **Four research streams,** each read-only and each ended COMPLETED: the public project page;
  Qwen's code at the pinned versions, asked neutral questions; radio, air traffic control and
  adaptation literature; labels, statistics and selective prediction literature. Claude checked
  the upstream stream's key quotes in its clone, and had six citations that are new here fetched
  a second time. A source marked *stream* was opened by a stream and not by Claude.
- **Measured 2026-12-18, 07:10 to 07:30 Eastern,** on the Pi, over SSH, with scripts that print
  counts only and write nothing (E58 to E60). They read dev and training days only. The 993
  clips on test days were never opened. Copies are kept, untracked, in
  `corpus/review-2026-12-18/` on the Mac.
- **Computed:** E61, exact binomial arithmetic in plain Python, the same folder.

### Both readings

- **Not done:**
  - No test-day label, transcript, prediction, or count derived from them was read, beyond the
    gold count per day that `infra/status.sh` prints.
  - No audio, transcript or radio ID went to any outside service.
  - Nothing was launched or trained.
- **How sure each statement is:**
  - **[verified]**: read in code or at a primary source, or measured here;
  - **[inference]**: reasoned from verified facts;
  - **[hypothesis]**: needs an experiment.
- **Numbering.** F, H and E are the first reading's findings, hypotheses and evidence. R and G
  are the second reading's findings and hypotheses, in the order they were made; E58 onward is
  its evidence.

### What the second reading changed

**Confirmed, by measurement or a separate reading of the source:** F1's re-scoring (E58); the
power table of section 5, to the digit (E61); F18, F19, F20 and F21 (E63); F7, F8, F10 to F13
and F17 by reading the same code.

**Corrected in place:**

1. **Executive finding 6 (the first reading's finding 4):** "the gain is text-side" rested on
   arms that were not paired (frozen arms on two days and 699 training calls, the unfrozen arm on
   one day and 1,059). What is shown is that word errors halve with the encoder and projector
   frozen.
2. **F15:** "98.0 %, not 99 %" was read from 50 right of 51. That count's 95 % interval is
   89.6 % to 99.95 %.
3. **F18:** pinning `attn_implementation` does not apply the encoder's windows, and for
   qwen3-asr-p25-0.6B the mismatch probably runs the other way. The windows matter for the stock
   models.
4. **Section 5:** the clustering of units within a call was called small. At today's test size it
   decides whether units can be shown at all (R3).
5. **Section 5 and old decision 8:** an abstention signal cannot be chosen on the dev days,
   which hold five wrong units (R5). It is chosen on mined errors (G3).
6. **Section 4:** the day-slope arms (A5, A6), the frozen arm (A8), weight averaging (S6) and the
   equal-size draft arm (A3) are out; gold only (L1) and a run without the short empties (L3)
   are in; single-seed arms are compared within seed; "as good as" has a margin of 1.0 point.
7. **The bar** (old decision 11): two of its four fields are the wrong targets, and the address
   is missing (R3).
8. **Section 7:** the working title, the hypotheses and the venues.

**Added:** findings R1 to R7 and R9 to R11; hypotheses G1 to G10; follow-up actions 1 to 12.
Lines were also added to F1, F2, F4, F8 to F12, F16, F17 and F21, each marked with its date or
"second reading", and the tests under H1 to H5 and H8 to H11 now name the arms of section 4.

**Renumbered:**

- The first reading's sixteen decisions; the table under "Follow-up actions to be taken" says
  where each went.
- Its five executive findings, which are now findings 5, 3, 2, 6 and 7 of section 1, in that
  order.

## Context

- **Where things stand** (`infra/status.sh`, 2026-12-18 07:07 Eastern):
  - gold is train 239, dev 144, test 254;
  - there are four dev days, three of them with gold (2026-12-04: 70, 2026-12-09: 56,
    2026-12-15: 18; 2026-12-18 has no calls yet), and three test days (`config/splits.json`);
  - nothing is alive on AWS.
- **What has been shown** (ADR 0013, "As run 2026-12-14" and "As run 2026-12-15"): every trained
  arm halves the starting model's word errors on the dev days (about 19 % to 9 %) and lifts unit
  coverage from about 60 % to 95 % or more. Each arm ran one seed, on two dev days and 85 calls.
- **What was planned next:** run `mcfrs-asr-3`, the bake-off of training recipes, about
  2026-12-19 (`infra/aws/recipe_plan.py`):
  - eight arms: the reference, and seven departures that each change one thing;
  - three seeds;
  - three folds of one held-out day each;
  - about 9.6 hours and $18, by ADR 0013's estimate.
- **What the project is for** (ADR 0009 decision 2): 99 % precision on the units, call type,
  talkgroup and time the system reports after matching. A call it cannot vouch for is flagged,
  not guessed. A second aim is a method another county could repeat with its own data.

## 1. Executive assessment: the seven findings that matter most

1. **The held-out gold is not a sample of the held-out days. It is the first three hours of each
   half-shift.** [verified measurement]
   - 136 of the 144 dev gold calls (94 %) fall between 07:00 and 10:00 or between 19:00 and
     22:00. Those two windows hold 26 % of the dev days' calls (R1).
   - From 16:00 to 19:00, the busiest three hours, there is no gold call. From 22:00 to 07:00
     there is one.
   - The cause is the correction queue, which serves each day's calls oldest first. The same
     code serves the test days.
   - So every held-out number the project has describes two windows and the few dispatchers who
     worked them. No interval covers that, because it is not chance.
2. **The reference is not independent of the systems it scores, and it moves.** [verified; the
   size of the bias is a hypothesis]
   - Held-out gold is corrected from drafts that contain the starting model's reading (F11).
   - The correction page puts the county list's notes beside held-out drafts (F12).
   - Gold is re-heard when it disagrees with a list, never when it agrees (F12).
   - ADR 0013 decision 13 would let a trained model draft the test days (F13).
   - The same stored transcripts scored 18.6 % on 2026-12-14 and 19.9 % now, because the dev
     gold changed in between.
   - In machine translation, a reference post-edited from one system's output ranks that system
     first, even when it is the worst one (E29). In speech recognition, one system scored 13.3 %
     against references corrected from its own output and 18.7 % against references written from
     scratch (R10).
   - The one measurement that sizes all this is the blind check of ADR 0013 decision 2, and it
     has not been run.
3. **The 99 % bar cannot be shown on the test set as it stands, it names the wrong fields, and
   "about 300 decisions" is the best case, not a plan.** [verified computation and measurement]
   - ADR 0013's arithmetic is right as a threshold: 299 reported decisions with no error give a
     one-sided 95 % lower bound of 99 %.
   - But a system that truly runs at 99.5 % passes such a test 22 % of the time. 80 % power needs
     about 1,950 decisions per field at 99.5 %, and 920 at 99.7 %.
   - If a call's units fail together, today's test days cannot show 99 % for units even with no
     error (R3).
   - Time needs no model: 59 of 61 gold times on dev are within 2 minutes of the recorder's
     clock. A talkgroup is assigned in about 1 call in 75, so its minimum test needs 22,425
     calls. Call type cannot pass on 254 test calls.
   - The address, the product's third output, is not in the bar. 45 % of the street mentions on
     dev name a street that no training label contains.
   - The bar is after matching, and no field-level gold exists yet (F10).
4. **The training set teaches that a short recording is a silent one.** [verified; the effect on
   the model is a hypothesis]
   - Every training call under 8 seconds has an empty target (198 of 198). Of the calls of 8
     seconds or more, 1,569 of 1,581 have text (R2).
   - Length alone tells the two apart 99 % of the time, and the model sees length.
   - About 1 dispatch in 8 is read in pieces shorter than 8 seconds, and the fireground
     talkgroups are mostly short. No held-out measure would notice a model that goes quiet on
     them.
5. **The bake-off as planned cannot see the differences it is looking for, and the run that
   should replace it is small.** [verified measurement; inference about the outcome]
   - Measured here (F1), two trained arms that differ in one setting differ by 0.1 to 0.7 points
     of word errors. The standard error of that paired difference is 0.3 to 0.7 points on two dev
     days. The smallest difference the bake-off can find four times in five is about 1 to 1.4
     points.
   - The arms that ADRs 0009 and 0013 already require are not in `recipe_plan.py` (F2): the stock
     starting model trained on the same data, the context-word baseline, gold against silver.
   - Collecting is free and stops by itself on 2027-01-29, and a run costs about a dollar. So
     "does more data help" and "which precision, rate or step count" change no decision now.
   - Section 4 is nine runs and about $5. Most of what decides the project is listening, not GPU
     time: where the next 150 corrections go (R1, R4), the blind check, the short-speech probe.
6. **The gain is in the words, not the house style. On what the dev days can see, units are
   close to solved, and nothing there can choose an abstention signal.** [verified measurement;
   inference]
   - **It is not the format.** Format alone (unit type words against their prefix, phonetic
     letters, leading zeros) is under 2 % of every system's word errors (E2). How the box area is
     written is a further 8 % or so of the trained arms' errors (R6).
   - **Much of it can be had on the text side.** With the audio encoder and its projector frozen,
     word errors still halve. Whether unfreezing adds anything is not shown: the frozen and
     unfrozen arms ran on different days and training sets.
   - **Units:** three trained arms made 1, 3 and 1 wrong units in 122 to 126. Four of those five
     are on the roster, so a roster check passes them. Requiring that an untrained engine also
     wrote the unit halves coverage, from 95 % to 51 %. 98 % of the unit mentions on dev are
     units the training labels contain (R5).
   - **So:** cheaper routes to the same gain, such as context words, are untested competitors
     (H1); a model that has learned the county's habits makes plausible, roster-valid mistakes
     that every later check passes; and five errors cannot rank detectors. The project needs a
     few hundred real errors with the truth beside them (G3).
   - The checks admit complete, typical dispatches, and about two thirds of the remaining errors
     are shared by every engine (F14, F15).
7. **The training code is sound where ADR 0013 looked, and off its design where it did not.**
   [verified in code, twice; size of the effect a hypothesis]
   - Under the attention that is installed, the audio encoder's 8-second attention windows are
     never applied, so every call in the corpus (8 s or longer) is encoded with full attention
     (F18). For qwen3-asr-p25-0.6B that is probably the condition it was last trained in; for the
     stock models it is not.
   - `--freeze audio` freezes the projector with the encoder (F20).
   - `--accum` above 1 multiplies the loss (F19).
   - All three are public upstream issues, as is the padding bug ADR 0013 found by reading the
     code (E8).
   - The published fine-tune whose learning-rate result ADR 0013 leaned on was trained with the
     padding bug, a 32-fold loss and bfloat16 weights, so that result is confounded (F23).

## 2. Critical findings

Each finding says what, where, how sure, what follows, and what would put it right. The
remedies are proposals; what they need is under "Follow-up actions to be taken".

### The experiment

**F1. The planned bake-off is under-powered for its departures.** [verified measurement;
inference]

- `infra/aws/recipe_plan.py:25-36` defines:
  - the reference;
  - seven departures: frozen, bfloat16, rate 5e-6, 150 and 600 steps, half and a quarter of the
    calls;
  - three seeds;
  - a fold per held-out day.
- **Measured 2026-12-17** (E1). The stored transcripts of run `mcfrs-asr-1` were re-scored with
  today's gold, on the 71 fully heard gold calls (1,687 words) of 2026-12-04 and 2026-12-09.
  - The four trained arms score 9.2 % to 9.8 % word errors.
  - Paired by call (bootstrap within day, 4,000 resamples), the six differences between them lie
    between -0.2 and +0.7 points. Each has a standard error of 0.3 to 0.7, and every interval
    contains 0.
  - The same weights served on two card types differ by 0.3 points (standard error 0.36) on 920
    words.
  - **Reproduced 2026-12-18** (E58): against that morning's gold the starting model is at 19.9 %
    and the trained arms at 9.2 % to 9.7 %; by day, the arms are at 10.0 % to 10.2 % on 2026-12-04
    and 8.2 % to 9.0 % on 2026-12-09. The standard errors were not derived again.
- **What the bake-off will score:** the dev days' gold, 144 calls now, about 3,000 to 3,500 fully
  heard words by 2026-12-19.
  - Standard errors shrink with the square root of the words: to about 0.35 to 0.5 points.
  - So a difference must be about 1 to 1.4 points (2.8 standard errors) to be found four times
    in five.
  - Three seeds narrow the seed part, not the calls part. Seed variance on small fine-tuning sets
    is large and partly unpredictable (E37).
- **So:** departures that change precision, rate, batch or steps by small amounts are expected to
  "tie".
  - Under ADR 0013's rule a tie keeps the reference. That is harmless, but it will read as
    "equivalent", which it is not (F3).
  - The money is small ($18). The real cost is a week's attention on answers the data cannot
    give, with the questions in F2 left unasked.

**F2. Arms required by accepted ADRs are missing from the plan.** [verified]

- **ADR 0009 decision 1** requires two baselines "on the same test set":
  - stock `Qwen/Qwen3-ASR-0.6B` trained on the same data;
  - qwen3-asr-p25-0.6B untrained, with the roster as context words.

  Neither is in `recipe_plan.py`.
  - The first cannot run without a change: `infra/aws/train-job.sh:79` fixes the starting model
    (`START_MODEL`).
  - The second needs an option in `bakeoff/serve.py` that does not exist
    (`docs/RESUME.md:122-123`).
- **ADR 0013 decision 11** says "The first comparison is gold only, against gold and checked
  silvers, at the same steps", and adds a gold-to-silver ratio arm (1 to 1, 3 to 1). Neither is
  in the plan, though `bakeoff/dataset.py` already has the options (`silver=False`,
  `gold_repeat`). Gold only is arm L1 of section 4.
- **These are the arms whose answers change what the project does next:**
  - what to train from;
  - whether the silver pipeline earns its keep;
  - whether training is needed for the gain at all.

**F3. "A tie keeps the reference" is not a test of equivalence, and seven comparisons at once
inflate false wins.** [verified text; inference]

- ADR 0013, "Decided 2026-12-14", item 3: a departure is adopted when it beats the reference "by
  more than the interval", and a tie keeps the reference. No margin is named for "as good as".
- Seven departures, each read from a 95 % interval on the winning side, give about a 16 % chance
  (1 - 0.975^7) that at least one "wins" when none truly differs.
- **Equivalence needs a stated margin and both bounds inside it** (two one-sided tests, E41).
  - At an interval half-width near 1 point, no margin under 1 point can be shown this round.
  - Under-powered comparisons are common and mislead in both directions (E42).

**F4. The data arms measure "more of the same", and confound variety with passes.** [verified;
inference]

- **They draw calls, not days.** `bakeoff/dataset.py:159-169` (`share_of`) draws calls at random
  within each tier. The quarter and half arms therefore hold the same shift days, crews and
  incidents as the whole.
- **That answers a different question.** ADR 0013 ("Added 2026-12-15", item 4) says this
  understates January. The problem is larger: collecting longer buys new days, crews, incidents
  and addresses, which random calls from the same days cannot show.
- **The pass count differs.** At a fixed 300 steps of 8, the whole (about 1,800 calls now) is seen
  about 1.3 times and the quarter about 5 times.
  - A worse quarter may be overfitting rather than short of variety.
  - That steepens the slope and favours "keep collecting".
  - In air traffic control, data from one airport did not generalize well to other airports
    (E52). Variety between sources is what matters, not volume within one.
- **Neither kind of data arm is in section 4.** Collecting is automatic and ends on 2027-01-29,
  and a run takes 28 minutes, so the final model can be trained again in January. The slope
  changes no decision now.

**F5. Leave-one-day-out triples the cost of a comparison without adding to what it can tell.**
[verified; inference]

- `recipe_plan.py` trains every arm once per fold day. For ranking recipes, one build that holds
  all dev days out scores the same calls with one training run per arm.
- What is lost is the dev days' gold from training: 144 of about 1,800 training calls. That bears
  on the final model, not on the ranking.
- Leave-one-day-out earns its cost for the final model's estimate, not for screening.

**F6. The final model's step count is undefined.** [verified text]

- ADR 0013 ("Added 2026-12-15", item 7): the bake-off picks a recipe, then "the chosen recipe on
  every training and dev day".
- A 300-step recipe chosen at about 1,800 calls means a different number of passes at 2,000
  calls, or at January's 3,000 to 3,500.
- The linear schedule decays to zero at the last step (E7). So step 150 of a 300-step run is not
  a 150-step run, and step counts cannot be read across schedules.
- Steps should be stated as passes over the data, or the scaling rule fixed before the run.

### The measures

**F7. Word error rate, the ranking measure, under-counts the errors that matter most.** [verified]

- **How it happens** (`bakeoff/wer.py:158-161`): punctuation is removed, then runs of numbers are
  joined.
  - "708, 7 Alpha 1" scores as the token "7087".
  - A box area followed by its time scores as one eight-digit token.
  - So one wrong digit costs one error where a field was wrong, and two wrong fields in a run
    still cost one.
- **Why it matters now:** this was found and left in ADR 0013 ("Found, not changed") when word
  errors were a secondary measure. Since "Decision 3 as applied to a sweep", they rank the arms.
- **Others report the same.** Entity errors run two to three times the word error rate in
  published benchmarks (E54). Normalisation choices move rankings (E12).
- **The fix:** the scorer's own field reading already cuts at punctuation first
  (`mcfrs_transcribe/score.py:107-110`). The word error rate needs the same cut before the
  bake-off, with older runs re-scored, so comparisons stay within one normalisation.

**F8. Unit precision leaves out exactly the calls where mistakes are likeliest.** [verified]

- `mcfrs_transcribe/score.py:161-166`: on a gold call with the marker or marked unsure, a unit
  the system names and the gold lacks is "unjudged", counted in neither precision nor coverage.
- Partly heard calls are where a model is most tempted to guess.
- Precision should be reported twice: with unjudged units left out (as now), and with them
  counted wrong, as a lower bound.
- **Measured 2026-12-18** (E58): 31 of the 199 gold units on the dev days are on partly heard
  calls, and each trained arm of the rehearsal has 1 or 2 unjudged units.

**F9. The intervals are about these calls on these days, not about other days.** [verified;
inference]

- `score.py:200-207` resamples calls within each shift day.
- **For paired comparisons this is defensible.** Two systems are scored on the same calls, so day
  effects largely cancel. The paired standard error is about a third of a single system's (E38).
- **For an absolute claim ("99 %", or "9 % word errors") it is not.**
  - The same system scored 4.8 % on one day and 9.3 % on another (ADR 0013, measurement 2).
  - Sentence-level intervals in speech recognition were 2.25 times too narrow against
    speaker-level ones (E38).
  - Clustered standard errors can be three times naive ones (E40).
  - A block bootstrap needs many blocks (E39), and three test days cannot estimate the spread
    between days.
- A claim about future days needs either many days, or a statement that it holds for these days.
- R4 puts a number on it. R1 adds that the calls of a day are themselves not sampled across the
  day.

**F10. There is no field-level gold, so the bar as written cannot be scored.** [verified]

- The label records carry the text, quality and flags (`bakeoff/labels.py:30-45`). They do not
  carry the dispatch's units, call type, talkgroup and time as fields.
- `score.py` reads units, box area and time from the transcript text, "before matching". ADR 0009
  decision 2 sets the bar after matching.
- ADR 0001 found the matcher itself loses fields on perfect transcripts (59 of 62 units).
- Speech errors, extraction errors and validation errors are not yet measured apart.
- Air traffic control measures each layer separately, with recognition, error and rejection rates
  per command (E19). Command recognition there stayed above 96 % at word error rates above 2.5 %:
  the two measures part ways.
- G1 proposes that code, not the matcher, reads units, box area and time from the trained model's
  text.

### The reference

**F11. Gold is anchored to the drafts it was corrected from, and the check on that was never
run.** [verified; size of the effect a hypothesis]

- Every gold label on the held-out days was corrected from a merged draft, and the merge reads the
  starting model's transcript.
- ADR 0013 decision 2, a blind check of 30 held-out calls, is still owed
  (`docs/RESUME.md:188-189`).
- **The project already had the control and dropped it.** The bake-off references of ADR 0001
  rotated which single engine drafted each call, and left each engine out of scoring on its own
  drafts (`bakeoff/refs_page.py:11-14`). That design was not carried over to the training gold.
- **What anchoring does:**
  - Errors that survive correction are errors of the draft's kind. Where the audio is unclear, the
    reference agrees with the draft's family.
  - Machine translation measured this: each system scored highest against its own post-edit, and
    with a weak system's post-edit as reference the weakest systems scored best (E29).
  - People who review a machine draft leave some of its errors in (E30).
  - Police radio transcribers disagree with each other at a median of about 26 % word errors
    (E13).
- **So:** comparisons between arms trained on silver from the same merge are fair to each other,
  and flattering to all of them against anything else.
- R10 adds a direct measurement from speech recognition, and the size of what careful
  transcribers disagree by.

**F12. The re-hearing of gold is one-sided, and the reference moves.** [verified]

- **Notes go to held-out drafts.** `mcfrs_transcribe/street_check.py:14-17` writes a note for
  every draft that names a street the county lacks, held-out drafts included. The correction page
  shows it (`bakeoff/label_page.py:159`).
- **Re-hearing goes one way.** `--review` brings saved gold back to be heard again
  (`bakeoff/label_page.py:18-23`). The calls it was given on 2026-12-16 are those that disagree
  with the county's list: 52 calls, 47 naming a street the list lacks and 6 with a house number it
  does not show (ADR 0010, "As built").
  - A draft or gold that names a wrong but real street, or a wrong unit that is on the roster,
    gets no note and is never heard again.
  - One-sided audits remove the implausible errors from the reference and keep the plausible
    ones. Those are the class the 99 % bar is about.
- **Measured here** (E1), against today's dev gold, compared with the scores on 2026-12-14:

  | Transcripts | Then | Now |
  |---|---|---|
  | baseline | 18.6 % | 19.9 % |
  | trained arms | 8.9 to 9.4 % | 9.2 to 9.8 % |

  The ranking held. The levels moved, and the gap between the baseline and the trained arms
  widened by about 0.8 points.
- **So:** every round should record which gold it scored against (a hash of the label records in
  force), and re-score older systems on the same gold before comparing across rounds.
- **Other test-day touches, each small** (second reading):
  - the checks on silver were measured on calls that "include the test day", and the box-area
    ending was admitted on calls that "include held-out days" (ADR 0009, "The free checks on
    silver labels");
  - the test days were re-chosen on 2026-12-13 by how carefully their gold was corrected
    (`docs/RESUME.md`, "Held-out days");
  - test-day gold is still being added and re-heard.

  Together they mean the days are frozen and the labels are not. Beside the hash, every change to
  held-out gold after the first hash should be logged.

**F13. ADR 0013 decision 13 would let a trained model draft the test days.** [verified text]

- Decision 13: "A trained model relabels only days it did not train on. It joins the merge as a
  fourth reading for those days."
- The test days are days no model trained on.
- A test-day draft that includes the model under evaluation anchors the reference to that model
  (F11).
- Held-out days should be drafted only by the untrained engines, fixed when the day is chosen.

### The labels that train

**F14. The checks select easy, typical dispatches, and one check is not independent of the
merge.** [verified; inference]

- **What the checks keep** (`mcfrs_transcribe/silver_checks.py:1-16`): drafts with no marker,
  every unit on the roster, and a text that ends with a time within 2 minutes of the clock (or
  with the box area).
  - ADR 0009 ("As built"): 783 of 2,848 drafts passed at first.
  - Mutual aid (units off the roster), dispatches cut off, and anything unusual stay out.
  - `bakeoff/dataset.py:223-226` also leaves out every training call with a marker or marked
    unsure, gold included.
  - Filtering by agreement or confidence keeps "only the easiest samples" (E53).
- **The time check is not independent.** It (`silver_checks.py:93-99`) compares the draft's time
  with the clock, and the merge is told the clock (`mcfrs_transcribe/merge.py:44`: "use it only
  to tell numbers apart").
  - Where the engines' digits were garbled, the merge may settle them from the clock. The check
    then passes the draft for that reason.
  - It measures agreement with the merge's input, not with the audio.
  - A cheap test: among calls whose gold ends without a time, how often the draft has one. Of
    308 clear gold labels, 179 would fail the checks, mostly because the dispatcher left the time
    out (ADR 0009).
- **What it does to the model:**
  - Trained on complete dispatches that end in a time, a model learns to complete a dispatch.
  - On a recording cut off before the end, the risk is a time or a unit that was never said.
  - That is ADR 0013's first probe, which is not yet written.

**F15. The errors that remain are shared by every engine, so agreement is weak evidence.**
[verified; inference]

- About two thirds of the merge's wrong or missing words are in no engine's transcript. ADR 0009
  counted 153 of 220, and 159 of 239 off the test days.
- ADR 0013 measurement 3: a unit two engines also wrote was right 50 times of 51. That count's
  95 % interval is 89.6 % to 99.95 %, so it says nothing either way about 99 %.
- Measured 2026-12-18 on the trained arms' units (R5): keeping only those an untrained engine also
  wrote halves coverage, from 95 % to 51 %.
- The engines are not independent readers: the channel destroys the same syllables for all of
  them.
  - Errors of strong models are correlated: pairs of language models agree on about 60 % of the
    items both get wrong (E31).
  - A model trained on silver from the merge adds a fourth reading whose errors correlate with the
    merge by construction.
- Agreement between it and the merge is not independent confirmation, for labeling or for
  abstention.

**F16. Calls without speech: the rule that labels them rests on 17 calls, and the loss barely
sees them.** [verified; inference]

- **The rule** (ADR 0014 decision 5): qwen3-asr-p25-0.6B's stock sentence, with nothing from
  Parakeet, makes an empty silver that trains unheard.
  - 17 of 17 heard had no words, which leaves the 95 % upper bound on the rule's error rate at
    16 %.
  - About 180 such calls train (ADR 0014, "Consequences"), so up to some 29 could be faint real
    speech labeled empty.
  - That would teach the model to drop faint speech, a documented risk: training on non-speech
    "teaches suppression without discrimination" (E50).
  - A random sample of 40 more, heard, would bound it near 5 %.
- **The loss** is a mean per token over the batch (E6), and an empty target supervises only the
  prefix and the end token.
  - So these calls are about a tenth of the calls but, at the 40 to 70 tokens of a dispatch
    label, about 1 % of the supervised tokens [inference]. Most of that is the prefix, the same
    in every call. The one token there is to learn, the end right after the prefix, is about
    0.2 %.
  - Whether that is enough is for the no-speech probe to say.
  - Upstream, real noise-only clips with empty targets fixed a fine-tune's hallucination where
    synthetic silence did not (E8, issue #232).
- R2 is a second risk from the same calls: every empty-target call but 12 is short, and every
  short call is empty.

### Generalization and leakage

**F17. Test days sit between training days, so addresses and incidents recur across the split.**
[verified; inference]

- `config/splits.json` puts test on 2026-12-06, 2026-12-11 and 2026-12-16, and dev on
  2026-12-04, 2026-12-09 and 2026-12-15. Every day between and around them trains.
- The same nursing homes, frequent addresses and multi-day incidents appear on both sides.
  - That is realistic for a deployed model in this county: it will have heard last week's
    addresses.
  - It is not a test of an address it has never heard, nor of a crew or county it has never
    heard.
- **The leak counts cannot see this.** They (`bakeoff/dataset.py:154-156, 287-290`) compare whole
  texts without the time, so they find only verbatim repeats.
  - A count of held-out addresses (street and number) that occur in training labels would say how
    much of the gain on addresses is recall of training labels.
  - So would scores split by seen and unseen address.
  - **Counted 2026-12-18 on dev gold** (E58): 98 % of unit mentions are of units the training
    labels contain; of 222 street mentions, 45 % name a street they do not; of 98 with a house
    number, 18 % match a number and street seen in training.
- **A prospective block is the clean form of ADR 0009's idea.** ADR 0009 ("As built") floats a
  fresh shift day a month after collecting ends. A block of the last days collected, used for
  nothing until the final test, costs only the decision.

### The training code, and the evidence ADR 0013 rested on

**F18. The audio encoder runs without its attention windows on every call in the corpus.**
[verified in code; size of the effect a hypothesis]

- **What happens in the installed package.** In `qwen-asr` 0.0.6 the encoder's layers are called
  without an attention mask (`modeling_qwen3_asr.py`, the layer loop at lines 727-731).
  - The 8-second windows are passed only as FlashAttention-2 arguments (lines 509-510).
  - The function that would build the windowed mask (line 649) is never called (E6).
- **Neither side sets the attention.** Neither `infra/aws/train_qwen.py` nor `bakeoff/serve.py`
  sets `attn_implementation`, so transformers uses SDPA. Every call of more than 8 seconds is
  encoded with full attention, not with the windows the encoder was built for and that the
  upstream report says it runs with under FlashAttention-2 and vLLM.
- **Public, and open.** Upstream issue #213 (E8) reports it and measured a 24.9 % relative change
  in the encoder's output on a 20-second clip.
- **Today the comparisons hold,** because training and serving agree. But:
  - the stock models may be scored below what they can do, and a stock model fine-tuned here is
    trained in a mode its encoder never saw;
  - a later move to vLLM or FlashAttention would change the input to every fine-tuned model.
- **For qwen3-asr-p25-0.6B the mismatch probably runs the other way** [inference]. Its encoder was
  itself moved by fine-tuning (ADR 0013, measurement 1), and its files have the shape the Hugging
  Face trainer writes (E63). So it was very likely last trained with full attention, the condition
  it is trained and served in here. The windows are the stock models' condition.
- **Remedy:**
  - record with every run the attention path it actually used. Pinning `attn_implementation`
    changes nothing by itself: the default is already SDPA, SDPA ignores the window boundaries,
    and the argument does not reach the nested configuration (upstream issue #201, open; E63).
    Applying the windows takes the block mask (upstream pull request #103, open) or
    FlashAttention-2;
  - score the stock models with the windows applied (protocol, S5) before choosing how the
    stock-start arms train.

**F19. `--accum` above 1 multiplies the loss.** [verified in code]

- Qwen's script replaces the model's `forward` with one that takes `**kwargs` (E5, lines 31-60).
  - Seeing that, the trainer assumes the model divides its loss over accumulated batches, and
    skips its own division (E7: `trainer.py` 635-641 and 4059-4064).
  - The model does not divide: its loss ignores `num_items_in_batch` (E6, line 1245).
- **Result:** with `--accum N` (`infra/aws/train-job.sh:113, 250`) the loss and gradients are N
  times too large, and the gradient clip at 1.0 is N times tighter.
- Harmless at accumulation 1, which every run so far used.
- Upstream issue #216 (E8). The fix is to set `model.accepts_loss_kwargs = False` in the
  launcher's hook. ADR 0013 ("Decided 2026-12-14", item 5) added `--accum` for large effective
  batches, so this must be fixed before it is used.

**F20. "Frozen audio" also freezes the projector.** [verified in code]

- `proj1` and `proj2`, the two layers that map the encoder into the language model, are inside
  `audio_tower` (E6, lines 630-632).
- `infra/aws/train_qwen.py:72-90` freezes the whole of it. So the frozen arm cannot adapt the
  bridge between hearing and text.
- The usual frozen design for audio-language models trains the projector.
- In qwen3-asr-p25-0.6B, `proj2` differs from the base in 78.5 % of sampled values, the most of
  the tensors checked by the upstream stream. Its training moved the bridge more than anything
  else.
- The frozen arm should freeze the encoder and train the projector.

**F21. Seeds vary only the order of the data.** [verified]

- The model has no dropout (every dropout in its configuration is 0), and nothing new is
  initialised.
- So `--seed` sets the data order (E5, E7), with GPU nondeterminism on top. Three seeds measure
  that and nothing else.
- In the plan, a share arm's seed also names its draw of calls (`recipe_plan.py`,
  `build_name`), so those arms' seeds vary which calls train as well as their order. The two
  kinds of seed are not comparable.
- **What follows for a comparison** (second reading): two arms with the same seed see the same
  batches, so single-seed arms are compared within seed. A spread taken from three seeds is known
  only to within 0.52 to 6.3 times its size (E61), so it is a floor, not a yardstick.
- `mcfrs_transcribe/score.py:348` draws seeds separately for each system, so a comparison of two
  arms never uses the fact that their seeds are pairs. It errs on the wide side.

**F22. The padding bug was public before ADR 0013 found it.** [verified]

- Upstream issue #70 (February 2026) reported it. The stale bot closed it.
- The fix (pull request #212) is open and unmerged. Issue #216 (October) confirms the bug is still
  on main (E8).
- The launcher's guard (`train_qwen.py`, `guard_padding`) stays right whichever way upstream goes.
- The lesson is cheap: read the open issues of anything pinned, before and after reading its
  code.

**F23. Evidence ADR 0013 leaned on was gathered under the same faults.** [verified;
inference]

- **The air traffic control fine-tune** (E11), from whose card ADR 0013 took "halving the learning
  rate to 1e-5 cost 5 to 14 points", ran Qwen's script at the same commit. Its recorded
  `training_args.json` shows batch 2 with accumulation 32, in bfloat16 weights.
  - So it had left padding supervising the prompt, a loss 32 times too large under a clip of 1.0
    (F19), and rounded-away updates.
  - Its learning-rate result is confounded.
  - The project's own `fp32-5e6-b4` arm did as well as 2e-5.
- **Smaller corrections to ADR 0013's reading:**
  - its "23 [clips] in another" run was another arm, not another seed;
  - it omits that an instruction-shaped prompt returned `language None` and nothing.
- **The P25 card's training loss** (128 falling to 2.0, against an evaluation loss near 0.25) fits
  the same 32-fold scaling (E10). That is one more reason to read that card as a lead only.
- **The literature ADR 0013 cites checks out, with corrections** (E12, E20, E25 to E28):
  - **Chaparala et al.:** used Qwen3-ASR-1.7B, not 0.6B.
  - **Huber and Waibel:** "earlier words more" is a remark, not a measurement (their lists were
    sorted alphabetically). "Far less among 250 distractors" holds for the speech language
    models, Qwen3-ASR-1.7B among them, not for the biasing methods built on Whisper.
  - **Rangappa et al.:** the 7,500-hour comparison is one dataset of two, on one seed.
  - **Gao et al.:** "80 hours at 5 % about equals 5 hours clean" is read off a figure.
  - **Ma et al.:** GPT-4 beat voting; GPT-3.5 did not always.
- **One note on names.** `AuggieActual/qwen3-asr-p25-0.6B` (ADR 0009, source 2) and
  `trunk-reporter/qwen3-asr-p25-0.6B` (`versions.env`) are the same repository; the first
  redirects to the second. The pinned revision is its head.

**F24. Why the float32 arm ran out of memory at step 3.** [inference; the numbers match]

- AdamW creates its state (two values per trainable weight) at the first optimizer step. From the
  second step on, activations sit on top of it.
- For 782.4M trainable weights in float32, that is 5.8 GiB, which matches the growth from 21.6
  to 27.5 GB seen on 2026-12-15.
- For the frozen arm's 596M weights it is 4.4 GiB. On top of 18.2 GiB that comes to 22.6, more
  than the 22 GB card.
- This answers the question ADR 0013 left open ("why step 3 ... needed more ... was not found").
  The three-step memory gate already guards against it.

### Added by the second reading, 2026-12-18

The numbers are in the order the findings were made; they are grouped here by subject. There is
no R8: it was the list of corrections to this ADR, now applied in place and listed under "What
the second reading changed".

#### The reference

**R1. Held-out calls are corrected oldest first, so the gold covers two windows of the day.**
[verified]

- **Where:** `bakeoff/label_page.py:59-69` (`_turns`) sorts calls by start time, groups them by
  shift day and band, and takes the first of each group, then the second, and so on. Lines 89-92
  put the held-out days first. Nothing draws at random.
- **Measured** (E58) on the three dev days with gold, by three-hour bin of the shift day:

  | | 07-10 | 10-13 | 13-16 | 16-19 | 19-22 | 22-01 | 01-04 | 04-07 |
  |---|---|---|---|---|---|---|---|---|
  | all calls (1,060) | 144 | 180 | 165 | 185 | 129 | 107 | 77 | 73 |
  | gold (144) | 69 | 4 | 3 | 0 | 67 | 0 | 0 | 1 |

  Within a day and band the gold sits at the start: its median position is 2 % to 12 % of the way
  through the band's calls, and 90 % to 100 % of it lies in the band's first third.
- **Not measured on the test days.** Which test calls have gold is not content, but it was left
  alone. The code is the same.
- **What follows** [inference]:
  - The rehearsals' word error rates, the unit precision, F1's noise floor and the usable gold
    targets all describe 07:00 to 10:00 and 19:00 to 22:00.
  - `docs/RESUME.md` ("Spread every sample across dispatcher shifts") asks for exactly this
    spread, because "some only work nights". Days and bands are spread. Hours within a band are
    not, and the hours after 22:00, where a night-only dispatcher would be heard longest, have one
    gold call.
  - Who speaks matters in this kind of audio: an air traffic control corpus scored 1.17 % word
    errors on a random split and 3.88 % on a speaker split (E52, *stream*).
- **Remedy:**
  1. From 2026-12-18 on, held-out calls are drawn at random within the day: a seeded shuffle
     within each three-hour bin, the empty bins served first. 2026-12-18 had no label when this
     was written, so it can be the first day done this way.
  2. The present held-out days get a top-up from their six thin bins. Four calls a bin is 24 a
     day, 72 for dev and 72 for test.
  3. Results are then reported with each bin weighted by its share of the day's calls, and until
     then every held-out number says which hours it covers.

**R4. New gold should go to new days, not to more calls on the same days.** [verified computation;
the scenario is an illustration]

- ADR 0013 decision 1 sets 20 to 30 corrected calls per held-out day, and `docs/RESUME.md` says
  more days matter more than more calls on a day. As built, the test days hold 103, 124 and 27
  gold calls and the dev days 70, 56 and 18.
- **Why it matters for the bar.** The zero-error rule assumes independent decisions. Suppose a
  system is at 1.5 % errors on average, but one day in four is a bad day at 5 % and the rest are
  at 0.33 %. The chance that it passes a zero-error test of about 350 decisions (E61):

  | Design | Passes, independent errors | Passes, with bad days |
  |---|---|---|
  | 3 days of 117 | 0.5 % | 13 % |
  | 12 days of 29 | 0.5 % | 2.6 % |
  | 30 days of 12 | 0.4 % | 0.9 % |

  Three days make a wrong pass 26 times likelier than the arithmetic says. Twelve days bring it
  near the nominal figure for the same listening.
- **Published:** resampling utterances where speakers or sessions are the real unit understates
  standard errors by 1.6 to 2.3 times, and nominal 95 % intervals then cover 41 % to 77 % (E39,
  checked again 2026-12-18).
- `mcfrs_transcribe/score.py:200-207` resamples calls within each day and says so in its
  docstring. That is honest and it is the right reading for a paired comparison (F9). It cannot
  carry a claim about days not yet heard.
- **Remedy:** from here on, each new held-out day gets about 25 random calls, with its role fixed
  in advance as now. The test set grows by days.

**R10. The reference's own error is still the largest unknown, and published work says it is not
small.** [verified that it is unmeasured; the size is a hypothesis]

- F11 to F13 stand, and the blind check of ADR 0013 decision 2 is still owed. Two sources add
  size to the worry:
  - **Speech recognition, measured directly:** one system scored 13.3 % character errors against
    references corrected from its own output, 16.1 % against references corrected from mixed
    drafts, and 18.7 % against references written from scratch. In 7 % of aligned words the
    corrector kept the machine's word where the from-scratch transcriber wrote another (E64,
    *stream*; a small study).
  - **What careful people disagree by:** 4.1 % to 4.5 % of words on telephone conversation, 1.3 %
    on broadcast news (E65, *stream*).
- **What follows** [inference]: a trained arm at 9 % against this gold may be within about twice
  what one careful listener differs from another. Differences between arms of under a point are
  then inside the reference's own noise, whatever the bootstrap says.
- **One more channel, unmeasured anywhere:** qwen3-asr-p25-0.6B is both the model being trained
  and one of the three engines whose readings make the drafts. The stream found no published
  measurement of that bias. G10 is a cheap one.

**R7. What was tested and found sound.** [verified] Listed so nobody repeats it.

- **Dispatches are not repeated** (E58). Of 119 dev gold calls that name a unit, none has another
  call within 10 minutes with the same units, and 2 share a unit. On training days it is 2 and 12
  of 205. So calls within a day can be resampled as independent as far as repeats go.
- **The trained arms do not invent a time** (E59, E60). They end 5 or 6 dev calls with four
  digits where the gold does not, against 1 for the starting model. In every such call the four
  digits are the arm's box area, not a number added after it (R6).
- **The gold's times agree with the clock** (E59): 59 of 61 on dev, 92 of 98 on training gold.
  That is a free check on one field of the gold, from a source no draft touched.
- **F1's re-scoring reproduces** (E58). Against today's gold, the starting model is at 19.9 % word
  errors on the two rehearsal dev days and the trained arms at 9.2 % to 9.7 %. By day, the arms
  are at 10.0 % to 10.2 % on 2026-12-04 and 8.2 % to 9.0 % on 2026-12-09.

#### The training set

**R2. Short means silent.** [verified; the effect on the model is a hypothesis]

- **Measured** (E58) on what a build would train on that morning (1,779 calls, 5.82 hours):

  | | empty target | text |
  |---|---|---|
  | under 8 s | 198 | 0 |
  | 8 s or more | 12 | 1,569 |

  The shortest call with text is 8.0 s; the median empty call is 2.5 s.
- **Why:** the labeling corpus is "8 s or longer" (`docs/RESUME.md`, "Corpus unit"). Short
  transmissions joined it on 2026-12-17 only where they have no speech (ADR 0014 decisions 4
  and 5).
- **The risk.** The model receives 13 audio tokens per second (E63), so length is the cheapest
  feature that fits these labels.
  - Training a whole decoder on non-speech with empty labels removed hallucination and left a
    model that wrote nothing: 100 % word errors (E50, "Calm-Whisper", checked again 2026-12-18).
    That run had only non-speech, so it shows the direction, not the size.
  - Missing words in training labels hurt about three times as much as wrong ones (9.2 % against
    3.1 % relative, at 6 % label errors; E66, checked). An empty label on a call with speech is
    the extreme case.
- **What is at stake:** about 1 dispatch in 8 is read in pieces under 8 seconds
  (`docs/RESUME.md`), and the tactical talkgroups are mostly short (ADR 0009, "Shorter
  transmissions"). The starting model was trained on clips of 2 to 60 seconds with speech (E10,
  *stream*), so it has a skill here to lose.
- **Why nothing would show it:** dev gold has no short call with words. The guard "text on
  no-speech calls" would read as perfect.
- **Remedy, in order:**
  1. A probe before any run: about 40 short clips with words from dev days, corrected by ear.
     Count how many each model leaves empty, starting with the untrained one.
  2. One arm of the next run without the 198 short empties (section 4, L3).
  3. The lasting fix is short calls with words in training. They take seconds each to correct.
- F16 (the rule that marks these calls rests on 17 heard) stands beside this and is a different
  point.

**R6. The box area is written two ways, and the scorer cannot see a box area or a time that was
never said.** [verified]

- **Measured** (E58, E60) on the fully heard dev gold of the two rehearsal days:
  - Where the gold has a box area (53 calls), the trained arms have it right 39 to 41 times,
    write another 12 to 14 times, and never leave it out. The starting model: 24, 12 and 17.
  - Of an arm's 12 to 14 disagreements, at most 1 is a number of the same length with different
    digits. The rest differ in length, or in a dash.
  - The gold's own box areas have 2 digits in 11 calls, 3 in 23 and 4 in 18. The style guide
    allows that: "two to four digits", as said (`docs/transcript-style.md`, "How a dispatch is
    read").
  - In 5 or 6 calls the arm ends with a four-digit box area and the gold does not. In 4 of them
    the gold ends with a shorter box area.
- **What follows** [inference]:
  - Either the model completes a box area to four digits that were not said, or the gold dropped
    digits that were. Hearing those 5 or 6 dev calls settles which.
  - At about 13 disagreements among roughly 160 word errors, this one field is near 8 % of what
    remains. E2 puts format under 2 % of word errors, by a definition that does not include it.
  - How numbers are written can move a score more than a model does: on police radio, number
    normalisation alone took one test set from 0.675 to 0.361 (E12, *stream*).
- **The scorer:** `mcfrs_transcribe/score.py:168-169` scores a box area or a time only when the
  gold has one. A box area or time written where the gold has none is counted nowhere. They were
  counted by hand above; the scorer should.
- **Remedy:** decide one written form for the box area, checked against the county's fire-box
  list; count false box areas and times in the scorer.

#### The bar

**R3. The four fields of ADR 0009 decision 2 are not the four that need a bar.** [verified
computation and measurement]

- **Per field** (E61), with decisions per call measured on dev gold, or taken from
  `docs/RESUME.md` where noted:

  | Field | Decisions per call | Calls for the zero-error minimum | Calls for 80 % power at a true 99.5 % | Note |
  |---|---|---|---|---|
  | units | 1.5 | 200 | 1,300 | the field that matters |
  | call type | 1.0 | 299 | 1,950 | 254 test gold calls: 98.8 % at best |
  | time | 0.55 | 544 | 3,546 | the clock already gives it |
  | talkgroup | 0.013 | 22,425 | 146,250 | 55 of 4,125 calls (`docs/RESUME.md`) |
  | box area | 0.46 | 650 | 4,240 | not in the bar; 74 % to 77 % right |
  | address | about 1 | | | not in the bar; never scored |

- **Time.** `mcfrs_transcribe/silver_checks.py:93-99` already tests a spoken time against the
  clock. The product can report the clock. The spoken time is a check on the hearing, not a field
  to certify.
- **Talkgroup.** Eight weeks of collecting give about 20,000 long calls (`docs/RESUME.md`), so
  about 270 talkgroup assignments in all, training days included.
- **Address.** `README.md` names units, call type and address as the output; the bar leaves the
  address out. Measured on dev gold (E58): of 222 street mentions, 101 (45 %) name a street in no
  training label, and of 98 with a house number, 18 % match a number and street seen in training.
  Units are the opposite: 98 % of mentions are of units the training labels contain. Whatever the
  model has learned about units says little about streets.
- **Units, counted honestly.** At about 350 unit decisions on the test days, no error gives a
  lower bound of 99.15 %. If a call's units fail together, the count is calls: about 230, and no
  error gives 98.71 %. So today's test set cannot show 99 % for units either, unless independence
  within a call is assumed.
- **A smaller point:** `docs/RESUME.md` and the public page set "finds 62 % of units" against "a
  99 % bar". The first is coverage; the bar is precision.
- **Remedy:** restate the bar (section 5; follow-up action 7).

**R5. The dev days cannot choose an abstention signal, and the two nearest to hand do not work.**
[verified; small counts]

- **Measured** (E58) on the rehearsal's stored transcripts, the two dev days, today's gold (128
  gold units):

  | Arm | Units right | Wrong | Unjudged | Coverage |
  |---|---|---|---|---|
  | `bf16-2e5` | 121 | 1 | 2 | 94.5 % |
  | `fp32-2e5-b4` | 122 | 3 | 2 | 95.3 % |
  | `fp32-5e6-b4` | 125 | 1 | 1 | 97.7 % |

  One wrong unit in 122 is 99.2 %, with a one-sided lower bound of 96.2 %. Pooled, 5 in 373 is
  98.7 %, bound 97.2 %.
- **The roster does not separate right from wrong.** Four of the five wrong units are on it. And
  7 or 8 right units per arm are not on it, so requiring the roster costs about 6 points of
  coverage and removes at most one error. (The roster has 286 units; the training labels name 178
  distinct units, 52 of them not on it.) This is the third probe of ADR 0013 decision 12, read
  from stored transcripts.
- **Agreement with an untrained engine costs half the coverage.** Keeping only units that Whisper
  or Parakeet also wrote leaves 65 or 66 right units of 128 (51 %), with 0, 1 and 0 wrong.
- **What follows** [inference]:
  - At 1.4 % errors, 100 errors take about 7,000 unit decisions with the truth known. Dev has 199
    gold units.
  - Published thresholds for a 1 % risk were set on 3,000 to 25,000 calibration items (E43, E44;
    *stream*).
  - So an abstention signal cannot be chosen on the dev days. G3 is a way to get the errors.

#### The training code, read a second time

**R9. What a second reading of the source adds.** [verified at the pinned commit `7c6daf7`, the
installed `qwen-asr` 0.0.6 and transformers 4.57.6; E63]

- **F18 to F22 are confirmed,** by a stream asked neutral questions and by Claude checking its
  quotes in the clone: the label mask (`qwen3_asr_sft.py:141-148`; the processor's default,
  `processing_qwen3_asr.py:26-30`); the loss under accumulation (`qwen3_asr_sft.py:42-50`;
  `trainer.py:635-641` and `4058-4065`); the windows (`modeling_qwen3_asr.py:728-732`; the helper
  at line 649 is never called); the projector inside the audio tower (lines 630-632), so
  `train_qwen.py:72-90` freezes 186,376,192 parameters, the bridge included.
- **New, each small** (found by the stream in the code; Claude checked the three line
  references):
  - The script's callback copies the starting model's `config.json` over the checkpoint's
    (`qwen3_asr_sft.py:167-199`), so a float32 checkpoint is labelled bfloat16. Serving loads in
    bfloat16 anyway.
  - The dev loss the trainer prints is measured on float32 weights; transcripts are made from the
    rounded ones. "Dev loss is lowest at step 150" is therefore not a statement about the weights
    that are served.
  - The gate that learns ten calls by heart runs at 1e-4 (`infra/aws/rehearsal_gates.py:192,
    230`). In bfloat16 that rate moves weights up to 0.031 in size, against 0.0078 at 2e-5, so
    its bfloat16 pass does not show that an arm's own rate moves them.
  - The package collapses repeated text after decoding (`qwen_asr/inference/utils.py:432`), so a
    loop is hidden from the transcript and from the score. Count them.
  - The starting model's card says empty labels were dropped from its training and that it "will
    hallucinate plausible-sounding dispatch text for silent inputs" (E10, *stream*). The stock
    sentence is a stated property of the start.
  - Upstream issue #186 (closed, not planned; *stream*): with context words, weak audio snaps to
    them and near-silence returns them. Any context-word arm therefore needs the no-speech and
    cut-audio probes run with the context in place.

**R11. The training choices, sorted by what supports them.**

| Choice | Where the project stands | Support | What follows |
|---|---|---|---|
| float32 weights with bfloat16 arithmetic | the reference | published (E34 to E36); in bfloat16 a step of 2e-5 survives only for weights under 0.0078 (E63) | keep; no arm |
| the label mask and the loss | fixed by the launcher, gated on the real model | verified in code (R9) | keep the guard |
| accumulation | never used | verified fault (F19) | none until the launcher sets `accepts_loss_kwargs` |
| nothing frozen against frozen | frozen halves word errors; unfrozen not shown to add | at scale, training the encoder at a tenth of the rate helped and cost accuracy on clean speech (E67, *stream*, a preprint) | hypothesis; an arm only with a retention set, and with the projector left trainable |
| full fine-tuning against LoRA | LoRA never run | no head-to-head for this model at this size was found; at scale full fine-tuning was slightly ahead (E67); LoRA forgets less (E47) | hypothesis; with a retention set |
| the rate | 2e-5 and 5e-6 tie on dispatch | a lower rate protects other speech (G5) | hypothesis; with a retention set |
| exposure | 300 steps is 1.3 passes today, and under one pass by January | F6 | state passes; arm T1 |
| gold against silver, and their mix | never compared | noisy student training mixes labeled and machine-labeled data per batch, 4:6 to 2:8 (E68, *stream*) | arms L1 and L2; `gold_repeat` exists if a mix is wanted |
| weighting silver by confidence | not built | the model's own confidence did not separate good labels from bad on police radio (E12); token weights helped at 10,000 hours (E33) | defer |
| audio preparation and augmentation | not measured (ADR 0013 decision 6 is owed) | codec augmentation helped narrowband tests modestly (E69, *stream*); training on a simulated codec was far worse than on real radio (E15) | low priority while real audio is free |
| calls without speech | train as empty text | R2; F16 | the probe first |
| context words | not built | H1, G7 | ten or fewer per call, with the probes |

## 3. Alternative hypotheses: approaches not yet tried

Each is a hypothesis until a run says otherwise. "Test" is the cheapest experiment that would
settle it.

**H1. Telling the model the county's words may buy much of what training buys, if the list is
short.**

- **For:**
  - Much of the gain can be had on the text side (finding 6).
  - Qwen3-ASR was trained to use context text in its system prompt, though its report gives no
    numbers for it (E9).
  - In air traffic control, biasing toward the callsigns expected at that moment raised callsign
    accuracy by 27 points (E16).
  - Recognizing freely and then matching against the list gained 54 (E17). The matcher already
    does the second.
  - Realistic lists of 140 to 214 entities did much worse than an oracle list holding only the
    right one (E18).
- **The cost is precision, and it grows with the list:**
  - with 250 distractors, Qwen3-ASR-1.7B's error rate on the biased words roughly doubled on
    one test set; with 10 it held (E20);
  - a word spotter's precision fell from 0.97 to 0.89 and then to 0.83 as its list grew from
    none to 100 and 1,000 entries (E21);
  - a prompt list raised Whisper's errors on words not on the list (E22);
  - upstream users report context text written into the transcript (E8, issue #106).
- The whole roster is hundreds of units: the risky regime.
- *Test:* S3 of the protocol.
  - A list of ten or fewer per call: the units of the first-due stations for the box area, once
    the box area is legible. The whole roster is run once, as the control expected to fail (G7).
  - Run on the untrained model and on the trained one, scored with the guards, and with the
    no-speech and cut-audio probes run with the context in place (R9).
  - Minutes of GPU.

**H2. A larger model of the same family may beat the P25 start once both are trained.**

- The deployment runs on a county server or in AWS, not on the Pi (ADR 0006), so 0.6B is not a
  hard limit. Qwen3-ASR-1.7B is already pinned.
- In-domain training may erase most of the P25 start's lead over the stock 0.6B model (34 %
  against 47 % word errors untrained, ADR 0009).
- *Test:* M1 and M2.

**H3. The system, not the speech model, should carry the 99 %.**

- About two thirds of the remaining errors are in no engine's transcript (F15). Some of them no
  one will ever hear right; police radio has about 13 % of utterances with a part nobody can make
  out (E13).
- If so, training reaches 99 % on no realistic share of calls. The bar is met by reporting only
  what can be vouched for: coverage at 99 % precision becomes the product's number, and word
  errors a means to it.
- *Test:* the blind check (follow-up action 4) on calls where every engine failed. If a person
  hearing the audio alone cannot tell either, the limit is the channel, not the model.

**H4. At this size, more noisy labels may beat fewer clean ones.**

- Clean labels win at equal hours (E25).
- But a much larger noisy set did about as well as a small clean one (E25). Keeping only
  segments where engines agreed matched training on everything at a fraction of the data (E26).
- A language-model judge filtered police radio labels better than confidence did, and still far
  short of an oracle (E12).
- Which side of that line a 4.5 % silver sits on, at about 1,500 calls, is unknown.
- *Test:* L1 and L2.

**H5. The model's own token probabilities on unit and number spans may rank its errors better than
engine agreement does.**

- Agreement is correlated (F15). A span's probability is a different signal.
- Entropy-based confidence found wrong words two to four times better than the top probability
  (E45).
- At low signal-to-noise, 10 to 20 % of Whisper's tokens are wrong at confidence above 0.7 (E46).
- Sentence-level confidence did not separate good police radio labels from bad (E12). The span
  level, for numbers, is untested.
- The package can return token scores through `generate` (E6).
- *Test:* offline, on the errors mined under G3. The dev days hold five wrong units (R5), too few
  to rank signals.
  - Plot a risk–coverage curve of each unit span's probability against the truth.
  - Plot the same curve for engine agreement.

**H6. Disagreement between several decodes of one call may flag the risky units.**

- Agreement between dropout samples is a published uncertainty signal for pseudo-labels (E56).
  This model has no dropout (F21), so the analogue is sampling, or small perturbations of the
  audio.
- Where the unit changes between decodes, the system abstains.
- *Test:* offline, as H5.

**H7. Constrained decoding against the roster helps only with abstention.**

- Forcing a unit slot to a roster entry turns a misheard unit into a real wrong unit, which every
  check passes (probe 3).
- Constrained decoding guarantees a valid value, not a right one.
- No published work was found that constrains an audio-language model's slots.
- Paired with H5 or H6, it may raise coverage at fixed precision.
- *Test:* after H5 and H6, offline.

**H8. Freezing the encoder, or averaging with the start, may protect what dispatch cannot
measure.**

- Full fine-tuning forgets more than low-rank adapters do (E47).
- Averaging a fine-tuned model's weights with its starting weights keeps much of the gain and
  much of the old skill (E48, E49).
- The fireground round will need the tactical talkgroups, whose audio this training never sees,
  and the dispatch dev days cannot see a loss there.
- *Test:* not in section 4, because nothing can judge it until a retention set exists. Then:
  - the encoder frozen with the projector trained, scored on the retention set;
  - A0's weights averaged with the start's, no training at all;
  - a lower rate, and adapters (LoRA), as arms (G5).

**H9. Speech made for the rare entities may teach units and streets the corpus holds a few times
or never, but only if the channel is real.**

- Synthetic speech fixed numbers (E57) and street names (E54) in other domains.
- But a model trained on a simulated radio codec and tested on real radio did 20 points worse
  than one trained on real radio (E15).
- The IMBE vocoder exists in open software. The real receiver's own distortion is the hard part.
- *Test:* only after the seen and unseen street scores exist (F17), and only if they say real
  data is not reaching the unseen ones.

**H10. A trained model may give better labels as a check than as a fourth vote.**

- ADR 0013 decision 13 adds the trained model to the merge. Its errors correlate with the merge's
  (F15).
- A text-only merge can also break transcripts that were already right (E32, a preprint), though
  ADR 0009 measured few added words here.
- Used as a check instead, the trained model triggers listening where it and the merge disagree.
  That spends the correlation on finding disagreements, not on outvoting.
- *Test:* on training-day gold, measure the share of merge errors that a trained model's
  disagreement flags, and the false alarms. G3 runs this across the training days.

**H11. Weighting silver tokens may beat admitting or rejecting whole calls.**

- Call-level checks drop every word of a call for one doubtful field (F14).
- Weighting each label token by confidence recovered most of the cost of 10 % to 20 % reference
  errors in a 10,000-hour study (E33). Call-level weights did far less.
- Engine agreement per token is free here.
- *Test:* needs a weighted loss inside Qwen's script. After L1 and L2, if they show that filtering
  costs coverage of hard calls.

### Added by the second reading, 2026-12-18

**G1. For units, box area and time, the model's own text may be the extraction.**

- The trained model writes the guide's form, and the project already reads fields from that form
  with code it trusts enough to score with (`silver_checks.py:55-79`, `score.py:122-137`).
- An extraction step has its own ceiling: on perfect transcripts, air traffic control extraction
  reached 98.2 % to 99.8 % for callsigns (E19, *stream*), and the matcher here lost 3 of 62 units
  on clean references (ADR 0001).
- If code reads these fields, the language model is needed only for call type and address, and
  "before matching" becomes the product's own number for units.
- *Test:* no GPU. On dev gold text, compare the units the code reads with the units the matcher
  returns.

**G2. A second adapted model of another kind may be the abstention signal that untrained engines
cannot be.**

- R5: agreement with untrained engines keeps 51 % of units, because they miss half of them.
- Every dataset build already writes NeMo manifests that nothing reads (`bakeoff/dataset.py`,
  `train.nemo.jsonl`). Parakeet-TDT 0.6B v3 is the natural second model: another decoder type,
  already in the labeling runs.
- The risk is that both learn the same silver and err together: filtering does not remove a
  teacher's systematic errors (E76, *stream*, abstract).
- *Test:* after the next run. Fine-tune it once with its own gates; measure the coverage of
  agreement on dev, and its error rate on G3's mined errors.

**G3. Errors can be mined from the training days, and only disagreements need hearing.**

- Train the reference three times, each time leaving a third of the training days out, and
  transcribe the days left out. Every training-day call then has a prediction from a model that
  never saw it: about 2,500 unit mentions.
- Where the prediction and the label agree, nothing is heard. Where they differ on a unit, a
  person listens. At 1 % to 3 % that is some 25 to 75 calls.
- This yields real errors of the trained model with the truth beside them (the set R5 lacks), and
  label errors in the silver as a by-product. It is H10 turned into an error source, and it is
  where H5 and H6 are tested.
- *Test:* three runs, about $1, and an hour of listening.

**G4. Text in dispatch form may teach the decoder streets it has never heard.**

- Adapting the language-model side on text alone helped, and mixing text with 10 % of the audio
  was "comparable to, or better than" full-audio fine-tuning in another domain (E71, checked).
- Dispatch text can be generated from the roster, the county's street list and the style guide's
  order. It is also the one step another county can run before it has a single label.
- The risk is the same as F12's: a model that knows every street writes a plausible wrong one.
- *Test:* after the seen and unseen street scores exist, one arm; judged on unseen streets and on
  the probes.

**G5. The learning rate matters most where the dispatch dev days cannot look.**

- For Qwen3-ASR-0.6B with LoRA on about 6 hours, a tenfold lower rate kept the in-domain gain and
  cut the damage on other speech by 78 % (E70, a preprint; abstract checked, table figures
  *stream*).
- The project's own `fp32-5e6-b4` arm did as well on dispatch as 2e-5.
- So the rate, LoRA and weight averaging (H8) are questions for a retention set, which the
  fireground round will need. On dispatch dev they will tie.

**G6. Voices can be counted without knowing names.**

- Cluster voice embeddings of the dispatcher's transmissions on the GPU instance during a
  labeling run. Nothing leaves the account.
- It gives the number of voices per window and day, turns R1's "few dispatchers" into a count,
  and lets a result be reported per voice.
- No source was found on speaker embeddings after the IMBE vocoder. *Test:* one labeling run.

**G7. A candidate list per call, never the whole roster.**

- H1, with the numbers that set its size. Boosting the 5 to 29 callsigns that radar says are
  present took callsign accuracy from 84.6 % to 96.3 % and from 94.2 % to 97.4 % (E73, *stream*).
- In Qwen3-ASR-1.7B a prompt list degrades by the hundreds (E20). With a retrieved list, the top
  1 or 2 candidates beat the top 10: 12.9 and 12.0 against 15.2 keyword error rate (E74,
  *stream*).
- So the whole roster (286 units) is a control that is expected to fail, and the arm worth running
  is ten or fewer units from the box area's first-due stations.

**G8. The bar can be tested as calls arrive, with the rule fixed first.**

- A sequential test of "at most 99 %" against "at least 99.7 %", at 5 % and 20 % error rates,
  accepts after 394 error-free decisions; each error adds about 171; at a true 99.7 % it takes
  about 812 on average, against 919 for the fixed test (E61).
- It fits a system run in shadow on new days, and the prospective block (follow-up action 19) is
  where it would start.

**G9. Voted labels may teach better than merged ones even when they score worse.**

- A student trained on text-model-merged labels did worse on a standard test than one trained on
  voted labels (3.87 and 8.93 against 3.38 and 8.44), though the merged labels had fewer word
  errors (E24, *stream*).
- The project tried a voting prompt on label accuracy (8.2 % against 7.5 %, ADR 0009, "A prompt
  variant was tried and dropped") and never as a training arm. Low priority unless the label arms
  surprise.

**G10. The model being trained may be confirming its own reading.**

- qwen3-asr-p25-0.6B's transcript is one of the three the merge reads, so a silver label can carry
  the starting model's own mistake back to it as the truth (R10).
- *Test:* merge a few hundred training-day calls again without that engine's reading. Count how
  many labels change on a unit or a number, and hear a sample of those. No GPU; a batch of merge
  requests.

## 4. The protocol for `mcfrs-asr-3`

This is the smallest run that can answer the questions that decide what happens next. It is
stated before the run, as ADR 0013 asks, and it replaces the plan in
`infra/aws/recipe_plan.py:25-36`. Once accepted, any change is written here before the run, never
after. Every launch still needs Frank's approval.

The first reading's version of this section had nine trained arms and eleven runs in its first
stage. The second reading narrowed it; "Left out" below says what went and why.

### What it asks, in order of what the answer is worth

| | Question | Arms | Why it matters |
|---|---|---|---|
| Q1 | Does the reference beat the starting model on every dev day, and how much do seeds move it? | A0 × 3 seeds, B0 twice | everything else is read against this noise |
| Q2 | Which labels should train? | L1 gold only, L2 every draft | whether the silver earns its keep, and where label effort goes; ADR 0013 decision 11; F14; H4 |
| Q3 | Do the short empty calls teach silence? | L3, the short-speech probe | R2 |
| Q4 | What should be trained from? | M1 stock 0.6B, M2 stock 1.7B, S1, S2, S5 | ADR 0009 decision 1; H2; what another county starts from |
| Q5 | Does training beat telling the untrained model the county's words? | S3 | ADR 0009 decision 1; H1; G7 |
| Q6 | Do more passes help, once steps are stated as passes? | T1 | the final model's steps; F6 |

### Before any GPU time

| | Work | Who | Why |
|---|---|---|---|
| P1 | The blind check (ADR 0013 decision 2): 40 dev gold calls transcribed again from the audio alone, 30 drawn at random by day and band and 10 where every engine missed something; each scored against its corrected gold | Frank, about 2 h | sizes the reference's own error (F11, R10); decides how P2 is made |
| P2 | The top-up: 24 random calls per held-out day from the thin three-hour bins (R1), made blind if P1 says so | Frank, 3 to 4 sessions | makes the dev days a sample of the day |
| P3 | The short-speech probe set: 40 short dev clips with words (R2) | Frank, 30 min | the guard R2 needs |
| P4 | The scorer: F7 and F8 fixed, false box areas and times counted (R6), one box-area form, a hash of the gold in force on every report | code, test first | the ranking measure |
| P5 | The launcher: `accepts_loss_kwargs = False` (F19); a freeze that leaves the projector trainable (F20); the attention path recorded with every run (F18) | code, test first | |
| P6 | One build holding out every dev day and the test days, from one snapshot of the label records | on the Pi | F5, F12 |

ADR 0013's rule for P1 stands: more than about 1.5 % of words apart, or any unit, and held-out
gold is done blind from then on, with the test days' gold heard blind a second time.

### Held fixed in every arm

- **One environment:** one commit, one card type (`g6e.xlarge`) and one session for every arm
  and its baselines (`docs/rehearsal-2026-12-15.md`, lesson 3).
- **One build** (P6). It is scored on all dev gold together, and every arm reads that build or a
  subset of it named below.
- **The recipe is ADR 0013's reference:**
  - Qwen's script through `infra/aws/train_qwen.py`;
  - nothing frozen, float32 weights with bfloat16 arithmetic;
  - rate 2e-5, linear schedule, 2 % warmup;
  - batch 8, no accumulation (F19), padding on the right. **M2 and its control A1 alone
    depart from this** (Frank, 2026-12-19): batch 4 with accumulation 2, an optimizer step
    still 8 lines. "The word given" says why.
- **Steps are stated as passes over the arm's own training set** (F6). The reference uses the
  passes that 300 steps of 8 give on the whole build (about 1.3 with 1,800 calls), and every
  subset uses the same number of passes.
- **Serving:** `bakeoff/serve.py` in bfloat16, greedy decoding, English forced (except S4), 512
  new tokens. Token scores are saved with every transcript; nothing in the package blocks it
  (E63, read in the code, not run).
- **Scoring:** `mcfrs_transcribe/score.py --days dev`, after P4. Every arm and baseline is scored
  in one invocation, so all share resamples.

### Stage 0: no training, the first 45 minutes

- **B0:** qwen3-asr-p25-0.6B as it is, transcribed twice. The difference is the noise between
  identical models.
- **S1, S2:** stock `Qwen/Qwen3-ASR-0.6B` and `Qwen/Qwen3-ASR-1.7B` as they are (pinned in
  `infra/aws/versions.env`).
- **S3:** B0 with ten or fewer context units per call, the units of the first-due stations for
  the box area, as words and never as an instruction; and once with the whole roster, as the
  control that is expected to fail (G7). Repeated on A0's checkpoint after stage 1.
- **S4:** B0 with the language not forced, on the no-speech and short calls (ADR 0014, "Open").
  Qwen's own form for no speech is `language None` and an empty text (E9).
- **S5:** S1 and S2 with the encoder's 8-second windows applied (F18), by the block mask or by
  FlashAttention-2, if that option is written in time. If either stock model beats its
  full-attention self by more than the floor, M1 and M2 train with the windows applied, decided
  and written here before stage 1 starts. (Amended 2026-12-21, item 3: deferred.)
- **The probes,** on B0 and then on A0 and any arm that would be adopted:
  - audio cut at half and at three quarters: is anything written past the cut?
  - no-speech and noise clips: is anything written?
  - **the short-speech set (P3): how many calls with words are left empty?**
  - of the wrong units, how many are on the roster?

  With S3, the first two are run again with the context in place (R9).

### Stage 1: ten runs

(Twelve since 2026-12-21: LG and LS, gold alone and checked silver alone at the reference's
steps. ADR 0017, "Amended 2026-12-21, evening".)

| Arm | Differs from A0 in | Hypothesis | Decision it feeds |
|---|---|---|---|
| A0 | the reference; seeds 1, 2 and 3 | sets the seed floor | all |
| L1 | gold only (ADR 0013 decision 11's first comparison) | checked silver is worth more than 1 point over gold alone | whether the silver earns its keep |
| L2 | every draft without a marker, plus gold | more, noisier calls beat fewer, cleaner ones at this size | where label effort goes |
| L3 | A0 without the short empty calls (amended 2026-12-21, item 2: the reference leaves them out and L3 keeps them) | no worse on dispatch, better on short speech | R2 |
| M1 | starts from stock `Qwen/Qwen3-ASR-0.6B` | after in-domain training, the P25 start is worth under 1 point | what another county starts from |
| M2 | starts from stock `Qwen/Qwen3-ASR-1.7B`, at batch 4 with accumulation 2; memory gate first, at nine tenths of the card | the larger model gains more than 1 point | the model's size |
| A1 | batch 4 with accumulation 2 (added 2026-12-19: M2's control) | as good as A0: putting a step's 8 lines through in two halves changes nothing | whether M2 can be read against A0 |
| T1 | about 2.5 passes | more passes help with nothing frozen (rehearsal 2's dev loss was still falling) | the final model's steps |

Every arm but A0 runs seed 1 and is compared with A0's seed 1. A seed here sets only the order of
the data (F21), so two arms with one seed see the same batches.

**What the arms need, each written test first:**

- **L1:** nothing new; `bakeoff/dataset.py` already has `silver=False`.
- **L2:** one option in `bakeoff/dataset.py`, for drafts that failed the checks, without markers,
  on training days only.
- **L3:** one option in `bakeoff/dataset.py` that leaves out empty-target calls under a stated
  length.
- **M1 and M2:** a starting-model option in `infra/aws/train-job.sh` (`START_MODEL` is fixed at
  line 79), and a memory gate for the 1.7B model.
- **T1:** steps computed from passes.
- **Stage 0:** the probes as scripts; context-word and language options and token scores in
  `bakeoff/serve.py`; for S5, a way to apply the encoder's windows.

**Stage 2, the same session or the next:** seeds 2 and 3 for at most two arms whose seed-1
difference from A0 is 1 point of word errors or more, or whose guard moved. The others stop.

### Left out, with the reason

- **From `recipe_plan.py`:** the frozen arm, bfloat16 weights, rate 5e-6, 150 steps, half and a
  quarter of the calls, and a fold per day (F1, F4, F5). The literature is clear that bfloat16
  weights without float32 masters lose updates (E34, E35, E36), and a tie keeps float32.
- **From this section's first version:**
  - *A5 and A6, a quarter and half of the training days.* Collecting is automatic and ends on
    2027-01-29, and a run takes 28 minutes, so the final model can be trained again in January.
    The slope changes no decision now.
  - *A8 (encoder frozen, projector trained) and S6 (weights averaged with the start's).* Nothing
    can judge them until a retention set exists (H8, G5).
  - *A3 (unchecked drafts at equal size).* L2 answers the practical question first. A3 comes back
    only if L2 wins and the reason matters.

Recipe details come back only when the scored gold has roughly tripled.

### Measures

- **Primary, for ranking:**
  - word error rate on fully heard dev gold, after P4, pooled over the dev days;
  - the difference from A0, paired by call, resampling calls within each day, within seed.
- **Guards, as counts that must not get worse:**
  - wrong units;
  - text written on no-speech calls;
  - **short calls with words left empty** (P3);
  - text written past a cut;
  - false box areas and times (R6).
- **Key secondary:** for each field (unit, box area, time, talkgroup, house number, street),
  precision and coverage read from the text by `score.py`, with F8's lower bound beside it;
  streets seen in training against unseen; each three-hour bin once P2 exists.
- **Reported, never used to decide:** dev loss, per-day and per-band rows.
- **Is word error rate adequate?** As a secondary measure of hearing, yes, after P4. As the
  product's measure, no: entity errors run 1.5 to 3 times the word error rate and do not rank
  systems the same way (E19, E78). It ranks the arms here only because wrong units are too few to
  rank anything (R5).

### How it is read

- **Better:** the paired 95 % interval, with a Holm correction over the six arms compared with
  A0, lies wholly beyond zero; the point estimate is at least 1.0 point; and no guard is worse.
  A winning starting model (M1, M2) changes ADR 0009 decision 1, and needs Frank's word.
- **As good as,** for L1, L3 and M1, where the simpler choice wins a tie: the one-sided 95 % bound
  of the arm minus A0 is under +1.0 point (F3).
- **Otherwise:** "not told apart at this size", with the half-width printed. Nothing is called
  equivalent beyond that margin.
- **Labels** (L1, L2):
  - If L1 is as good as A0, the checked silver is not shown to help at this size. Listening is
    then worth more than label machinery.
  - If L2 wins, train on every draft without a marker, and keep the checks for what they are
    needed for: abstention, not admission.
- **Short empties** (L3): if L3 is as good as A0 on dispatch and leaves fewer short calls with
  words empty, builds leave the short empties out until short calls with words train too.
- **Context** (S3):
  - If context words on the untrained model come within 1 point of A0, the first version of the
    product may not need a trained model.
  - If they add to A0 without costing a guard, they go into serving.

### Size, time and cost

(Amended 2026-12-21, item 4: about 330 minutes and $10.20 under a cap of 420 minutes.)

- **What it can see:** about 1 to 1.4 points of word errors at 80 % power on today's dev gold
  (F1). The top-up of P2 adds about half again as many words. To see 0.5 points would take about
  four times the scored words, which hand-corrected gold will not reach this month.
- **Time,** by `recipe_plan.py`'s timings of 2026-12-15 (4.5 minutes per 300 steps, 2 minutes
  around each arm, 12 minutes of setup, 6 minutes a gate):

  | Stage | Minutes |
  |---|---|
  | Setup and gates | about 25 |
  | Stage 0 | about 45 |
  | Stage 1, the eight 0.6B runs | about 60 |
  | M2 | 25 to 30, if its gate passes |
  | Stage 2 | up to 30 |

  That is about 2.6 hours of one `g6e.xlarge` without stage 2: **about $5** at $1.861 an hour. The
  plan in `recipe_plan.py` is about 9.6 hours and $18. M2's step time is an estimate until its
  gate runs.

### Stops

- The session stops if a gate fails, or if B0's two transcriptions differ by more than 1 point;
  the noise floor would then swamp the arms.
- An arm stops after stage 1 unless it meets the stage 2 rule.
- A direction is closed when two rounds put it under the floor. Context prompts close if ten
  candidates gain under 1 point, or cost a guard, in two rounds.

### After it

- **The model to use:** the chosen labels and starting model on every training and dev day, at
  the stated passes, scored once on the test days (ADR 0013, "Added 2026-12-15", item 7). The
  blind check's result and the field-level score of section 5 go beside it.
- **The test days are scored once per round** (ADR 0013 decision 1), after this ADR's fixes,
  against a recorded gold snapshot, with the original test gold and the random top-up reported
  apart.
- **Then the errors are mined** on the training days (G3), which is where an abstention signal is
  chosen.

## 5. An evaluation framework for what the system is for

### Measure each layer apart

| Layer | Question | Measure | Reference | Exists? |
|---|---|---|---|---|
| Speech | did the text say what was said? | word errors (with F7 fixed); per-field errors read from the text (unit, box area, time, talkgroup, house number, street); text on no-speech calls; text past a cut; short calls with words left empty | transcript gold | yes, apart from the F7, F8 and R6 fixes and the short-speech set |
| Extraction | given the text, are the fields right? | the matcher, and the code that reads fields (G1), each run on **gold transcripts** and scored against field gold: precision and recall per field | field gold | no (F10) |
| Validation | do the checks catch what is wrong, and only that? | of wrong fields, the share flagged (catch rate); of right fields, the share flagged (false alarms) | field gold | no |
| End to end | what the system reports | per field, precision at the coverage reached, after matching and checks; a call is right when every field it reports is right | field gold | no |

- **Running the extraction on gold transcripts** separates its errors from the speech model's.
  ADR 0001 saw the matcher lose 3 of 62 units on clean references. At 99 % that alone is too many,
  and no training of the speech model can fix it.
- **The field measures can follow air traffic control's** (E19), which counts per field:
  - recognized (right);
  - error (wrong or added);
  - rejected (left out or flagged).

  Precision is then right over right plus error, and the rejection rate is the abstention.

### Field gold

- **Made apart from the matcher it scores.** There are two ways:
  - a person fills the fields from the audio and the gold transcript on the test days, without
    seeing the matcher's answer;
  - or a machine fills them and a person confirms. That carries the same anchoring risk as F11,
    and the blind check then says how far to trust it.
- **Units, box area and time can be read from the gold text by code and confirmed once by a
  person** (G1); call type is filled by hand.
- **Units are judged against the roster at that moment.** A unit that has since moved or been
  renamed is right if it was right that day; the roster is pinned per run.

### The 99 % bar, restated so it can be shown

- **Which fields** (R3):

  | Field | What the bar asks |
  |---|---|
  | units | 99 %, one-sided 95 %, counted by call: a call is right when every unit it reports is right; at a coverage floor named in advance |
  | call type | reported with its interval; its bar is set once it has been measured |
  | time | taken from the recorder's clock; the spoken time is kept as a check on the hearing |
  | talkgroup | reported, not certified: about 270 assignments in the whole archive |
  | address | its own measure, not yet designed: against the county's list, seen and unseen streets apart |

- **Per field, never pooled.** Pooling units with a field that is nearly always right would let
  the easy field carry the hard one. Two fields claimed together at 95 % confidence need 97.5 %
  for each; four need 98.75 %.
- **A one-sided exact (Clopper–Pearson) lower bound,** reported with the count it rests on (E3,
  E61):

  | Errors | Decisions for 99 % at 95 % confidence | at 97.5 % | at 98.75 % |
  |---|---|---|---|
  | 0 | 299 | 368 | 437 |
  | 1 | 473 | 555 | 636 |
  | 2 | 628 | 720 | 810 |
- **Planned for power, not for the best case** (E3, E61; exact binomial):

  | True precision | P(shown) with 300 decisions | with 1,000 | with 2,000 | Decisions for 80 % power |
  |---|---|---|---|---|
  | 99.5 % | 0.22 | 0.44 | 0.79 | about 1,950 |
  | 99.7 % | 0.41 | 0.82 | 0.99 | about 920 |
  | 99.9 % | 0.74 | 1.00 | 1.00 | about 480 |
- **What the test set can show today.** At about 1.5 units a call, the 254 test calls hold some
  300 to 350 gold units.
  - If every unit decision were independent, no error at all would give a lower bound of 99.15 %
    at 350.
  - Counted by call, as the bar now asks, there are about 230 calls that name a unit, and no
    error gives 98.71 %. So the bar cannot be shown for units on today's test days.
  - Call type has one decision per call: 254 calls give 98.8 % at best.
  - The bar cannot be shown on hand-corrected gold at the present rate within the collecting
    window.
- **Clustering.** Units within a call share its audio, and calls within a day share a crew.
  - Within a call: a call has about 1.5 units, so the design effect is at most 1.5. At today's
    size that is the difference between 99.15 % and 98.71 %. Counting by call removes the
    question.
  - Across days: the same system scored 4.8 % against 9.3 % on two days, and three test days
    cannot estimate it. With one day in four a bad day, three days of 117 decisions pass a
    zero-error test 26 times as often as the arithmetic says; twelve days of 29 come near the
    nominal figure (R4).
  - Within a day: the gold covers two windows of the day (R1). Until it does not, a claim holds
    for those hours.
  - Dispatches are not repeated within a day (R7), so calls need no further grouping.
  - Report per day. A claim holds for these days unless many more days are scored.
- **Abstention without fooling ourselves:**
  - The dev days hold five wrong units (R5), so no signal can be chosen or tuned on them. Choose
    it (a probability, an agreement rule, a check) on errors mined from the training days (G3),
    never on test. Then score precision and coverage on test once.
  - For a guarantee rather than an estimate, pick the threshold by a procedure that controls the
    error rate with stated confidence over the calibration calls: Learn then Test (E43), or
    selective classification with a risk bound (E44). Published uses calibrate on 3,000 to 25,000
    items.
  - Both assume exchangeable calls, which days and crews strain. With a few hundred calibration
    decisions they pick a cautious threshold, which is the honest answer.
  - A rule fixed in advance can also be run as calls arrive (G8).
- **Report coverage and the risk–coverage curve beside every precision.** 99 % at 20 % coverage is
  a different product from 99 % at 90 %. Calls flagged, calls with no field reported, and calls a
  person could not fully hear are counted, not dropped.

### Other measures worth their cost

- **Unseen entities:** the error rate on units, streets and places of the held-out days that
  occur in no training label, apart from the seen ones (F17). This is the number another county
  cares about. Speech models get US street names wrong far more often than other words (E54).
  Measured on dev gold (E58): 98 % of unit mentions are of units the training labels contain, and
  45 % of street mentions name a street they do not.
- **Hallucination and false silence:**
  - text on no-speech calls (E51);
  - text past a cut;
  - short calls with words left empty (R2);
  - a box area or a time written where none was said (R6);
  - training addresses produced from blank input, from the memorization check of ADR 0009
    decision 8.

  Word error rate cannot tell a hallucinating model from one that is not.
- **Calibration** of whatever score drives abstention (H5, H6): reliability per bin, and expected
  calibration error, before the score is trusted on test.
- **Per day, per band and per three-hour bin,** each bin weighted by its share of the day's calls
  once the top-up exists (R1).
- **Word errors** stay as a secondary measure of speech, with F7 fixed. They are not a measure of
  the product.

## 6. Research roadmap, ranked

Ranked by what the answer is worth to the next decision, against effort, money and how uncertain
the outcome is. "Frank" in the effort column is his listening time. "Action" is the number under
"Follow-up actions to be taken".

| Rank | Work | Value | Effort | Cost | Uncertainty | Action |
|---|---|---|---|---|---|---|
| 1 | Random draws for held-out calls, and the top-up of the present held-out days (R1) | high: every held-out number depends on it | a queue change; Frank, 3 to 4 sessions | $0 | low | 1, 2, 3 |
| 2 | The blind check of held-out gold (ADR 0013 decision 2): 40 calls, 10 of them where every engine missed something | high: sizes F11, F12, R10 and H3 at once | Frank, about 2 hours | $0 | high, which is why it is early | 4 |
| 3 | The short-speech probe set, and the run without the short empties (R2) | high for the fireground goal | Frank, 30 minutes | under $1 | high | 5, 6 |
| 4 | Restate the bar (R3) | high: it sets what is measured | a decision | $0 | low | 7 |
| 5 | Fixes before any comparison: F7, F8, R6, F19, F20; the attention path recorded (F18); a gold hash per round; re-score the rehearsals | high: the ranking measure is wrong where it matters | small, test first | $0 | low | 13, 23 |
| 6 | Held-out drafts from untrained engines only, with no notes beside them; ADR 0013 decision 13 amended; re-hearing made symmetric | high: stops the reference drifting toward the systems it scores | small | $0 | low | 15, 16 |
| 7 | Hold out a prospective block now; new held-out gold on new days, 25 random calls each (R4) | high, and the block can only be done in advance | a decision; Frank, steady | $0 | low | 8, 19 |
| 8 | Stage 0: probes, context words, language not forced, the stock models with their windows | high: the failure modes that matter, and the cheapest competitor | options in `serve.py`, the probe scripts | about $1 | medium | 14 |
| 9 | `mcfrs-asr-3` as section 4 has it | high for labels and the starting model; low for recipe details | a starting-model option, two dataset options, the plan | about $5 | medium | 10 |
| 10 | Mine errors on the training days (G3); then span confidence, decode disagreement and agreement compared on them, with risk–coverage curves (H5, H6) | high: the 99 % bar is met by abstention or not at all | three runs; serving returns token scores; an hour of listening | about $1 | high | 11, 18 |
| 11 | Field gold on the test days; the matcher and the field-reading code scored on gold transcripts (G1) | high: without it the bar cannot be scored | Frank, and a page change | $0 | low | 17 |
| 12 | One written form for the box area; hear the 5 or 6 dev calls (R6) | medium | Frank, minutes; a style-guide line | $0 | low | 9 |
| 13 | A random audit of 40 empty silvers (F16) | medium | Frank, 30 minutes | $0 | low | 20 |
| 14 | A second adapted model for agreement (G2) | medium to high | a NeMo training path with its own gates | a few dollars | high | none yet |
| 15 | A retention set; then the rate, LoRA, the frozen arm and averaging (H8, G5) | medium now, high for the fireground round | small | under $1 | medium | none yet |
| 16 | Dispatch-form text for unseen streets (G4); speech made for rare entities through the codec (H9) | medium; uncertain | a generator and one arm; large for H9 | small | high | none yet |
| 17 | Voice clustering (G6); the merge without the starting model's reading (G10) | medium | one script each | small | high | none yet |
| 18 | Token-weighted silver (H11) | medium | a change inside the script | small | high | none yet |
| 19 | Recipe details: bfloat16, rate, batch | low: below the floor at this size | none, already scripted | about $5 | low | none |
| 20 | A second county or system (section 7) | high for publication; nothing for MCFRS | large | small | high | 12 |

**What to stop doing:**

- adding held-out gold in time order, and adding it to the same days;
- adding checks whose only purpose is to admit more silver, until L1 and L2 say whether
  filtering helps training at all;
- running recipe arms;
- reading single-day or single-seed differences under 1 point, or differences of one to three
  units, as results.

## 7. Publication: a realistic path to a methods paper

### What is new, and what is known methods applied to a new channel

**New, as far as the streams of both readings could find:**

- **Measured speech recognition on P25 Phase 1 (IMBE) dispatch audio.** No published word error
  rate on Phase 1 was found; the second reading's stream found no speech recognition study on
  P25, IMBE, AMBE, TETRA, DMR or codec2 audio at all. The closest work:
  - police radio in two US cities, with Whisper and Qwen3-ASR-1.7B (E12);
  - Chicago police radio (E13);
  - a P25 Phase 2 codec study with Whisper and crowdsourced listeners (E14).
- **What it takes to certify a field at 99 % from one listener's corrections.** Sampling within
  days (R1), days as the unit (R4), which fields can be shown at all (R3), and the reference's
  own error (R10). The negative results are the contribution, and others need them.
- **A field-level, abstention-aware evaluation of dispatch extraction,** with the precision bar
  stated per field and planned for power. This follows air traffic control's command metrics
  (E19); no radio-dispatch work reports it.
- **A one-person, low-cost protocol another county could repeat:**
  - a receiver and a correction page;
  - a few hundred corrected calls;
  - three engines merged by a language model into checked silver;
  - a GPU budget of tens of dollars.
- **Reproducibility notes worth others' time:**
  - the upstream fine-tuning faults and their measured effects (F18 to F23, R9);
  - a community model card whose stated recipe its own weights contradict (ADR 0013, measurement
    1).

**Known methods, new domain:**

- fine-tuning an audio-language model;
- pseudo-labels from several engines merged by a language model (E23, E24);
- contextual biasing (E16, E17);
- selective prediction (E43, E44).

**The nearest published work** is on police radio, from one group: fine-tuning and human
agreement (E13), pseudo-labels with Qwen3-ASR-1.7B and held-out days (E12), and valid intervals
from a small hand-labelled sample (E72). A paper here should not compete on pseudo-labeling. It
should be about formulaic dispatch, field-level precision with abstention, and what a claim
costs.

### What the evidence supports today

- **Supported:** "Fine-tuning qwen3-asr-p25-0.6B on about 700 to 1,000 calls of one county's
  dispatch roughly halves word errors, and lifts unit coverage from about 60 % to 95 %, on two
  held-out days of the same county, in the words rather than the format." The caveats:
  - one seed;
  - two days, **between 07:00 and 10:00 and between 19:00 and 22:00** (R1);
  - gold corrected from the merge's drafts (F11);
  - units the model had seen in training (R5).
- **Not supported:** anything about 99 %, about other hours, about unseen streets, about short
  transmissions, about other days at large, about other crews, or about other counties.

### What a paper would need

1. **The blind check** (follow-up action 4), and its agreement with corrected gold, as the
   reference's own error bar. Reviewers will ask, given that police radio transcribers disagree
   at a median of about 26 % (E13).
2. **Held-out gold drawn at random across the day,** on a dozen days or more (R1, R4), and **the
   prospective test block** (follow-up action 19), scored once.
3. **The comparisons of section 4,** each with its interval:
   - seeds (A0);
   - the label-source comparison (L1, L2);
   - the base-model comparison (M1, M2);
   - the context baseline (S3).
4. **The field-level evaluation with abstention** (section 5), with the risk–coverage curve.
5. **Unseen-entity results** (F17), because that is what transfers.
6. **The short-speech, no-speech and cut-audio probes** as reported results (R2).
7. **A public stand-in:** the same code run end to end on a public radio corpus, so a reader can
   repeat every step. The air traffic control corpora are the obvious candidates; their licences
   were not checked here.
8. **Generalization without assuming it.** Air traffic control models did not carry from one
   airport to another (E52), and fine-tuning on one city's police radio and testing on another's
   was worse than using the model off the shelf (E12). Either:
   - a second jurisdiction runs the same protocol (another county's volunteer with a receiver;
     the protocol and code are public); or
   - the paper claims one county, and reports which parts of the method are county-specific (the
     lists, the style guide, the dispatchers) and which are not.

   A second talkgroup class (the tactical talkgroups, after dispatch) is a within-county transfer
   test worth reporting either way.

### Reproducibility without releasing the recordings

- **Release:**
  - the code (already public, BSL 1.1, converting to Apache-2.0);
  - the protocol and the style guide;
  - the scorer, synthetic examples and a generator of synthetic dispatches;
  - the pinned upstream versions;
  - every aggregate result with its counts;
  - the gold snapshot hashes;
  - the public stand-in run, a model card and a datasheet.
- **Do not release** audio, transcripts or labels (`CLAUDE.md`). Dispatch pairs addresses with
  medical complaints.
- **Weights.** ADR 0009 decision 8 allows a Hugging Face release at Frank's call, after a
  memorization check. That check should be a stated test, not a look:
  - generate from blank input, from noise, and from cut training audio, and count the training
    addresses produced;
  - plant a few synthetic canary "addresses" in a training run, then measure how exposed they are
    (E55);
  - a masking attack recovered the right name from 11.8 % of training utterances in one study
    (E77, *stream*, abstract).

  Without it, no release.
- **Replication by others** then means their receiver, their correction page and their lists,
  with our scorer and protocol, and a comparison of their curve with ours.

### A paper

- **Working title:** "Can one listener certify a dispatch transcriber? Sampling, labels and the
  cost of a 99 % precision claim on P25 fire dispatch."
- **Question:** with one county's received P25 dispatch audio and one person's corrections:
  - how far can a 0.6B audio-language model be adapted?
  - which choices matter: the starting model, the label source?
  - what must be true of the reference before a field-level precision claim means anything, and
    can 99 % be shown, with abstention, at a useful coverage?
- **Hypotheses:**
  1. Adaptation halves field errors on held-out days across the whole day, not only where the
     gold happened to be.
  2. The gain on units is a gain on seen units; unseen streets gain far less.
  3. Checked silver adds more than 1 point over gold alone; unfiltered drafts add no more.
  4. With abstention chosen on mined errors, unit precision reaches a one-sided 95 % bound of
     99 % at a coverage fixed in advance, on a prospective block.
- **Outline:**
  1. the channel and the task;
  2. data and labeling (the correction page, the merge, the checks);
  3. the reference and its errors (the blind check, sampling within the day);
  4. the training recipe and the upstream faults;
  5. the protocol and its power (seeds, the prospective block);
  6. results by layer (speech, extraction, validation, end to end) and by hour;
  7. abstention and certification;
  8. what transfers;
  9. limitations and ethics.
- **Venues:**
  - IEEE SLT and Interspeech, where the police radio work appeared (E12, E13). An Interspeech
    2027 long paper is 8 pages plus 2 (paper kit, *stream*); its deadline was seen only on a
    third-party tracker (9 February 2027), which is too soon for this evidence in any case.
  - IEEE ASLI 2027, the merged ASRU and SLT: Singapore, 29 November to 4 December 2027,
    submissions due 21 April 2027 (an IEEE newsletter, *stream*, abstract level; confirm before
    planning on it). This is the realistic first target.
  - TACL or Computer Speech & Language for the longer methods paper.
  - ISCRAM (information systems for crisis response), for the operational framing.
  - The NeurIPS datasets track does not fit: it requires the data to be hosted.
- **Ethics:** recordings received lawfully in the clear are still, in effect, personal data. The
  paper needs an ethics statement and a data-handling section, and every example must be
  synthetic.

## Follow-up actions to be taken

Recorded as the follow-up actions to be taken (Frank, 2026-12-18). The ADR stays PROPOSED:
recording an action here starts none of them. Each starts on Frank's word for its number, one
action per number, and code changes are each test first, on their own branch, as usual.

### From the second reading

Actions 1 to 12 are stated word for word as they were put to Frank on 2026-12-18; "my" is the
reviewer and "your" is Frank. The lines under each say where it comes from and add nothing to it.

1. **Draw held-out calls at random within the day, from 2026-12-18 on.**
   - R1. A change to the correction queue (`bakeoff/label_page.py`, `_turns`): a seeded shuffle
     within each three-hour bin, the empty bins served first.
   - This amends ADR 0013 decision 1, which says how many calls a held-out day gets and not how
     they are chosen.
2. **Top up the three dev days with 24 random calls each from the thin hours.**
   - R1; section 4, P2. Four calls from each of the six thin three-hour bins of 2026-12-04,
     2026-12-09 and 2026-12-15.
3. **Top up the three test days the same way.**
   - 2026-12-06, 2026-12-11 and 2026-12-16. They stay unscored until the final model, and the
     top-up is then reported apart from the original test gold.
4. **Run the blind check first, and let it decide whether the top-ups are made blind.**
   - ADR 0013 decision 2, owed since 2026-12-13; section 4, P1, which keeps the first reading's
     design of 40 calls and ADR 0013's rule.
5. **Make a probe set of 40 short dev clips with words.**
   - R2; section 4, P3. Clips of 2 to 8 seconds from dev days, corrected by ear.
6. **Leave the short empties out of builds until that probe is read (my recommendation), or keep
   them in and test leaving them out.**
   - R2; arm L3 of section 4 tests whichever way is not the reference.
   - Leaving them out amends ADR 0014 decision 4 for as long as it holds.
7. **Restate the bar: units counted by call with a coverage floor, time from the clock, talkgroup
   reported only, address given its own measure.**
   - R3; the table and the arithmetic are in section 5, "The 99 % bar, restated so it can be
     shown": a one-sided exact 95 % lower bound of 99 %, with the count it rests on, coverage
     beside it, per-day rows, and planned for power (about 1,000 to 2,000 decisions), not the
     best case.
   - This amends ADR 0009 decision 2, and replaces its "Telling 99 % from 97 % takes a few
     hundred units".
8. **Put new held-out gold on new days, about 25 random calls each.**
   - R4. Roles are fixed in advance, as now.
9. **Fix one written form for the box area, and hear the 5 or 6 dev calls where an arm wrote four
   digits and the gold did not.**
   - R6. The form goes into `docs/transcript-style.md`, checked against the county's fire-box
     list.
10. **Run the review's section 4 as `mcfrs-asr-3`; each launch still needs your approval.**
    - Section 4 of this ADR: stage 0, nine runs in stage 1, more seeds for at most two arms in
      stage 2. About 2.6 hours and $5.
    - This amends ADR 0013: "Decided 2026-12-14" item 3 (one build instead of a fold per day, for
      this round), "Added 2026-12-15" items 1 to 3 (the half and quarter arms are dropped), and
      `infra/aws/recipe_plan.py`. The reference recipe itself is unchanged.
11. **Mine errors on the training days after that run.**
    - G3. Three runs, each leaving a third of the training days out; only disagreements on a
      unit are heard.
12. **Decide whether a paper is a goal.**
    - Section 7. If yes, its list becomes part of the plan, its claim is the one stated there,
      and the memorization test (canaries and blank input) is written before any weights leave
      the account.

### Kept from the first reading

These were its decisions 2, 3, 5 to 10, 12 to 14 and 16, with the second reading's corrections
applied.

13. **Fix the scorer before the run** (F7, F8, R6):
    - in the word error rate, numbers are cut at punctuation;
    - unit precision is also reported with unjudged units counted wrong;
    - a box area or a time written where the gold has none is counted;
    - every report carries a hash of the gold in force, and every change to held-out gold after
      the first hash is logged;
    - the rehearsals' arms are re-scored on the same gold.
14. **Write what stage 0 needs before the run:**
    - the three probes (ADR 0013 decision 12), and the short-speech probe of action 5;
    - context-word and language options in `bakeoff/serve.py`;
    - token scores in its reply (H5);
    - a way to apply the encoder's windows to the stock models (F18, S5), if it can be written in
      time.
15. **Held-out days are drafted only by the untrained engines,** never by a trained model, and
    get no notes beside their drafts.
    - This amends ADR 0013 decision 13: "days it did not train on" becomes "training days it did
      not train on".
    - It also changes the correction page's notes for held-out calls.
16. **Re-hearing of held-out gold is symmetric.** Whenever gold that disagrees with a list is
    brought back, as many gold calls that agree are brought back with it, at random and unmarked.
    The effect of re-hearing can then be measured, and the reference does not drift one way.
17. **Make field gold for the test days, apart from the matcher,** and score the matcher and the
    field-reading code on gold transcripts (section 5; G1). Units, box area and time are read by
    code and confirmed once by a person; call type is filled by hand. Without it ADR 0009's bar
    cannot be scored.
18. **Choose the abstention signal on the mined errors of action 11, and the way its threshold is
    certified, before the test days are scored.**
    - Compare risk–coverage curves for span confidence, decode disagreement and engine agreement
      (H5, H6). The dev days cannot do this: they hold five wrong units (R5).
    - Pick the threshold by a procedure that controls the error rate with stated confidence.
19. **Hold out a prospective block now:** the last full week of collecting (by today's stop,
    shift days 2027-01-22 to 2027-01-28; the last week before an earlier stop, if collecting
    stops early).
    - It joins `config/splits.json` as test.
    - It is used for nothing (no labeling, no tuning, no look) until the final model is frozen.
    - Then its calls are drawn at random (action 1), corrected blind and scored once.
    - This turns ADR 0009's "As built" idea of a fresh day a month into a rule.
20. **Hear a random 40 of the empty silvers that train** (F16). Keep the rule only if at most one
    holds words.
21. **Read comparisons with a Holm correction, and claim "as good as" only within the margin of
    1.0 point that section 4 states** (F3). This amends ADR 0013 "Decided 2026-12-14" item 3,
    which keeps its tie rule.
22. **State the final model's training as passes over its data,** fixed before the bake-off reads
    out (F6). This amends ADR 0013 "Added 2026-12-15" item 7.
23. **Fix the launcher before the run:**
    - set `accepts_loss_kwargs = False` in the hook (F19);
    - record the attention path each run actually used (F18); an argument alone does not change
      it;
    - make `--freeze audio` freeze the encoder and leave the projector trainable, with the old
      behaviour kept under another name (F20).
24. **Decide whether to add the project's measurements to the open upstream issues** #213 and
    #216 (E8): a public comment, from Frank's account. The default is no; nothing needs it.

### Where the first reading's sixteen decisions went

| First reading | Now |
|---|---|
| 1, run its protocol | action 10, with section 4 as amended |
| 2, scorer fixes | action 13 |
| 3, stage 0 options | action 14 |
| 4, the blind check | action 4 |
| 5, held-out drafts | action 15 |
| 6, symmetric re-hearing | action 16 |
| 7, field gold | action 17 |
| 8, the abstention signal chosen on dev | action 18, on mined errors |
| 9, the prospective block | action 19 |
| 10, the empty silvers | action 20 |
| 11, restate the bar | action 7, with the fields changed |
| 12, Holm and a margin | action 21 |
| 13, steps as passes | action 22 |
| 14, launcher fixes | action 23 |
| 15, a paper | action 12 |
| 16, comment upstream | action 24 |

### The word given, 2026-12-18

Frank gave his word that afternoon for the actions as they were put to him by number, in one
answer. The ADR stays PROPOSED: section 4 has not run, and each launch still needs his approval.
By number:

- **Started as code,** each test first on its own branch, each commit and merge his to approve:
  1, 13, 23; 15 and 16 (the correction page shows no note on a held-out call); 19 (the week
  joins `config/splits.json`, and a build allows a held-out day that is not recorded yet); 6 (a
  build leaves the short calls without speech out of training unless told to keep them); and the
  tool for 4 (`mcfrs_transcribe/blind_check.py`).
- **Decided as written above, with no code of their own yet:**
  - 7: the bar is the one section 5 states;
  - 8: each new held-out day gets about 25 calls drawn at random;
  - 6: the short empties are left out until the probe of action 5 is read, and arm L3 of section 4
    then tests keeping them;
  - 21 and 22;
  - 24: no comment upstream.
- **Waiting on Frank's listening,** in this order: 4, 5, 9, 20, then 2 and 3, blind or not as 4
  turns out.
  - **All heard by 2026-12-21,** but for action 3: the set of action 5 is whole (40 short dev
    calls with words); the calls of action 9 were heard again and saved as they stood, and
    the form is fixed ("Amended 2026-12-21", item 7); of the 40 empty silvers of action 20
    none held words, so the rule is kept; the dev days' top-up of action 2 is done (72 of 72);
    the test days' top-up of action 3 is deferred until before the final model (item 6).
  - **Action 4, the blind check, is dropped** (Frank, 2026-12-19, after typing 4 of its 40
    calls). His reason: the point of speech recognition is that it does better than a person
    transcribing, and a person plainly leans toward the transcript being corrected; two hours
    of typing are not needed to prove that. This sets aside ADR 0013 decision 2 and section
    4's P1.
    - *What it means:* the lean of the gold toward its draft is taken as given and its size
      is not measured. Held-out gold goes on being corrected from the plain merge of the
      three engines (action 15), and the top-ups (2, 3) are done that way.
    - *What Claude adds:* a transcript typed cold from radio audio is not a better truth
      than a corrected one, so the check could not have told the draft's pull from typing
      errors, and its rule would likely have fired on those alone. What stays open is
      whether the lean favors arms that start from the drafting engine's own family over
      arms that do not (M1, M2): ADR 0016, Q11.
    - The tool stays in the repository, unused (`mcfrs_transcribe/blind_check.py`).
  - **Action 5, the short-speech set, is corrected from a draft** (Frank, 2026-12-21: the
    requirement to type from the audio alone went with the blind check). `short-set bring
    --transcripts` brings each engine's transcript with a waiting call, and the plain merge
    then drafts it like any held-out call (action 15).
    - *What it means:* the set's gold leans toward its draft as the other held-out gold does.
      The draw is unchanged, so which calls are heard is still no engine's choice.
    - *What Claude adds:* an engine can write words on a call without speech, and the merge
      may keep them, so a draft with words is not by itself a sign of speech; the reading
      counts calls a person found words in.
    - *That day:* the merge drafted the 40 calls then waiting, all with words. All 40 were
      saved with words, 29 as the draft stood and 11 edited, and with the 4 heard before
      without a draft the set was whole. The 8 calls of the draw whose gold has no words
      were heard on 2026-12-17, before the draw.
- **After those:** 14, then 10, 11, 18 and 17.
- **Open:** 12, whether a paper is a goal.

Since that evening the block is sealed: `config/sealed-days.json` lists its days, and
`bakeoff select` keeps their calls out of every corpus, so that it is "used for nothing" as
action 19 says. The same evening 14, 21 and the code of 10 were written (the run plan, stage 0
as its steps, the readout); none of it has run on a GPU. `docs/RESUME.md` has where each stands.

**Later that evening Frank decided the three things section 4 left unsaid.** Each was put to him
with its alternatives, by number.

- **S3's words: the box area comes from a first transcript of the call.** Section 4 gives a
  call "the units of the first-due stations for the box area", and a call's box area is not
  known before it is transcribed.
  - *Decided:* the box is the one the same model's own first transcript of the call names. A
    product would do this with two passes. A box given for a call from elsewhere wins over the
    transcript's, where there is one.
  - *The station* is read through the county's list of box areas, not from the written
    digits alone. A dispatcher says a box as its two numbers ("twenty-five one" for 2501), so a
    transcript often writes fewer than four digits, and "251" may be 0251 or 2501. A written
    box names a station only when every box on the list that is said that way has the same
    one; otherwise the call gets no words. This is also a fact for action 9: the short forms
    in the gold are how the box was said.
  - *The units* are that one station's on the pinned roster, in the roster's order, ten at
    most, written in the form the whole-roster control is written in.
  - *Made by* `bakeoff.probes context ten`; the plan takes the file with `--context-ten`.
  - *What it can reach* (measured that evening on the Pi, dev days, counts only): of 144 gold
    dev calls, 104 name a box area. The untrained model's first transcript names a box on 61
    of those, and the same number as the gold on 42. So the arm gives words to under half the
    dispatches before the station rule drops any, which is part of what S3 measures.
  - *Rejected:* the box from the gold label (the label would help the model it scores; at
    most a ceiling); one fixed short list for every call (simple, and no test of the
    hypothesis that the right ten matter).
  - *Two arms* (Frank, 2026-12-19). The first is the one above, the box read from a
    transcript for every call. The second is served the same way with a file in which a box
    area was given for the calls that have one (`context ten --boxes`), and reads the
    transcript's for the rest. Read against the first, it says what knowing a call's box
    area is worth. The plan takes it with `--context-given`; each of its steps (`s3-given`)
    runs right after the first arm's own, and both are scored in the one command.
- **M2's batch is measured before it is chosen, and whatever happens fails safe.**
  - *Decided:* a short first session runs the 1.7B model's gates at batch 8, 4 and 2. M2
    trains at the largest batch whose gate passes, with the accumulation that keeps an
    optimizer step at 8 lines; that batch is written here before the run. If none passes, M2
    is left out and the base-model question stays open on this card.
  - *His condition:* nothing may crash the session or lose data. So a gate that runs out of
    memory ends as a failed gate with the step it reached and the peak before it on file,
    every rung is optional and none waits on another, and `m2-s1` is optional as its gate is:
    whatever the 1.7B model does, what ran before it is on the Pi and the instance is ended.
  - *Why a ladder and not batch 4 outright:* weights, gradients and the optimizer's two
    averages take 16 bytes a parameter in float32. For the 0.6B model that is about 12.5 of
    its 27.5 GB peak (`docs/rehearsal-2026-12-15.md`). For a model near 2 billion parameters it would
    be near 32 GB of a 46 GB card before any audio, so halving the batch may not be enough.
    This is arithmetic, not a measurement; the ladder is the measurement.
  - *Not decided:* what M2 does if no batch fits (bfloat16 weights at batch 8 is the
    candidate: the first rehearsal could not tell the precisions apart on 85 calls). And one
    more A0 run at M2's batch and accumulation, to show accumulation alone changes nothing,
    if M2 trains with it.
  - *Made by* `recipe_plan.py first`, under a run name of its own: `mcfrs-asr-4` (Frank,
    2026-12-19). `mcfrs-asr-3` stays the name of section 4's run, though it comes later.
  - *Measured 2026-12-19* (`docs/first-session-2026-12-19.md`): no rung passed. The model
    has 2,038,052,480 parameters, and 38.0 GB is in use after the first optimizer step
    whatever the batch, against a limit of 35.6 GB (four fifths of the card). Batch 8 ran out
    of memory at the second step; batch 4 ran three steps and peaked at 39.3 GB; batch 2 at
    38.0 GB. By the rule above M2 would be left out.
  - *Decided 2026-12-19, after that measurement* (Frank, on Claude's recommendation; the
    routes are in ADR 0016): **M2 trains at batch 4 with accumulation 2 on this card.**
    - The gate's margin is waived for this arm alone: M2's gate allows nine tenths of the
      card where the others allow four fifths. Batch 4 was measured at 88 %.
    - **A1 is added as its control:** A0 trained at batch 4 with accumulation 2. Read
      against A0 it says what that alone does; M2 read against A1 differs in its start
      alone. Stage 1 is ten runs.
    - *Rejected:* a bigger card (`g7e.2xlarge`, 96 GB, about $3.36 an hour) for the whole
      run, which pays about twice the rate for arms that barely use the GPU; a bigger card
      for M2 alone, which needs the launch policy, the launcher and the image changed
      first and an A0 on that card besides; bfloat16 weights, a departure in precision
      where this one is in how a batch is split.
    - If M2's training runs out of memory all the same, it is an optional step: the rest
      of the run is on the Pi and the instance is ended.
- **`b0-plain`, `b0-saved` and the reading "worse" stay.** The two steps show what section 4
  assumes: that keeping token scores changes no transcript, and that the route an arm's
  checkpoint takes to disk changes none. Both are optional and together cost about ten
  minutes. "worse" is a fourth reading for action 21: a system whose Holm interval lies wholly
  on the bad side of zero and that is not "as good as". Without it the whole-roster control, if
  it fails clearly as G7 expects, would read "not told apart at this size". Neither word adopts
  an arm, so no decision rule changes.

## Amended 2026-12-21, before the run

Section 4 says a change is written here before the run, never after. On 2026-12-21 Claude read
the ADRs against the plan and the builds and found six places where they disagreed; Frank then
approved preparing `mcfrs-asr-3` **as an exploratory screening experiment** and set thirteen
conditions. Each item below says what stood, what holds now, and why. Nothing above is
rewritten; section 4 carries a pointer where an item changes it.

1. **What the run is.** A screen. A finding on one seed is exploratory and adopts nothing; the
   reference recipe is kept wherever the evidence is inconclusive (item 12).
2. **L3 keeps the short empty calls; the reference leaves them out.**
   - *What stood:* section 4's table and its reading rule call L3 "A0 without the short empty
     calls". "The word given" (action 6) had already made leaving them out the reference, with
     L3 testing the other way, and the builds follow that.
   - *Checked on the builds of 2026-12-21:* `mcfrs-asr-3-l3`'s training lines are
     `mcfrs-asr-3-a0`'s 2,120 and 262 more, every one of the 262 with an empty text; no line
     of the reference is missing or changed. Lines with an empty text: 12 of 2,120 in the
     reference (calls of 8 seconds or more without speech), 274 of 2,382 in L3.
   - *Optimizer exposure:* both train 1.13 passes over their own lines (F6), so L3 takes 336
     steps to the reference's 300. A line with speech is seen as often in both; L3 has 36 more
     optimizer steps, 12 %, and its schedule runs over those. So L3 differs from A0 in the 262
     empty lines and in the steps the equal passes bring, and in nothing else.
   - *The reading, in place of section 4's:* builds go on leaving the short empties out unless
     L3 writes text on fewer calls without speech, leaves no more short calls with words empty,
     and is as good as A0 on full-length speech.
3. **S5's rule for training is deferred; S5 is still measured.**
   - *What stood:* if a stock model gains from the encoder's windows by more than the floor,
     M1 and M2 train with the windows applied, decided before stage 1 starts.
   - *Why it could not hold:* no option trains with the windows, and the driver goes from
     stage 0 into stage 1 by itself. A gate between the stages could only have stopped M1 and
     M2, not trained them as the rule asks, so the order of the steps would have decided.
   - *Now:* M1 and M2 train with full attention whatever S5 shows, and are read as that. If
     either stock model with the windows beats itself without them by more than the floor,
     training with the windows is an arm of a later round, once it can be done. The plan prints
     this where it printed the rule.
4. **Size.** (Later the same day: 42 steps and about 350 minutes with the two label arms, and
   about 7 minutes more for each arm that keeps its checkpoints. ADR 0017's two amendments.)
   Section 4 gives about 2.6 hours and $5, with 45 minutes for stage 0. With the
   builds of 2026-12-21 (281 dev calls to score, both arms of S3, A1, the second serving of
   item 8) the plan is 40 steps and about 280 minutes by `recipe_plan.py`, which says its
   training runs are timed low by about 4.7 minutes each: about 330 minutes and $10.20 at
   $1.861 an hour. The cap is 420 minutes, at most $13.03; `bakeoff.aws` allowed 360 and now
   allows 420 (`MAX_CAP_MIN`).
5. **Preflight, and the configuration a run really has.**
   - The two tests of the launcher that need the training environment
     (`bakeoff.tests.test_weight_movement`, `bakeoff.tests.test_gate_tools`) had never run on a
     GPU. They now run on the instance at the start of every gate step, before any gate, and a
     failure or a skipped test stops the step; the reference gate is a session's first step.
   - The 2 % warmup and the linear schedule are defaults of Qwen's script at the pinned commit
     (`--warmup_ratio 0.02`, `--lr_scheduler_type linear`, `--lr 2e-5`; read 2026-12-21), and
     nothing of ours sets them. `job_checks.py schedule` reads the rates a run's trainer
     logged: two earlier reference-recipe runs (`mcfrs-asr-2/ref-f1204-s1`,
     `mcfrs-asr-1/bf16-2e5`) show a warmup of 6 of 300 steps and then a line to zero.
   - Each trained step of this session is checked the same way when it is back, `a0-s1` first,
     and the result is in the run's manifest (item 13). The driver does not stop on it: a check
     that fails after a run's training time should be read by a person, not end the session.
6. **The test set stays frozen.** The test days' top-up (action 3; section 4, P2) is deferred
   until before the final model. No step of this session transcribes, reads or scores a test
   call: every step scores the dev calls.
7. **The box area, fixed before any result is read** (action 9; section 4, P4). A dispatcher
   says a box as its two numbers, and a label writes what was said: "25 dash 1", "251" or
   "2501". The scorer counts two written forms as one box when a way of saying the one is a way
   of saying the other, and two boxes written whole as the same only when they are the same
   number (`mcfrs_transcribe/score.py`, `same_box`). The seven dev calls of action 9 were heard
   again on 2026-12-21 and saved as they stood. The word error rate still reads the number as
   written.
8. **An identical checkpoint transcribed twice is not traded for an arm.** B0's two runs stay
   the first steps after the gates and stop the session if they fail. `a0-s1`'s checkpoint is
   also served a second time right after it is trained, before any other arm (ADR 0016, Q4).
   The cap cuts from the end of the plan, where M2 is.
9. **Gold alone and silver alone at the reference's optimizer steps: looked at, not added.**
   (Superseded the same evening: both were added. ADR 0017, "Amended 2026-12-21, evening".)
   - *Gold alone, 300 steps:* 230 lines, 10.4 passes. L1 is gold alone at the reference's
     passes (30 steps), so it answers "at equal exposure of each line" and not "at equal
     steps". The comparison would say whether the silver adds anything that more steps on gold
     do not. Its limit: ten passes over 230 lines and one pass over 2,120 differ in repetition
     as well as in data, and T1 is the only arm that shows what repetition does.
   - *Silver alone, 300 steps:* 1,890 lines, 1.27 passes. No arm answers it and no build
     option makes it. It would say what the gold adds. Its limit: the silver and the dev gold
     both come from the engines' merged drafts, so a silver-only model may be flattered (ADR
     0016, Q11).
   - *Cost of each:* one more training run, about 12 minutes and $0.37. Gold alone needs a
     step count the plan can state apart from passes; silver alone needs a build option too.
     Neither is in the plan; adding one is Frank's to decide.
10. **Dev results are reported in three parts,** fixed on 2026-12-21 from the reference build's
    281 dev calls, as lists on the Pi (`corpus/label/strata/mcfrs-asr-3/`, with their hashes):
    225 full-length calls with speech, 44 short calls with speech, 12 calls without speech.
    - The ranking measure of section 4 is read on the full-length calls with speech.
    - The short calls with speech are their own part: no arm trains on short speech.
    - The calls without speech are a challenge set, reported as counts: most were picked
      because the starting model fails on them (ADR 0014), so they are not a sample.
11. **A sensitivity reading without 17 calls.** 17 dev calls of 2026-12-15 were corrected, on
    2026-12-17, from a draft made another way than the plain merge of the three engines, before
    action 15 held on that day. Every comparison is also read without them (208 full-length
    calls with speech), and a finding that changes its reading there is said to.
12. **What moves an arm on,** stated before the launch:
    (Superseded the same evening by ADR 0017, "What moves an arm on", which adds units, numbers,
    writing what is not there, annotation and computation to word errors.)
    - *To more seeds (stage 2):* an arm whose seed 1 differs from `a0-s1` on the ranking
      measure by 1.0 point or more and by more than the three seeds of A0 differ among
      themselves, or whose guard moved. At most two arms.
    - *To adoption:* never on one seed. With three seeds, section 4's "How it is read" holds.
    - *Otherwise* the reference recipe stands, and the arm is reported as not told apart at
      this size.
13. **A manifest of each session,** (later the same day it also holds each step to what the plan
    states and names any discrepancy, and carries the kept checkpoints' hashes and a run's time
    by checkpoint: ADR 0017) `infra/aws/run_manifest.py`: the builds' hashes, options
    and counts, each model's repository and pinned revision, each step's configuration, seed,
    effective batch, optimizer steps and exposure, the software pins, the machine and the
    decoding configuration, as one JSON file. It is made before the launch and again after the
    session, when it adds what each step left and whether its schedule was the recipe's.

## Alternatives considered

- **Run the plan in `recipe_plan.py` as it is.** It costs $18 and runs cleanly. But it answers
  mostly questions below its floor, and leaves the base-model, label and context questions to a
  later round (F1, F2).
- **Run that plan with more seeds.** Seeds narrow only the seed part of the interval (F1). The
  calls part is the larger, and only more scored gold shrinks it.
- **Run this ADR's first protocol as written,** with its day-slope, frozen and averaging arms.
  The slope changes no decision while collecting is free and a run takes 28 minutes, and the
  frozen and averaging arms have nothing to be judged on yet (section 4, "Left out").
- **Skip the bake-off and wait for January's data.** The base-model, label and context answers do
  not need January.
- **Keep correcting held-out days in time order, and weight the hours afterwards.** A bin with
  no gold cannot be weighted (R1).
- **Keep the bar's four fields and plan each for power.** Talkgroup can never reach its count,
  and time does not need a model (R3).
- **Make the 99 % bar a goal for word errors.** Word errors do not measure the product (F10, E19).
- **Use the trained model as a fourth vote in the merge** (ADR 0013 decision 13 as written). Its
  errors correlate with the merge's (F15), and on held-out days it anchors the reference (F13).

## Consequences

- **Code, each test first:**
  - the queue's random draw (action 1), and a way to correct a call without seeing its draft if
    the top-ups are made blind (action 4);
  - the scorer fixes (action 13);
  - the launcher fixes (action 23);
  - the stage-0 options and probes (action 14);
  - two options in `bakeoff/dataset.py` and a starting-model option in `train-job.sh`
    (action 10);
  - `recipe_plan.py` rewritten for section 4.
- **The style guide has a version that every label carries.** A new written form for the box
  area (action 9) is a new version, and `bakeoff/dataset.py` refuses labels in another version
  until they are converted.
- **Frank's time:**
  - the blind check, about 2 hours;
  - the top-ups, 144 calls over 3 to 4 sessions;
  - the short-speech probe set, about 30 minutes;
  - the empty-silver audit, about 30 minutes;
  - field gold on the test days, the most of all.
- **ADRs this changes, once accepted:**
  - 0009: decision 1's baselines get run; decision 2's bar is restated, its fields included;
  - 0013: decisions 1, 2, 11 and 13, and items in "Decided 2026-12-14" and "Added 2026-12-15";
  - 0014: decision 4, while action 6 leaves the short empties out.

  Each later ADR supersedes rather than edits, as usual.
- **The bake-off date (about 2026-12-19) slips** by the time the listening and the code take.
  The protocol is cheaper to run, so nothing is lost in money.

## Open

- How large the post-editing bias is: the blind check.
- Whether the trained model goes quiet on short speech: the probe of action 5.
- Whether the test days' gold sits in the same two windows as the dev days'. The code is the
  same; it was not measured.
- The coverage floor for units, and the measure for the address (action 7).
- Whether the stock models gain from the encoder's windows by more than the floor (S5).
- The memory and step time of Qwen3-ASR-1.7B in float32 on the 48 GB card (M2's gate).
- What makes a good retention set before the tactical talkgroups have gold.
- Whether the matcher, given ten candidates per call, keeps its precision.

## Evidence register

Each line says what supports what. Sources marked *preprint* are not peer reviewed. The
streams opened every source below at the address given. Claude re-checked E5 to E8 in the code
and on GitHub, and E55 on arXiv. E58 onward were added by the second reading, and say for each
source who opened it.

**Measured and computed here (2026-12-17; scripts kept in `corpus/review-2026-12-17/`, not
tracked):**

- **E1. Paired noise between arms** (`noise_floor.py`).
  - Method: the stored transcripts of runs `mcfrs-asr-1` and `-2`; current gold on 2026-12-04 and
    2026-12-09 only; `score.score_call` per call; paired word error difference, bootstrapped
    within day 4,000 times.
  - Used in: F1, F12, finding 5.
- **E2. Format-only share of word errors** (`style_share.py`).
  - Method: `bakeoff/wer.py` tokens, then unit type words mapped to prefixes, phonetic letters to
    letters, and leading zeros dropped.
  - Result: on 71 fully heard dev calls, the share is under 2 % for every system: the untrained
    model, two trained arms and the three engines.
  - Used in: finding 6.
- **E3. Exact binomial bounds and power** (`power.py`, `scipy`). Used in: finding 3, section 5.
- **E4. `infra/status.sh`,** 2026-12-17 21:31 Eastern. Used in: context.

**Upstream code and models:**

- **E5. `QwenLM/Qwen3-ASR`, `finetuning/qwen3_asr_sft.py`** at `7c6daf77`, the pin, which is
  `main`; the script is unchanged since its first commit.
  - The model loads in bfloat16 (lines 248-253).
  - Labels and masking (lines 124-150).
  - The forward patch takes `**kwargs` (lines 31-60).
  - Used in: F19, F21.
- **E6. `qwen-asr` 0.0.6** (PyPI), `core/transformers_backend/`:
  - `modeling_qwen3_asr.py`:
    - the encoder layers are called without a mask (727-731);
    - the windows go to FlashAttention-2 only (509-510);
    - `_prepare_attention_mask` is unused (649);
    - `proj1` and `proj2` are inside the audio tower (630-632);
    - the loss ignores `num_items_in_batch` (1245-1247);
    - token scores pass through `generate`.
  - `processing_qwen3_asr.py`: left padding by default.
  - Used in: F16, F18, F19, F20, H5.
- **E7. transformers 4.57.6:**
  - `trainer.py`: 635-641 (`accepts_loss_kwargs`), 4059-4064 (normalising for accumulation);
  - `trainer_callback.py`: 601-606 (a save at the last step);
  - `optimization.py`: 99-102 (warmup starts at 0);
  - the defaults of `training_args.py`: weight decay 0, clip 1.0, fused AdamW.
  - Used in: F6, F19, F21.
- **E8. Upstream issues** in `QwenLM/Qwen3-ASR`, with state and date checked 2026-12-17:
  - #70: left padding breaks the prefix mask (closed by the stale bot, 2026-02-06);
  - #212: its fix (open);
  - #213: the encoder windows are not applied on SDPA or eager (open, 2026-09-19);
  - #216: the loss is scaled by GPUs × accumulation (open, 2026-10-05);
  - #232: no-speech hallucination after fine-tuning (open, 2026-12-15);
  - #106: context written into the output (closed).
  - Used in: F16, F18, F19, F22, H1.
- **E9. "Qwen3-ASR Technical Report",** arXiv 2601.21337 (January 2026).
  - Context tokens in the system prompt are trained "as background knowledge", with no numbers
    reported.
  - No speech is written as `language None<asr_text>`.
  - The 0.6B model is Qwen3-0.6B, a projector and a 180M-parameter encoder.
  - Used in: H1, S4.
- **E10. `trunk-reporter/qwen3-asr-p25-0.6B`** at `ec57b5c`, which `AuggieActual/...` redirects
  to.
  - Card: encoder "frozen (317M)", batch 64, 3 epochs, a citation to an unrelated paper.
  - Training loss 128 to 2.0, against an evaluation loss near 0.25.
  - Used in: F23.
- **E11. `thomaseibner/qwen3-asr-0.6b-us-atc-v1`,** card and `training_args.json`: the same
  script and commit, batch 2 × accumulation 32, bfloat16. Used in: F23.

**Radio, air traffic control, entities, biasing:**

- **E12.** Chaparala, Huang, Morgan, Miller, Field. "Pretrained ASR Pseudo-labeling for Noisy
  Police Audio." IEEE SLT 2026 (accepted). arXiv 2609.30469.
  - Qwen3-ASR-1.7B and Whisper on police radio.
  - A language-model judge filter beat confidence filters, which failed.
  - Iterating barely helped.
  - Training on another city's data hurt.
  - Normalising numbers moves word errors.
- **E13.** Srivastava, Chou, Shroff, Livescu, Graziul. "Speech Recognition for Analysis of Police
  Radio Communication." IEEE SLT 2024. arXiv 2409.10858.
  - Transcribers disagree at a median of 25.9 % to 28.9 % word errors.
  - About 13 % of utterances hold an unintelligible part.
  - Digits and codes are hardest.
- **E14.** Janak et al. "Conducting Mission-Critical Voice Experiments with Automated Speech
  Recognition and Crowdsourcing." arXiv 2509.13724 (2025): P25 Phase 2 and AMR-WB; Phase 1 not
  tested.
- **E15.** Stein, Winkler, Schwenninger. "Harmonic Distortion in the TETRA Channel and its Impact
  on ASR." DAGA 2012. A model trained on the simulated codec scored 62.8 % on real radio, against
  42.3 % trained on real radio.
- **E16.** Kocour et al. "Boosting of Contextual Information in ASR for Air-Traffic Call-Sign
  Recognition." Interspeech 2021, 3301-3305: callsign accuracy +27.1 points.
- **E17.** Nigmatulina, Zuluaga-Gomez, Prasad, Sarfjoo, Motlicek. "A two-step approach to
  leverage contextual data: speech recognition in air-traffic communications." ICASSP 2022.
  arXiv 2202.03725: recognize, extract, match; +53.7 points.
- **E18.** Zuluaga-Gomez et al. "Lessons Learned in ATCO2: 5000 hours of ATC Communications for
  Robust ASR and Understanding." arXiv 2305.01155: realistic lists of 140 to 214 entities;
  oracle lists far better.
- **E19.** Helmke et al. "Measuring Speech Recognition and Understanding Performance in ATC Domain
  Beyond Word Error Rates." SESAR Innovation Days 2021: recognition, error and rejection rates per
  command; command recognition above 96 % at word errors above 2.5 %.
- **E20.** Huber, Waibel. "How to Recognize New Words: A Comparison Between Context Biasing
  Methods and Speech LLMs." arXiv 2608.05759 (2026), *preprint*.
  - Qwen3-ASR-1.7B: biased-word errors 11.28 → 15.69 and 24.52 → 48.32 with 250 distractors.
  - Robust at 10 distractors.
- **E21.** Andrusenko et al. "Fast Context-Biasing for CTC and Transducer ASR models with CTC-based
  Word Spotter." Interspeech 2024. arXiv 2406.07096: precision 0.97 → 0.89 → 0.83 as lists grow.
- **E22.** Jogi et al. "Improving Rare-Word Recognition of Whisper in Zero-Shot Settings." IEEE SLT
  2024. arXiv 2502.11572: non-list word errors rise with a prompt list.
- **E23.** Wüstenbecker, Ohneiser, Kleinert. "Can YouTube Stream Recordings Improve Speech
  Recognition for Air Traffic Control?" Journal of Open Aviation Science 4 (2026).
  doi:10.59490/joas.2026.8477.
  - A language model merging three engines: 37 % relative better than the best one.
  - A student trained on the merged labels.

**Labels, references, self-training:**

- **E24.** Prakash et al. "Better Pseudo-labeling with Multi-ASR Fusion and Error Correction by
  SpeechLLM." Interspeech 2025. arXiv 2506.11089: label word errors 14.36 (ensemble), 11.60
  (text language-model merge), 9.30 (speech language-model merge).
- **E25.** Gao, Sun, Cao, Du. "Human Transcription Quality Improvement." Interspeech 2023. arXiv
  2309.14372.
  - 3 % against 6 % label errors cost 0.46 to 1.38 points.
  - "80 h at 5 % ≈ 5 h clean" is read off Figure 3.
- **E26.** Rangappa et al. Interspeech 2025. arXiv 2506.03681: a three-engine agreement filter;
  100 h against 7,500 h on one dataset; one seed.
- **E27.** Ma, Qian, Gales, Knill. "ASR Error Correction using Large Language Models." arXiv
  2409.09554: GPT-4 beat voting; GPT-3.5 not always.
- **E28.** Koluguri et al. "Granary." Interspeech 2025. arXiv 2505.13404: about 61 % of hours kept
  after filters.
- **E29.** Popović, Arčan, Lommel. "Potential and Limits of Using Post-edits as Reference
  Translations for MT Evaluation." EAMT 2016. ACL Anthology W16-3410: each system scores best on
  its own post-edit.
- **E30.** Zhou et al. JAMA Network Open 2018. doi:10.1001/jamanetworkopen.2018.0530: errors
  survive review of speech-recognition drafts.
- **E31.** Kim, Garg, Peng, Garg. "Correlated Errors in Large Language Models." ICML 2025. arXiv
  2506.07962.
- **E32.** Kudryavtsev et al. "Text-Only LLM Correctors Break Correct Transcripts." arXiv
  2610.30385 (2026), *preprint*.
- **E33.** Keren, Zhou, Kalinli. "Token-Weighted RNN-T for Learning from Flawed Data." arXiv
  2406.18108.

**Training:**

- **E34.** Micikevicius et al. "Mixed Precision Training." ICLR 2018. arXiv 1710.03740.
- **E35.** Zamirai, Zhang, Aberger, De Sa. "Revisiting BFloat16 Training." arXiv 2010.06192:
  bfloat16 weights cost BERT 84.26 → 77.53 on MNLI; float32 weights or stochastic rounding
  recover it.
- **E36.** Rae et al. "Scaling Language Models: Methods, Analysis & Insights from Training
  Gopher." arXiv 2112.11446, Appendix C.2.
- **E37.** Dodge et al. "Fine-Tuning Pretrained Language Models: Weight Initializations, Data
  Orders, and Early Stopping." arXiv 2002.06305.
- **E47.** Biderman et al. "LoRA Learns Less and Forgets Less." TMLR 2024. arXiv 2405.09673.
- **E48.** Wortsman et al. "Robust fine-tuning of zero-shot models" (WiSE-FT). CVPR 2022. arXiv
  2109.01903.
- **E49.** Vander Eeckt, Van hamme. ICASSP 2023. arXiv 2210.15282: averaging old and adapted
  speech models against forgetting.
- **E50.** Zolkepli. "How to Reduce Whisper Hallucination." arXiv 2609.32560 (2026), *preprint*,
  single author. With Wang et al., "Calm-Whisper," Interspeech 2025, arXiv 2505.12969: training
  the whole decoder on non-speech alone broke speech recognition.
- **E51.** Koenecke et al. "Careless Whisper: Speech-to-Text Hallucination Harms." arXiv
  2402.08021.
- **E52.** Zuluaga-Gomez et al. IEEE SLT 2022. arXiv 2203.16822: data from one airport did not
  generalize to others.
- **E53.** Gandhi, von Platen, Rush. "Distil-Whisper." arXiv 2311.00430: filtering keeps "only the
  easiest samples".
- **E54.** Zhou, Bartelds, Bianchi, Zou. "'Sorry, I Didn't Catch That': How Speech Models Miss What
  Matters Most." arXiv 2602.12249 (2026), *preprint*: 44 % of US street names wrong across 15
  models.
- **E56.** Khurana, Moritz, Hori, Le Roux. "Unsupervised Domain Adaptation for Speech Recognition
  via Uncertainty Driven Self-Training" (DUST). ICASSP 2021. arXiv 2011.13439.
- **E57.** Peyser, Zhang, Sainath, Wu. "Improving Performance of End-to-End ASR on Numeric
  Sequences." arXiv 1907.01372.

**Statistics, selective prediction, privacy:**

- **E38.** Bisani, Ney. "Bootstrap Estimates for Confidence Intervals in ASR Performance
  Evaluation." ICASSP 2004, 409-412.
- **E39.** Liu, Peng. "Statistical Testing on ASR Performance via Blockwise Bootstrap."
  Interspeech 2020. arXiv 1912.09508.
- **E40.** Miller. "Adding Error Bars to Evals." arXiv 2411.00640.
- **E41.** Lakens. "Equivalence Tests: A Practical Primer for t Tests, Correlations, and
  Meta-Analyses." Social Psychological and Personality Science, 2017.
  doi:10.1177/1948550617697177.
- **E42.** Card et al. "With Little Power Comes Great Responsibility." EMNLP 2020. arXiv
  2010.06595.
- **E43.** Angelopoulos, Bates, Candès, Jordan, Lei. "Learn then Test." arXiv 2110.01052.
- **E44.** Geifman, El-Yaniv. "Selective Classification for Deep Neural Networks." arXiv
  1705.08500.
- **E45.** Laptev, Ginsburg. IEEE SLT 2022. arXiv 2212.08703: entropy-based confidence for ASR.
- **E46.** Huo, Zhang, Tang. ASRU 2025. arXiv 2509.07195: overconfident tokens at low SNR.
- **E55.** Carlini, Liu, Erlingsson, Kos, Song. "The Secret Sharer: Evaluating and Testing
  Unintended Memorization in Neural Networks." arXiv 1802.08232. Title and authors checked; venue
  not checked here.

**Added by the second reading (2026-12-18).** Scripts are kept in `corpus/review-2026-12-18/`,
not tracked. A source marked *stream* was opened by a research stream and not by Claude; one
marked *checked* was fetched a second time on 2026-12-18 for its title, authors and the claim
used.

- **E58. Counts on the label records** (`pi_aggregates.py`), dev and training days only.
  - What it counts: what would train, by length and target; where dev gold sits in the day;
    repeats; dev gold by kind; units and streets seen in training; the rehearsal arms by day;
    units by roster and by engine agreement.
  - Its last section, on the short corpus, read the wrong place and printed 0; it is discarded.
  - Used in: R1, R2, R3, R5, R7, F1, F8, F17.
- **E59. Times against the recorder's clock** (`pi_time_check.py`). Used in: R3, R7.
- **E60. Box-area disagreements by kind** (`pi_box_check.py`). Used in: R6, R7.
- **E61. Exact binomial arithmetic in plain Python** (`stats.py`): decisions for a bound; power;
  calls per field; the bad-day simulation; the sequential test; how well three values estimate a
  spread. It reproduces E3. Used in: R3, R4, G8, F21, section 5.
- **E62. `infra/status.sh`,** 2026-12-18 07:07 Eastern. Used in: context.
- **E63. The upstream code, read a second time** by a stream asked neutral questions:
  `QwenLM/Qwen3-ASR` at `7c6daf77` (still the head of `main`; the fine-tuning script has one
  commit), `qwen-asr` 0.0.6 from PyPI (identical to the clone), transformers 4.57.6, torch 2.8.0's
  Adam.
  - Claude checked these quotes in the clone: `qwen3_asr_sft.py` 42-50, 141-148 and 167-199;
    `modeling_qwen3_asr.py` 500-515, 630-632, 649 and 728-732; `processing_qwen3_asr.py` 26-30;
    `trainer.py` 635-641 and 4058-4065; `qwen_asr/inference/utils.py` 432.
  - Read by the stream only: the model has 782,426,112 parameters, 186,376,192 of them in the
    audio tower; 13 audio tokens per second; bfloat16 arithmetic (a step of 2e-5 survives only for
    weights under 0.0078); upstream issues #103, #186 and #201; an explicit `attn_implementation`
    does not reach the nested configuration.
  - Used in: R2, R9, R11, F18, F21.
- **E64.** Novák, Polák, Rysová, Rysová, Bojar. "Towards Automated Spoken Language Assessment: A
  Study of ASR Transcription of Examinations for Non-Native Speakers of Czech." Prague Bulletin of
  Mathematical Linguistics 122 (2024), 43-70. *Stream.* One system: 13.3, 16.1 and 18.7 % character
  errors against references corrected from its own output, from mixed drafts, and written from
  scratch. A small study.
- **E65.** Glenn et al. "Transcription Methods for Consistency, Volume and Efficiency." LREC 2010.
  *Stream.* Careful double transcription differs by 1.3 % on broadcast news and 4.1 to 4.5 % on
  telephone conversation.
- **E66.** Chen, King, Droppo. "Investigation of Training Label Error Impact on RNN-T." arXiv
  2112.00350. *Checked.* At 6 % label errors: 9.2 % relative for deletions, 3.1 % for
  substitutions, 0.4 % for insertions. In-house data, one setup.
- **E67.** Dutta et al. "How to Train a Frontier LLM-based ASR Model." arXiv 2612.15931 (2026),
  *preprint*. *Stream.* At scale: LoRA 8.90, full fine-tuning 8.62, with the encoder at a tenth of
  the rate 8.23 and a regression on clean speech.
- **E68.** Park et al. "Improved Noisy Student Training for Automatic Speech Recognition."
  Interspeech 2020. arXiv 2005.09629. *Stream.*
- **E69.** Balam et al. "Improving Noise Robustness of an End-to-End Neural Model for Automatic
  Speech Recognition." arXiv 2010.12715. *Stream.*
- **E70.** Cheung, Lam, Wu. "When Does Fine-Tuning Hurt? Cross-Domain Generalization in
  Low-Resource Cantonese ASR." arXiv 2611.41510 (2026), *preprint*. *Checked:* the abstract
  supports the direction (a tenfold lower rate "preserved the in-domain gain" and cut the damage
  on other speech by 78 % at 0.6B); the table figures were not seen verbatim.
- **E71.** Bañeras-Roux et al. "Closing the Speech-Text Gap with Limited Audio for Effective
  Domain Adaptation in LLM-Based ASR." Interspeech 2026. arXiv 2604.06487. *Checked.*
- **E72.** Molloy, Miller, Morgan, Field. "Conducting Reliable Keyword Estimation with Unreliable
  ASR in Police Audio Data." arXiv 2610.26614 (2026), *preprint*. *Checked.* A small
  hand-labelled sample combined with machine output, for valid intervals.
- **E73.** Nigmatulina, Braun, Zuluaga-Gomez, Motlicek. "Improving callsign recognition with
  air-surveillance data in air-traffic communication." arXiv 2108.12156. *Stream.*
- **E74.** Kong et al. "Contextual Biasing for LLM-Based ASR with Hotword Retrieval and
  Reinforcement Learning." arXiv 2512.21828. *Stream.*
- **E76.** Lin et al. "Pseudo2Real: Task Arithmetic for Pseudo-Label Correction in Automatic
  Speech Recognition." Findings of ACL 2026. arXiv 2510.08047. *Stream,* abstract.
- **E77.** Amid et al. "Extracting Targeted Training Data from ASR Models, and How to Mitigate
  It." Interspeech 2022. arXiv 2204.08345. *Stream,* abstract.
- **E78.** Del Rio et al. "Earnings-21: A Practical Benchmark for ASR in the Wild." Interspeech
  2021. arXiv 2104.11348. *Stream.* Entity word errors of 16.6 to 30.4 % against overall 11.3 to
  17.8 %.
- **Sources of the first reading used again:** E12 (number normalisation; no transfer between
  cities), E19 (extraction on perfect transcripts), E24 (voted against merged labels as a
  teacher), E39 (*checked*; its venue was not confirmed on the page), E43 and E44 (the sizes of
  calibration sets), E50 (Calm-Whisper, *checked*: whole-decoder training on non-speech with empty
  labels gave 100 % word errors), E52 (a random split against a speaker split: 1.17 % against
  3.88 %).

**Not verified at a primary source:**

- the Dutch fine-tune card's claim that token probabilities rank transcript quality;
- the venues of SLUE and STOP;
- a 2025 report on Whisper over trunked radio, whose file was too large to fetch;
- the Interspeech 2027 deadline (a third-party tracker) and the page limit of IEEE ASLI;
- the licences of the public air traffic control corpora;
- whether token scores come through `generate` in practice (read in the code, not run);
- anything about the test days beyond the gold counts `infra/status.sh` prints.

None of them carries a finding above.
