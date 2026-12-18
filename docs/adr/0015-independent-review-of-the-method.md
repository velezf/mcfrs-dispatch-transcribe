# ADR 0015 — An independent review of the method, and a smaller bake-off that can answer its questions

Status: PROPOSED 2026-12-17. Written by Claude at Frank's request, as an outside reviewer
rather than the engineer of ADRs 0009, 0013 and 0014. Nothing in it is decided. Each item
under "Decision" waits for Frank's word on its own. Where an item would change an accepted
ADR, it names the ADR and the item.

## How this review was made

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
- **Not done:**
  - No test-day label, transcript, prediction, or count derived from them was read, beyond the
    gold count per day that `infra/status.sh` prints.
  - No audio, transcript or radio ID went to any outside service.
  - Nothing was launched or trained.
- **How sure each statement is:**
  - **[verified]**: read in code or at a primary source, or measured here;
  - **[inference]**: reasoned from verified facts;
  - **[hypothesis]**: needs an experiment.

## Context

- **Where things stand** (`infra/status.sh`, 2026-12-17 21:31 Eastern):
  - gold is train 239, dev 144, test 254;
  - there are three dev and three test shift days (`config/splits.json`);
  - nothing is alive on AWS.
- **What has been shown** (ADR 0013, "As run 2026-12-14" and "As run 2026-12-15"): every trained
  arm halves the starting model's word errors on the dev days (about 19 % to 9 %) and lifts unit
  coverage from about 60 % to 95 % or more. Each arm ran one seed, on two dev days and 85 calls.
- **What is planned next:** run `mcfrs-asr-3`, the bake-off of training recipes, about
  2026-12-19 (`infra/aws/recipe_plan.py`):
  - eight arms: the reference, and seven departures that each change one thing;
  - three seeds;
  - three folds of one held-out day each;
  - about 9.6 hours and $18, by ADR 0013's estimate.
- **What the project is for** (ADR 0009 decision 2): 99 % precision on the units, call type,
  talkgroup and time the system reports after matching. A call it cannot vouch for is flagged,
  not guessed. A second aim is a method another county could repeat with its own data.

## 1. Executive assessment: the five findings that matter most

1. **The bake-off as planned cannot see the differences it is looking for. It also leaves out the
   questions that decide the project.** [verified measurement; inference about the outcome]
   - Measured here (F1), two trained arms that differ in one setting differ by 0.1 to 0.7 points
     of word errors. The standard error of that paired difference is 0.3 to 0.7 points on two dev
     days.
   - With every dev day scored, the smallest difference the bake-off can find four times in five
     is about 1 to 1.4 points. Most of its seven departures are expected to land under that and
     "tie".
   - The arms that ADRs 0009 and 0013 already require are not in `recipe_plan.py` (F2), and they
     could move results by several points:
     - the stock starting model trained on the same data;
     - the context-word baseline;
     - gold against silver.
2. **The 99 % bar cannot be shown on the test set as it stands, and "about 300 decisions" is the
   best case, not a plan.** [verified computation; verified that no field gold exists]
   - ADR 0013's arithmetic is right as a threshold: 299 reported decisions with no error give a
     one-sided 95 % lower bound of 99 %.
   - But a system that truly runs at 99.5 % passes such a test 22 % of the time.
   - 80 % power needs about 1,950 decisions per field at 99.5 %, and 920 at 99.7 %.
   - The bar is per field and after matching, and no field-level gold exists yet (F10).
3. **The reference is not independent of the systems it scores, and it moves.** [verified; the
   size of the bias is a hypothesis]
   - Held-out gold is corrected from drafts that contain the starting model's reading (F11).
   - The correction page puts the county list's notes beside held-out drafts (F12).
   - Gold is re-heard when it disagrees with a list, never when it agrees (F12).
   - ADR 0013 decision 13 would let a trained model draft the test days (F13).
   - The same stored transcripts scored 18.6 % on 2026-12-14 and 19.9 % now, because the dev
     gold changed in between.
   - In machine translation, a reference post-edited from one system's output ranks that system
     first, even when it is the worst one (E29).
   - The one measurement that sizes all this is the blind check of ADR 0013 decision 2, and it
     has not been run.
4. **The gain is in the words, not the house style, and it is text-side. The silver that teaches
   it is the easy part of the corpus.** [verified measurement; inference]
   - **It is not the format.** Format alone (unit type words against their prefix, phonetic
     letters, leading zeros) is under 2 % of every system's word errors (E2). ADR 0013's caution
     that the gain may be style is not borne out.
   - **It is text-side.** The arms with the audio encoder and its projector frozen gained about
     as much as the one with nothing frozen. So the model is mostly learning this county's
     vocabulary and habits.
   - **That has three consequences:**
     - cheaper routes to the same gain, such as context words, are untested competitors (H1);
     - a model that has learned the county's habits makes plausible, roster-valid mistakes that
       every later check passes, and the probes that would show this (ADR 0013 decision 12) are
       not written;
     - the checks admit complete, typical dispatches, and about two thirds of the remaining
       errors are shared by every engine (F14, F15).
5. **The training code is sound where ADR 0013 looked, and off its design where it did not.**
   [verified in code; size of the effect a hypothesis]
   - Under the attention that is installed, the audio encoder's 8-second attention windows are
     never applied, so every call in the corpus (8 s or longer) is encoded with full attention
     instead of the windows the encoder was built with (F18).
   - `--freeze audio` freezes the projector with the encoder (F20).
   - `--accum` above 1 multiplies the loss (F19).
   - All three are public upstream issues, as is the padding bug ADR 0013 found by reading the
     code (E8).
   - The published fine-tune whose learning-rate result ADR 0013 leaned on was trained with the
     padding bug, a 32-fold loss and bfloat16 weights, so that result is confounded (F23).

## 2. Critical findings

Each finding says what, where, how sure, what follows, and what would put it right. The
remedies are proposals; the decisions they need are under "Decision".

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
  `gold_repeat`).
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
- ADR 0013 measurement 3: a unit two engines also wrote is right 98.0 % of the time (50 of 51),
  not 99 %.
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
  - the untrained baselines may be scored below what the model can do;
  - the frozen arms run an encoder in a mode it never trained in;
  - a later move to vLLM or FlashAttention would change the input to every fine-tuned model.
- **Remedy:**
  - pin `attn_implementation` and record it with every run;
  - score the untrained model with the windows applied (protocol, S5) before choosing which way
    to train.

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

## 3. Alternative hypotheses: approaches not yet tried

Each is a hypothesis until a run says otherwise. "Test" is the cheapest experiment that would
settle it.

**H1. Telling the model the county's words may buy much of what training buys, if the list is
short.**

- **For:**
  - The gain is text-side (finding 4).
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
  - First the whole roster, then a list of ten or fewer per call: the units of the first-due
    stations for the box area, once the box area is legible.
  - Run on the untrained model and on the trained one, scored with the guards.
  - Minutes of GPU.

**H2. A larger model of the same family may beat the P25 start once both are trained.**

- The deployment runs on a county server or in AWS, not on the Pi (ADR 0006), so 0.6B is not a
  hard limit. Qwen3-ASR-1.7B is already pinned.
- In-domain training may erase most of the P25 start's lead over the stock 0.6B model (34 %
  against 47 % word errors untrained, ADR 0009).
- *Test:* A1 and A2.

**H3. The system, not the speech model, should carry the 99 %.**

- About two thirds of the remaining errors are in no engine's transcript (F15). Some of them no
  one will ever hear right; police radio has about 13 % of utterances with a part nobody can make
  out (E13).
- If so, training reaches 99 % on no realistic share of calls. The bar is met by reporting only
  what can be vouched for: coverage at 99 % precision becomes the product's number, and word
  errors a means to it.
- *Test:* the blind check (decision 4) on calls where every engine failed. If a person hearing the
  audio alone cannot tell either, the limit is the channel, not the model.

**H4. At this size, more noisy labels may beat fewer clean ones.**

- Clean labels win at equal hours (E25).
- But a much larger noisy set did about as well as a small clean one (E25). Keeping only
  segments where engines agreed matched training on everything at a fraction of the data (E26).
- A language-model judge filtered police radio labels better than confidence did, and still far
  short of an oracle (E12).
- Which side of that line a 4.5 % silver sits on, at about 1,500 calls, is unknown.
- *Test:* A3 and A4.

**H5. The model's own token probabilities on unit and number spans may rank its errors better than
engine agreement does.**

- Agreement is correlated (F15). A span's probability is a different signal.
- Entropy-based confidence found wrong words two to four times better than the top probability
  (E45).
- At low signal-to-noise, 10 to 20 % of Whisper's tokens are wrong at confidence above 0.7 (E46).
- Sentence-level confidence did not separate good police radio labels from bad (E12). The span
  level, for numbers, is untested.
- The package can return token scores through `generate` (E6).
- *Test:* offline on dev, with A0's checkpoint.
  - Plot a risk–coverage curve of each unit span's probability against gold.
  - Plot the same curve for engine agreement.
  - No training is needed.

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
- *Test:*
  - A8: encoder frozen, projector trained, scored on a retention set;
  - S6: A0's weights averaged with the start's, no training at all;
  - adapters (LoRA) as a later arm, if either shows a cost.

**H9. Speech made for the rare entities may teach units and streets the corpus holds a few times
or never, but only if the channel is real.**

- Synthetic speech fixed numbers (E57) and street names (E54) in other domains.
- But a model trained on a simulated radio codec and tested on real radio did 20 points worse
  than one trained on real radio (E15).
- The IMBE vocoder exists in open software. The real receiver's own distortion is the hard part.
- *Test:* only after the day slope (A5, A6) says more real data has stopped helping.

**H10. A trained model may give better labels as a check than as a fourth vote.**

- ADR 0013 decision 13 adds the trained model to the merge. Its errors correlate with the merge's
  (F15).
- A text-only merge can also break transcripts that were already right (E32, a preprint), though
  ADR 0009 measured few added words here.
- Used as a check instead, the trained model triggers listening where it and the merge disagree.
  That spends the correlation on finding disagreements, not on outvoting.
- *Test:* on training-day gold, measure the share of merge errors that a trained model's
  disagreement flags, and the false alarms.

**H11. Weighting silver tokens may beat admitting or rejecting whole calls.**

- Call-level checks drop every word of a call for one doubtful field (F14).
- Weighting each label token by confidence recovered most of the cost of 10 % to 20 % reference
  errors in a 10,000-hour study (E33). Call-level weights did far less.
- Engine agreement per token is free here.
- *Test:* needs a weighted loss inside Qwen's script. After A3 and A4, if they show that filtering
  costs coverage of hard calls.

## 4. A revised protocol for `mcfrs-asr-3`

This is the smallest run that can answer the questions that decide what happens next. It is
stated before the run, as ADR 0013 asks. Once accepted, any change is written here before the
run, never after.

### What it asks, in order of what the answer is worth

| | Question | Arms | Why it matters |
|---|---|---|---|
| Q1 | Does the reference beat the starting model on every dev day, and how much do seeds move it? | A0 × 3 seeds, B0 twice | everything else is read against this noise |
| Q2 | What should be trained from? | A1 stock 0.6B, A2 stock 1.7B | ADR 0009 decision 1; H2 |
| Q3 | Does training beat telling the untrained model the county's words? Are the encoder's windows worth applying? | S3, S5 | ADR 0009 decision 1; F18; H1 |
| Q4 | Is filtering the silver worth what it throws away? | A3 drafts at equal size, A4 all drafts | where label effort goes; F14; H4 |
| Q5 | Do more days help, at this size? | A5 a quarter of the days, A6 half | the collecting decision; F4 |
| Q6 | Do more passes help, once steps are stated as passes? | A7 about 2.5 passes | the final model's steps; F6 |
| Q7 | Does freezing the encoder, or averaging with the start, cost dispatch accuracy? | A8, S6, the retention set | H8 |

**Left out this round, each with its reason:**

- **bfloat16 weights.** The literature is clear that bfloat16 weights without float32 masters
  lose updates (E34, E35, E36). ADR 0013 already chose float32, and a tie keeps it.
- **Rate 5e-6.** Its expected effect is under the floor, and the evidence for 2e-5 is confounded
  (F23).
- **150 steps.** Folded into Q6.
- **Batch.** No difference was seen at 4 against 8.

They come back only if Q1 shows a seed spread small enough to see them.

### Held fixed in every arm

- **One environment:** one commit, one card type (`g6e.xlarge`) and one session for every arm
  and its baselines (`docs/rehearsal-2026-12-15.md`, lesson 3).
- **One build** that holds out every dev day of `config/splits.json`, and the test days; every
  other day trains (F5).
  - It is scored on all dev gold together.
  - It is made once on the Pi, from one snapshot of the label records, whose hash `stats.json`
    records (F12).
  - Every arm reads that build, or a subset of it named below.
- **The recipe is ADR 0013's reference:**
  - Qwen's script through `infra/aws/train_qwen.py`;
  - nothing frozen, float32 weights with bfloat16 arithmetic;
  - rate 2e-5, linear schedule, 2 % warmup;
  - batch 8, no accumulation (F19), padding on the right;
  - the attention implementation pinned and recorded (F18).
- **Steps are stated as passes over the arm's own training set** (F6). The reference uses the
  passes that 300 steps of 8 give on the whole build (about 1.3 with 1,800 calls), and every
  subset uses the same number of passes.
- **Serving:** `bakeoff/serve.py` in bfloat16, greedy decoding, English forced (except S4), 512
  new tokens.
- **Scoring:** `mcfrs_transcribe/score.py --days dev`, after F7 and F8 are fixed. Every arm and
  baseline is scored in one invocation, so all share resamples.

### The arms

**Stage 0, no training, the first hour of the session:**

- **B0:** qwen3-asr-p25-0.6B as it is, transcribed twice. The difference is the noise between
  identical models.
- **S1, S2:** stock `Qwen/Qwen3-ASR-0.6B` and `Qwen/Qwen3-ASR-1.7B` as they are (pinned in
  `infra/aws/versions.env`).
- **S3:** B0 with context words: the roster's units and the call types, as words, never as an
  instruction (ADR 0009 decision 1; ADR 0013 decision 7). Then the same with ten or fewer words
  per call (H1). Repeated on A0's checkpoint after stage 1.
- **S4:** B0 with the language not forced, on the no-speech and short calls (ADR 0014, "Open").
  Qwen's own form for no speech is `language None` and an empty text (E9).
- **S5:** B0 with the encoder's 8-second windows applied (F18), by the mask or by
  FlashAttention-2.
  - If it beats B0 by more than the floor, stage 1 trains with the windows applied, decided and
    written here before stage 1 starts.
- **The three probes** of ADR 0013 decision 12, on B0 and then on A0 and any arm that would be
  adopted:
  - audio cut at half and at three quarters: is anything written past the cut?
  - no-speech and noise clips: is anything written?
  - of the wrong units, how many are on the roster?

**Stage 1, one seed each unless stated:**

| Arm | Differs from A0 in | Hypothesis |
|---|---|---|
| A0 | the reference, seeds 1, 2 and 3 | sets the seed spread |
| A1 | starts from stock `Qwen/Qwen3-ASR-0.6B` | after in-domain training, the P25 start is worth under 1 point |
| A2 | starts from stock `Qwen/Qwen3-ASR-1.7B`; memory gate first | the larger model gains more than 1 point |
| A3 | its silver drawn at random from every draft without a marker, checked or not, to the same count as A0's silver; A0's gold kept | at equal size, filtering is worth under 1 point |
| A4 | every draft without a marker, plus gold | more, noisier calls beat fewer, cleaner ones at this size |
| A5 | a quarter of the training shift days, whole days drawn by seed | the day slope |
| A6 | half of the training days, the quarter's days included | the day slope |
| A7 | about 2.5 passes | more passes help with nothing frozen (rehearsal 2's dev loss was still falling) |
| A8 | encoder frozen, projector trained (F20) | no worse on dispatch; better on the retention set |
| S6 | no training: A0's weights averaged half and half with the start's | keeps most of A0's gain; better on the retention set |

**What the arms need, each written test first:**

- **A3 and A4:** one option in `bakeoff/dataset.py`, for drafts that failed the checks, without
  markers, on training days only.
- **A5 and A6:** `share_of` drawing shift days instead of calls.
- **A1 and A2:** a starting-model option in `infra/aws/train-job.sh` (`START_MODEL` is fixed at
  line 79), and a memory gate for the 1.7B model.
- **A8:** a freeze of the encoder that leaves `proj1` and `proj2` trainable.
- **S6:** a few lines that average two checkpoints.
- **The retention set:** a few hundred public English utterances cut to the radio's band, and
  later a small gold set from the tactical talkgroups. Without it, A8 and S6 are scored on
  dispatch only, and Q7 waits.

**Stage 2, the same session or the next:** seeds 2 and 3 for at most three arms, those whose
stage-1 difference from A0 is at least 0.5 points of word errors, or whose guards moved. The
others stop.

### Measures

- **Primary, for ranking:**
  - word error rate on fully heard dev gold, with F7's fix, pooled over the dev days;
  - the difference from A0, paired by call, resampling calls within each day, and seeds where
    there are several.
- **Key secondary:** for each field (unit, box area, time, talkgroup, house number), precision
  and coverage read from the text by `score.py`, with F8's lower bound beside it.
- **Guards, which must not get worse:**
  - wrong units;
  - text written on no-speech calls;
  - text written past a cut (probe 1);
  - wrong units that are on the roster (probe 3).
- **Reported, never used to decide:** dev loss, per-day and per-band rows, the retention set.

### How it is read

- **An arm wins** when all of these hold:
  - its word errors are below A0's, with the paired 95 % interval wholly below zero after a Holm
    correction over the arms compared;
  - its point estimate is larger than A0's seed spread;
  - no guard is worse: wrong units at most A0's plus two, and no new text on no-speech calls or
    past a cut.

  A winning starting model (A1, A2) changes ADR 0009 decision 1, and needs Frank's word.
- **"Not distinguishable"** is reported with the smallest difference the run could have found. No
  arm is called equivalent this round: that needs a stated margin with both bounds inside it
  (F3).
- **The day slope** (A5, A6 against A0) is read as ADR 0013 ("Added 2026-12-15", item 3) reads its
  call slope, but by days.
- **Labels** (A3, A4):
  - If A4 wins, train on every draft without a marker, and keep the checks for what they are
    needed for: abstention, not admission.
  - If A3 ties A0, the checks are not shown to improve training at this size. They stay, and no
    more effort goes into admission checks until more gold can see a difference.
- **Context** (S3):
  - If context words on the untrained model come within 1 point of A0, the first version of the
    product may not need a trained model.
  - If they add to A0 without costing a guard, they go into serving.

### Size, time and cost

- **What it can see:** about 1 to 1.4 points of word errors at 80 % power (F1). To see 0.5 points
  would take about four times the scored words, which hand-corrected gold will not reach this
  month.
- **Time**, by `recipe_plan.py`'s timings of 2026-12-15: 4.5 minutes per 300 steps, 2 minutes
  around each arm, 12 minutes of setup, 6 minutes a gate.

  | Stage | Minutes |
  |---|---|
  | Stage 0 | about 45 |
  | Stage 1, the 0.6B arms | about 75 |
  | A2 | 25 to 30, if its gate passes |
  | Stage 2 | up to 45 |

  That is about 3 to 3.5 hours of one `g6e.xlarge`, in one or two launches: **about $6 to $7** at
  $1.861 an hour. The present plan is about 9.6 hours and $18. A2's step time is an estimate
  until its gate runs.
- **Stops:**
  - The session stops if a gate fails, or if B0's two transcriptions differ by more than 1 point;
    the noise floor would then swamp the arms.
  - An arm stops after stage 1 under the rule above.
  - A direction is closed when two rounds put it under the floor.

### After it

- **The model to use:** the winning recipe on every training and dev day, at the same passes,
  scored once on the test days (ADR 0013, "Added 2026-12-15", item 7). The blind check's result
  and the field-level score of section 5 go beside it.
- **The test days are scored once per round** (ADR 0013 decision 1), after this ADR's fixes,
  against a recorded gold snapshot.

## 5. An evaluation framework for what the system is for

### Measure each layer apart

| Layer | Question | Measure | Reference | Exists? |
|---|---|---|---|---|
| Speech | did the text say what was said? | word errors (with F7 fixed); per-field errors read from the text (unit, box area, time, talkgroup, house number, street); text on no-speech calls; text past a cut | transcript gold | yes, apart from the F7 and F8 fixes |
| Extraction | given the text, are the fields right? | the matcher run on **gold transcripts**, scored against field gold: its own precision and recall per field | field gold | no (F10) |
| Validation | do the checks catch what is wrong, and only that? | of wrong fields, the share flagged (catch rate); of right fields, the share flagged (false alarms) | field gold | no |
| End to end | what the system reports | per field, precision at the coverage reached, after matching and checks; a call is right when every field it reports is right | field gold | no |

- **Running the matcher on gold transcripts** separates its errors from the speech model's. ADR
  0001 saw it lose 3 of 62 units on clean references. At 99 % that alone is too many, and no
  training of the speech model can fix it.
- **The field measures can follow air traffic control's** (E19), which counts per field:
  - recognized (right);
  - error (wrong or added);
  - rejected (left out or flagged).

  Precision is then right over right plus error, and the rejection rate is the abstention.

### Field gold

- **Made apart from the matcher it scores.** There are two ways:
  - a person fills the fields from the audio and the gold transcript on the test days, without
    seeing the matcher's answer;
  - or the matcher fills them and a person confirms. That carries the same anchoring risk as F11,
    and the blind check (decision 4) then says how far to trust it.
- **Units are judged against the roster at that moment.** A unit that has since moved or been
  renamed is right if it was right that day; the roster is pinned per run.

### The 99 % bar, restated so it can be shown

- **Per field, never pooled.** Pooling units with talkgroups, which are nearly always right, would
  let the easy field carry the hard one. Four fields claimed together at 95 % confidence need
  98.75 % for each.
- **A one-sided exact (Clopper–Pearson) lower bound,** reported with the count it rests on:

  | Errors | Decisions for 99 % at 95 % confidence | Decisions at 98.75 % |
  |---|---|---|
  | 0 | 299 | 437 |
  | 1 | 473 | 636 |
- **Planned for power, not for the best case** (E3; exact binomial):

  | True precision | P(shown) with 300 decisions | with 1,000 | with 2,000 | Decisions for 80 % power |
  |---|---|---|---|---|
  | 99.5 % | 0.22 | 0.44 | 0.79 | about 1,950 |
  | 99.7 % | 0.41 | 0.82 | 0.99 | about 920 |
  | 99.9 % | — | — | — | about 480 |
- **What the test set can show today.** At about 1.5 units a call, the 254 test calls hold some 300
  to 350 gold units.
  - With no error at all, that gives a lower bound just under or at 99 % for units, and nothing
    for a field with fewer decisions.
  - The bar cannot be shown on hand-corrected gold at the present rate within the collecting
    window.
- **Clustering.** Units within a call share its audio, and calls within a day share a crew.
  - Within a call the effect is small, at about 1.5 units a call.
  - Across days it is not: the same system scored 4.8 % against 9.3 % on two days, and three test
    days cannot estimate it.
  - Report per day. A claim holds for these days unless many more days are scored.
- **Abstention without fooling ourselves:**
  - Choose the threshold (a probability, an agreement rule, a check) on dev, never on test. Then
    score precision and coverage on test once.
  - For a guarantee rather than an estimate, pick the threshold by a procedure that controls the
    error rate with stated confidence over the calibration calls: Learn then Test (E43), or
    selective classification with a risk bound (E44).
  - Both assume exchangeable calls, which days and crews strain. With a few hundred calibration
    decisions they pick a cautious threshold, which is the honest answer.
- **Report coverage and the risk–coverage curve beside every precision.** 99 % at 20 % coverage is
  a different product from 99 % at 90 %. Calls flagged, calls with no field reported, and calls a
  person could not fully hear are counted, not dropped.

### Other measures worth their cost

- **Unseen entities:** the error rate on units, streets and places of the held-out days that
  occur in no training label, apart from the seen ones (F17). This is the number another county
  cares about. Speech models get US street names wrong far more often than other words (E54).
- **Hallucination:**
  - text on no-speech calls (E51);
  - text past a cut;
  - training addresses produced from blank input, from the memorization check of ADR 0009
    decision 8.

  Word error rate cannot tell a hallucinating model from one that is not.
- **Calibration** of whatever score drives abstention (H5, H6): reliability per bin on dev, and
  expected calibration error, before the score is trusted on test.
- **Per day and per band,** as now.
- **Word errors** stay as a secondary measure of speech, with F7 fixed. They are not a measure of
  the product.

## 6. Research roadmap, ranked

Ranked by what the answer is worth to the next decision, against effort, money and how uncertain
the outcome is. "Frank" in the effort column is his listening time.

| Rank | Work | Value | Effort | Cost | Uncertainty | Decision |
|---|---|---|---|---|---|---|
| 1 | The blind check of held-out gold (ADR 0013 decision 2): 40 calls, 10 of them where every engine missed something | high: sizes F11, F12 and H3 at once | Frank, about 2 hours | $0 | high, which is why it is first | 4 |
| 2 | Fixes before any comparison: F7, F8, F19, F20; pin the attention (F18); a gold hash per round; re-score the rehearsals | high: the ranking measure is wrong where it matters | small, test first | $0 | low | 2, 14 |
| 3 | Hold out a prospective block now | high, and it can only be done in advance | a decision | $0 | low | 9 |
| 4 | Held-out drafts from untrained engines only, with no notes beside them; ADR 0013 decision 13 amended; re-hearing made symmetric | high: stops the reference drifting toward the systems it scores | small | $0 | low | 5, 6 |
| 5 | Stage 0: probes, context words, language not forced, encoder windows | high: the failure modes that matter, the cheapest competitor, and a possible free gain | options in `serve.py`, the probe scripts | about $1 | medium | 3 |
| 6 | The revised `mcfrs-asr-3` (section 4) | high for Q2, Q4, Q5; low for recipe details | a starting-model option, two dataset options, the plan | about $6 | medium | 1 |
| 7 | Span confidence and decode disagreement on dev, with risk–coverage curves (H5, H6) | high: the 99 % bar is met by abstention or not at all | serving returns token scores | under $1 | high | 8 |
| 8 | Field gold on the test days; the matcher scored on gold transcripts | high: without it the bar cannot be scored | Frank, and a page change | $0 | low | 7 |
| 9 | A random audit of 40 empty silvers (F16) | medium | Frank, 30 minutes | $0 | low | 10 |
| 10 | A retention set; the frozen arm and averaging (H8) | medium now, high for the fireground round | small | under $1 | medium | 1 |
| 11 | A trained model as a check on labels, not a fourth vote (H10) | medium | small | $0 | medium | 5 |
| 12 | Token-weighted silver (H11) | medium | a change inside the script | small | high | none yet |
| 13 | Recipe details: bfloat16, rate, batch | low: below the floor at this size | none, already scripted | about $5 | low | 1 |
| 14 | Speech made for rare entities through the codec (H9) | uncertain | large | small | high | none yet |
| 15 | A second county or system (section 7) | high for publication; nothing for MCFRS | large | small | high | 15 |

**What to stop doing:**

- adding checks whose only purpose is to admit more silver, until A3 and A4 say whether filtering
  helps training at all;
- reading single-day or single-seed differences under 1 point as results.

## 7. Publication: a realistic path to a methods paper

### What is new, and what is known methods applied to a new channel

**New, as far as three streams could find:**

- **Measured speech recognition on P25 Phase 1 (IMBE) dispatch audio.** No published word error
  rate on Phase 1 was found. The closest work:
  - police radio in two US cities, with Whisper and Qwen3-ASR-1.7B (E12);
  - Chicago police radio (E13);
  - a P25 Phase 2 codec study with Whisper and crowdsourced listeners (E14).
- **A field-level, abstention-aware evaluation of dispatch extraction** (units, call type,
  talkgroup, time), with the precision bar stated per field and planned for power. This follows
  air traffic control's command metrics (E19); no radio-dispatch work reports it.
- **A one-person, low-cost protocol another county could repeat:**
  - a receiver and a correction page;
  - a few hundred corrected calls;
  - three engines merged by a language model into checked silver;
  - a GPU budget of tens of dollars.
- **Reproducibility notes worth others' time:**
  - the upstream fine-tuning faults and their measured effects (F18 to F23);
  - a community model card whose stated recipe its own weights contradict (ADR 0013, measurement
    1).

**Known methods, new domain:**

- fine-tuning an audio-language model;
- pseudo-labels from several engines merged by a language model (E23, E24);
- contextual biasing (E16, E17);
- selective prediction (E43, E44).

### What the evidence supports today

- **Supported:** "Fine-tuning qwen3-asr-p25-0.6B on about 700 to 1,000 calls of one county's
  dispatch roughly halves word errors, and lifts unit coverage from about 60 % to 95 %, on two
  held-out days of the same county, in the words rather than the format." The caveats:
  - one seed;
  - two days;
  - gold corrected from the merge's drafts (F11).
- **Not supported:** anything about 99 %, about other days at large, about other crews, or about
  other counties.

### What a paper would need

1. **The blind check** (decision 4), and its agreement with corrected gold, as the reference's own
   error bar. Reviewers will ask, given that police radio transcribers disagree at a median of
   about 26 % (E13).
2. **The prospective test block** (decision 9), scored once.
3. **The comparisons of section 4,** each with its interval:
   - seeds and the base-model comparison (A0 to A2);
   - the label-source comparison (A3, A4);
   - the day slope (A5, A6);
   - the context baseline (S3).
4. **The field-level evaluation with abstention** (section 5), with the risk–coverage curve.
5. **Unseen-entity results** (F17), because that is what transfers.
6. **Generalization without assuming it.** Air traffic control models did not carry from one
   airport to another (E52). Either:
   - a second jurisdiction runs the same protocol (another county's volunteer with a receiver;
     the protocol and code are public); or
   - the paper claims one county, and reports which parts of the method are county-specific (the
     lists, the style guide) and which are not.

   A second talkgroup class (the tactical talkgroups, after dispatch) is a within-county transfer
   test worth reporting either way.

### Reproducibility without releasing the recordings

- **Release:**
  - the code (already public, BSL 1.1, converting to Apache-2.0);
  - the protocol and the style guide;
  - the scorer and synthetic examples;
  - the pinned upstream versions;
  - every aggregate result with its counts;
  - the gold snapshot hashes.
- **Do not release** audio, transcripts or labels (`CLAUDE.md`). Dispatch pairs addresses with
  medical complaints.
- **Weights.** ADR 0009 decision 8 allows a Hugging Face release at Frank's call, after a
  memorization check. That check should be a stated test, not a look:
  - generate from blank input, from noise, and from cut training audio, and count the training
    addresses produced;
  - plant a few synthetic canary "addresses" in a training run, then measure how exposed they are
    (E55).

  Without it, no release.
- **Replication by others** then means their receiver, their correction page and their lists,
  with our scorer and protocol, and a comparison of their curve with ours.

### A paper

- **Working title:** "One county, a few hundred corrections: adapting a small speech model to P25
  public-safety dispatch, and what it takes to show 99 % precision."
- **Question:** with a few hours of locally received P25 dispatch audio and a few hundred
  person-corrected transcripts:
  - how far can a 0.6B audio-language model be adapted?
  - which choices matter: the starting model, the label source, the amount of data?
  - can a field-level precision of 99 % be shown, with abstention, at a useful coverage?
- **Hypotheses:**
  1. Fine-tuning lowers per-field errors on held-out days by at least half, on seen and unseen
     entities alike.
  2. The gain grows with the number of days, not of calls.
  3. Checked silver beats unchecked drafts at equal size, but not at four times the size.
  4. A calibrated abstention reaches 99 % per field (one-sided 95 % bound) at a coverage stated
     in advance.
- **Outline:**
  1. the channel and the task;
  2. data and labeling (the correction page, the merge, the checks, the blind check);
  3. the training recipe and the upstream faults;
  4. the protocol (power, seeds, the prospective block);
  5. results by layer (speech, extraction, validation, end to end);
  6. abstention and certification;
  7. what transfers;
  8. limitations and ethics.
- **Venues:**
  - IEEE SLT and Interspeech, where the police radio work appeared (E12, E13);
  - ISCRAM (information systems for crisis response), for the operational framing.

  Deadlines were not checked for this review.
- **Ethics:** recordings received lawfully in the clear are still, in effect, personal data. The
  paper needs an ethics statement and a data-handling section, and every example must be
  synthetic.

## Decision (proposed): what waits for Frank

One decision per item, so each can be answered by its number. None is taken until Frank says so.
Code changes are each test first, on their own branch, as usual.

1. **Run section 4's protocol as `mcfrs-asr-3`, in place of the present plan.**
   - Stage 0: no training, with baselines, context words, the language not forced, the encoder's
     windows and the probes.
   - Stage 1: A0 with three seeds; A1 to A8 and S6 with one.
   - Stage 2: more seeds for at most three arms.
   - One build holds every dev day out. About 3 to 3.5 hours and $6 to $7.
   - This amends ADR 0013: "Decided 2026-12-14" item 3 (one build instead of a fold per day, for
     this round), "Added 2026-12-15" items 1 to 3 (days instead of calls), and
     `infra/aws/recipe_plan.py`. The reference recipe itself is unchanged.
2. **Fix the scorer before the run** (F7, F8):
   - in the word error rate, numbers are cut at punctuation;
   - unit precision is also reported with unjudged units counted wrong;
   - every report carries a hash of the gold in force;
   - the rehearsals' arms are re-scored on the same gold.
3. **Write what stage 0 needs before the run:**
   - the three probes (ADR 0013 decision 12);
   - context-word and language options in `bakeoff/serve.py`;
   - token scores in its reply (H5);
   - a way to apply the encoder's windows (F18).
4. **Run the blind check now** (ADR 0013 decision 2, owed since 2026-12-13).
   - 40 calls from the dev days, transcribed from the audio alone: 30 drawn at random by day and
     band, and 10 where every engine missed something.
   - Each is scored against its corrected gold.
   - ADR 0013's rule stands: more than about 1.5 % of words apart, or any unit, and held-out gold
     is done blind from then on, with the test days' gold heard blind a second time.
5. **Held-out days are drafted only by the untrained engines,** never by a trained model, and get
   no notes beside their drafts.
   - This amends ADR 0013 decision 13: "days it did not train on" becomes "training days it did
     not train on".
   - It also changes the correction page's notes for held-out calls.
6. **Re-hearing of held-out gold is symmetric.** Whenever gold that disagrees with a list is
   brought back, as many gold calls that agree are brought back with it, at random and unmarked.
   The effect of re-hearing can then be measured, and the reference does not drift one way.
7. **Make field gold for the test days, apart from the matcher,** and score the matcher on gold
   transcripts (section 5). Without it ADR 0009's bar cannot be scored.
8. **Choose the abstention signal on dev, and the way its threshold is certified, before the test
   days are scored.**
   - Compare risk–coverage curves for span confidence, decode disagreement and engine agreement
     (H5, H6).
   - Pick the threshold by a procedure that controls the error rate with stated confidence.
9. **Hold out a prospective block now:** the last full week of collecting (by today's stop, shift
   days 2027-01-22 to 2027-01-28; the last week before an earlier stop, if collecting stops
   early).
   - It joins `config/splits.json` as test.
   - It is used for nothing (no labeling, no tuning, no look) until the final model is frozen.
   - Then it is corrected blind and scored once.
   - This turns ADR 0009's "As built" idea of a fresh day a month into a rule.
10. **Hear a random 40 of the empty silvers that train** (F16). Keep the rule only if at most one
    holds words.
11. **Restate ADR 0009 decision 2's bar so it can be shown:**
    - per field, a one-sided exact 95 % lower bound of 99 % (98.75 % each, if all four fields are
      claimed together);
    - with the count it rests on, coverage beside it, and per-day rows;
    - planned for power: about 1,000 to 2,000 decisions per field, not the best case.

    This replaces "Telling 99 % from 97 % takes a few hundred units".
12. **Read comparisons with a Holm correction, and claim equivalence only within a stated margin**
    (F3). This amends ADR 0013 "Decided 2026-12-14" item 3, which keeps its tie rule.
13. **State the final model's training as passes over its data,** fixed before the bake-off reads
    out (F6). This amends ADR 0013 "Added 2026-12-15" item 7.
14. **Fix the launcher before the run:**
    - set `accepts_loss_kwargs = False` in the hook (F19);
    - pin and record `attn_implementation` (F18);
    - make `--freeze audio` freeze the encoder and leave the projector trainable, with the old
      behaviour kept under another name (F20).
15. **Decide whether a methods paper is a goal.** If yes, section 7's list becomes part of the
    plan, and the memorization test (canaries and blank input) is written before any weights
    leave the account.
16. **Decide whether to add the project's measurements to the open upstream issues** #213 and
    #216 (E8): a public comment, from Frank's account. The default is no; nothing needs it.

## Alternatives considered

- **Run the present plan as it is.** It costs $18 and runs cleanly. But it answers mostly
  questions below its floor, and leaves the base-model, label and context questions to a later
  round (F1, F2).
- **Run the present plan with more seeds.** Seeds narrow only the seed part of the interval
  (F1). The calls part is the larger, and only more scored gold shrinks it.
- **Skip the bake-off and wait for January's data.** The base-model, label and context answers do
  not need January. The day slope is more useful now, as an early reading.
- **Make the 99 % bar a goal for word errors.** Word errors do not measure the product (F10, E19).
- **Use the trained model as a fourth vote in the merge** (ADR 0013 decision 13 as written). Its
  errors correlate with the merge's (F15), and on held-out days it anchors the reference (F13).

## Consequences

- **Code, each test first:**
  - the scorer fixes (decision 2);
  - the launcher fixes (decision 14);
  - the stage-0 options and probes (decision 3);
  - two options in `bakeoff/dataset.py` and a starting-model option in `train-job.sh`
    (decision 1);
  - `recipe_plan.py` rewritten for section 4.
- **Frank's time:**
  - the blind check, about 2 hours;
  - the empty-silver audit, about 30 minutes;
  - field gold on the test days, the most of the three.
- **ADRs this changes, once accepted:**
  - 0009: decision 1's baselines get run; decision 2's bar is restated;
  - 0013: decisions 2, 11 and 13, and items in "Decided 2026-12-14" and "Added 2026-12-15".

  Each later ADR supersedes rather than edits, as usual.
- **The bake-off date (about 2026-12-19) slips** by the time the code takes, likely a day or two.
  The protocol is cheaper to run, so nothing is lost in money.

## Open

- How large the post-editing bias is: the blind check.
- Whether the encoder windows change the untrained model's scores by more than the floor (S5).
- The memory and step time of Qwen3-ASR-1.7B in float32 on the 48 GB card (A2's gate).
- What makes a good retention set before the tactical talkgroups have gold.
- Whether the matcher, given ten candidates per call, keeps its precision.

## Evidence register

Each line says what supports what. Sources marked *preprint* are not peer reviewed. The
streams opened every source below at the address given. Claude re-checked E5 to E8 in the code
and on GitHub, and E55 on arXiv.

**Measured and computed here (2026-12-17; scripts kept in `corpus/review-2026-12-17/`, not
tracked):**

- **E1. Paired noise between arms** (`noise_floor.py`).
  - Method: the stored transcripts of runs `mcfrs-asr-1` and `-2`; current gold on 2026-12-04 and
    2026-12-09 only; `score.score_call` per call; paired word error difference, bootstrapped
    within day 4,000 times.
  - Used in: F1, F12, finding 1.
- **E2. Format-only share of word errors** (`style_share.py`).
  - Method: `bakeoff/wer.py` tokens, then unit type words mapped to prefixes, phonetic letters to
    letters, and leading zeros dropped.
  - Result: on 71 fully heard dev calls, the share is under 2 % for every system: the untrained
    model, two trained arms and the three engines.
  - Used in: finding 4.
- **E3. Exact binomial bounds and power** (`power.py`, `scipy`). Used in: finding 2, section 5.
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

**Not verified at a primary source:**

- what upstream issue #186 says beyond its title;
- the Dutch fine-tune card's claim that token probabilities rank transcript quality;
- the venues of SLUE and STOP;
- a 2025 report on Whisper over trunked radio, whose file was too large to fetch.

None of them carries a finding above.
