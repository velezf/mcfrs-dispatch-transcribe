# ADR 0013 — How qwen3-asr-p25-0.6B-mcfrs is trained, measured and relabeled

Status: ACCEPTED 2026-12-13 (Frank), as its second draft, with the changes to
earlier decisions listed under "Departures". The first draft took its recipe from
the starting model's card and was reviewed the same day by three independent
reviews (sources, method, consistency with this repository). This draft is
what survived. It fills in ADR 0009 decision 7 and amends the earlier
decisions listed under "Departures". Nothing here has run on a GPU.

## Context

- **Frank, 2026-12-13:** "review the best practives for training a model like
  this and getting the labels in tipm top shop (look at how envida does it)
  and what ever is best for our model Qwen", "lets train those silvers to the
  higest accuracy possible we have lots og data we can get for free here",
  and, on the review: "lets verfiy what we can from this and make our plan".
- **No rush** (Frank): calls and gold are collected until about 2026-12-19;
  the work starts in earnest then.
- **What exists:** the dataset build (`bakeoff/dataset.py`), the free checks
  on silver labels (`mcfrs_transcribe/silver_checks.py`), and since this ADR
  the audio preparation, the launcher and the training environment
  (`infra/aws/prep-audio.sh`, `train_qwen.py`, `setup-train.sh`).

## What was measured here, 2026-12-13

One-off counts on the Pi and one comparison of published weights; none is the
repository's scorer. Gold was corrected from merged drafts, which favours
anything built from those drafts.

1. **The starting model's audio encoder was trained, whatever its card says.**
   The card of `trunk-reporter/qwen3-asr-p25-0.6B` says the audio encoder was
   frozen (317M parameters) and about 310M trained. Compared with
   `Qwen/Qwen3-ASR-0.6B` at the revisions pinned in `infra/aws/versions.env`,
   tensor by tensor over byte ranges:
   - the model holds 186,376,192 parameters under `thinker.audio_tower` and
     596,049,920 under `thinker.model`; nothing is 317M or 310M;
   - in six audio-encoder tensors picked at random, the three weight matrices
     differ from the base in 26 %, 33 % and 75 % of their values, the same
     order as the text side (21 % and 25 %). A frozen tensor would be
     identical.
   - A reviewer found the same on five other tensors, and that a model that
     says it froze nothing differs from the base by as much. The card's batch
     (64) and steps (2,205 for 23,519 calls over 3 epochs, which is 32 a step)
     also disagree, and its one citation points at an unrelated paper.
   - **So the card is a lead, not a recipe.** Its sox chain is the one fact
     taken from it, and that is tested below, not assumed.
2. **Held-out gold is too thin to rank training runs.** Usable gold: 41 calls
   on 2026-12-03, 40 on 2026-12-04 (dev), 41 on 2026-12-11 (test), 2 on
   2026-12-01. By paired bootstrap over calls, with two real systems (two
   merges of the same engines, so an optimistic case):
   - dev day, 896 words: a difference under about 0.9 points of word errors is
     noise; unit precision 96 %, with a 95 % range of 91 to 100 %;
   - test day, 1,056 words: under about 1.6 points is noise;
   - the same system scores 4.8 % on the dev day and 9.3 % on the test day.
     Days differ more than runs would.
   - Gold that may train: about 43 usable calls, from one day.
3. **Units, precision against coverage,** on the 83 usable gold calls outside
   the test day (126 units):

   | who writes the unit | reported | right | precision | of gold units found |
   |---|---|---|---|---|
   | Whisper `large-v3-turbo` | 75 | 51 | 68.0 % | 40 % |
   | Parakeet-TDT 0.6B v3 | 60 | 41 | 68.3 % | 33 % |
   | qwen3-asr-p25-0.6B | 82 | 72 | 87.8 % | 57 % |
   | the merge | 121 | 114 | 94.2 % | 90 % |
   | the merge, and an engine wrote the same unit | 84 | 82 | 97.6 % | 65 % |
   | the merge, and two engines wrote it | 51 | 50 | 98.0 % | 40 % |

   This is the curve a trained model has to beat, and it shows the shape of
   ADR 0009's bar: precision is bought with coverage, by reporting only what
   independent readings agree on.
4. **What qwen3-asr-p25-0.6B gets wrong about units:** 54 gold units it did
   not write as a unit at all, 10 with the right number and the wrong type,
   none one digit off. Omission and form, by this count, not a misheard digit.
   (The count cannot see a number garbled into another length.)
5. **Our recordings do not carry the tones the card's notch filters remove.**
   400 raw clips, 8 kHz mono: the average spectrum at 1000, 1200 and 1800 Hz
   stands +0.1, +0.3 and +0.1 dB over its neighbourhood. A tone held for part
   of a call shows at 1000 Hz in 17 clips (alert tones), at 1200 Hz in 8, at
   1800 Hz in none; a control frequency with no filter, 700 Hz, shows in 78.
   The three notches together take about 725 Hz out of a 3,100 Hz band.
6. **The card's silence threshold does not fit our levels.** RMS under 0.01,
   the card's line for blank audio, is 31 of 400 of our calls of 8 seconds or
   more (median RMS 0.024, peak 0.46). It would drop real dispatches.
7. **The checks on silver labels:** ADR 0009, "As built". A draft that passes
   is at about 4.5 % word errors on 39 calls, a lower bound: the second merge
   shares the engines and the prompt of the first. The box area is wrong in
   about 1 in 5 passing drafts. A draft naming no unit passed the unit check
   (9 of 807 marked); fixed with this ADR.

## What was read

**Read at the source, by a reviewer fetching the raw documents, with quotes:**

- **Qwen's fine-tuning script and README** (`QwenLM/Qwen3-ASR`, `finetuning/`,
  the commit pinned in `infra/aws/versions.env`, Apache-2.0):
  - data is JSONL, `audio` and `text`, the text as `language
    English<asr_text>...`; an optional `prompt` becomes the system message;
  - every parameter trains; no freezing, no LoRA;
  - the loss covers the whole `text` field (the language prefix too) and the
    end token; the chat prefix and the audio are masked;
  - defaults: batch 32, accumulation 4, learning rate 2e-5, linear schedule,
    warmup 2 %, 1 epoch;
  - it saves and evaluates only every `--save_steps` (default 200), keeps the
    newest 5 checkpoints, does not save at the end and does not keep the best.
    A run shorter than `--save_steps` saves nothing.
- **A Qwen3-ASR-0.6B fine-tune for air traffic control**
  (`thomaseibner/qwen3-asr-0.6b-us-atc-v1`), the only recipe for this model
  found with measured word error rates and two seeds: the same script at the
  same commit, nothing frozen, linear schedule.
  - Machine labels were worth 2.5 to 5 points of word error rate and did not
    measurably help identifier recall.
  - An instruction in the prompt changed the output "by not one character";
    context words did change it. The model sometimes transcribed its prompt
    in place of the audio (2 of 285 clips in one run, 23 in another).
  - Halving the learning rate to 1e-5 cost 5 to 14 points.
  - The model "silently tidied away" a spoken self-correction. Our style
    writes self-corrections as said.
- **Chaparala et al., arXiv 2609.30469** (police radio; Whisper and Qwen3-ASR):
  - the model's own confidence did not tell good machine labels from bad;
  - 5.6 hours of well-filtered labels beat 23.7 hours unfiltered;
  - **repeating the label-train loop barely helped:** each round more labels
    passed the filter while the training set's error rate rose, "transcripts
    that look more plausible for the domain without necessarily increasing
    accuracy";
  - labels from a different model helped more than a model's own, unless the
    other model's labels were much noisier.
- **Gao et al., arXiv 2309.14372** (read speech, 10 hours): 3 % against 6 %
  label errors is 0.5 to 1.4 points of word error rate. Clean beats noisy at
  the same size. It does not say a small clean set beats a much larger noisy
  one: 80 hours at 5 % errors did about as well as 5 hours clean.
- **Rangappa et al., arXiv 2506.03681:** keeping segments where three engines
  nearly agree (character error under 5 % between them) matched training on
  everything, 100 hours against 7,500. One seed, a thin margin.
- **NVIDIA's Granary, arXiv 2505.13404:** machine labels, then rule filters
  (repeated n-grams, over-long words, phrases the labeler is known to invent,
  characters per second, character set). A language model's rewrite is
  dropped when it differs from the labeler's text by more than 5 % of
  characters; that rule is for punctuation only. About 58 % of the audio
  kept; the result is compared with another filtered set, not with unfiltered
  data.
- **Ma et al., arXiv 2409.09554:** a strong language model merging several
  engines beat voting; a weaker one did not.
- **Huber and Waibel, arXiv 2608.05759:** context words help, far less among
  250 distractors, and earlier words more.

**Not found:** a controlled study of freezing the encoder for this model or
for radio audio; evidence for any gold-to-silver ratio; evidence that the
card's sox chain helps.

## Decision

### Measure before training

1. **Gold comes first, on more days.** `config/splits.json` holds two test
   days and two dev days from 2026-12-13, and the roles of the next days are
   fixed in advance (`docs/RESUME.md`). The aim per held-out day is 20 to 30
   corrected calls over both bands.
   - **No comparison under this ADR is read on one day.** Runs are compared by
     paired bootstrap over calls on every non-test gold day, leaving out of
     training the day being scored, and reported with their interval.
   - **The test days are scored once per round,** not once per run.
   - **Nothing under this ADR speaks to 99 %.** Showing 99 % precision takes
     about 300 reported decisions with no error, 470 with one. Each result
     says how many decisions it rests on.
2. **A blind check of the gold.** Frank transcribes 30 held-out calls from
   the audio alone, and the result is compared with his corrected labels. If
   they differ by more than about 1.5 % of words, or on any unit, held-out
   gold is done blind from then on.
3. **One primary measure, named now:** unit precision at the coverage the run
   reaches, on non-test gold, after the same unit parsing for every system.
   Word error rate, box area right and time right are reported beside it.
   Units, call type, talkgroup and time after matching (ADR 0009 decision 2)
   are scored when the matcher runs on the model's output; until then the
   report says "before matching".
4. **Calls a person could not fully hear stay in the held-out sets.** A label
   with `[?]`, unsure or no speech is still scored: units outside the marked
   stretch count, and any text written for a no-speech call is a false
   report. (Today the build drops them from every split.)

### The rehearsal

5. **One short run that tests the path, not the model.** `g6.xlarge`, run
   `mcfrs-asr-1` (tags `Workload=training`, `Run=mcfrs-asr-1`), a time cap
   set at launch, its model thrown away; only logs and numbers come back. It
   must show, each with a check that can fail:
   - the environment installs and runs cuDNN (`setup-train.sh`);
   - **zero steps:** the checkpoint saved before any update gives the starting
     model's transcripts on 20 calls, word for word;
   - **overfit:** 10 calls trained to near-zero loss are then transcribed as
     their labels;
   - the longest calls fit in one batch;
   - a checkpoint loads in `bakeoff.serve`;
   - with `--freeze audio`, the audio encoder's weights have the same checksum
     before and after;
   - how long 100 steps take.
6. **The audio preparation is measured, not adopted.** The untrained model
   transcribes every non-test gold call four ways: raw, resampled only, the
   band-pass only, and the card's full chain (`infra/aws/prep-audio.sh`).
   The chain is used only if it wins by more than the interval. By
   measurement 5 above, the notches have nothing to remove here.
7. **The two baselines ADR 0009 decision 1 requires** run in the same
   session: stock `Qwen/Qwen3-ASR-0.6B`, and qwen3-asr-p25-0.6B given the
   roster's units as context words (words only, never an instruction).

### Training

8. **Runs are compared at the same number of updates, with seeds.** A run is
   a fixed count of optimizer steps, 300 to start, at batch 8 with no
   accumulation, evaluating every 50. Three seeds each. The first sweep is
   the learning rate (1e-5, 2e-5) and the count (150, 300, 600). Three epochs
   at batch 64 on our data would be about 40 updates, against the thousands
   the published fine-tunes ran.
9. **Freezing is an arm, not a default.** `train_qwen.py --freeze audio` and
   `--freeze none` are compared at the same steps. Measurement 4 leans toward
   the text side being the problem; measurement 1 says nobody has trained
   this model frozen. If neither wins by more than the interval, frozen is
   kept: fewer parameters to overfit on five hours of audio.
10. **The checkpoint is chosen by the step count the pilot picks,** the same
    for every run of a comparison, not by each run's lowest loss. Loss is
    dominated by addresses and style, and the best-of-run on a small set is
    biased upward.
11. **Labels in training.**
    - Silver trains only when a check has passed (ADR 0009), and never from a
      held-out day.
    - The first comparison is gold only, against gold and checked silvers,
      at the same steps. What was read does not predict the winner.
    - Gold is drawn more often than silver. The ratio is one more arm (1 to
      1, 3 to 1), not a setting.
    - Silvers with a box area are known to be wrong there about 1 time in 5.
      Until a check covers the box area, a result that depends on it says so.
    - No-speech gold calls train with an empty transcript, if the script
      accepts one, so the model is shown that silence gives nothing.
    - The card's filters are not adopted as written: fewer than 3 words and
      more than 8 words a second remove almost nothing here, and RMS under
      0.01 removes real calls (measurement 6). Calls over 60 seconds are left
      out of training, for memory.
12. **Three probes on every model, starting with the untrained one:**
    - audio cut at half and at three quarters: does the text run past the cut?
    - no-speech and noise clips: is anything written?
    - of the units it gets wrong, how many are on the roster? A wrong unit
      that exists passes every later check.

### The loop

13. **A trained model relabels only days it did not train on.** It joins the
    merge as a fourth reading for those days. On a day it trained on it would
    repeat its own labels, and the merge and the checks would count that as
    agreement.
14. **Each round is judged on gold from days no model in it saw,** and
    reports, beside accuracy, the share of errors on which every engine
    agrees. If more labels pass the checks while accuracy does not rise, the
    loop stops: that is the failure Chaparala et al. describe.

### How it is run

15. **Qwen's script as shipped, at a pinned commit, through
    `infra/aws/train_qwen.py`.** The launcher replaces the one function the
    script calls after loading the model, freezes there when asked, and
    refuses to start without a local model folder, an evaluation file,
    existing audio and a stated freeze. It fails when no checkpoint was
    saved.
16. **The dataset is built on the Pi** (it reads the labels) with the audio
    prefix of the instance; the JSONL, the audio and the labels' text go to
    the instance; the model's transcripts, the logs and `trainer_state.json`
    come back. A job script does this end to end and compares both sides, as
    `run-job.sh` does for the engines. Not written yet.

## Departures from earlier decisions

Each needs Frank's acceptance with this ADR.

- **ADR 0009 decision 7, "Frank's fork ... our changes go on a branch":**
  replaced by decision 15. No fork exists; the script already masks the
  prompt; the freeze is a few lines in our launcher.
- **ADR 0009 decision 7, "text decoder only ... 2 to 3 epochs, stopping early
  on the dev split ... the same sox preprocessing at training time and
  live":** replaced by decisions 6, 8, 9 and 10. Each of those lines came
  from the card.
- **ADR 0009 decision 3, "Anything sent to a GPU is the audio and a clip ID
  only", and ADR 0007 decision 6, "References and drafts stay on the Pi":**
  training sends label text to an instance in our own account, as `CLAUDE.md`
  allows. (`run-job.sh` already sends the engines' earlier transcripts, for
  `--resume`.)
- **ADR 0009 decision 4, three engines:** a trained model becomes a fourth
  reading, under decision 13.
- **ADR 0009, "frozen before the first training run":** the test days changed
  on 2026-12-13, before any run. They are frozen from the first run of
  decision 8.
- **ADR 0009, the checkpoint "If the dev score is flat between 5,000 and
  10,000, collecting stops then":** at today's gold, flat is what noise looks
  like. That decision waits for the gold of decision 1.
- **ADR 0011 decision 6, model weights not backed up:** unchanged for the
  rehearsal. Where a kept model lives is open.

## Alternatives considered

- **The card's recipe as written** (the first draft): see measurement 1.
- **Train on every merged draft:** kept as a later arm. Label errors of 7 %
  and more cost accuracy at equal size, and the errors here are not random:
  70 % are words no engine wrote, the starting model included.
- **Adapters on the encoder's top layers,** between frozen and not: a
  reasonable third arm if decision 9 shows the encoder matters. The script
  has none, so it is a larger change.
- **Weighting the loss on units:** needs a change inside the script. After
  the probes and the context-word baseline, if units still lag.
- **Wait for more gold before any GPU time:** the rehearsal and decisions 6
  and 7 need no training gold, and cost a few dollars.

## Consequences

- **To write, test-first, before the rehearsal:** the job script (decision
  16); a scorer against gold label records with the bootstrap (decisions 1
  and 3; `bakeoff/report.py` scores only the bake-off references); the three
  probes; a corpus layout for the four audio variants.
- **To change in the dataset build:** keep marked and no-speech labels in the
  held-out splits (decision 4); the 60-second limit; drawing gold more often;
  a seed.
- **`infra/aws/setup-train.sh`** is not in the kept image (ADR 0012); the
  next image should include it.
- **The leak count in `stats.json`** compares whole texts, and every dispatch
  ends in a different time, so it reads 0 whatever happens. It should compare
  without the time, for dev as well as test.

## Open

- Whether an empty transcript can be a training target in the script.
- Whether the processor pads on the right, which the script's masking
  assumes, and whether the pinned script runs with `qwen-asr` 0.0.6.
- The real name of the audio part under `thinker` (the weights say
  `audio_tower`); the launcher stops if it finds none or two.
- Whether shift-day splits keep one incident on one side: an incident across
  07:00, a second dispatch, and repeat addresses cross them.
- Package versions for training are recorded by `setup-train.sh`, not pinned,
  until a set is known to work.

## As built (2026-12-13)

Written the evening this was accepted. Nothing here has run on a GPU.

- **The scorer** (`mcfrs_transcribe/score.py`, decisions 1, 3 and 4). Its
  docstring is the authority for what it counts. Three choices it makes that
  the decisions left open:
  - **An extra unit on a call the gold could not fully hear is "unjudged",**
    not wrong: a gold with the marker or marked unsure may be missing exactly
    that unit. The gold's own units still count as right or missed, and the
    call's words are not a reference for the word error rate. Unjudged units
    are counted and printed.
  - **Units, box areas and times are read in three spellings,** the guide's
    ("Medic 708"), dispatch form ("PE708") and words ("medic seven oh
    eight"), with a comma allowed between a unit's type and number. Reading
    only the guide's spelling undercounted the raw engines: one engine's
    right units went from 31 to 55 of 153 once "Engine, 708" was read.
  - **The bootstrap resamples calls within each shift day.** It says how
    sure a number is given these days, not how much another day would differ;
    the per-day rows are printed for that.
- **First run, 101 gold calls outside the test days, 153 gold units, before
  matching:** qwen3-asr-p25-0.6B 90.0 % unit precision (82.8 to 95.8) at
  52.9 % coverage on 90 reported units; Whisper large-v3-turbo with prompt
  67.1 % (57.3 to 76.1) at 35.9 % on 82; Parakeet-TDT 0.6B v3 71.2 % (59.2
  to 82.3) at 30.7 % on 66. Paired by call, Whisper is 22.9 points below
  qwen3-asr-p25-0.6B on precision (13.0 to 32.4) and Parakeet 18.8 below (7.9
  to 29.3). qwen3-asr-p25-0.6B alone: 85.0 % on 2026-12-03, 93.8 % on
  2026-12-04. These are the numbers a trained model has to beat, read by the
  same program.
- **The dataset build** (`bakeoff/dataset.py`; its docstring is the
  authority). `dev.manifest.json` and `test.manifest.json` (first written as
  `.calls.jsonl`; changed 2026-12-14 so the engine harness reads them as a
  corpus) list every gold call on the held-out days for a model to
  transcribe, the ones a person could not fully hear included; `dev.jsonl` and `test.jsonl` keep clean labels only,
  because the fine-tuning script measures loss on them. Also built: the
  60-second limit on training calls, each gold training line written N times,
  a build with no silver, and leak counts that ignore the time at the end of
  a dispatch and cover dev.
  - **No seed was added.** Writing a line N times has no randomness; the
    fine-tuning script does the shuffling and takes its own seed.
  - **No-speech gold still does not train,** until the rehearsal answers the
    first item under "Open".
- **What the build gives today:** 699 training calls, 2.54 hours: 43 gold
  and 656 checked silver. 1,163 silver labels sit on the four held-out days
  and cannot train. With `--no-silver`, 43 calls. 49 calls to score on the
  dev days and 48 on the test days. No call is over 60 seconds; both leak
  counts are 0. More training days are what changes this, not more checks.
- **Found, not changed:** `bakeoff/wer.py` joins numbers across a comma, so
  "708, 7 Alpha 1" is read as 7087 and a box area and its time as one number.
  The same for every system, so comparisons hold, but it hides some number
  errors and the bake-off's published word error rates were computed with it.
  The scorer's unit, box area and time reading cuts the text at punctuation
  first and is not affected.
- **Still to write before the rehearsal:** the scorer cannot yet be told
  which days to score, and for a trained model it must score only the days
  that run held out; the job script (decision 16); the three probes; the
  corpus layout for the four audio variants.

## Changed 2026-12-14, after a review of the training job

Three independent reviews of `infra/aws/train-job.sh` (sources, method, consistency)
and a second look at numerical precision. Frank's decisions that day are marked.
Nothing here has run on a GPU.

**Corrections to statements above.**

- **"The chat prefix and the audio are masked" is wrong for the script as shipped.**
  It masks by position, which holds only with padding on the right, and the
  `qwen-asr` processor pads on the left. In a batch of mixed lengths every row but
  the longest is trained mostly on the chat template and the audio placeholders
  (read at both sources; a reviewer ran the real collator: rows meant to supervise
  8, 10 and 4 tokens supervised 62, 10 and 123). This answers the padding item
  under "Open". Evaluation loss is the same mixture.
- **A checkpoint is saved at the last step whatever the save interval;** only the
  evaluation there depends on the interval dividing the step count.
- **An empty transcript is a valid training target** (run on a tiny model by a
  reviewer), which answers the first item under "Open". The dataset build still
  leaves no-speech gold out of training; that is now a choice, not a limit.
- **The first optimizer step has learning rate 0** (warmup starts there), so a
  one-step run saves the starting model.

**Decision 15 changes: the script is no longer run "as shipped"** (Frank: patch
it; the practice here is still being worked out, so stay nimble). The launcher
now changes three things, each stated in its docstring and each checked:

1. **Padding on the right while training,** and a run stops if a batch still
   starts with padding. Serving is another process and keeps left padding.
2. **The weights' precision is stated per arm,** `bf16` or `fp32` (below).
3. **Where the script builds its training arguments:** the step count and seed
   (the script has an option for neither), evaluation one call at a time (the
   script leaves 8, and held-out calls have no length limit), and checkpoints
   without optimizer state.

**Precision is an arm, and comes before the learning rate.**

- **Shown:** the script loads the model in bfloat16 and trains those numbers
  directly; there are no float32 master weights; the optimizer's state is
  bfloat16 too.
- **Shown in a simulation** (synthetic weights of typical size, AdamW, 300
  steps): in bfloat16 at 2e-5, 86 % of single-step updates round away and 30 %
  of weights have changed at the end, against 100 % in float32; at 1e-5, 15 %;
  at 5e-6, 8 %. Average movement is 4.6, 9 and 18 times smaller.
- **Consistent with it:** measurement 1 above (26 to 33 % of values changed in
  several matrices of the starting model).
- **Not shown:** that this costs accuracy on our calls, that float32 weights
  generalise better, or that a lower rate is better under float32.
- **So decision 8's first sweep is replaced** by three arms at the same steps,
  seed, batch and freeze: bfloat16 at 2e-5, float32 at 2e-5, float32 at 5e-6.
  It compares two precision policies (weights and optimizer state together),
  not weight rounding alone. The 1e-5 against 2e-5 comparison in bfloat16 would
  mostly have measured rounding.
- **Every arm reports** the share of weights changed, at each evaluation and at
  the end, and the share still changed once rounded to bfloat16, which is how a
  checkpoint is served (`bakeoff/serve.py`); and `infra/aws/weight_movement.py`
  compares the saved checkpoint with the starting model by the size of the
  starting weight. Every arm's transcripts are therefore already "after
  deployment rounding".

**Decision 3 as applied to a sweep** (Frank: accepted). On the dev days the
primary measure can only show differences of roughly 8 to 10 points of unit
precision (a reviewer's estimate from the counts above), so arms are ranked by
word error rate, with unit precision and text written on no-speech calls as
guards that must not get worse, and fewer arms are run. Unit precision stays
the measure a model is finally judged on.

**The rehearsal runs the production path** (Frank: "rehearse what we plan to
run in production, so if we need to experiment do it there"). It is
`train-job.sh` itself, not a separate script, and the three precision arms are
its experiment.

**The baseline arm** is `--steps 1 --save-steps 1`: the starting model saved and
served the way every arm's checkpoint is, in the same session. The stored
engine transcripts are not a like-for-like baseline (another session, 256 new
tokens against the 512 every arm is now served with).

**Decision 1 is now built.** `python3 -m bakeoff dataset --fold-day D` holds out
one day and always the splits file's test days. `score.py --days arms` scores
each arm folder on its own build's dev days, pools folds, averages seeds and
lists each, and refuses arms that cover different days or a build that did not
hold the test days out.

**What "JOB OK" now means** is in the header of `infra/aws/train-job.sh`. The
review found it could be printed over partly failed transcription, that logs
were lost when a late step failed, and that one arm's checkpoints nearly filled
the disk; each has a check or a fix, and a test that fails without it.

**Backup** (amends ADR 0011): `infra/pi/backup.sh` copies `label/datasets/` and
`label/train-runs/`. Weights are deleted from the instance after each arm; with
`--keep-in-s3` an arm's last checkpoint is first copied to the labels bucket
(ADR 0011, "Amended 2026-12-14"). One file serves both uses: it is the training
result, and serving loads it in bfloat16.

**The rehearsal's gates are written** (`infra/aws/rehearsal_gates.py`, run by
`train-job.sh --gates-only` before the first arm of each precision): the same
call's loss alone and inside a padded batch; the longest batch through its
first optimizer step, where AdamW allocates its state, with peak memory; ten
calls learned by heart. On a tiny random model on a CPU the first gate passed
with the padding fix and failed without it (9 target tokens, 44 supervised).
The job also counts each arm's transcripts that reached the 512-token limit.

**Still to write:** the three probes; the context-word baseline (decision 7),
which needs an option in `bakeoff/serve.py`; the audio variants (decision 6).
None of them blocks the three precision arms. Also open:
whether the starting model's folder overrides the padding side or has dropout,
and its exact file names, all of which the first minutes on the instance show.

## As run 2026-12-14: the rehearsal, and what it taught

Run `mcfrs-asr-1`, one `g6.xlarge` from the kept image (ADR 0012), at commit
`f83fb13`, build `rehearsal-2026-12-14` (default options; its counts are in its
`stats.json`). Frank's settings for the three precision arms, which the sections
above left open: 300 steps, evaluation every 50, batch 8, seed 1, `--freeze audio`,
`--keep-in-s3` when the instance has the `aws` command (it does). Results are in
`corpus/label/train-runs/mcfrs-asr-1/` on the Pi.

**What passed, for the first time on a GPU.**

- `setup-gpu.sh` from the image in about 8.5 minutes, and `setup-train.sh` in
  about 1 minute.
- The bfloat16 gates (`gates-bf16/gates.json`): a call's loss alone and inside a
  padded batch agrees to 0.01 with exactly the label tokens supervised; the
  longest batch (8 calls of 23 to 27 s) peaks at 14.6 GB after its first
  optimizer step; ten calls are learned by heart in 10 steps (loss 0.583 to
  0.043). The padding fix of "Changed 2026-12-14" therefore holds on the real
  model, which answers the padding item under "Open".
- The float32 gates (`gates-fp32/gates.json`): the same three, with the peak
  at 18.2 GB. The ten calls took 20 steps to learn by heart, against 10 in
  bfloat16, at the same rate.

**What stopped the run, and what each stop asks for.**

- **The boot-time package lock.** `setup-gpu.sh` failed at its first package
  step in the first two minutes after launch: Ubuntu's automatic update held
  `/var/lib/dpkg/lock-frontend`. Waiting 25 seconds and starting again was
  enough. *Owed:* the setup scripts wait for the lock themselves.
- **`--gates-only` still demands a full arm's command line.** The job refused
  the gates with exit 2 because `--save-steps` (default 50) did not divide
  `--steps 1`. Nothing ran. *Owed:* `--gates-only` asks only for what the gates
  use (freeze, weights, batch).

**Time and memory.**

- **The audio copy is the largest fixed cost: 6 minutes for 670 MB,** Pi to Mac
  to instance at about 2 MB/s, and `train-job.sh` repeats it for every arm on
  the same instance. *Owed, in this order:* (1) copy once per instance, and
  skip the copy when the instance already holds the same build and audio;
  (2) once the corpus is a few times this size, pull the audio from our own
  bucket in the same region with the one-hour credential `--keep-in-s3`
  already uses.
- **A persistent EBS volume for the dataset was considered and not chosen**
  (Frank asked). It pins every launch to one availability zone, and launches
  move zones for capacity (two zones on this day); it still has to be refreshed
  from the Pi; and `status.sh` counts a leftover volume as alive. Putting the
  audio in the image is ruled out: ADR 0012's image holds no call audio, and a
  restored snapshot reads slowly the first time.
- **The longest batch peaks at 14.6 GB in bfloat16 and 18.2 GB in float32**
  (batch 8, audio frozen), against 21 GB allowed on this 23 GB card. Both
  precisions fit here; neither fits a 16 GB card at batch 8 with room to
  spare. Use over a whole arm is under "Time, use and cost".

**How a run is kept safe from the session that started it.**

- The sequence ran as one detached process on the Mac (`nohup caffeinate -i`),
  each step one `train-job.sh` call, so a finished step is on the Pi and
  verified before the next starts. Before each step it compares the time left
  before the cap with what the previous arm took, and skips rather than start
  an arm the cap would cut. It writes one line per event and a last line
  whatever happens. It still needs the Mac awake and online: the data passes
  through it.
- GPU use, memory and power were sampled on the instance every 5 seconds
  (`nvidia-smi`) and CPU every 15 (`vmstat`), and copied to the Mac every
  minute so they outlive the instance.
- *Owed:* that driver and the sampling as a tracked, tested script. On this day
  they were written by hand, untracked, and the driver's first start failed on
  a mistyped command line.

**Two machines of one type.** Frank had a labeling run (`mcfrs-asr-label-5`)
start beside the rehearsal instead of after it.

- `bakeoff.aws launch --second` allows one more instance of a type beside a live
  one, never a third, and only when asked for. ADR 0008 decision 1 stays the
  default.
- **Another machine type would not have done:** transcript folders carry the
  type (`runs/g6.xlarge.<engine>`), so `--resume` on another type finds nothing
  finished and transcribes every call again, and the merge reads the old names.
- `bakeoff.aws terminate` exits non-zero while any other project instance is
  alive (known since 2026-12-04, `docs/RESUME.md`), so with two machines up a
  job's "STILL ALIVE" line is not evidence. `infra/status.sh` is.
- The engines and the rehearsal never shared a GPU: the rehearsal measures step
  time and peak memory.

**The labeling update beside it.**

- **The archive is as old as its timer's last run** (daily, just after
  midnight Eastern). An update that should include today's calls runs the
  archive unit first, then `select`. Nothing was lost: every 7A2 recording in
  the scanner's spool since 2026-12-13 was in the archive after that run.
- **What it produced:** the corpus ends 2026-12-14 12:00 with 3,865 long and
  3,500 short clips, and every engine has a transcript for each of them on the
  Pi. The instance took 68 minutes, setup included. The merge for the 351 long
  calls that were new was not submitted that day.
- **`select` was run while the rehearsal was inside a gate, not during a
  step's audio copy:** `tar` reading `clips/` while files are added to it can
  exit non-zero and fail that step.

**Float32 does not fit at batch 8 on this card.** `fp32-2e5` stopped at step 3
of 300 with `CUDA out of memory` (18.9 GB allocated, 1.7 GB more asked for, 22 GB
on the card), though its gate had passed at 18.2 GB. *Owed:* the memory gate is
not the worst case in training; it should run more than one optimizer step, or
leave more headroom than 21 of 23 GB. The precision comparison was therefore run
at batch 4 and 600 steps (the same number of calls seen), with a bfloat16 arm
repeated at batch 4 as its pair. The instance sat idle about 35 minutes after
that failure because nothing was watching the driver's end. *Owed:* the driver
tells someone when it stops.

**The arms**, each one seed, audio frozen, scored by `score.py --days arms` on the
85 gold calls of the two dev days (125 gold units, 72 fully heard calls), before
matching. Intervals and per-day rows are in the score's output; the paired
differences from the baseline are below the table.

| arm | unit precision | unit coverage | word errors | box area | time | weights changed (as served) |
|---|---|---|---|---|---|---|
| baseline (starting model, one step at rate 0) | 93.3 %, 84 of 90 | 67.2 % | 18.6 % | 31 of 66 | 16 of 50 | none |
| `bf16-2e5` (batch 8, 300 steps) | 98.3 %, 118 of 120 | 94.4 % | 9.2 % | 48 of 66 | 46 of 50 | 14.0 % |
| `bf16-2e5-b4` (batch 4, 600 steps) | 97.5 %, 118 of 121 | 94.4 % | 9.4 % | 49 of 66 | 45 of 50 | 12.7 % |
| `fp32-2e5-b4` | 96.7 %, 119 of 123 | 95.2 % | 9.0 % | 51 of 66 | 43 of 50 | 100 % (76.7 %) |
| `fp32-5e6-b4` | 100 %, 122 of 122 | 97.6 % | 8.9 % | 47 of 66 | 43 of 50 | 99.7 % (48.7 %) |

- **Every trained arm beats the starting model by far more than the interval:**
  word errors fall by 9.2 to 9.7 points (the narrowest interval is 6.6 to 11.8)
  and unit coverage rises by 27 to 30 points. Both dev days move the same way.
- **The arms cannot be told apart from each other.** Their word error rates lie
  within 0.5 points and their intervals overlap almost entirely; the precision
  differences rest on 0 to 4 wrong units. "Changed 2026-12-14" predicted this
  for unit precision. `fp32-5e6-b4` has no wrong unit in 122, which is one seed
  and far short of what decision 1 asks before anything is said about 99 %.
- **Rounding is real and, at this size, not shown to matter.** In bfloat16 only
  weights under 0.01 moved at all (13 to 14 % of values); in float32 every
  weight moved, and half to three quarters stay changed once rounded for
  serving. The scores do not separate the two.
- **Batch 4 against batch 8 in bfloat16:** no difference seen.
- **Dev loss is lowest halfway through every arm** (step 150 of 300, step 300 of
  600: 0.224 to 0.252) and rises after, most in float32 at 2e-5 (to 0.280).
  Decision 10's step count for the next comparison is therefore nearer half of
  what was run, about 1.7 passes over these 699 calls; it should be tried
  beside the present count, not assumed.
- **No transcript came near the token limit** (longest 76 of 512).
- **Caution on all of it:** most training labels are checked silver from the
  same merge the dev gold was corrected from, so part of the gain is the
  model learning the house style, which the scorer rewards. The test days were
  not scored.

**Time, use and cost.**

- 300 steps at batch 8 in bfloat16 took 249 s with six evaluations, so 100
  steps take about 83 s. 600 steps at batch 4 took 252 s in bfloat16 and 416 s
  in float32.
- **An arm is 14 to 18 minutes, of which training is 4 to 7** and the audio copy
  6 to 8. The rehearsal instance ran 2 h 36 min (about $2.10 at roughly $0.80 an
  hour, a rate not rechecked that day) and the labeling instance 68 minutes
  (about $0.90).
- **GPU while training:** median 59 to 87 % busy, 53 to 58 W; CPU about 22 % of
  the 4 vCPUs. `nvidia-smi` showed 20 to 21 GB in use in every arm, batch 4
  included, because PyTorch keeps memory it has freed; it does not measure
  need. The gates' own peaks do: 14.6 GB (bfloat16) and 18.2 GB (float32) at
  batch 8.
- **A cheaper machine (Frank asked):** not for training at batch 8, which does
  not fit a 16 GB card. Batch 4 in bfloat16 might; its real peak was not
  measured. The saving would be small either way, since most of an arm's time
  is copying and serving, not training, and the older card is slower. Serving
  and labeling need 2.4 GB and about a quarter of the GPU, so they are the
  work a cheaper card could take.
- **Checkpoints:** the last checkpoint of all four trained arms is in the labels
  bucket under `checkpoints/mcfrs-asr-1/`, sizes equal on both sides (1.58 GB
  each in bfloat16, 3.15 GB in float32).

**Not done in this run:** decision 5's word-for-word comparison of the zero-step
checkpoint with the starting model's stored transcripts (the baseline arm was
scored, not compared); the audio-encoder checksum under `--freeze audio`
(`weight_movement.py` reports 0.0 % of its values changed, which is the same
fact by another route); seeds; folds; the probes, the context-word baseline
and the audio variants.

## Decided 2026-12-14, after the rehearsal: the reference recipe, and what a departure needs

Frank, the same evening: "I want to do the best practice for my model even if we
need to run a larger gpu, at a minimum we need a bakeoff style evidence to
deviate." Each item below is marked with what he said to it.

1. **The reference recipe** (Frank: approved). Qwen's own fine-tuning recipe at the
   pinned commit, with the two changes this ADR showed to be necessary:
   - learning rate 2e-5, linear schedule, 2 % warmup, **nothing frozen**;
   - padding on the right while training ("Changed 2026-12-14");
   - float32 weights with the trainer's bfloat16 arithmetic (`--weights fp32`).
     See item 6: Frank asked why; bfloat16 stays in the first comparison.
2. **Anything else is a departure and must win a bake-off** (Frank: agreed). The
   departures in hand: the audio encoder frozen; bfloat16 weights; float32 at
   5e-6; a batch other than the reference's; a step count other than the pilot's.
   - **This reverses decision 9's tie rule.** It read "if neither wins by more
     than the interval, frozen is kept". A tie now keeps nothing frozen, which is
     what Qwen's script and the one measured fine-tune of this model did.
   - **No arm of run `mcfrs-asr-1` was the reference recipe:** every one froze the
     audio encoder. The reference has not been run.
3. **What a bake-off is** (Frank: agreed, "but keep all the data (same as
   today)"). Stated before the run, for every arm in it:
   - three seeds;
   - every non-test gold day as a fold (decision 1);
   - paired bootstrap over calls against the reference, with its interval;
   - a departure is adopted only when it beats the reference by more than the
     interval on word error rate, with unit precision and text written on
     no-speech calls not worse ("Decision 3 as applied to a sweep");
   - a tie keeps the reference;
   - **everything is kept, as on 2026-12-14:** each arm's transcripts, logs,
     `trainer_state.json`, weight movement and gates on the Pi and in the backup,
     and its last checkpoint in the labels bucket (`--keep-in-s3`), for every
     seed and fold. A float32 checkpoint is 3.15 GB.
4. **Training runs on a 48 GB card** (Frank: agreed, "update the scripts and ADRs
   and such as necessary"). `g6e.xlarge`, one L40S: its row is in ADR 0007's
   table, `MACHINES` in `bakeoff/aws.py` and the launch policy
   (`infra/aws/bakeoff-policy.json`). Memory then picks neither the batch nor the
   precision. Labeling and serving stay on `g6.xlarge`, where they use 2.4 GB.
   - **The policy file is changed in the repository only.** Frank pastes it into
     IAM himself; until he does, a `g6e.xlarge` launch is refused.
   - **Not yet shown:** that the kept image (ADR 0012, made on a `g6.xlarge`)
     boots on it with a working driver. The first launch shows it.
   - **Transcript folders carry the machine type** ("Two machines of one type"),
     so an arm's transcripts are named for `g6e.xlarge`; arms are only compared
     within one run, on one type.
5. **The scripts, changed the same day, each test first:**
   - **The memory gate** runs three optimizer steps on the longest batch, not
     one, and its limit is four fifths of the card it runs on unless stated
     (`MEMORY_SHARE`, `MEMORY_STEPS` in `infra/aws/rehearsal_gates.py`). The
     18.2 GB that passed on 2026-12-14 would now fail on a 22 GB card. Why step 3
     of that arm needed more than the longest batch's first step was not found;
     the spare fifth is the guard, the extra steps are not a proof.
   - **`train-job.sh --accum N`** adds up N batches before an optimizer step and
     records it with the arm, so a large effective batch does not need the
     memory of one.
6. **Why float32, when bfloat16 scored as well with few weights moving** (Frank
   asked, then: yes to float32 as the reference with bfloat16 as an arm).
   - **What the rehearsal shows:** bfloat16 scored within the noise of float32,
     on one seed. The dev days cannot see a difference under about 1 point of
     word errors.
   - **Why that is not yet a reason to choose it:** in bfloat16 which weights
     move is settled by their size (only those under 0.01 did), not by what the
     loss asks for; a lower rate or a longer run moves fewer still, so the
     learning rate stops meaning what it says; and float32 with bfloat16
     arithmetic is how fine-tuning is ordinarily done, which Qwen's script
     departs from without saying why.
   - **Why it may still be right here:** few weights moving may act as a brake on
     overfitting 699 calls. Not shown either way.
   - **So bfloat16 at 2e-5 is an arm of the first bake-off,** under item 3's
     rule. The cost of float32 is small: 7 minutes of training against 4, and a
     checkpoint twice the size.

7. **Batch and step count are swept, with no tie rule** (Frank: yes). They have
   no reference that fits 699 calls: Qwen's default is 32 with accumulation 4
   for one pass, which here is 5 or 6 optimizer steps in all. They are compared
   at equal calls seen. The first reference arm runs at batch 8 with no
   accumulation, at 150 steps beside 300, which is where the rehearsal's dev
   loss points.
8. **The first hour on the 48 GB card is a rehearsal again** (Frank: yes), not a
   separate day. The gates for the reference recipe, the baseline, then one
   reference arm end to end; the bake-off's arms start only if all of it passes
   with no step repeated by hand. The reference recipe, this card and the two
   script changes above have never run, and the rehearsal's own "Not done" list
   is still not done.

**Measured the same evening:** Frank pasted the changed policy into IAM, and a
dry run of a `g6e.xlarge` launch from the kept image was allowed. The account's
limit for G instances is 64 vCPUs; the type has 4.

**Not decided.**

- **Size. Five arms by three seeds by two folds is 30 arm runs. At the 14 to
  18 minutes an arm took on 2026-12-14 that is 7 to 9 hours, about $13 to $17 at
  $1.861 an hour, over more than one 3-hour launch or two machines side by
  side. Unmeasured on this card and with nothing frozen; the audio copy fixed
  first would cut it by a third or more.

## As run 2026-12-15: the rehearsal hour on the 48 GB card

Run `mcfrs-asr-2`, item 8 above. The whole account is `docs/rehearsal-2026-12-15.md`;
what bears on the decisions:

- **It passed with no step repeated by hand,** so the bake-off's arms may start. Frank
  the same morning: the bake-off itself waits for the week's collecting, about
  2026-12-19, since the training set grows daily (699 calls to 1,059 in a day) and more
  held-out gold narrows every interval.
- **The reference recipe peaks at 27.5 GB** at batch 8, nothing frozen, float32. It does
  not fit the 22 GB card. Item 4 stands on a measurement now.
- **One reference arm, one fold, one seed:** word errors 20.1 % to 9.2 %, unit coverage
  58.6 % to 98.6 %, on 49 calls.
- **Dev loss was still falling at step 250** with nothing frozen. Item 7's 150-step arm
  stays, and a longer one (450 or 600) joins it.
- **The same starting model gave different transcripts on the L4 and the L40S** (17 of
  49 calls). Added to item 3: every arm of a comparison, its baseline included, runs on
  one card type, and each session transcribes one checkpoint twice so that the
  difference between two identical models is known.
- **Corrected 2026-12-16: no trial of loader workers.** This item blamed a single loading
  process; the script already runs four. The waste found instead is checkpoints along the
  way, about 45 of 222 seconds, and only the last step is saved now
  (`docs/rehearsal-2026-12-15.md`, "GPU use").
- **The kept image serves `g6e.xlarge`** (ADR 0012, "Tested 2026-12-15").

## Added 2026-12-15: does more data help?

Frank, 2026-12-15: whether to hold out for about 10,000 calls by 2027-01-01; then "lets
add the test weather more data helps step into the bake off plan"; then "i suppose are
numbers are to small still to see where the data size asymptotes".

1. **Two arms join the bake-off: the reference recipe on half of the training calls, and on
   a quarter.** Same steps, same everything else, so each arm sees as many examples and only
   their variety differs. Gold and silver are cut alike, and each seed draws other calls.
   The reference arm is the whole.
2. **What it can show is the slope, not the level where it ends.** On 2026-12-15 about 1,160
   checked silvers and 87 usable gold calls could train. A quarter is there because half
   against whole may well differ by less than the dev days can see (about 1 point of word
   errors); over a fourfold range the difference is likelier to show.
3. **How it is read,** stated before the run, whole against quarter, paired by call over the
   folds, with its interval:
   - the whole is better by more than the interval: more calls help at this size. Collecting
     goes on, and the final model waits for January's calls;
   - no such difference: either the curve is flat or the dev days are too few to tell. Then
     harder calls and better labels are worth more than waiting, until the next point says
     otherwise.
4. **It understates what January adds.** The smaller sets come from the same shift days and
   crews as the whole; new calls bring new days and new voices.
5. **January adds the fourth point:** the same arms on the set of that day, which is ADR
   0009's checkpoint at four weeks. At about 316 long calls a day the corpus reaches about
   9,500 then, of which some 3,000 to 3,500 would train at today's rate of passing drafts.
6. **The plan is made by `infra/aws/recipe_plan.py`,** one plan and one instance per fold;
   the earlier draft was never tracked and was lost. It also holds what "As run 2026-12-15"
   asked for: 600 steps, and the starting model transcribed twice.
   - **Size:** 28 steps a fold, about 3.2 hours by that day's timings; three folds are about
     9.6 hours and $18 at $1.861 an hour. The two new arms are about 2 hours and $4 of it.
   - **Checkpoints:** 78 of up to 3.13 GB, about 235 GB in the labels bucket, some $5 a
     month for as long as they stay. Item 8 says how long.
7. **The bake-off picks a recipe, not a model.** Every arm leaves a day out. The model to use
   is one more run after it: the chosen recipe on every training and dev day, then scored
   once on the test days.
8. **Which weights are kept** (Frank, 2026-12-15: "cant we just have a rule in place"). This
   narrows "everything is kept" for weights only:
   - **`models/` in the labels bucket is kept for good:** each finished model of item 7, and
     any other checkpoint put to use. Nothing else goes there.
   - **`checkpoints/` goes cold, then empties itself:** every bake-off and rehearsal
     checkpoint moves to S3 Glacier Deep Archive 45 days after its upload, long enough to
     choose the recipe and train January's model, and is deleted after a year. One that
     should stay is copied to `models/`. Deletion at 45 days was proposed first; Frank
     found it aggressive, and cold storage costs a small fraction of the $5 (list price not
     looked up). A checkpoint takes up to 48 hours to come back from there.
   - **Transcripts, logs, scores, settings and the builds stay for good.** They are small,
     and with them a recipe's model can be trained again, close to the first though not the
     same to the bit.
   - The bucket does the moving and the deleting, by a lifecycle rule Frank sets once
     (`infra/aws/README.md`, "Backup"). The project's identity still cannot delete.

## Added 2026-12-17: calls without speech train

Decision 11 asked for no-speech gold calls to train with an empty transcript "if the script
accepts one". It does: Qwen's collator puts the prefix, the text and the end token together,
so an empty text leaves the prefix and the end token to learn (read in the script at the
pinned commit; no run has used one yet). Until this day the build left these calls out.

- **Why it matters:** qwen3-asr-p25-0.6B writes one and the same sentence of small talk where
  there is no speech: on all 15 calls of 8 seconds or more that the merge read as empty, and on
  290 of 4,283 shorter ones, where Parakeet wrote nothing on 259.
- **A likely part of the cause is ours.** The engines are run with English forced, which writes
  the prefix `language English<asr_text>` for the model and so takes away Qwen's own answer for
  audio without speech, `language None`. Not tested: the same calls without the forced language.
- **The training line** is therefore the prefix it is run with, and nothing after it.
- **Gold, and silver whose checks passed.** An empty draft from the merge has none, so it does
  not train. One check exists (Frank, 2026-12-17): qwen3-asr-p25-0.6B wrote its stock
  sentence and Parakeet wrote nothing. Of the 17 such calls a person had heard that day none held
  words, which leaves room for an error rate of some 15 %. Held-out calls are still left out
  of the loss files and, once gold, scored: any text there is a false report (decision 4).
- **Few so far:** 9 such calls on training days when this was written. Whether that many is
  enough is for the no-speech probe (decision 12) to say.

**ADR 0014, the same day, is the whole decision:** the kinds of calls without speech, the
dispatcher's tones, the second check, and the counts since.

## Amended 2026-12-21: what ADR 0017 changes here

ADR 0017 and its amendments of the same day are the decision; this says which statements above
they touch, so that none is read alone.

- **Which checkpoints are kept.** "Decided 2026-12-14", item 3, keeps each arm's last checkpoint,
  and "As run 2026-12-15" saves the last step only. Both still hold for every arm; seven chosen
  arms of `mcfrs-asr-3` may keep all six of theirs as well, where time and disk allow, for
  learning curves read afterwards (ADR 0017, "Amended 2026-12-21, night"). "Added 2026-12-15",
  item 8, covers them as it covers the others: `checkpoints/` goes cold and then empties.
- **Decision 11's first comparison,** gold only against gold and checked silver "at the same
  steps", is arm LG of ADR 0017. ADR 0015 had restated the arms in passes, which made L1 gold
  only at the same passes; both now run, and LS, checked silver alone, beside them.
- **What a bake-off is** ("Decided 2026-12-14", item 3) is unchanged as the rule for adopting
  anything: three seeds, a paired interval, a tie keeps the reference. `mcfrs-asr-3` is a
  screen before it: one seed names candidates by the table in ADR 0017, "What moves an arm
  on", and adopts nothing.
- **The recipe a run really has.** The 2 % warmup and the linear schedule of item 1 are defaults
  of Qwen's script that nothing of ours sets. They are now read from each run's logged rates
  (`infra/aws/job_checks.py schedule`) and held to the plan in the run's manifest.
