# ADR 0017 — `mcfrs-asr-3` runs as an exploratory screen, under conditions set before the launch

Status: ACCEPTED 2026-12-21 (Frank), and amended three times the same day ("evening": two label
arms and what moves an arm on; "night": checkpoints kept for learning curves; "late": the
tagged commit and the watch). Where the first text
and an amendment differ, the amendment stands. Amends ADR 0015 section 4 (the protocol of `mcfrs-asr-3`)
without rewriting it. The conditions themselves, each with what stood before, what holds now
and why, are stated once: ADR 0015, "Amended 2026-12-21, before the run", items 1 to 13. This
ADR is the record of the decision around them: why it was taken, what was weighed, what it
costs, and what is still open. Nothing here is a transcript or audio.

## Context

- **The run was prepared on 2026-12-21.** Frank finished the listening ADR 0015 asked for: the
  short-speech set is whole (40 calls with words), the dev days' top-up is done (72 of 72), all
  40 empty silvers were heard with none holding words, and the seven box-area calls were heard
  again. The four builds, the context files and a plan of 39 steps were made that afternoon.
- **Frank asked for a review before running:** all ADRs and the project's notes against the
  plan, the builds and the job scripts. The recipe and the arms matched. Six things did not:
  1. L3 was described one way in section 4 and built the other way, after action 6;
  2. S5's rule for training could not be carried out, and the driver's order would have decided it;
  3. the session was about 320 minutes, not the 2.6 hours of section 4, over a cap limit of 360;
  4. the test days' top-up, listed before any GPU time, was not done;
  5. the box area's written form was not fixed;
  6. the launcher's fixes had never run on a GPU, and their two tests were no step of the plan.
- **Frank's answer** was to go on with the preparations **as an exploratory screening
  experiment**, under thirteen conditions, and to see a revised plan and its cost before any
  launch.

## Decision

1. **`mcfrs-asr-3` is a screen.** One seed finds candidates and adopts nothing. Where the
   evidence is inconclusive the reference recipe of ADR 0013 stands.
2. **The thirteen conditions hold as ADR 0015's amendment states them,** by its item numbers:
   the reconciliation itself (1), L3 (2), S5 (3), the size and the cap (4), the preflight and
   the configuration a run really has (5), the frozen test set (6), the box area (7), repeated
   inference of one checkpoint (8), the two arms looked at and not added (9), the three parts
   dev results are reported in (10), the sensitivity reading (11), what moves an arm on (12),
   the manifest (13).
3. **What was built for them, each test first,** and merged that day
   (`feat/asr-3-before-launch`, COMPLETED, written in the main thread):

   | Condition | What changed |
   |---|---|
   | 4 | `bakeoff/aws.py`: `MAX_CAP_MIN` |
   | 7 | `mcfrs_transcribe/score.py`: `same_box`; `docs/transcript-style.md` |
   | 3, 8 | `infra/aws/recipe_plan.py`: the plan says S5 is deferred, and serves `a0-s1`'s checkpoint a second time right after it is trained |
   | 5 | `infra/aws/train-job.sh`: a gate step first runs the launcher's two tests on the instance; `infra/aws/job_checks.py schedule` |
   | 13 | `infra/aws/run_manifest.py` |
   | 10 | lists on the Pi, `corpus/label/strata/mcfrs-asr-3/`, with their hashes |

   The amendments below added, the same way: `bakeoff dataset --no-gold` and the arms LG and LS
   (`feat/asr-3-label-arms`); discrepancies in the manifest; and `train_qwen.py
   --keep_checkpoints` with its clock lines, `train-job.sh --keep-checkpoints`,
   `infra/aws/checkpoint_record.py` and `train-run.sh`'s `--retain-if-left`
   (`feat/checkpoint-retention`). All three branches are COMPLETED and merged.

4. **Every launch still needs Frank's word,** with its cap and its estimate. This ADR approves
   none.

## Amended 2026-12-21, evening: two label arms at the reference's steps, and what moves an arm on

Frank, the same day, on "Open" below: both arms join the session, the rule for moving an arm on
is widened beyond word errors, and the launch is planned for 07:00 Eastern on 2026-12-22. This
supersedes ADR 0015's amendment items 9 (the two arms were looked at and not added) and 12
(what moves an arm on); the 420-minute cap, the checks against leakage, the repeated
transcriptions and the untouched test set stand as they were.

### The two arms

| Arm | Trains on | Lines | Audio | Steps | Passes | Lines with an empty text |
|---|---|---|---|---|---|---|
| A0, the reference | gold and checked silver | 2,120 | 7.57 h | 300 | 1.13 | 12 |
| L1, kept as it was | gold alone | 230 | 0.80 h | 30 | 1.04 | 11 |
| **LG** | gold alone | 230 | 0.80 h | 300 | 10.43 | 11 |
| **LS** | checked silver alone | 1,890 | 6.77 h | 300 | 1.27 | 1 |

- **Held as the reference's,** by construction of the plan: the starting model
  (qwen3-asr-p25-0.6B at its pinned revision), seed 1, batch 8 without accumulation, rate 2e-5,
  the script's optimizer, warmup and schedule, nothing frozen, float32 weights, six
  evaluations, and the same serving and scoring. Each differs from `a0-s1` in its build alone.
- **The builds.** LG trains on L1's build. LS has a build of its own, made with the new
  `bakeoff dataset --no-gold`, which leaves the gold out of training and nowhere else. Tried on
  the Pi against the builds of that day: its 1,890 lines are all lines of the reference, it
  shares none with the gold-only build, the two together are the reference exactly, the
  held-out files are the same bytes, and no training text is also a dev or a test text. The
  plan refuses an LS build whose lines are not the reference's silver count.
- **What each comparison says, and its limit.**
  - *LG against A0:* what the checked silver adds to the gold at equal optimizer steps. LG sees
    each of its lines 10.4 times and A0 each of its lines 1.13 times, so data and repetition
    change together; L1 (the same lines, one pass) and T1 (the reference at 2.49 passes) are
    the two arms that show what repetition alone does at either end.
  - *LS against A0:* what the 230 gold lines add to 1,890 silver ones at equal steps. LS has
    1.27 passes to A0's 1.13, a small difference in repetition.
  - *LG against LS:* human-corrected against machine-made labels at equal steps, with 8 times
    the audio on the silver side: it is not a comparison at equal data.
  - *Annotation bias, in all three:* the silver is the engines' merged draft that passed its
    checks, and the dev gold was corrected from drafts of the same kind, one of whose engines
    is the family every one of these arms starts from (ADR 0016, Q11). A model trained on
    silver may be flattered by a reference that leans the same way. The gold is not free of it
    either: it was corrected from the same drafts. Read with the reading without the 17 calls
    beside it, and as a screen.
- **Size.** Stage 1 is twelve runs. The plan is 42 steps and about 293 minutes by
  `recipe_plan.py`, about 350 with what it says it times low: about $10.85 at $1.861 an hour,
  and $13.03 at the cap of 420 minutes, which does not move.

### What moves an arm on

**Two words, kept apart.** *Screening* is stage 1: one seed, on dev. It names candidates and
adopts nothing. *Confirmation* is three seeds read as section 4's "How it is read" says: the
paired interval after Holm's correction for "better", the one-sided bound for "as good as". A
difference under about 1 point of word errors cannot be told at this size (section 4, "Size"),
which is why a candidate is not a finding.

**The seed floor.** For each measure, the most the three seeds of A0 differ among themselves on
it. A screening signal is a difference from `a0-s1` that is larger than that floor and at least
the least amount stated below. Counts are on the full-length calls with speech unless said.

| | A candidate when, against `a0-s1` | Read from |
|---|---|---|
| Word errors | 1.0 point or more lower | `score.py`, word errors |
| Unit recognition | unit precision 1.0 point or more higher with coverage not lower beyond its floor; or coverage 2.0 points or more higher with precision not lower beyond its floor; or fewer wrong units with neither rate lower beyond its floor | unit precision, coverage, wrong units |
| Numbers | box areas right, or times right, 3.0 points or more higher, the other not lower beyond its floor | box and time, where the gold has one |
| Writing what is not there | text on 3 or more fewer of the calls without speech; or 3 or more fewer false box areas and times together; in both cases with no more short calls with words left empty | the challenge set, the noise clips, false boxes and times, the short-speech reading |
| Annotation | an arm that trains on fewer human-corrected labels, or on labels no person checked, and is within 1.0 point of word errors with no guard worse (L1, LG, LS, L2) | as above |
| Computation | an arm that trains in at most half the reference's optimizer steps and is within 1.0 point with no guard worse (L1). An arm that costs more (T1, M2) is a candidate only by one of the rows above | steps, model size |

- **A signal on any row makes a candidate,** though its word errors moved less than 1.0 point.
  Every candidate is reported with the row that named it and the seed floor beside it.
- **Confirmation takes at most two arms a session,** chosen in this order when more qualify:
  writing what is not there and units (the bar is precision on what is reported), numbers,
  word errors, annotation, computation. The others are listed as candidates still to confirm.
- **Where the evidence is inconclusive the reference recipe stands.** A candidate that
  confirmation does not bear out is reported as not told apart.
- **Not in these rules because nothing scores them by code yet:** house numbers and streets.

### The configuration is verified before a comparison is read

- **Before any training:** the preflight of amendment item 5.
- **Each trained step, as soon as it is back:** its training log is held to its arm by the
  job, as before; `job_checks.py schedule` reads its logged rates; and
  `run_manifest.py --results` holds what the step recorded and what its trainer's state says
  (steps, batch, seed, rate, build, commit, the number of transcripts) to what the plan
  states. Anything else is printed as `DISCREPANCY` and the tool exits 3.
- **A discrepancy in `a0-s1`,** which every arm is read against, stops the session: Claude ends
  the driver and the instance and tells Frank at once. A discrepancy in another step is told
  at once, and no comparison that depends on that step is read until it is explained.

## Amended 2026-12-21, night: checkpoints kept for learning curves read afterwards

Frank, the same night, after a feasibility note on a second question: how much compute a result
costs, by arm. The session as it stood kept each arm's last checkpoint only, so a curve of word
errors against training could not have been drawn afterwards. Chosen arms now keep all six of
their checkpoints. Nothing of the optimizer, the schedule, the seeds, the data, the decoding or
the arms changes, no checkpoint is transcribed in this session, and the test set is untouched.

- **Which arms, in his order:** `a0-s1`, `m1-s1`, `t1-s1`, `lg-s1`, `ls-s1`, `a0-s2`, `a0-s3`.
- **It is secondary to the session, by construction:**
  - *Time.* Each of these arms asks the driver for it (`--retain-if-left`): it is kept only if,
    when the arm starts, the time left before the cap covers the plan's estimate of everything
    still to run, 45 minutes of contingency, about 7 minutes for its own archive, and 7 more
    for each arm of higher priority still to come. With less, the arm runs as any other.
  - *Disk.* An arm keeps all six only if the instance has 15 GB free and room for six
    checkpoints beside; else it keeps its last step and says so. The 1.7B model is never kept.
  - *Failure.* The arm's results are on the Pi and its last checkpoint is in the bucket before
    any earlier checkpoint is touched. One that cannot be archived is reported, and the arm
    stands with exit 0.
- **How they leave the instance:** one at a time. Each is deleted from the instance only once
  its size in the bucket is its size there. One that was not verified goes with the arm's
  folder, or, for `a0-s1`, whose folder stays, when under 36 GB is free.
- **What is recorded:** before anything leaves, every checkpoint's files with their sizes and
  SHA-256 hashes, the time its weights were written and the trainer's state at that step
  (`checkpoints.json`, which goes home with the arm's results); then which reached the bucket
  (`<arm>.archive.json` beside the arm's folder). The manifest carries both, with each step's
  planned lines, passes and expected audio at every checkpoint.
- **How many, on the plan's own figures** (`recipe_plan.py`, with 7 minutes an archive, which is a
  guess until one has run): the first three, `a0-s1`, `m1-s1` and `t1-s1`, and the session ends
  about 52 minutes before the cap. A session 10 % faster keeps six; one 10 % slower keeps
  `a0-s1` alone; one 20 % slower keeps none, and is then at the cap's edge without them.
- **Storage:** a float32 checkpoint of a 0.6B model is 3.15 GB (measured in the bucket). Five
  more for each arm kept: 47 GB for three arms, 110 GB for all seven, which is about $1.09 and
  $2.54 a month at $0.023 a GB (the list price as remembered, not looked up that day), until
  the bucket's rule moves checkpoints to cold storage (ADR 0013, "Which weights are kept").

### What a kept checkpoint is, and is not

- **A mid-schedule checkpoint is not a model trained with that much compute.** Every run warms
  up over 2 % of its own steps and then lowers its rate in a line to zero at its own last
  step. `t1-s1`'s checkpoint at step 330 was written at half the peak rate; `a0-s1`'s last, at
  step 300, at zero. A curve through one run's checkpoints shows that run on its way, not what
  shorter runs would have reached.
- **Independently annealed runs are the points with a budget of their own:** L1 (30 steps) and
  LG (300) on the gold; A0 (300) and T1 (660) on the reference's data. A comparison at fixed
  compute is made between such points. A mid-schedule checkpoint that already reaches a level
  shows the level can be reached with at most that compute, and nothing closer.
- **L1 against LG, and A0 against T1,** therefore differ in their schedules as well as their
  steps: ten times, and 2.2 times, the sum of rate over steps, with the same peak. That is
  what "more optimization" means under this recipe; it is said beside any reading of them.
- **The spread of A0's three seeds is a floor for screening and no more.** Three runs do not
  establish that two arms are equivalent. "As good as" is claimed only by the one-sided bound
  of section 4, on seeds, and a difference inside the seed spread is "not told apart".

### What is measured for a later reading of compute

- **Time.** Every run's log now carries the instance's clock at the start of training, at the
  end of each step that is evaluated, when that evaluation is done, when a checkpoint is
  written, and at the end (`[train_qwen] clock ...`). From them: training seconds up to each
  checkpoint with evaluating and saving taken out, and each of those two apart.
- **Power.** The GPU's use, memory and power are sampled every 5 seconds on the same instance
  with the same clock, so they line up with those lines without any correction.
- **Audio.** Lines seen at each checkpoint are exact. Audio seconds are the lines seen at the
  build's mean, exact at whole passes and an expectation between.
- **Supervised tokens** are not counted during training: it would mean a hook in the model's
  forward pass the night before a launch. They can be counted afterwards from each build's
  training file with the tokenizer, with the same exactness as the audio.
- **Operations.** The trainer's own count at each kept checkpoint is in its record. It is the
  library's estimate, and is reported as one.

## Amended 2026-12-21, late: the commit is tagged, and the session is watched without a session

Frank asked that the code be frozen as a version, and whether a detached run needs anyone at
the Mac. Neither changes what is run or how it is read.

- **The commit the session runs is the tag `mcfrs-asr-3-launch`** (annotated, pushed; no
  release). The launch refuses when `main`, GitHub's `main`, the Pi's checkout and the tag do
  not name one commit. Nothing is merged between the tag and the launch; this amendment was
  written on a branch and merged after the session.
- **The checks "as soon as it is back" are made by a detached watch on the Mac,** started with
  the driver, so that no Claude session has to be open: B0's pair is scored when both runs are
  back; each trained step's logged rates are held to the recipe; after `a0-s1` the manifest is
  made with what has run.
- **Who stops what.** More than 1 point between B0's two runs (ADR 0015 section 4): the watch
  ends the driver and the instance itself and says so. **A discrepancy in `a0-s1`: the watch
  announces it and a person stops the session,** where the section above says Claude does. The
  discrepancy check has never read real results, and a stop that a first false alarm would
  trigger costs the session. That is Claude's choice and Frank's to change; after one session
  that reads clean the watch can make that stop too.
- **What still needs the Mac:** all data between the Pi and the instance passes through it, so
  it stays awake, on its charger, lid open and on the network for the whole session. The
  driver and the watch run under `caffeinate`; the launch refuses on battery. Should the Mac be
  lost anyway, the instance ends itself at its cap, as every launch does (ADR 0007).
- **Not in the repository yet:** the launch script and the watch live beside the session's
  outputs, outside the tracked tree. The watch enforces a rule of this ADR, so it is owed as a
  tracked script with tests before the next session. Run dry against two earlier sessions'
  results, it read a B0 pair and a schedule; its stop and its wrap-up have not run for real.
- **Scores and the account are not the watch's:** the three parts, the reading without the 17
  calls, GPU use and the written account are made in a session afterwards.

## Alternatives considered

- **Run the plan as it stood.** The mismatches were small one by one, but section 4 says a
  change is written before the run, and two of them (L3, S5) would have made a result mean
  something else than the ADR says it means.
- **A gate for S5 in place of a deferral.** A stop between stage 0 and stage 1, with the score
  read by a person. It could only have kept M1 and M2 from training: nothing can train with
  the encoder's windows applied. Deferring the rule and saying so costs nothing and leaves S5's
  measurement in the session.
- **Let the driver stop a session on the schedule check.** The check reads a run's logged
  rates, so it can only fail after that run has trained. A failure there should be read by a
  person; the same recipe passed it on two earlier runs.
- **Two servings of the trained checkpoint through the stage-0 entries,** as B0 has, instead of
  one beside the arm's own transcripts. Cleaner, and seven minutes more. One was taken: if the
  bytes are the same, the question is answered; if not, `b0-saved` says whether the route is
  why.
- **Split the session in two** to stay under the old cap of 360 minutes. Section 4 holds one
  session fixed for every arm and its baselines, because the same model transcribed calls
  differently across sessions and cards.
- **Add a gold-only and a silver-only arm at the reference's steps** before asking. Each is a
  comparison with a limit of its own (ADR 0015's amendment, item 9), and the second needs a
  build option and a fifth build of the same snapshot.

## Consequences

- **Size:** 40 steps, about 330 minutes and $10.20 at $1.861 an hour when this was first
  written; **42 steps, about 350 minutes and $10.85 since the evening's amendment,** and about
  7 minutes more for each arm that keeps its checkpoints (three on the plan's figures: about
  367 minutes and $11.40). At the cap of 420 minutes, $13.03, which did not move. If the session runs long the driver skips from the end of the plan, where M2
  is.
- **A result of this session is reported,** not adopted: in three parts, with the reading
  without the 17 calls beside it, and with the manifest of what was run.
- **No labeling update may run on the Pi while the session does.** Each step compares the
  instance's audio with the Pi's, and `bakeoff select` changes the Pi's.
- **The preflight costs every gate step its time,** which is not measured yet: the two tests
  have not run on a GPU.
- **The test days stay as they are** until the final model: their top-up is still owed then.
- **Not in the backup:** the lists of the three parts and the context files of S3, which exist
  on the Pi with second copies on the Mac. They can be made again from the builds and the
  label records; `infra/pi/backup.sh` copying them is owed.
- **M1 and M2 are read as trained with full attention.** If S5 gains more than the floor, a
  later round owes the arm that trains with the windows.

## Open

- **Settled the same evening** ("Amended 2026-12-21, evening"): both label arms join, the rule
  for moving an arm on is the table there, and the launch is planned for 07:00 Eastern on
  2026-12-22, which still needs Frank's word on the day.
- **The least amounts in that table** (1.0, 2.0 and 3.0 points; 3 calls) are Claude's, set to
  Frank's condition that they be stated before the launch; they stand unless he changes them
  before it.
- **The reading rule for L3** (ADR 0015's amendment, item 2) likewise.

## Evidence

- **The review:** Claude's reading of ADRs 0009, 0013, 0014, 0015 and 0016 against the plan of
  39 steps, the four builds and the job scripts, 2026-12-21.
- **The builds:** `mcfrs-asr-3-a0` 2,120 training lines, `-l1` 230, `-l2` 2,748, `-l3` 2,382;
  281 dev calls to score in each; no training text also in dev. L3 against the reference: 262
  more lines, all with an empty text, none missing.
- **The schedule:** `job_checks.py schedule` on `mcfrs-asr-2/ref-f1204-s1` and
  `mcfrs-asr-1/bf16-2e5` on the Pi: warmup 6 of 300 steps, then linear to zero from 2e-5, 30
  logged rates each. The script's defaults were read at the commit `QWEN3_ASR_COMMIT` of
  `infra/aws/versions.env`.
- **The box-area calls:** seven heard again on 2026-12-21, all saved unchanged.
- **The parts of the dev calls:** 225 full-length with speech, 44 short with speech, 12 without
  speech; the 17 calls of item 11 are all in the first.
- **Tests on the merged `main`'s tree:** `python3 -m unittest discover -s bakeoff/tests -t .`
  1,028 tests, OK, 3 skipped (they need torch); `uv run pytest -q` 307 passed. After the
  evening's amendment 1,037 and 307; after the night's, 1,053 and 307.
