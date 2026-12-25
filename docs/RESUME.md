# RESUME — mcfrs-dispatch-transcribe

## Start here

**Run `infra/status.sh` first, and again before stating any count.** It asks
this checkout, AWS and the Pi now: labels by shift day, gold saved in the last
24 hours, the archive, builds, training runs, the last backup, what is alive.
Frank corrects calls while a session runs; a count from an hour ago is not a
fact (2026-12-14: a session reported two days at 0 gold after he had done 58).

**As measured 2026-12-21, 19:24 Eastern** (re-measure, do not quote; the usable counts and the
checked silver are from 14:50 that day, and no label was saved in between):
- **Gold:** train 318, dev 281 (2026-12-04: 104, 2026-12-09: 89, 2026-12-15: 52, 2026-12-18: 36),
  test 254 (2026-12-06: 103, 2026-12-11: 124, 2026-12-16: 27). Usable: dev 197 of the 100
  wanted, test 213 of 200, train 219. The newest gold was saved 2026-12-21.
- **Checked silver on training days:** 2,092 calls, 203 of them short calls without speech
  marked by rule (ADR 0014), which a build leaves out unless told to keep them (ADR 0015
  action 6).
- **The label corpus ends 2026-12-23 20:22 Eastern** (labeling update 12, below; this line
  alone is as measured 2026-12-24 00:30 Eastern). Short calls (2 to 8 s) are in the manifest
  when they are without speech, carry a dispatcher's tone, or belong to the short-speech set
  brought to the page.
- **Backed up 2026-12-21 15:16 Eastern;** no label changed since. The backup now also copies the
  lists of drawn calls (`short-speech.txt`, `top-up-*.txt`; ADR 0011, amended that day).
- **AWS:** nothing alive; one kept image, which serves `g6.xlarge` and
  `g6e.xlarge`. Checkpoints in the labels bucket: four under
  `checkpoints/mcfrs-asr-1/`, two under `checkpoints/mcfrs-asr-2/`.
- **The correction page serves a list first** (`--first corpus/label/first.txt`; 163 calls on
  2026-12-21, of which the short-speech set, the 40 empty silvers, the dev top-up and the seven
  box-area calls are all heard). It brings back saved calls to check again (`--review`) and
  shows notes on drafts (`--hints`) on training days only; `bakeoff/README.md`, "Labeling".
  **Nothing on it needs hearing before the launch, and a training call saved before it would
  cost the five builds** (below).
- **The blind check's page is stopped** (dropped 2026-12-19). `corpus/blind-1` on the Pi
  keeps the 4 calls typed there.
- **2026-12-18 (dev)** is the first held-out day drawn at random within the day; 36 of its
  calls are gold (25 of the draw, the rest short calls of the short-speech set).

**2026-12-22: `mcfrs-asr-3` ran** (06:52 to 13:53 Eastern, one `g6e.xlarge`, about $13.0). 41 of 42
steps passed; `m2-s1` ran out of memory and has no result. **The account, with every score, is
`docs/mcfrs-asr-3-2026-12-22.md`; the same as data, `docs/results/mcfrs-asr-3.json`.** It selects
nothing: by Frank's word of that day no model is chosen and no further training starts until he
has reviewed the complete results. **An independent review was finished that evening:
`docs/review-mcfrs-asr-3-2026-12-22.md`**; the account's addendum reconciles the two where they differ
(the count of transcripts at the token limit above all), with no score changed. It
names no model either: what is confirmed or trained next is Frank's to say. What is still owed
is `docs/after-mcfrs-asr-3.md`. AWS: nothing
alive at 13:59. Backed up at 14:33, both buckets matching the Pi. The labels bucket holds 47
checkpoints of this run under `checkpoints/mcfrs-asr-3/`. The steps below are the launch as it
was prepared, and are done.

**NEXT, since 2026-12-22 evening: a usable system first.** Frank changed the objective that
day: an accurate, usable transcription system for his own scanner and dashboard, the A0 recipe
of `mcfrs-asr-3` as the working baseline, research kept and deprioritized, nothing called
validated. **The record is ADR 0018 (proposed); the plan is
`docs/production-roadmap-2026-12-22.md`, a proposal:** the table at its top, in three columns
(deploy now, needs training, needs engineering). No GPU is needed for the first items. As it
stood on 2026-12-25:

1. **Done:** `a0-s1`'s checkpoint of step 300 is in `models/mcfrs-asr-3/a0-s1/checkpoint-300/`
   in the labels bucket (copied 2026-12-22 on Frank's word; 13 files, the weights' checksum
   equal on both sides).
2. **Merged 2026-12-23, on Frank's word:** the matcher's three definitions
   (`feat/matcher-definitions`; roadmap 13); transcripts at the token limit counted from the
   tokens the model wrote (`feat/limit-from-tokens`; the review's P1); a cap on new tokens by
   the audio's length as a serving option (`feat/token-cap`; roadmap 6, tested with
   stand-ins, not yet run on a GPU).
3. **Next in code, each test first:** the bucket census with its readiness line (roadmap 3);
   the plain reader of a dispatch's fields, then the event format this repo owns (roadmap 7);
   validation from parts that exist, as states and never as replacement (roadmap 7 and 8).
4. **Shadow transcription runs since labeling update 12** (2026-12-23; below, "Labeling update
   12"): the checkpoint transcribes inside the labeling session and no merge reads it
   (`bakeoff/shadow.py`, `run-job.sh --checkpoint`). The second merge with the model's
   transcript is written (`corpus_merge --fine-tuned`, the label's `route`,
   `silver_checks --route`, `merge_trial`) and **is not run for `a0-s1`**: its trial on dev
   gold failed the rule stated beforehand (ADR 0018, point 3).
5. **Frank answered ADR 0018's five open points on 2026-12-25** (the record is in that ADR):
   collecting for training ends 2027-01-29 as decided and the work moves to a production
   system around then; ADR 0006's direction stands as the later goal, after this local
   prototype is in production. The roadmap's section 12 is
   the plan for `mcfrs-asr-5`, without drafts of the second merge. **Still open:** the
   specification of the inference host, what the running system keeps of its audio, and the
   dev call marked without speech to hear again.

**NEXT, as it stood before the launch, 2026-12-22 at 07:00 Eastern: launch `mcfrs-asr-3`.** Everything is prepared; only Frank's
word for the launch is missing (one `g6e.xlarge`, cap 420 minutes, about $10.85 to $11.40
expected, $13.03 at most). In this order:

1. **`infra/status.sh`.** It must show: nothing alive on AWS; this checkout's `main`, GitHub's
   and the Pi's at the commit the tag `mcfrs-asr-3-launch` names; the newest gold still saved
   2026-12-21 13:36 Eastern; the five builds `mcfrs-asr-3-a0`, `-l1`, `-l2`, `-l3`, `-ls`; no
   `mcfrs-asr-3` among the training runs. A label saved since then, or a labeling update, means
   the five builds, the three parts and the context files are made again first.
2. **The Mac:** on its charger (`pmset -g batt` says "AC Power"), lid open, on the network, for
   about six hours. Every byte between the Pi and the instance passes through it. On the
   evening of 2026-12-21 it was on battery.
3. **Frank's word, then `corpus/bakeoff-mcfrs-asr-3/launch.sh`** (in the ignored `corpus/`, on
   the Mac only). It refuses on battery, with anything alive on AWS, with `main` off the tag,
   with the Pi on another commit, or with a plan that is not the 42 steps; then it launches and
   starts two detached processes under `caffeinate -ims`: the driver (`infra/aws/train-run.sh`)
   and the watch (`watch.sh` beside it). Frank typing `! corpus/bakeoff-mcfrs-asr-3/launch.sh`
   himself is his word.
4. **While it runs, nothing needs a session.** The watch scores B0's two runs when both are
   back and, above 1 point apart, ends the driver and the instance by itself; it holds each
   trained step's logged rates to the recipe; after `a0-s1` it makes the manifest with what has
   run. **A discrepancy in `a0-s1` it only announces:** ADR 0017 says that stops the session,
   and that stop is a person's (end the driver's processes by their IDs, then
   `bakeoff.aws terminate`). It writes `watch.log` beside the driver's `state.log` and sends
   macOS notifications.
5. **When the driver has written `DONE`,** the watch asks AWS what is alive, makes the final
   manifest on the Pi and runs the backup. **What is left for a session is one list,
   `docs/after-mcfrs-asr-3.md`** (written 2026-12-22): work through it in its order.

- **The tag `mcfrs-asr-3-launch` names the commit the session runs** (annotated, on GitHub, no
  release). **Nothing is merged to `main` between the tag and the launch.** This text and ADR
  0017's last amendment were written on the branch `docs/eve-of-launch` for that reason and
  are merged after the session, with its account.
- **Never run for real before this session:** the watch's stop (ending the driver and the
  instance), the manifest made on the Pi, and the watch's wrap-up. It was run dry against the
  results of `mcfrs-asr-4` (B0's pair: 23.55 % and 23.55 %) and `mcfrs-asr-2` (a schedule that
  passes). The preflight, the kept checkpoints and their archive have not run on a GPU either.
- **Owed after the session:** `docs/after-mcfrs-asr-3.md`, sections 6 and 7.

**2026-12-21, afternoon: `mcfrs-asr-3` is prepared and waits for Frank's word to launch.**
ADR 0017 is the decision; ADR 0015, "Amended 2026-12-21, before the run", has each condition.

- **It runs as an exploratory screen** (Frank), under thirteen conditions he set after a review
  of the ADRs against the plan found six mismatches. One seed adopts nothing.
- **On the Pi, made that afternoon:** the four builds `mcfrs-asr-3-a0`, `-l1`, `-l2`, `-l3` (one
  snapshot; 2,120, 230, 2,748 and 2,382 training lines; 281 dev calls to score); the context
  files `corpus/label/context/roster.json`, `ten.json` and `ten-given.json` (words form; the
  county's box areas are `corpus/county-box-areas.json`); the three parts dev results are
  reported in, `corpus/label/strata/mcfrs-asr-3/`.
- **The plan is 42 steps, about 350 minutes and $10.85, under a cap of 420 minutes** ($13.03 at
  most), since two label arms joined that evening: LG, gold alone, and LS, silver alone, each at
  the reference's 300 steps (ADR 0017, "Amended 2026-12-21, evening"; `feat/asr-3-label-arms`).
  **The fifth build, `mcfrs-asr-3-ls`, was made at 15:12 that day** and the plan takes all five
  as one snapshot. It refuses the fifth unless its lines are the reference's silver, so a
  training label changed before the launch means all five again, with the strata and the
  context files. `recipe_plan.py plan --run mcfrs-asr-3 --stats corpus/label/datasets --context-ten
  context/ten.json --context-given context/ten-given.json` makes it.
- **Merged that day, each test first, written in the main thread** (all COMPLETED):
  `feat/top-up-draw` (`bakeoff.top_up`), `feat/backup-draw-lists`, `feat/short-set-drafts`
  (`short-set bring --transcripts`), and `feat/asr-3-before-launch` (the 420-minute cap,
  `same_box` in the scorer, S5 deferred in the plan and `a0-s1` served a second time, the
  preflight before the gates, `job_checks.py schedule`, `infra/aws/run_manifest.py`).
- **Seven arms may keep all six checkpoints,** for learning curves read afterwards, only while the
  time and the disk allow, and never at the session's cost (ADR 0017, "Amended 2026-12-21,
  night"; `feat/checkpoint-retention`). On the plan's figures three do: `a0-s1`, `m1-s1`, `t1-s1`.
  No checkpoint is transcribed in this session; that is a later one.
- **No labeling update may run on the Pi while the session does:** each step compares the
  instance's audio with the Pi's. Labeling update 12 waits until it has ended.
- **During the session:** B0's two runs scored as soon as both are back (more than 1 point
  apart stops it), and `job_checks.py schedule` on each trained step, `a0-s1` first. Since that
  night a detached watch does both (above, "NEXT").
- **After it:** `docs/after-mcfrs-asr-3.md`.
- **The launch is planned for 07:00 Eastern on 2026-12-22** and needs Frank's word on the day.
  What moves an arm on is the table in ADR 0017, "What moves an arm on".

**2026-12-18, afternoon: Frank's word on ADR 0015, and eight branches merged.** The ADR's "The
word given, 2026-12-18" says which of the 24 actions have it. The ADR stays PROPOSED: section 4
has not run. What is on `main` since then, each written test first:

| Action | Branch | What it does |
|---|---|---|
| 1 | `feat/held-out-random-draw` | A held-out day from `DRAWN_FROM` (`bakeoff/label_page.py`) on is served at random within each three-hour bin, the bins with less gold first |
| 15, 16 | `feat/held-out-unmarked` | On a test or dev day the page shows no hint, and gold in the `--review` file comes back without its note |
| 4 | `feat/blind-check` | `mcfrs_transcribe/blind_check.py`: draws dev gold calls into a side corpus with no label, then compares what was typed with the gold |
| 19 | `feat/prospective-test-block` | 2027-01-22 to 2027-01-28 are test days in `config/splits.json`; a build and the scorer accept a test day with no calls yet |
| 6 | `feat/short-empties-out` | A build leaves training calls under 8 s without speech out; `--short-empties` keeps them |
| 13 | `fix/scorer-adr-0015` | Numbers cut at punctuation in the word error rate, precision's lower bound, false box areas and times, a hash of the gold and `--since` |
| 23 | `fix/launcher-adr-0015` | The trainer divides the loss, the attention path is logged, `--freeze audio` leaves the projector trainable |
| record | `docs/adr-0015-word-given` | The ADR's record of the word, and this section |

- **Streams:** the scorer and the launcher were written by two worker agents in their own
  worktrees and read and re-tested before merging; the rest in the main thread. All eight are
  COMPLETED and merged; their worktrees are removed and the branches kept.
- **Checked on the merged `main`** after the evening's branches (below): `uv run pytest -q`
  300 passed; `python3 -m unittest discover -s bakeoff/tests -t .` 932 tests, OK, 3 skipped
  (they need torch).
- **Word error rates from before 2026-12-18 are not comparable with later ones** (F7). A
  transcript without commas now pays two errors where two numbers run together.
- **The launcher fixes have not run on a GPU.** Before the first arm, on the instance:
  `~/asr/venv-train/bin/python -m unittest bakeoff.tests.test_weight_movement bakeoff.tests.test_gate_tools`
  (the weight-movement report has three parts now and was not executed on the Mac). Only a
  GPU can show: that `proj1` and `proj2` sit right under the audio part (a `--gates-only
  --freeze audio` step stops at the hook if not), that the loss is the same size with
  `--accum 1` and `--accum 2`, what the attention line reads, and memory with the projector
  training.
  - **`--freeze audio` changed meaning:** it leaves the projector trainable. What it meant in
    run `mcfrs-asr-1` is now `--freeze audio+projector`; that run's `arm.txt` says `audio`.
    The plan `infra/aws/recipe_plan.py` now makes has no frozen arm.
  - **The `--commit` given to `train-job.sh` must hold this change,** or an arm trains the old
    way and fails the log check after its training time.
  - `infra/aws/job_checks.py trainlog` knows the three freezes and wants the three new log
    lines, so a log from a launcher before ADR 0015 fails it.
- **The January week is sealed** (`config/sealed-days.json`): `bakeoff select` leaves its calls
  in the archive, so no engine, merge or page sees them, and a build accepts that those test
  days have no clips. A day is unsealed by taking it out of that file.
- **Held-out drafts:** 509 held-out calls whose draft in force was not the plain merge of the
  three engines got that merge back as their draft, as a new silver revision (action 15). 114
  more had no plain merge in their record (2026-12-15: 67, 2026-12-16: 41, 2026-12-18: 2,
  2026-12-11: 4). They were sent to be merged again that evening with
  `corpus_merge --only FILE --force --batch submit` (114 requests, one batch); all 114 came
  back and each now opens with that plain merge. No held-out call that is not gold is left
  with another kind of draft.
- **A random draw of a held-out day includes its short calls without speech,** which the
  checks after each update put in the manifest.

**Waiting on Frank's listening,** in this order (ADR 0015):
1. the blind check (4): **dropped by Frank on 2026-12-19** after 4 of its 40 calls; the lean of
   gold toward its draft is taken as given (ADR 0015, "The word given"; ADR 0016, Q11);
2. the short-speech probe set (5): drawn on 2026-12-19, 40 at a time at the top of the page's
   list until 40 with words are saved. **Whole on 2026-12-21:** 52 heard, 44 with words. From
   that day the waiting calls were drafted by the plain merge (Frank; ADR 0015, "The word
   given");
3. the box area (9): the dev calls where a trained arm of the rehearsals ends with a
   four-digit box area and the gold has two or three digits: six on 2026-12-18, seven by
   the gold of 2026-12-21. **Heard again that day, all saved unchanged;** the form is fixed
   (`same_box` in `mcfrs_transcribe/score.py`: a label writes what was said). The county's list writes every
   box with four digits (738 of them). Dev gold has 36 box areas of four digits, 35 of
   three, 15 of two and 1 of one. The written form is his to decide after hearing them;
4. 40 of the empty silvers that train (20): **heard, 2026-12-21:** all 40, none with words,
   so the rule is kept;
5. the top-ups of the dev and test days (2, 3), corrected from the plain merge as before.
   **The dev days' top-up was drawn on 2026-12-21** with `bakeoff.top_up` (merged that day,
   `feat/top-up-draw`, COMPLETED, written in the main thread): 72 calls, 24 from each of
   2026-12-04, 2026-12-09 and 2026-12-15, in `corpus/label/top-up-dev.txt` on the Pi and at
   the top of the page's list under the short-speech set. On all three days the gold sat in
   the first three hours of each band (69 of 71 on 2026-12-04). **All 72 were gold by 13:37 that day.**
   **The test days' top-up is deferred until before the final model** (Frank, 2026-12-21; ADR
   0017): no test call is read or scored before then.

**2026-12-18, evening: eight more branches merged** (Frank's word for each), all test first:

| What | Branch |
|---|---|
| `corpus_merge --only FILE`: merge the calls a file names, with `--force` again | `feat/merge-only` |
| Sealed shift days (action 19) | `feat/sealed-days` |
| The log check knows the three freezes | `fix/job-checks-freeze` |
| `score.py --calls FILE`, and comparisons read with Holm and a 1.0-point margin (actions 13, 21) | `feat/score-readout` |
| Context words, token scores, the encoder's windows and the probes (action 14) | `feat/stage-0` |
| The run plan of section 4, `--failed-drafts`, steps from passes, `--start` (action 10) | `feat/run-plan-asr-3` |
| Stage 0 as steps of the plan: `train-job.sh --serve-only`, token scores for every arm | `feat/stage-0-steps` |
| Brush and utility units read with the roster's prefix | `fix/unit-prefixes` |

- **Streams:** four were written by worker agents (the scorer's readout, stage 0, the run plan,
  stage 0's steps), read and re-tested before merging; four in the main thread. All eight are
  COMPLETED and merged; their worktrees are removed and the branches kept.
- **The rehearsals' arms were re-scored on today's gold** with the fixed scorer, on the calls
  they transcribed (`--calls`; the dev days hold more gold now). The reports, with the first
  gold hashes, are on the Pi as `score-2026-12-18.json` in each run's folder under
  `corpus/label/train-runs/`; keep them, `--since` reads them.

  | Run | Calls scored (left out) | Starting model | Trained arms | Read |
  |---|---|---|---|---|
  | `mcfrs-asr-1` | 85 (41) | 20.8 % word errors | 8.9 to 9.3 % | all four "better", 11.4 to 11.9 points |
  | `mcfrs-asr-2` | 49 (21) | 22.3 % | 9.1 % | "better", 13.2 points |

  On 2026-12-14 the same arms read 18.6 % and about 9 % under the old count. Three of the
  four arms of `mcfrs-asr-1` write one box area where the gold has none; the starting model
  writes none.
- **The run plan** (`infra/aws/recipe_plan.py`: `builds`, `plan`, `stage2`) makes section 4's
  session and nothing of ADR 0013's plan. With invented call counts: 30 steps, about 182
  minutes and $5.64 on one `g6e.xlarge` without the ten-unit context file, 34 steps and about
  196 minutes with it. Stage 0 alone is 66 to 76 minutes against the ADR's 45; all but one
  of its figures are guesses from the 2026-12-15 timings. A cap set from the ADR's 2.6 hours
  would cut M2 and the repeats on A0.
- **Nothing of stage 0, the plan or the launcher fixes has run on a GPU.** The stage-0 notes
  list six checks and the plan's notes nine. A short first session (the reference gates, B0
  twice, `b0-plain`, the noise probe; about 35 minutes) would settle most of them before the
  long one: that `generate` gives logits under transformers 4.57.6 (every arm now depends on
  it), that token scores change no transcript, that two runs of one model give the same
  bytes.
- **Frank decided these that night** (ADR 0015, "The word given", last part):
  - S3's context words: the units of the first-due station for the box area that the same
    model's first transcript of the call names;
  - M2's batch: measured first by a ladder (the 1.7B model's gates at batch 8, 4 and 2), and
    everything about it fails safe;
  - `b0-plain`, `b0-saved` and the scorer's fourth reading, "worse", stay.
- **What the plan cannot do:** stop by itself when B0's two transcriptions differ by more
  than 1 point, or decide on the windows before stage 1 (both need a score on the Pi in the
  middle of a plan: it prints the rule and the command); train with the encoder's windows
  applied (S5's rule for M1 and M2); run stage 2 in the same session.
- **The window's length is not settled:** the ADR says 8 seconds, the package's class default
  is 4. The model's own configuration decides, and the server prints it when it loads.
- **Found on the way:** the unit reading gave "Brush 705" the prefix `BR` and "Utility 705"
  `U`, where the roster has `B` and `UT`. No label in the corpus names such a unit in words
  today. Fixed that evening (`fix/unit-prefixes`): a type's words mean the prefix the
  roster's units carry.

**2026-12-18, night: three branches for those decisions, merged** (Frank's word), each test
first, written in the main thread. All three are COMPLETED; their worktrees are removed and
the branches kept. On the merged `main`: 961 harness tests (3 skipped for want of torch), 304
matching.

| What | Branch |
|---|---|
| A gate that runs out of memory is a failed gate with its numbers in `gates.json`, not a traceback; the overfit gate is then not run | `fix/gates-out-of-memory` |
| `recipe_plan.py first`: the short first session with the 1.7B model's ladder; `m2-s1` optional | `feat/first-session-plan` |
| `bakeoff.probes context ten`: each call's ten or fewer units from its box area | `feat/context-ten` |

- **The first session** (`recipe_plan.py first --run mcfrs-asr-N --stats FOLDER`): the
  reference's gates, B0 twice, `b0-plain`, the noise probe, then the 1.7B model's gates at
  batch 8, 4 and 2. With invented call counts: 8 steps, about 68 minutes, $2.11 on one
  `g6e.xlarge`; a rung of the ladder is guessed at 12 minutes. It needs a run name of its
  own (the run's plan has steps of the same names) and that run's reference build
  (`<run>-a0`), which can be made today: it measures nothing that depends on the gold.
- **What fails safe, and how it was shown:** with a fake job that fails, the driver runs every
  rung of the ladder, ends the run as FINISHED with the instance ended, and names what was
  passed over; the same for `m2-s1` failing while it trains. Before, `m2-s1` was not
  optional and a failure in it would have left the instance up until its cap. Not shown
  until a GPU runs it: that the library's out-of-memory error is the class the gate catches.
- **The ten-unit file** needs the county's box areas as a JSON list on the Pi (the county
  publishes them; 738) and the label records' name for the model B0 is. On dev gold today
  the untrained model's first transcript names a box on 61 of the 104 calls whose gold names
  one, and the same number on 42.
- **A box area is said as its two numbers** ("twenty-five one"), so a written "251" may be
  0251 or 2501. The tool names a station only when the county's list leaves one. This bears
  on action 9, the written form.

**2026-12-19, morning** (Frank's word for each):

- **S3 has two arms** (ADR 0015, "The word given"). `recipe_plan.py plan --context-given FILE`
  names the second ten-unit file, in which a box area was given for the calls that have one;
  merged that morning (`feat/s3-second-arm`, COMPLETED, written in the main thread). With
  both arms and invented call counts the run's plan is 38 steps, about 211 minutes and
  $6.54.
- **The short first session is `mcfrs-asr-4`.** Its reference build, `mcfrs-asr-4-a0`, is on
  the Pi (144 dev calls to score), and the plan from it is 8 steps, about 67 minutes and
  $2.08 on one `g6e.xlarge`. It waits on Frank's word; nothing in it depends on the gold.
- **The blind check was drawn and then dropped** (action 4). `corpus/blind-1` on the Pi holds
  the draw (30 random and 10 hard calls from the 133 dev gold calls with speech) and the 4
  calls Frank typed before he dropped it that afternoon; its page on port 8097 is stopped.
- **The 40 empty silvers that train are drawn** (action 20) and go to the top of the page's
  list. All 40 are short calls: 197 of the 198 such silvers are, and a labeling update takes
  the short calls out of the manifest until the checks after it put them back.
- **The short-speech set is drawn** (action 5). `bakeoff.probes short-set`, with `draw`,
  `bring` and `count`, was merged that morning (`feat/short-speech-draw`, COMPLETED, written
  in the main thread). It draws every short call of the dev days in an order no engine and
  no label has a say in, and brings them to the page a batch at a time with no draft; the
  set is the first 40 a person finds words in. The draw is `corpus/label/short-speech.txt`
  on the Pi: 1,072 short calls of the four dev days, of which 45 already carry a label
  without speech (8 gold, 37 by the rule of ADR 0014); the first 40 in the draw have no
  label. **`bring` has to be run again after each labeling update,** after the checks that
  put the short calls without speech back.
- **These short calls become dev calls,** so once gold they also count in the dev word
  errors. Say so in any score, as for the short calls without speech.

**The first session ran that morning** (run `mcfrs-asr-4`, 09:52 to 10:41 Eastern, one
`g6e.xlarge`, 49 minutes, about $1.51). The full account is `docs/first-session-2026-12-19.md`.
In short:

- **Shown:** two runs of the untrained model give the same bytes on all 144 dev calls;
  keeping token scores changes no transcript; the serve-only step works end to end.
- **The untrained model on today's dev gold:** 23.6 % word errors on 114 fully heard calls,
  unit coverage 65.8 %, text on 11 of 11 calls without speech and on 12 of 12 noise clips.
- **Qwen/Qwen3-ASR-1.7B passes its gate at no batch** in float32: 38.0 GB is in use whatever
  the batch, over the gate's limit of 35.6 GB. Batch 4 does run (39.3 GB peak).
  **Decided that afternoon (Frank): M2 trains at batch 4 with accumulation 2,** its gate
  allows nine tenths of the card, and A1, the reference trained the same way, joins stage 1
  as its control (ADR 0015 section 4; ADR 0016). Merged that afternoon
  (`feat/m2-batch-4-and-control`, COMPLETED, written in the main thread). With both arms of
  S3 and invented call counts the plan is 39 steps, about 217 minutes and $6.74.
- **The reference gates failed on the padding check,** on a long call without speech whose
  label is 4 tokens. The numbers point at the check's tolerance, not at the padding. **Owed
  before section 4's run:** the check fixed, test first, and the gate run again; the
  session stops on that gate.
- **The other seven steps were run by hand after that failure,** on the same instance and
  under the same cap, because they train nothing. Frank was told at once.

**The padding check was fixed that afternoon** (`fix/padding-check-few-tokens`, merged, written
in the main thread, COMPLETED): it judges the shortest, the middle and the longest call with at
least 20 label tokens and names any it passes over. Fed the session's own losses, the old
check fails as it did and the new one passes. **Owed:** the gate run again on a GPU, as the
first step of section 4's run, which stops on it.

**ADR 0016 (PROPOSED)** records what that session showed, Frank's word that going on after
the failed gate was right, the four routes for M2 with what a bigger card would take, and ten
questions for research with the cheapest test of each.

**Not started:** making the two ten-unit files; the builds for `mcfrs-asr-3` (P6: after the
listening).

**Labeling update 12** (`mcfrs-asr-label-12`, 2026-12-23 20:27 to 23:33 Eastern, one
`g6.xlarge` from the kept image, cap 240 minutes, ended by itself):
- 1,005 new calls of 8 s or more and 785 new short ones, three engines each; the corpus now
  ends 2026-12-23 20:22 Eastern. It covers two and a half days: no update ran on 2026-12-22.
  The archive on the Pi is brought up to the hour only once a day, just after midnight, so
  `mcfrs-transcribe-archive.service` was started by hand before the selection.
- **The first update with shadow transcription** (`run-job.sh --checkpoint`, `bakeoff/shadow.py`):
  after the three engines' transcripts were verified on the Pi, the checkpoint `a0-s1` step 300
  of `mcfrs-asr-3` was served as a fourth engine, `qwen3-asr-p25-0.6b-mcfrs-asr3-a0s1`, over
  the list made on the Pi: 2,746 calls, 9.19 hours (1,005 new, 1,741 drafts that have not
  passed their checks; no call of a test day, no labeled call of a dev day). All 2,746 were
  written and verified on the Pi, in `corpus/label/runs/g6.xlarge.<name>/` with
  `checkpoint.json`. No merge reads them.
- 92 minutes from launch to the three engines' transcripts verified on the Pi: setup 10, audio
  copy 5, engines 58 for the long corpus and 17 for the short one. Then the checkpoint: 14
  seconds to fetch from the bucket, 87 minutes for its pass (about 32 calls a minute), 180
  minutes from launch to everything verified, 186 to the instance ended. GPU use over the
  session: mean 21 %, busy in 77 % of samples, peak memory 5,254 MiB; during the checkpoint's
  pass mean 25 %, busy in 97 %, peak 4,004 MiB. About $2.50.
- **The 1,741 old drafts were a cost of this first time.** The transcripts are copied to the
  instance with the others and `--resume` keeps them, so the next update's pass covers only
  the calls without one. Count the list `bakeoff.shadow manifest` prints into the cap anyway.
- Merge: one batch of 1,005 drafts, all written, back in 4 minutes. Free checks: 420 passed.
- The checks after it ended at 00:30 with a backup in which both buckets match the Pi.
- Not run: the second merge. Its trial on dev gold failed the rule stated beforehand; the
  numbers are in the draft of ADR 0018, on the branch `docs/adr-0018-objective`.

**Labeling update 11** (`mcfrs-asr-label-11`, 2026-12-21 07:18 to 08:43 Eastern, one
`g6.xlarge` from the kept image, cap 120 minutes, ended by itself):
- 683 new calls of 8 s or more and 621 new short ones, three engines each; the corpus now
  ends 2026-12-21 07:12 Eastern. It covers two days: no update ran on 2026-12-20.
- 78 minutes from launch to verified transcripts on the Pi: setup 11, audio copy 2, engines 48
  for the long corpus and 12 for the short one. GPU use: mean 15 %, busy in 48 % of samples,
  peak memory 5,254 MiB. About $1.10.
- **A two-day update leaves little room under a 90-minute cap:** this one would have ended 12
  minutes before it. qwen3-asr-p25-0.6B is the slow part: counted on the instance, it wrote
  328 transcripts of long calls in 9.7 minutes, so about 20 of the 48 minutes for 683 calls.
  Give a cap of 120 minutes when more than a day is waiting.
- Merge: one batch of 683 drafts, all written, back in 4 minutes. Free checks: 298 passed.
- The checks after it ended at 08:55 with a backup in which both buckets match the Pi.

**Labeling update 10** (`mcfrs-asr-label-10`, 2026-12-19 08:17 to 09:20 Eastern, one
`g6.xlarge` from the kept image, ended by itself):
- 379 new calls of 8 s or more and 283 new short ones, three engines each; the corpus now
  ends 2026-12-19 08:11 Eastern.
- 56 minutes from launch to verified transcripts on the Pi: setup 10, audio copy 2, engines 35
  for the long corpus and 6 for the short one. GPU use: mean 11 %, peak memory 5,354 MiB.
- Merge: one batch of 379 drafts, all written. Free checks: 166 passed.
- The checks after it ended at 09:50 with a backup in which both buckets match the Pi.

**Labeling update 9** (`mcfrs-asr-label-9`, 2026-12-18 07:24 to 08:24 Eastern, one
`g6.xlarge` from the kept image, ended by itself):
- 319 new calls of 8 s or more and 343 new short ones, three engines each.
- 53 minutes from launch to verified transcripts on the Pi: setup 10, audio copy 2, engines 32
  for the long corpus and 8 for the short one. The whole corpus is transcribed each time.
- GPU use: mean 11 %, busy in 35 % of samples, peak memory 5,248 MiB (Parakeet). The first
  load of each model took 5 to 8 minutes (466 s, 337 s, 294 s) because the restored volume
  reads slowly the first time; the second load 21 s or less. Frank decided against a warm-up
  step and against a smaller card that day.
- Merge: 319 drafts, none failed. Free checks: 148 passed.
- A labeling update drops the short calls from the manifest and the checks after it put
  them back: the gold counts dip in between (220, 136, 246 that morning). Measure after both.

**2026-12-18: ADR 0015 amended by a second reading** (PROPOSED; on `main`). Where the two
readings disagreed the second stands (Frank), and the ADR's "What the second reading changed"
lists every change. Nothing in it has started. What bears on the next steps, each measured that
morning on dev and training days only (the ADR has the counts and how they were made):
- **Held-out gold covers two windows of the day** (R1). The correction queue serves a day's calls
  oldest first, so 136 of the 144 dev gold calls lie between 07:00 and 10:00 or between 19:00 and
  22:00 Eastern. Every held-out score so far is for those hours. Not measured on the test days;
  the code is the same.
- **Every training call under 8 s has an empty target** (R2), 198 of 198. A model may learn that
  short means silent, and no held-out measure would show it.
- **The 99 % bar is restated** (R3; section 5), as a proposal: units counted by call with a
  coverage floor, the time taken from the clock, the talkgroup reported only, the address given
  its own measure.
- **Units on the dev days:** the rehearsal's arms made 1, 3 and 1 wrong units in 122 to 126, too
  few to choose an abstention signal there (R5).
- **`mcfrs-asr-3` as now proposed is section 4:** a stage without training, then nine runs, about
  2.6 hours and $5 by the ADR's figures. `infra/aws/recipe_plan.py` makes that plan since the
  evening of 2026-12-18, with its own, larger estimate.
- **The 24 follow-up actions** start on Frank's word, by number; the section above says where
  each stands.
- **Working files,** untracked on the Mac: `corpus/review-2026-12-18/` (the scripts and their
  arithmetic).

**2026-12-17: calls without speech, open mics and the tones** (ADR 0014, ACCEPTED; all on `main`):
- **The page marks "open mic", "box alarm tone" and "attention tone"** beside "no speech"
  (`bakeoff/labels.py`, `bakeoff/label_page.py`). An open mic is not a call without speech;
  both train as empty text.
- **`bakeoff/tones.py` finds the two 1000 Hz tones in a recording:** the box alarm tone (always
  three beeps; two means the recording is clipped) and the attention tone (one steady tone of
  about 2 s, before a dispatch to a unit out of quarters). 28 and 50 found, plus 2 clipped.
- **Calls without speech train** (`bakeoff/dataset.py`): on training days a gold or checked
  silver call without speech becomes a line with empty text; a build's stats count them. About
  11 % of training calls that day (197 of 1,766). First real test: the gates at the start of
  run `mcfrs-asr-3`.
- **Why:** on a recording without speech qwen3-asr-p25-0.6B writes one stock sentence (15 of 15
  long calls, 290 of 4,283 short ones). Frank's rule: that sentence and nothing from Parakeet is
  no speech, marked unheard; so is a tone alone in its recording. Of 21 doubtful ones Frank
  heard, none had words.
- **Not tested:** whether the stock sentence comes from our forcing English; to try on the
  calls without speech during a labeling update.
- **Held-out calls without speech were picked because that model fails on them:** say so
  beside any score that includes them.
- **ADR 0015 (PROPOSED)** reviews the bake-off plan; it was amended the next day ("2026-12-18"
  above).

**Offered to Frank 2026-12-17, not asked for:** putting the 7 goldens whose street the
county lacks on the "check again" list and checking goldens' streets each day; 20 rule-marked
calls drawn at random to hear, for the rule's error; making "open mic" and "no speech"
exclude each other on the page; a name for the page.

**The rehearsal ran on 2026-12-14** (run `mcfrs-asr-1`). The full account,
with every number, failure and lesson, is `docs/rehearsal-2026-12-14.md`; the
decisions are in ADR 0013. In short: the path works end
to end; every trained arm halves the starting model's word errors on the dev
days (18.6 % to about 9 %) and lifts unit coverage from 67 % to 94 % or more;
the precision arms cannot be told apart on 85 calls; float32 does not fit this
card at batch 8.

**The second rehearsal ran on 2026-12-15** (run `mcfrs-asr-2`,
`docs/rehearsal-2026-12-15.md`): the reference recipe on a `g6e.xlarge`, every
step clean, 28 minutes from launch. The bake-off (run `mcfrs-asr-3`) was to run
about 2026-12-19 on ADR 0013's plan. Since 2026-12-18
it is ADR 0015's section 4 instead (action 10), after the listening and the code
listed above; no date is set, and the items below that speak of 2026-12-19 and
of folds describe the plan it replaces.

**Next, in order:**
1. **Each day until then:** a labeling update (archive, select, engines,
   merge), then the backup, which is also what puts the new clips in the
   bucket (`infra/aws/README.md`, "Backup").
2. **Frank corrects from the top of the page's list.** 2026-12-15 (dev) and
   2026-12-16 (test) joined `config/splits.json` on 2026-12-16, 2026-12-18 (dev)
   on 2026-12-18. From that day on a held-out day's calls are drawn at random within
   the day (ADR 0015 action 1), about 25 a day (action 8).
3. **Owed before the bake-off,** each test first on its own branch:
   - Done 2026-12-15: a dropped connection no longer fails a job
     (`infra/aws/remote-step.sh`). `train-job.sh` had the same fault as
     `run-job.sh`; both now run their long steps detached and ask about them.
     Tried over a real SSH link to the Pi with the link cut. First run
     on an instance 2026-12-16 (`mcfrs-asr-label-7`): every step finished; whether
     the link dropped during it was not checked.
   - Dropped 2026-12-16: the trial of data-loader workers; the script already runs four.
     Instead only an arm's last step is saved (`docs/rehearsal-2026-12-15.md`, "GPU use").
   - Done 2026-12-15, in `infra/aws/recipe_plan.py`: the starting model
     transcribed twice per fold, 600 steps beside 150 and 300, and whether more
     calls help: a half and a quarter of them (ADR 0013, "Added 2026-12-15").
   - Making the builds on the Pi with its `builds` output, all in one go, **on the
     morning of 2026-12-19** (Frank, 2026-12-16): shift day 2026-12-18 ends at 07:00
     that day. In order: labeling update, merge, checks, the last corrections, the
     builds, the bake-off. The checks put the short calls without speech back into the
     manifest, which the update drops, so no build before them (ADR 0014, "Order matters").
   - Proposed 2026-12-18 and waiting for Frank (ADR 0015, actions 13, 14 and 23, and section
     4, "What the arms need"): the scorer fixes, the launcher fixes, the options and probes
     for the stage without training, two dataset options and a starting-model option. None is
     started.
4. **The bake-off of training recipes, run `mcfrs-asr-3`,** about 2026-12-19
   (ADR 0013, "Decided 2026-12-14, after the rehearsal"): the reference recipe
   against each departure, three seeds, three folds (2026-12-03, 2026-12-04,
   2026-12-09, more if new dev days have gold), everything kept, on
   `g6e.xlarge` in the morning, driven by `infra/aws/train-run.sh`. Fresh fold
   builds first. Each launch needs Frank's approval.
   **ADR 0015 (PROPOSED 2026-12-17, amended 2026-12-18)** reviews this plan and proposes a
   smaller one in its place (its section 4; action 10), with 24 numbered follow-up actions;
   none starts before Frank's word for its number.
5. **More gold on training days,** where 189 are usable.

**Built 2026-12-14 and 2026-12-15, all run for real on 2026-12-15:**
`apt-wait.sh`; `--gates-only` asking only for the freeze and the weights; the
build and audio copied once per instance; the clips in the raw bucket and
`--audio-from-s3` (ADR 0011, "Amended 2026-12-15"); `infra/aws/train-run.sh`;
the memory gate over three steps.

**Built 2026-12-15: the tactical flag** (Frank; `bakeoff/tactical.py`). The correction page
ticks "tactical" for calls that send units to a tactical talkgroup and can list only those:
55 of 4,125 calls that day, found by rule, nearly all unchecked by ear. Next for it: joining
each with its 7A3 or 7A4 recordings. A dispatch read in pieces under 8 s is not in this corpus.

**2026-12-16: streets** (ADR 0010, ACCEPTED; its "As built" has the numbers). The county's
spelling went into 41 gold calls; drafts are checked against the county's list
(`mcfrs_transcribe/street_check.py`, to be run after each merge); a one-time correction changed
street names in 623 drafts. Next of that ADR: clues from the map in the merge request, address
points, the box area.

**2026-12-16: labeling update 6** (`mcfrs-asr-label-7`, `g6.xlarge` from the kept image): 400 new
long calls and 267 short. 57 minutes from launch to the transcripts on the Pi: setup 10, copying 2,
engines 37 and 6. GPU 11 % busy on average. The merge wrote 399 of 400 as one batch in 8 minutes.

**2026-12-16, evening:**
- **The unit list was updated** (`mcfrs-incidents` `b774c2b`: towers that moved, units added and
  dropped, from the public unit list its README names). This repo's pin moved to it, on `main`
  and on the Pi (`2981f53`). Drafts merged before that used the old list; none was redone for it.
- **Drafts naming an unlisted street may train** (Frank).
- **Measured, no gain: first-due station and medic rules in the merge prompt.** On 184 gold calls
  word errors went from 6.91 % to 6.72 % (95 % interval of the change -0.68 to +0.26 points) and
  unit mistakes from 32 to 34 of 287. Left out; parked as a stash on `feat/medic-aboard`. First
  due may do better as a check in code.
- **The Pi lost power three times:** about 14:02 to 14:07, 16:15 to 16:25 and 18:30 to 19:22.
  The scanner is the boot default since that afternoon (`mcfrs-scanner` `632dd81`) and came
  back by itself after the last two. No label file was damaged. Dispatches in those gaps were not
  recorded, nor those from 14:07 to 14:23, before the boot default changed.

**Waiting for Frank, 2026-12-16:** how the Pi is powered. A supply plugged into the Pi's own USB-C
runs it at 5 A, but when that supply died the PiSugar did not take over, though it read 100 %.
Frank recalls it holding when the PiSugar was the only supply; it did once that day, for about ten
minutes. Through the PiSugar the Pi gets 3 A, and it reset for low voltage on 2026-12-05 under
a four-thread speech-to-text job. Not tested: a cut with the PiSugar as the only supply from a
known charge.

**Small things owed:** the street check flags "Mount" where the county writes "Mt"
(`mcfrs-incidents`, `services/streets.py`); the correction page lists every call, done or not, in
one list; a "hide done" filter and a day picker were offered to Frank and not
yet asked for. The three probes, the context-word baseline and the audio
variants (ADR 0013) are not written and block nothing yet.
`bakeoff.aws launch --second` (2026-12-14) allows a second instance of a type
when asked for.

**2026-12-13 and 2026-12-14:**
- **Labeling update 3 done** (ADR 0009, "As built"): `corpus/label` 3,514
  calls, `corpus/label-short` 3,154, three engines' transcripts each. The
  merge of update 2 is finished; the calls new in update 3 are merged in
  part, so the correction page shows some without a guess.
- **A set-up GPU image is kept** (ADR 0012, ACCEPTED, "As built"):
  `launch --own-image`. It cost less time than hoped that day (about 15
  minutes net) and about $5 a month; open there: a slimmer image and warming
  the volume.
- **Every GPU run goes through `infra/aws/run-job.sh --terminate <id>`,**
  started as soon as the instance answers SSH: transcripts come home and are
  verified without waiting on anyone, then the instance ends. The time cap
  set at launch is still the guarantee.
- **The backup includes the engines' transcripts** (ADR 0011, amended), run
  and matching the Pi on 2026-12-13.
- **Held-out days:** test 2026-12-06 and 2026-12-11, dev 2026-12-04 and
  2026-12-09 (Frank, 2026-12-13). One held-out day could not tell two runs
  apart: on the 40 usable gold calls of 2026-12-04 a difference under about
  0.9 points of word errors is noise, and the same merge scored 4.8 % on that
  day and 9.3 % on 2026-12-11. More days matter more than more calls on a
  day: 20 to 30 corrected calls each, both bands. The two new days were
  picked for the weekday (a Sunday, a Wednesday) before any of their calls
  was corrected, and no check or prompt was tuned on them.
  **Roles fixed in advance for the days still to come:** 2026-12-14 train,
  2026-12-15 dev, 2026-12-16 test, 2026-12-17 train, 2026-12-18 dev. Each
  joins `config/splits.json` when its calls are in `corpus/label`.
- **Which merged drafts may train:** `mcfrs_transcribe.silver_checks` (ADR
  0009, "As built"). A draft that passes is at about 4.5 % word errors, an
  unfiltered one 7.5 %. Every long call has a label; about 2,300 drafts fail
  the checks and wait for correction or a better check.
- **Training: ADR 0013, ACCEPTED 2026-12-13 (second draft),** after three independent
  reviews of the first. It holds what was measured that day (the starting
  model's card is wrong about its own training; one held-out day cannot rank
  runs; our audio lacks the tones the card's filters remove), what was read,
  and the plan: gold on more days first, a rehearsal that tests the path,
  then runs compared at equal steps with seeds. Built, never run on a GPU:
  `infra/aws/prep-audio.sh`, `train_qwen.py`, `setup-train.sh`. To write
  before the rehearsal: ADR 0013, "Changed 2026-12-14", last paragraph.
- **The training job was reviewed on 2026-12-14** by three independent
  reviews, and rewritten. What changed and why is in ADR 0013, "Changed
  2026-12-14": Qwen's script trains on the wrong tokens unless padding is
  set to the right (now patched and checked); weights stored in bfloat16
  lose most small updates, so precision is the rehearsal's first experiment
  (bfloat16 at 2e-5, float32 at 2e-5, float32 at 5e-6); arms are ranked by
  word error rate with unit precision as a guard; the rehearsal is
  `infra/aws/train-job.sh` itself. The scorer now handles seeds and folds
  (`--days arms`), and `dataset --fold-day` builds one fold.
- **The rehearsal, when Frank approves a launch:** a dataset build on the Pi
  with `--audio-prefix /home/ubuntu/job/label/`; then on one instance
  `train-job.sh --gates-only` for each precision, the baseline arm (`--steps 1
  --save-steps 1`), and the three arms (bfloat16 at 2e-5, float32 at 2e-5,
  float32 at 5e-6), each further one with `--no-setup`; then `score.py --days
  arms` on the Pi. `--keep-in-s3` keeps each arm's last checkpoint in the
  labels bucket (ADR 0011, "Amended 2026-12-14"); whether the instance image
  has the `aws` command is not known until it is tried.
- **The scorer is written** (`mcfrs_transcribe/score.py`; its docstring is
  the authority for what it counts): unit precision at coverage against the
  gold label records, word errors, box area and time beside it, intervals by
  bootstrap over calls, and each further system compared with the first call
  by call. Run on the Pi on 2026-12-13 over the three engines' transcripts:
  101 gold calls outside the test days.
- **For Frank, when there is an hour:** 30 held-out calls transcribed from
  the audio alone (ADR 0013 decision 2).

**2026-12-11:**
- **The apparatus roster is in the merge prompt** (ADR 0009, "As built").
  Calls merged from now on get it; no re-merge. Not measured yet.
- **ADR 0010, PROPOSED:** county streets, address points and named places
  as lists the system checks against, with candidates per call for Claude.
  Frank answered its one question for him (counted call locations may go
  to Claude as candidates); the rest of its Open section stands.
- **The model's name is qwen3-asr-p25-0.6B-mcfrs** (Frank; ADR 0009, "As
  built"). Model names are written in full everywhere.
- **The merge has a batch path** (`corpus_merge --batch submit`, then
  `--batch collect`; `bakeoff/README.md`, "Labeling"): the same requests
  through Anthropic's Message Batches interface at half the price. Frank:
  results held by Anthropic until collected are acceptable for training
  data, not for the product. Run once for real on the Pi: 5 calls in the
  scratch corpus `corpus/batch-test` (kept, Frank), back in under 6
  minutes, 5 of 5 written, 4 of 5 read the prompt from cache.
- **Engines and the merge against gold** (a one-off count on the Pi, not
  the repo's scorer; the gold was corrected from the merged draft, which
  favours it): on 69 usable gold calls the merged draft has 6.2 % word
  errors and finds 96 of 105 units, 96 of the 100 it writes being right;
  qwen3-asr-p25-0.6B alone has 26.8 % and finds 60, 60 of 66 right. Frank:
  keep all three engines and Claude Opus. Silver unit precision (96 %) is
  below the bar, so the matcher's checks still have to filter it.
- **A dispatch is sometimes read as several short transmissions** (Frank's
  listening session, 07:15 to 09:30): about 1 in 8 that morning had every
  piece under 8 s, so the labeling corpus's 8-second minimum drops them.
  Kept at 8 s for the next update (Frank); joining pieces is its own work.
- **Labeling update done 2026-12-12** (`mcfrs-asr-label-2`; ADR 0009, "As
  built"): `corpus/label` has 3,012 calls of 8 s or longer, each with the
  three engines' transcripts; 2,074 of them have no merged guess yet, so
  the correction page shows those without one until the merge runs.
  `corpus/label-short` holds 2,789 transmissions of 2 to 8 s with the same
  three transcripts and no labels (Frank: silver labels for training,
  later). The machine ended itself at its cap; `status.sh` was clean after.
- **7A3 and 7A4 are archived too** (Frank; ADR 0009, "As built"): the box
  alarm tactical talkgroups, for the fireground round, each in its own
  folder under `corpus/archive/`. About 14 MB a day together. Not labeled
  or trained yet. 7A1 is not archived, by decision: no direct use in the
  applications planned (Frank, 2026-12-11).
- **Tactical is a separate goal after dispatch, and collects longer: hard
  stop 2027-04-30** (Frank, 2026-12-11; ADR 0009, "As built"). The dispatch
  stop below is unchanged. Open there: how much tactical traffic the
  single receiver misses, and marking box alarm incidents from dispatch.
- **The Pi's card:** 13 GB free; the archive grows about 90 MB and 1,000
  transmissions a day. The archive and the gold labels exist only on it.

- **Collecting ends 2027-01-29, a hard stop** (Frank, 2026-12-11; ADR 0009,
  "As built"): eight weeks of 7A2, about 20,000 dispatch-length calls and
  60 hours by the last nine days' rate. **Checkpoint at four weeks, about
  2027-01-01:** train on 2,500, 5,000 and 10,000 calls; if the dev score is
  flat between 5,000 and 10,000, collecting stops then.
  **Built and live 2026-12-11** (`f4c7f89`): `--until 2027-01-29` in the
  timer's unit, reinstalled on the Pi; the last shift kept ends at 07:00
  Eastern that day.

**Next AWS session (`mcfrs-transcribe`, a plain key: no MFA), in this order:**
1. **Back up the archive and the label records to S3: built and first run
   2026-12-12** (`docs/adr/0011-s3-backup.md`, "As built"). Run it again at
   each session: `infra/aws/README.md`, "Backup". Between runs the newest
   days are only on the card.
2. **Labeling update 3: done 2026-12-13** (above). Left: a merge batch for
   the new calls that have no guess. The cache test passed on 2026-12-12
   (99 of 100), so it can go as one batch.

## Status (2026-12-06)

**2026-12-05, end of day:**
- **Frank can correct now.** The correction page runs on the Pi
  (`bakeoff/README.md`, "Labeling") over `corpus/label`: 938 calls, all
  with a merged best guess; no gold labels saved by the morning of
  2026-12-06.
- **The merge stopped twice on the Anthropic account:** first the spend
  limit, then "Your credit balance is too low". Both arrive as a 400, so
  the run stops cleanly and a rerun skips the finished calls. Frank added
  credit and the last 53 went through. The live matcher uses the same key.
- **GPU batch `mcfrs-asr-label-1`** ran the three engines on all 938 calls
  and is terminated (results: ADR 0009, "As built"). `infra/aws/status.sh
  --profile mcfrs-transcribe` was clean at close.
- **One call got `bad_reply` twice** in the first run (the reply ran past
  the 4,096-token cap); it went through on the last run.
- **Never verified in a browser by Claude:** the page's JavaScript was
  syntax-checked and its API exercised with curl only.
- **Merge and style, 2026-12-08 (Frank's notes while correcting):**
  - The style guide has "How a dispatch is read": the order, box area and
    time as two numbers, "respond on" against "proceed on", an ALS 2 call
    with its transport unit, mutual aid, and location words on outdoor
    calls. The merge prompt includes the guide, so it reads this too.
  - The merge is told the hour and minute a transmission ended, to tell a
    time of day from a box area (Frank: yes, no seconds; the rule in
    `CLAUDE.md` now lists it).
  - A new field, **incomplete**: the dispatcher left part of a dispatch
    out, most often the time. Still trained on.
  - A time is always four digits ("0704").
  - On Frank's 15 corrected calls the new guess matched his text on 4,
    the old on 3: it fixed morning times and a unit number, and one run
    lost a unit the other found. Too few calls to say more.
  - **No re-merge** (Frank): the 938 existing guesses stay; the new prompt
    applies to calls merged from now on.
- **Billing, 2026-12-06 (Frank):** `Workload` and `Run` are active cost
  allocation tags, backfilled from 2026-12-01, and the project has its
  monthly budget. The budget's limit and alerts are defined in the
  `aws-billing` repo (`infra/budgets/`), which replaces the alert levels
  in ADR 0007 decision 2. Billing work goes through that repo's role,
  never this project's identity (`~/code/CLAUDE.md`, "Shared AWS account:
  billing").
- **Fixed 2026-12-06:** `infra/aws/status.sh` without `--profile` failed
  to authenticate and still printed "Nothing … is alive" with exit 0. It
  now exits 3 when AWS cannot be asked.

**2026-12-05:**
- **7A2 archive timer** (`a47bc21`): `python3 -m bakeoff archive` daily as a
  systemd user unit on the Pi; 3,079 transmissions after its first run.
- **Transcript style guide** (`757da5d`): `docs/transcript-style.md`.
- **Samples spread across dispatcher shifts** (Frank): see step 3 below.
- **An outside plan compared** (a generic Label Studio, Parakeet and paid
  annotator pipeline). Frank: ours is similar but specific to the project.
  Taken from it, inside ADR 0009 with no new ADR: flags as fields beside
  the text (now in the style guide); an append-only revision history;
  checks on Frank's own labels (blind repeats, a second listen on test
  calls where he and the model disagree); test days split on Eastern
  dates (since refined to shift days, step 3); playback speed; a
  NeMo-format export beside Qwen's. Not taken: Label Studio (its
  Community Edition has no roles, review step or
  agreement metrics; those are paid tiers), paid annotators, S3.

**2026-12-04:**
- **AWS dispatch round done:** `g6.xlarge`, `g4dn.xlarge` and `c8g.4xlarge`
  ran all 7 engines; `g6f` had no capacity. Results in ADR 0001, "AWS
  dispatch round". All terminated, about $2.50.
- **Matcher fixed and merged** (`20edd28`): Frank's dispatch order, the
  level and talkgroup never units, new template fields, the county's 404
  incident types (`mcfrs-incidents` `77d6b48`). On Frank's references it
  misfiles 3 units instead of 24. Everything re-scored.
- **Frank ended the bake-off:** the best engine finds 62 % of units against
  a 99 % bar. Next is training qwen3-asr-p25-0.6B-mcfrs (ADR 0009, ACCEPTED).
- **The 7A2 archive** (ADR 0009, decision 3) is in `corpus/archive/7A2/` on
  the Pi, kept by a daily timer since 2026-12-05 (3,079 transmissions then).

Decisions: ADRs 0001–0009 (index below). Direction (ADR 0006, 2026-12-03):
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
- `docs/adr/0008-bakeoff-machines-in-parallel.md` (ACCEPTED 2026-12-04): one
  instance of each type at a time; outcome of the round.
- `docs/adr/0012-gpu-image.md` (ACCEPTED 2026-12-13): keep a set-up GPU machine
  as an image so a launch skips the 40-minute setup; image made that day ("As built").
- `docs/adr/0013-training-recipe-and-label-practice.md` (ACCEPTED 2026-12-13):
  how qwen3-asr-p25-0.6B-mcfrs is trained, measured and relabeled; lists the
  earlier decisions it changes. Nothing in it has run on a GPU.
- `docs/adr/0014-calls-without-speech-and-tones.md` (ACCEPTED 2026-12-17): open mics, the box
  alarm and attention tones, and calls without speech training on writing nothing.
- `docs/adr/0015-independent-review-of-the-method.md` (PROPOSED 2026-12-17, amended 2026-12-18
  by a second reading, whose corrections stand): an outside review of ADRs 0009, 0013 and 0014
  and their code, with measurements, a smaller `mcfrs-asr-3`, and 24 follow-up actions waiting
  for Frank's word.
- `docs/adr/0009-train-qwen3-asr-mcfrs.md` (ACCEPTED 2026-12-04): train
  qwen3-asr-p25-0.6B-mcfrs from qwen3-asr-p25-0.6B. Covers the 99 % bar, the archive,
  the style guide, gold and silver labels, the correction app and GPU
  batches. Supersedes ADR 0006 decision 5.
- `docs/adr/0010-county-addresses-and-places.md` (ACCEPTED 2026-12-16):
  county streets, address points and named places, imported in
  `mcfrs-incidents`; every reported address checked in code; candidates
  per call for Claude.
- `docs/adr/0011-s3-backup.md` (ACCEPTED 2026-12-12): the archive and the
  labels copied to two private buckets in Frank's AWS account.

**Corpus unit:** one dispatcher transmission on 7A2, 8 s or longer. Frank,
2026-12-02: about 95 % of 7A2 transmissions carry one dispatch; a busy
dispatcher sometimes keeps the mic open and reads a second. So no grouping
step is needed, but matching must handle two dispatches in one transcript
(next steps, matching questions).

## Next steps

1. **Bake-offs: ended 2026-12-04** (Frank). Results in ADR 0001: the Pi
   2026-12-03, AWS 2026-12-04. Two follow-ups, test-first, fold into ADR
   0009's work:
   - Both setup scripts stop at their last step: `read` exits 1 on an IMDS
     token with no newline.
   - `bakeoff.aws terminate` exits 1 while another instance is alive.
2. **Matcher: template fixed 2026-12-04** (`20edd28`). Left:
   - **Plausibility checks** (Frank, 2026-12-03, "semi-truths"): the units
     should fit the box area (unless already on a call, or bordering the
     county); the time read last is the transmission time, or within a
     minute; an incident type gets its response plan's unit types.
     Sources:
     - the response plans in the county's matrix (`mcfrs-incidents` now
       ships its CONSOLIDATED INCIDENT TYPES tab);
     - the fire boxes,
       `https://gis3.montgomerycountymd.gov/arcgis/rest/services/GDX/fire_box/MapServer/0`
       (1,241 polygons);
     - the apparatus roster in `mcfrs-incidents` (`data/stations.json`).

     Checking units against the roster comes first: it raises precision on
     unit numbers for every model.
   - **County streets, address points and named places** (Frank,
     2026-12-04 and 2026-12-11): ADR 0010 (PROPOSED), which holds the
     layers, their counts and the order of building. This is also the
     geocoding ADR 0001 needs before addresses are scored.
   - **The matcher model:** Haiku with escalation to a stronger model when a
     check fails. Opus found about 18 points more units than Haiku from
     garbled transcripts (ADR 0001); ADR 0009 uses it to write training
     labels.
   - **Seven reference call types** where Haiku and Sonnet disagree need a
     rule or Frank's choice before they serve as truth.
3. **Train qwen3-asr-p25-0.6B-mcfrs** (ADR 0009, ACCEPTED 2026-12-04), in
   this order:
   1. **Done 2026-12-05:** the daily 7A2 archive (`python3 -m bakeoff
      archive`, a systemd user timer, `a47bc21`), installed on the Pi.
      3,079 transmissions after its first run. Check it from the files
      (`bakeoff/README.md`, "Archive"); the Pi's journal holds only hours.
   2. **Done 2026-12-05:** `docs/transcript-style.md` (`757da5d`). Its four
      open questions were answered by Frank on 2026-12-06, each as the
      guide already had it, so the guide and its version are unchanged:
      - unit letter suffixes as said: "Medic 708 Bravo";
      - box area as one number: "1402";
      - call types in lower case as said (Frank: not important);
      - the roster may settle unclear audio, test set included.

   **Spread every sample across dispatcher shifts** (Frank, 2026-12-05:
   dispatchers work shifts, and some only work nights, so one time window
   gives the same few voices).
   - The archive already keeps all 24 hours: 36 % of 7A2 traffic falls
     between 7 pm and 7 am Eastern.
   - The 39 references come from two windows (Dec 1, 6–8 pm; Dec 2, 7–10 am).
     That makes them a first check, not a measure of other voices.
   - **Test days:** whole shift days (07:00 to 07:00 Eastern), spread over
     different weekdays and weeks so other crews are on shift.
   - **Labeling queue and machine labels:** a quota per shift, so night
     calls are not crowded out by the busier day.
   - **Results:** reported per shift as well as overall.

   3. **Done 2026-12-05: the label records**
      (`bakeoff/labels.py`, its docstring is the format). One append-only
      `labels/<clip>.jsonl` per clip: engine transcripts kept unchanged,
      every label a new revision with the style guide's fields and version
      (`Version:` in `docs/transcript-style.md`, equal to `STYLE_VERSION` by
      test). Gold outranks silver; a damaged file blocks appends.
      **Done 2026-12-05: the dataset build** (`python3 -m bakeoff dataset`,
      `bakeoff/dataset.py`, its docstring is the rules; `bakeoff/README.md`,
      "Dataset"). Qwen JSONL and NeMo manifests per split, stats per shift
      day and band, a duplicate-audio check, the same bytes from the same
      inputs. Open, Frank's call when the first real build is near:
      - calls with `[?]`, no speech or unsure are left out of every split,
        test included, and counted. The scorer will need a rule for them,
        or the test set loses its hardest calls.
      - no-speech clips could instead train as empty text, against
        hallucination on tones and noise.
      - freezing the test split (the days are chosen: step 6).
      - **Split unit: the shift day, 07:00 to 07:00 Eastern,** named by the
        date it starts (Frank, 2026-12-05). This refines "Eastern dates":
        MCFRS dispatchers work 24-hour shifts, 7 am to 7 am (Frank, "i
        think"), so one split day is one crew, and a night is never cut in
        two. The 07:00 start is one setting.
      - **Per shift** means per shift day (crews rotate), plus day hours
        (07–19) against night (19–07) for the night-only dispatchers. Crew
        letters go on top if the rotation is ever known.
   **2026-12-05, evening (Frank: "I want to start editing the golden
   transcripts while I have time", with the best guess preloaded):**
   - **The Pi must not run speech-to-text.** A 4-thread Parakeet job reset
     it at 17:12 ET (under-voltage, the PiSugar path gives 3 A); the scanner
     came back by `sdr-mode scanner` at 17:17 with Frank's leave. Engines
     run on the GPU batch only (papercuts 2026-12-05).
   - **The labeling corpus** is `corpus/label` on the Pi: every archived 7A2
     transmission of 8 s or longer (938 on 2026-12-05).
   - **Built on `feat/labeling-batch`:** the launcher takes labeling runs
     (`mcfrs-asr-label-<n>`, `Workload=labeling`); the merge step
     (`mcfrs_transcribe/merge.py`, `corpus_merge.py`, Opus by default,
     `MERGE_MODEL`); the correction page (`python3 -m bakeoff label`,
     `bakeoff/label_page.py`). How they fit: `bakeoff/README.md`,
     "Labeling". An empty label must be marked no speech.
   - **Taken out of order, Frank's call:** the check on the 39 references
     that the merged guess beats each engine alone has not run yet.
   - **Not built yet:** the daily update (select new archive calls, a GPU
     batch for them, merge). (The roster in the merge prompt: done
     2026-12-11. The page's unit: done 2026-12-06, item 4.)
   4. **Built 2026-12-05** (`be20d6a`): the correction page, with playback
      speed and the style guide's field keys. **2026-12-06:** a permanent
      systemd user unit (`systemd/mcfrs-label-page.service`), and the
      held-out days served first (below). Left: the check on the 39
      references that the merged three-engine guess beats each engine
      alone (about $0.60 of Opus); the 8096 row of the port table in
      `~/code/CLAUDE.md`, which still names the older page; the queue
      ordered by engine disagreement.
   5. **First batch done 2026-12-05** (`mcfrs-asr-label-1`); the merged
      guesses are drafts (`checks: false`), never trained on. **Built
      2026-12-06:** engine runs that keep finished clips (`--resume`), so
      a grown corpus costs only its new calls (`bakeoff/README.md`, "When
      the archive has grown"). Left: running that update, by hand each
      time, since the GPU leg needs a session from the Mac; the matcher's
      checks that turn a draft into a silver label.
   6. **Started 2026-12-05:** Frank corrects over several days ("I'll
      correct as I can but i will be slow"), with blind repeats (not
      built); the test split is frozen.
      - **Frank's target** (2026-12-06): about 350 usable gold calls to
        start. Test 200 or more (ADR 0009 decision 2); dev about 100
        (Claude's estimate). Calls with `[?]`, no speech or unsure do not
        count, so about 250 corrections bank 200.
      - **Held-out days**, in `config/splits.json`: test is shift day
        2026-12-11 (Frank, 2026-12-13: its gold is the most carefully
        corrected, 48 calls so far, 41 usable); it needs more gold
        or a second day to reach 200. Dev stays shift day 2026-12-04 (49
        gold calls) until a better-corrected day replaces it. Shift day
        2026-12-03, the test day agreed 2026-12-06, trains again with its
        50 gold calls. Every other day trains. Not frozen yet.
      - The page serves those days first and counts gold on each.
   7. Training runs, each scored against the 99 % bar and reported per
      shift.

   The fireground round waits until dispatch reaches the bar. Frank's PC
   (PowerSpec G526: AMD Radeon RX 7600 8 GB, Ryzen 5 8400F, 16 GB, Windows
   11 Home; where it sits: the private `home-network` repo) has no CUDA, so
   it suits only Vulkan inference tests in whisper.cpp, not the NVIDIA
   tools or fine-tuning.
   **Kept in mind, not planned (Frank, 2026-12-07): retrieval beside
   training.** Lookups against the county's lists, not a vector store:
   - matcher: once a call names a box area, give Claude only that box's
     streets and first-due units (the plausibility checks and street
     snapping of step 2, moved before the guess);
   - merge: a few of Frank's corrected calls that resemble the new one,
     as examples, once there are a hundred or so;
   - speech model: a second pass with looked-up streets and units as
     context, an experiment after the first training run.

   Cautions: a plausible wrong candidate costs precision, so check the
   chosen item was said; test days stay out of anything retrievable.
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
