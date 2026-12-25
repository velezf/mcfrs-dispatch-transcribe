# After `mcfrs-asr-3`: what is owed once the session has ended

Written 2026-12-22, before the launch. This is the one list of what follows the screening
session; `docs/RESUME.md` points here and does not repeat it. The decisions are in the ADRs
and are cited, not restated: where this file and an ADR differ, the ADR stands. Tick an item
when it is done and verified, with the date. No transcript or audio is in this file.

The session's folders:
- **The Pi:** `corpus/label/train-runs/mcfrs-asr-3/` (each step's results, the manifests).
- **The Mac:** `corpus/bakeoff-mcfrs-asr-3/` (the driver's and the watch's logs, the GPU and
  CPU samples).
- **The labels bucket:** `checkpoints/mcfrs-asr-3/`.

## 1. As soon as the driver has written `DONE`

- [x] (2026-12-22) **`infra/status.sh`:** nothing alive on AWS. If the driver ended on a failed step, the
      instance is left up until its cap: take its logs, then end it.
- [x] (2026-12-22) **Read `DONE`, `state.log` and `watch.log`:** which steps ran, which were skipped for
      time, which failed and were passed over, which arms kept every checkpoint.
- [x] (2026-12-22) **The watch's wrap-up, each part checked and not assumed** (none of it had run for real
      before): `status-after.txt`; `manifest-final.json` and its `.out` (any `DISCREPANCY`);
      the backup's last line, "Both buckets match the Pi." If the backup did not run, run it.
- [x] (2026-12-22: 78 files, every hash equal on both sides; not yet in a backup) **The Mac's session folder into the run's folder on the Pi,** as `mac-session/`, after
      the final manifest is made (Frank, 2026-12-22). The GPU and power samples (`gpu.csv`)
      exist nowhere else and the Mac has no backup of its own. `run_manifest.py --results`
      reads folders by the plan's step names, so a folder of that name is passed over.
- [x] (2026-12-22: 47 checkpoints, 13 files each; six for each of the seven arms, as their `.archive.json` say) **The checkpoints in the bucket:** one last checkpoint for every trained arm that ran;
      for an arm that kept all six, its `checkpoints.json` and `<arm>.archive.json` on the Pi
      agree with what the bucket lists.

### After the review, 2026-12-22 (evening)

An independent review of the results is finished: `docs/review-mcfrs-asr-3-2026-12-22.md`. It
adopts nothing and launches nothing. What it changes here:

- **The account has an addendum that reconciles the two** (Frank: the first version is not
  corrected), and the results file a key `addendum`. Four differences (the review's section
  3.7), each checked again from the run's files: the count of transcripts at the token limit
  (9 were missing), training seconds, the one call without speech with text, the cut probes'
  reading. No score changed.
- **Its reading of the candidates is its section 9:** the rule as written names L3 and A1
  (numbers) and L2 (annotation); the review argues against spending seeds on them and for the
  stock start and checked silver alone. Frank's to decide; nothing is named here.
- **Its list of work before any GPU time is its section 11.1** (P1 to P9), and its proposal
  for a next session its section 11.2. Neither is started by this list. P1 and P9 are items
  of section 7 below.
- **One call to hear again:** the dev call marked without speech on which every system writes
  21 or 22 words (2026-12-15).

### The objective changed, 2026-12-22 (evening)

Frank changed the objective that evening: a usable system first, the A0 recipe as the
baseline (ADR 0018, proposed). The plan that follows from it is
`docs/production-roadmap-2026-12-22.md`, and what is next is `docs/RESUME.md`, "NEXT, since
2026-12-22 evening". For this list it means:

- **Naming candidates for confirmation is not scheduled** (section 6 below). The results
  stand; an arm comes back as one arm of a run that is being made anyway.
- **`a0-s1`'s checkpoint of step 300 is kept in `models/`** in the labels bucket (copied
  2026-12-22 on Frank's word), so the 45-day rule on `checkpoints/` does not reach it.
- **Where the review's section 11.2 and the roadmap's section 12 differ, the roadmap is the
  later one:** the next session is `mcfrs-asr-5`, not a research session.

### Sections 2 to 4, 2026-12-22

Done that afternoon, with what Frank asked to be added (secondary readings, marked as such): the
account is `docs/mcfrs-asr-3-2026-12-22.md`. Still open below: naming anything for confirmation,
the plan's measured times in code, the ADRs' "as run", the merge.

### As it ended, 2026-12-22

`FINISHED` at 13:59 Eastern, instance ended, 41 of 42 steps passed. The account has to say each of these:

- **`m2-s1` failed and was passed over:** out of memory at its third optimizer step (41.6 GB
  allocated by PyTorch on a 44.4 GB card, 1.9 GB more reserved and unusable). Its gate had passed
  that morning at 39.3 GB against a limit of 40.0. Logs: `m2-s1.failed` on the Pi. The 1.7B arm
  has no trained result; A1, its control, stands alone.
- **The cap was moved during the session** (Frank, 08:57 Eastern: the session may be extended;
  completing the run comes first), from 420 minutes to 16:28 Eastern. A running driver cannot be
  given a new cap, so the first driver was ended during the last probe of stage 0 and a second
  one ran the rest (`extend.sh`, `extend.log`, `plan-rest.txt` in the session folder). One line
  of `state.log`, for `probe-noise-s3-roster`, is written by that script and says so. The
  session ended at 13:53, the minute the first cap would have fallen. What the move bought: all
  seven arms kept every checkpoint, where under the first cap each started with less time left
  than it asks for, and the last steps were not cut.
- **`launch.json` and the manifests still say 420 minutes.**
- **The GPU samples are in two files,** `gpu-part1.csv` (to 10:08) and `gpu.csv` (from 10:08),
  and so are the CPU samples. The last minute, `m2-s1`'s failure, was never pulled.
- **The Mac was on battery four times** (07:44 to 08:38, 09:33, 11:10, 11:55 to 12:45) and lost
  its network once, from 09:46 to 09:54, when its Wi-Fi changed band. The step then running
  (`probe-cut50-s3-roster`) waited and passed, in 17 minutes. No step failed for it.
- **`lg-s1` took 35 minutes:** recording its six checkpoints' hashes read the instance's disk at
  about 5 MB/s for 19 minutes, where `a0-s1`'s took 77 seconds at about 127 MB/s. Not explained.
- **The final manifest names 5 discrepancies, each read and none a departure from the plan:**
  `b0-saved` logs no learning rate, being one step; `l1-s1`, `l2-s1`, `l3-s1` and `a1-s1` save
  their last step only, so the trainer's `save_steps` is their step count by design, and each
  was evaluated at the planned steps. The watch announced the first of these under `a0-s1`'s
  name; `a0-s1`'s own list is empty.
- **Step times in `state.log` include the Mac's network and the slow disk step:** for compute,
  read the instance's clock lines.

## 2. Before any comparison is read

ADR 0017, "The configuration is verified before a comparison is read".

- [x] (2026-12-22: 33 tests OK; the gate passed) **The preflight and the reference gate:** the launcher's two tests ran on a GPU for the
      first time, and the padding check for the first time since its fix (ADR 0016, Q1).
- [x] (2026-12-22: all twelve on the recipe; the five discrepancies read, none a departure) **Each trained step's schedule** (`job_checks.py schedule`), `a0-s1` first, and the
      manifest's discrepancies. One in `a0-s1` voids every comparison until it is explained.
- [x] (2026-12-22: 0.00 points apart; all the same bytes) **B0's pair,** and whether `b0-plain` and `a0-s1-again` are the same bytes as the runs
      they repeat (ADR 0016, Q4); `b0-saved` if they are not.
- [x] (2026-12-22: in the account, "The checks made before any comparison was read"; the window is `n_window_infer` 800, its unit not checked) **What only a GPU could show** (RESUME, "The launcher fixes have not run on a GPU"): the
      attention path each run logged, the window length the server prints when it loads, the
      loss at accumulation 1 and 2 (A1; ADR 0016, Q3), memory with the projector training,
      M2's gate at nine tenths of the card.

## 3. The scores

- [x] (2026-12-22: `score.json`, 26 systems) **Every run of the dev calls in one invocation,** `a0-s1` named first: the command is
      the last comment of the session's `plan.txt`. No test call is read or scored.
- [x] (2026-12-22) **In the three parts** (ADR 0015, "Amended 2026-12-21", item 10;
      `corpus/label/strata/mcfrs-asr-3/`), the ranking measure on the full-length calls with
      speech.
- [x] (2026-12-22: no reading changes) **Again without the 17 calls** of that amendment's item 11, and any finding that reads
      differently there is said to.
- [x] (2026-12-22: 0.37 points of word errors on the full-length calls) **The seed floor** for each measure, from A0's three seeds.
- [ ] (2026-12-22: the rule's rows are computed and in the account; the review is finished, its section 9; none is named until Frank says which) **The candidates,** by ADR 0017's table "What moves an arm on": each with the row that
      named it and the floor beside it; at most two for confirmation, in that section's order.
- [x] (2026-12-22: reported, nothing decided) **Each arm read by its own rule:** L3 (the amendment's item 2); L1, LG, LS and L2 with
      the limits ADR 0017 states for each comparison; M1; M2 against A1; T1.
- [x] (2026-12-22) **Stage 0:** S1, S2, S3 with ten units and with the roster and again on A0's
      checkpoint, S4, and S5, which is measured and decides nothing in this session (item 3).
- [x] (2026-12-22) **The probes:** text past a cut, text on noise and on calls without speech, short calls
      with words left empty, how many wrong units are on the roster.
- [x] (2026-12-22: in the account's first paragraphs) **Said beside every score:** it is a screen and one seed adopts nothing; the calls
      without speech and the short calls were picked, not sampled; the hash of the gold in
      force; word error rates from before 2026-12-18 are not comparable.
- [x] (2026-12-22, 14:33 Eastern: both buckets match the Pi) **The backup again once the scores are written** (Frank, 2026-12-22): the watch's backup
      runs before they exist.

## 4. Time, compute and cost

ADR 0017, "What is measured for a later reading of compute".

- [ ] (2026-12-22: measured, in the account and `telemetry.json`; `recipe_plan.py` not changed yet) **Minutes by step against the plan's estimate.** Most of stage 0's figures, a
      checkpoint archive's 7 minutes and the preflight's time were guesses: put the measured
      ones into `infra/aws/recipe_plan.py`.
- [x] (2026-12-22: by step, `secondary/telemetry.json`) **GPU use, memory and power by stage,** from `gpu.csv` and each run's clock lines.
- [x] (2026-12-22: 7.0 hours, about $13.0) **The cost,** and how close the session came to its cap.

## 5. The record

- [x] (2026-12-22: `docs/mcfrs-asr-3-2026-12-22.md`, and every count as data in `docs/results/mcfrs-asr-3.json`) **The account as a document** in `docs/`, with every number, failure and lesson, as the
      rehearsals and the first session have.
- [ ] **ADR 0015 and ADR 0017, "as run";** ADR 0016's questions this session answers (Q1, Q3,
      Q4).
- [x] (2026-12-22) **`docs/RESUME.md`** after `infra/status.sh`, and `~/code/papercuts.md`.
- [x] (2026-12-22: `1ff227d`) **`docs/eve-of-launch` merged to `main`** with the account, on Frank's approval.

## 6. Then

Each of these needs Frank's word; none is started by this list. **Frank, 2026-12-22: no model is
chosen and no further training starts until the complete results have been reviewed.** The
review was finished that evening (above); each item still needs his word.

- [ ] **Labeling update 12,** only after the session has ended. More than a day is waiting:
      a cap of 120 minutes (RESUME, "Labeling update 11").
- [ ] **Confirmation:** seeds 2 and 3 for at most two candidates, a launch of its own.
- [ ] **A session that transcribes the kept checkpoints,** for the learning curves (ADR 0017,
      "Amended 2026-12-21, night").
- [ ] **The test days' top-up,** before the final model and not sooner.
- [ ] **If S5 gains more than the floor:** an arm that trains with the encoder's windows.
- [ ] **Any checkpoint worth keeping is copied to `models/`** before `checkpoints/` goes cold
      (ADR 0013, "Which weights are kept").

## 7. Owed in code, each test first

- [ ] **The watch and the launch as tracked scripts with tests** (ADR 0017, "Amended
      2026-12-21, late"). Its wrap-up should run the backup as a step of its own, so that
      nothing else can stop before it.
- [ ] **After one session that reads clean:** whether the watch makes the stop on a
      discrepancy in `a0-s1` itself (the same amendment; Frank's to decide).
- [ ] **`infra/pi/backup.sh` copies the three parts and the context files.** Copied by hand on
      2026-12-22 before the launch, to `label/strata/mcfrs-asr-3/` and `label/context/` in the
      labels bucket: seven files, read back with the Pi's hashes.
- [ ] **`run_manifest.py` holds an arm to the right field:** evaluations to the plan's save steps,
      and the trainer's `save_steps` only for an arm that keeps every checkpoint; a run too short
      to log a rate is said to be unjudged without being a discrepancy.
- [ ] **The watch names the step a discrepancy belongs to,** and counts `a0-s1`'s apart.
- [ ] **A driver's cap can be moved while it runs** (a file it reads before each step), so that
      an extension is not a hand-over between two drivers.
- [ ] **The memory gate predicts training:** it ran one batch three times and read 3 GB under
      what `m2-s1` then needed. Batches of several shapes, and the allocator's reserve counted.
- [ ] **The driver pulls the samples once more before it ends the instance,** not after.
- [ ] **The launch refuses on battery; nothing watches for it afterwards.** The watch could say
      so, as it says everything else.
- [ ] **The scorer says what was added by hand this time:** substitutions, deletions and insertions
      apart, and how many transcripts are at the limit on new tokens, which can be one arm's whole
      result (L1: one call, 341 insertions). **Counted from the generated tokens** kept beside each
      transcript, not from the text on file: that count missed 9 loops in this session (the
      review's P1). `infra/aws/token_ceiling.py` counts that way since 2026-12-23 (branch
      `feat/limit-from-tokens`; run on this session's folders it finds the 9, and the 22 of
      `s3-roster` as before). The scorer does not print the count yet.
- [ ] **The driver's samples and logs reach the Pi by themselves,** so that the copy of
      section 1 is not a person's to remember.
