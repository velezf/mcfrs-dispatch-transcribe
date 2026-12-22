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

- [ ] **The preflight and the reference gate:** the launcher's two tests ran on a GPU for the
      first time, and the padding check for the first time since its fix (ADR 0016, Q1).
- [ ] **Each trained step's schedule** (`job_checks.py schedule`), `a0-s1` first, and the
      manifest's discrepancies. One in `a0-s1` voids every comparison until it is explained.
- [ ] **B0's pair,** and whether `b0-plain` and `a0-s1-again` are the same bytes as the runs
      they repeat (ADR 0016, Q4); `b0-saved` if they are not.
- [ ] **What only a GPU could show** (RESUME, "The launcher fixes have not run on a GPU"): the
      attention path each run logged, the window length the server prints when it loads, the
      loss at accumulation 1 and 2 (A1; ADR 0016, Q3), memory with the projector training,
      M2's gate at nine tenths of the card.

## 3. The scores

- [ ] **Every run of the dev calls in one invocation,** `a0-s1` named first: the command is
      the last comment of the session's `plan.txt`. No test call is read or scored.
- [ ] **In the three parts** (ADR 0015, "Amended 2026-12-21", item 10;
      `corpus/label/strata/mcfrs-asr-3/`), the ranking measure on the full-length calls with
      speech.
- [ ] **Again without the 17 calls** of that amendment's item 11, and any finding that reads
      differently there is said to.
- [ ] **The seed floor** for each measure, from A0's three seeds.
- [ ] **The candidates,** by ADR 0017's table "What moves an arm on": each with the row that
      named it and the floor beside it; at most two for confirmation, in that section's order.
- [ ] **Each arm read by its own rule:** L3 (the amendment's item 2); L1, LG, LS and L2 with
      the limits ADR 0017 states for each comparison; M1; M2 against A1; T1.
- [ ] **Stage 0:** S1, S2, S3 with ten units and with the roster and again on A0's
      checkpoint, S4, and S5, which is measured and decides nothing in this session (item 3).
- [ ] **The probes:** text past a cut, text on noise and on calls without speech, short calls
      with words left empty, how many wrong units are on the roster.
- [ ] **Said beside every score:** it is a screen and one seed adopts nothing; the calls
      without speech and the short calls were picked, not sampled; the hash of the gold in
      force; word error rates from before 2026-12-18 are not comparable.
- [ ] **The backup again once the scores are written** (Frank, 2026-12-22): the watch's backup
      runs before they exist.

## 4. Time, compute and cost

ADR 0017, "What is measured for a later reading of compute".

- [ ] **Minutes by step against the plan's estimate.** Most of stage 0's figures, a
      checkpoint archive's 7 minutes and the preflight's time were guesses: put the measured
      ones into `infra/aws/recipe_plan.py`.
- [ ] **GPU use, memory and power by stage,** from `gpu.csv` and each run's clock lines.
- [ ] **The cost,** and how close the session came to its cap.

## 5. The record

- [ ] **The account as a document** in `docs/`, with every number, failure and lesson, as the
      rehearsals and the first session have.
- [ ] **ADR 0015 and ADR 0017, "as run";** ADR 0016's questions this session answers (Q1, Q3,
      Q4).
- [ ] **`docs/RESUME.md`** after `infra/status.sh`, and `~/code/papercuts.md`.
- [ ] **`docs/eve-of-launch` merged to `main`** with the account, on Frank's approval.

## 6. Then

Each of these needs Frank's word; none is started by this list.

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
- [ ] **The driver's samples and logs reach the Pi by themselves,** so that the copy of
      section 1 is not a person's to remember.
