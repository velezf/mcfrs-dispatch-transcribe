# The training rehearsal of 2026-12-14 (run `mcfrs-asr-1`)

The whole account of one day's run, in one place: what it was for, what ran, every
number it produced, what failed, what was learned and what was decided from it.
Times are US Eastern.

- **Decisions live in ADR 0013** (`docs/adr/0013-training-recipe-and-label-practice.md`):
  "As run 2026-12-14" and "Decided 2026-12-14, after the rehearsal". Where this
  report and the ADR disagree on a decision, the ADR wins.
- **The data lives on the Pi** under `corpus/label/train-runs/mcfrs-asr-1/`, one folder
  per arm, and in the backup; the checkpoints are in the labels bucket under
  `checkpoints/mcfrs-asr-1/`. No transcript or audio is in this file.

## In short

- **The path works end to end.** Setup from the kept image, the gates, training
  through Qwen's script, serving a checkpoint, scoring on the Pi and keeping the
  checkpoint in S3 all ran on a real GPU for the first time.
- **Training helps a great deal.** Every trained arm cut the starting model's word
  errors from 18.6 % to about 9 % and raised unit coverage from 67 % to 94 % or more,
  on both dev days, by far more than the interval.
- **The trained arms cannot be told apart.** Precision, rate and batch made no
  difference this run could see: one seed each, 85 calls.
- **Float32 did not fit the 22 GB card at batch 8,** although its memory gate had
  passed. The comparison was rerun at batch 4.
- **No arm was the recipe now taken as the reference:** all froze the audio encoder.
- **Cost:** 2 h 36 min of one `g6.xlarge`, about $2.10.

## What it was for

ADR 0013 decision 5: one short run that tests the path, not the model. Frank widened
it that morning ("rehearse what we plan to run in production"), so it ran
`infra/aws/train-job.sh` itself, with the three precision arms of "Changed
2026-12-14" as its experiment.

## Setup

| | |
|---|---|
| Machine | one `g6.xlarge` (L4, 22 GB usable), from the kept image of ADR 0012, cap 180 minutes |
| Commit | `f83fb13` |
| Starting model | qwen3-asr-p25-0.6B |
| Build | `rehearsal-2026-12-14`, default options |
| Training calls | 699 (43 gold, 656 checked silver), 2.54 hours, none over 60 s |
| Scored | 85 gold calls on the dev days 2026-12-04 (49) and 2026-12-09 (36): 125 gold units, 72 fully heard calls, 1,720 words |
| Not scored | the test days (2026-12-06, 2026-12-11) |
| Arm settings (Frank) | 300 steps, evaluation every 50, batch 8, seed 1, `--freeze audio`, `--keep-in-s3` |
| Scorer | `mcfrs_transcribe.score --days arms`, before matching, 2,000 resamples |

Left out of training by the build: 1,546 silvers whose checks failed, 1,080 silvers
on held-out days, 31 labels with the `[?]` marker, 6 marked unsure. Both leak counts
were 0.

## Timeline

| Time | Event |
|---|---|
| 11:38 | instance launched |
| 11:39 | first start refused: `--gates-only` with `--steps 1` also needs `--save-steps 1` (exit 2) |
| 11:41 | second start failed: `setup-gpu.sh` could not take the package lock held by Ubuntu's automatic update |
| 11:42 | third start, after the lock was free (25 s) |
| 12:04 | a second `g6.xlarge` launched beside it for labeling update 4 |
| 12:06 | bfloat16 gates pass (24 min, setup and the first audio copy included) |
| 12:12 | float32 gates pass |
| 12:23 | baseline arm done |
| 12:39 | `bf16-2e5` done, checkpoint kept |
| 12:45 | `fp32-2e5` fails at step 3 of 300: out of GPU memory |
| 12:45 to 13:19 | instance idle: nothing was watching the driver's end |
| 13:12 | labeling job done, its instance ended |
| 13:19 | restarted at batch 4 and 600 steps |
| 13:36 | `fp32-2e5-b4` done |
| 13:50 | `bf16-2e5-b4` done |
| 14:07 | `fp32-5e6-b4` done |
| 14:14 | instance terminated; arms scored on the Pi; `infra/aws/status.sh` says nothing alive |

## The gates

Run by `train-job.sh --gates-only` before the first arm of each precision, batch 8,
audio frozen (596,049,920 trainable parameters).

| Gate | bfloat16 | float32 |
|---|---|---|
| A call's loss alone and inside a padded batch | agree to 0.01; exactly the label tokens supervised | the same |
| Longest batch (8 calls of 22.9 to 26.9 s), peak memory | 14.6 GB | 18.2 GB |
| Ten calls learned by heart | 10 steps, loss 0.583 to 0.043, label tokens ranked first 85.0 % to 99.6 % | 20 steps, loss 0.584 to 0.041, 85.4 % to 99.2 % |

All passed. The padding fix of "Changed 2026-12-14" therefore holds on the real
model. The memory gate's pass in float32 was wrong in effect: see "What failed".

## The arms

Each is one seed, audio frozen. Intervals are 95 %, from the scorer.

| Arm | Weights | Rate | Batch | Steps | Unit precision | Unit coverage | Word errors | Box area | Time |
|---|---|---|---|---|---|---|---|---|---|
| baseline | starting model | 0 | 8 | 1 | 93.3 % (87.7 to 97.9), 84 of 90 | 67.2 % (58.0 to 75.8) | 18.6 % (15.7 to 21.7) | 31 of 66 | 16 of 50 |
| `bf16-2e5` | bfloat16 | 2e-5 | 8 | 300 | 98.3 % (95.8 to 100), 118 of 120 | 94.4 % (90.6 to 97.7) | 9.2 % (7.5 to 11.2) | 48 of 66 | 46 of 50 |
| `bf16-2e5-b4` | bfloat16 | 2e-5 | 4 | 600 | 97.5 % (94.4 to 100), 118 of 121 | 94.4 % (90.6 to 97.7) | 9.4 % (7.7 to 11.4) | 49 of 66 | 45 of 50 |
| `fp32-2e5-b4` | float32 | 2e-5 | 4 | 600 | 96.7 % (92.6 to 100), 119 of 123 | 95.2 % (90.9 to 99.0) | 9.0 % (7.5 to 10.7) | 51 of 66 | 43 of 50 |
| `fp32-5e6-b4` | float32 | 5e-6 | 4 | 600 | 100 % (100 to 100), 122 of 122 | 97.6 % (94.8 to 100) | 8.9 % (7.3 to 10.6) | 47 of 66 | 43 of 50 |
| `fp32-2e5` | float32 | 2e-5 | 8 | 300 | failed at step 3 | | | | |

No dev call is a no-speech call, so "text written on no-speech calls" could not be
measured (0 of 0).

**By day** (unit precision, unit coverage, word errors):

| Arm | 2026-12-04, 49 calls | 2026-12-09, 36 calls |
|---|---|---|
| baseline | 93.8 %, 64.3 %, 19.5 % | 92.9 %, 70.9 %, 17.6 % |
| `bf16-2e5` | 98.5 %, 95.7 %, 9.4 % | 98.1 %, 92.7 %, 9.1 % |
| `bf16-2e5-b4` | 97.1 %, 95.7 %, 9.5 % | 98.1 %, 92.7 %, 9.3 % |
| `fp32-2e5-b4` | 98.6 %, 97.1 %, 9.3 % | 94.4 %, 92.7 %, 8.7 % |
| `fp32-5e6-b4` | 100 %, 98.6 %, 9.5 % | 100 %, 96.4 %, 8.3 % |

**Against the baseline, in points, paired by call:**

| Arm | Unit precision | Unit coverage | Word errors |
|---|---|---|---|
| `bf16-2e5` | +5.0 (+1.3 to +9.9) | +27.2 (+19.2 to +36.0) | -9.4 (-12.1 to -6.7) |
| `bf16-2e5-b4` | +4.2 (+0.2 to +9.2) | +27.2 (+19.2 to +36.0) | -9.2 (-11.8 to -6.6) |
| `fp32-2e5-b4` | +3.4 (-1.6 to +9.3) | +28.0 (+18.9 to +38.0) | -9.6 (-12.5 to -7.0) |
| `fp32-5e6-b4` | +6.7 (+2.1 to +12.4) | +30.4 (+22.0 to +39.5) | -9.7 (-12.4 to -7.2) |

**Dev loss at each evaluation** (the baseline's, at its one step, was 0.788):

| Arm | 1/6 | 2/6 | 3/6 | 4/6 | 5/6 | end |
|---|---|---|---|---|---|---|
| `bf16-2e5` (every 50 steps) | 0.254 | 0.236 | **0.226** | 0.235 | 0.237 | 0.237 |
| `bf16-2e5-b4` (every 100) | 0.260 | 0.233 | **0.227** | 0.241 | 0.245 | 0.247 |
| `fp32-2e5-b4` (every 100) | 0.301 | 0.286 | **0.252** | 0.269 | 0.264 | 0.280 |
| `fp32-5e6-b4` (every 100) | 0.256 | 0.237 | **0.224** | 0.241 | 0.251 | 0.268 |

**How far the weights moved** (`weight_movement.py`, checkpoint against the starting
model; the audio encoder 0.0 % in every arm, as frozen):

| Arm | Values changed | Still changed once rounded to bfloat16, as served |
|---|---|---|
| `bf16-2e5` | 14.0 %, only weights under 0.01 in size | the same |
| `bf16-2e5-b4` | 12.7 %, only weights under 0.01 | the same |
| `fp32-2e5-b4` | 100 % | 76.7 % |
| `fp32-5e6-b4` | 99.7 % | 48.7 % |

**Token limit:** no transcript of any arm came within 8 tokens of the 512-token limit
(0 of 85 in each; the longest was 76).

## What the numbers say, and do not

- **Training works, on both days.** Word errors fall by 9.2 to 9.7 points and unit
  coverage rises by 27 to 30; the narrowest interval on word errors is 6.6 to 11.8.
- **The arms are not separated.** Their word error rates lie within 0.5 points with
  intervals that overlap almost entirely, and the precision differences rest on 0 to
  4 wrong units.
- **`fp32-5e6-b4` made no unit error in 122.** That is one seed. ADR 0013 decision 1
  asks about 300 decisions with no error before anything is said about 99 %.
- **Rounding is real and not shown to matter.** In bfloat16 an eighth of the weights
  moved, picked by their size; in float32 all did. The scores are the same.
- **Dev loss was lowest halfway in every arm** and rose after, most in float32 at
  2e-5. The step count for the next comparison should include half of what was run.
- **Part of the gain is house style.** Most training labels are checked silver from
  the same merge the dev gold was corrected from, and the scorer rewards the style.
- **The gain is over a baseline served the same way** (the starting model saved and
  served as a checkpoint in the same session, 512 new tokens), not over the stored
  engine transcripts.

## What failed, and why

| What | Cause | Cost | State |
|---|---|---|---|
| First start, exit 2 | `--gates-only` checks a whole arm's options; `--steps 1` needs `--save-steps 1` | 1 min | owed: gates ask only for what they use |
| Second start, setup failed | Ubuntu's automatic update held the package lock in the first minutes after boot | 2 min | owed: setup scripts wait for the lock |
| `fp32-2e5` out of memory at step 3 | 18.9 GB held, 1.7 GB more asked for, 22 GB card; the gate measured one step at 18.2 GB under a 21 GB limit. Why step 3 needed more was not found | the arm, and the batch-8 comparison | fixed the same day: three steps, limit four fifths of the card |
| 35 minutes idle after that failure | the driver ended and nothing told anyone | about $0.45 | owed: the driver notifies when it stops |
| The labeling job printed "STILL ALIVE", exit 3 | `bakeoff.aws terminate` exits non-zero while any other project instance is alive | none; `status.sh` showed its instance ended | known since 2026-12-04 |

## Time, GPU use and cost

- **Setup from the kept image:** 8.5 minutes for `setup-gpu.sh`, about 1 for
  `setup-train.sh`.
- **The audio copy:** 6 to 8 minutes for 670 MB, Pi to Mac to instance at about
  2 MB/s, repeated for every arm.
- **Training:** 249 s for 300 steps at batch 8 in bfloat16 (about 83 s per 100
  steps, six evaluations included); 252 s for 600 steps at batch 4 in bfloat16;
  414 to 416 s in float32.
- **A whole arm:** 14 to 18 minutes, of which training is 4 to 7.
- **GPU while training:** median 59 to 87 % busy, 53 to 58 W. CPU about 22 % of 4
  vCPUs. `nvidia-smi` showed 20 to 21 GB in every arm, batch 4 included, because
  PyTorch keeps freed memory: it is not a measure of need.
- **GPU while transcribing:** 2.4 GB, about a quarter busy.
- **Cost:** the rehearsal instance ran 2 h 36 min, about $2.10; the labeling
  instance 68 minutes, about $0.90, both at $0.805 an hour (ADR 0007's table; not
  read from a bill).
- **A cheaper machine:** no for training at batch 8, which does not fit 16 GB; yes
  in principle for serving and labeling.

## How the run was kept safe

- One detached process on the Mac ran the sequence, one `train-job.sh` call per
  step, so each finished step was on the Pi and verified before the next began.
- Before each step it compared the time left before the cap with the last arm's
  duration, and would skip an arm rather than let the cap cut it.
- GPU and CPU use were sampled on the instance and copied to the Mac every minute.
- The instance had its own shutdown timer from launch, whatever the Mac did.
- All of that was written by hand that morning and is not tracked. It still needs
  the Mac awake and online, since the data passes through it.

## The labeling update beside it

- Frank asked for the engines to run on a second machine, leaving the rehearsal's
  GPU alone. `bakeoff.aws launch --second` was added for it, test first: one more
  instance of a type, never a third, only when asked.
- Another machine type would not have served: transcript folders carry the type, so
  `--resume` on another type would transcribe every call again.
- The archive only reached midnight; its unit was run by hand first. No recording
  was missing from the archive afterwards.
- Result: the label corpus ends 2026-12-14 12:00 with 3,865 long and 3,500 short
  clips, every engine's transcript for each. The 351 new long calls were merged
  as a batch that evening (351 written, none failed), and a backup followed.

## Not done in this run

- The word-for-word comparison of the zero-step checkpoint with the starting
  model's stored transcripts (decision 5): the baseline arm was scored instead.
- The audio encoder's checksum under `--freeze audio`: `weight_movement.py` reports
  0.0 % of its values changed, the same fact by another route.
- Seeds, folds, the test days.
- Nothing frozen; batch 8 in float32.
- The three probes, the context-word baseline, the audio variants.

## Lessons

1. **A gate that measures one step is not the worst case.** Give it room and more
   than one step. Done.
2. **Memory should never pick the recipe.** Training moves to a 48 GB card. Done in
   the launcher and the policy; not yet launched.
3. **A run needs something that tells a person it stopped,** not only something
   that keeps it safe. Owed.
4. **The fixed costs dwarf the training.** Copy the audio once per instance, then
   pull it from our own bucket in the region. Owed.
5. **Wait for the package lock after boot.** Owed.
6. **A step's command line should ask only for what the step uses.** Owed.
7. **`nvidia-smi` memory is not need;** the gate's peak is.
8. **Update the archive before selecting,** when today's calls are wanted.
9. **With two machines up, only `infra/status.sh` says what is alive.**
10. **One seed on 85 calls ranks nothing.** It shows that training helps and that
    the path works, which is what a rehearsal is for.
11. **A persistent volume for the dataset was considered and not chosen** (ADR 0013,
    "Time and memory", has the reasons).

## What was decided from it

In ADR 0013, "Decided 2026-12-14, after the rehearsal" (Frank):

- the reference recipe is Qwen's with nothing frozen and float32 weights;
- any departure must win a bake-off: three seeds, every fold, paired intervals, a
  tie keeps the reference, everything kept;
- bfloat16 is an arm of the first bake-off, not the default;
- batch and step count are swept, starting at batch 8 with 150 beside 300 steps;
- training runs on `g6e.xlarge`, and its first hour is a rehearsal again.

## Where everything is

| What | Where |
|---|---|
| Each arm's transcripts, logs, `trainer_state.json`, `weights.json`, `ceiling.txt`, `arm.txt`, versions | the Pi, `corpus/label/train-runs/mcfrs-asr-1/<arm>/` |
| The gates' numbers | the Pi, `.../gates-bf16/gates.json`, `.../gates-fp32/gates.json` |
| The failed arm's logs | the Pi, `.../fp32-2e5.failed/` |
| The build | the Pi, `corpus/label/datasets/rehearsal-2026-12-14/` |
| Last checkpoints of the four trained arms | the labels bucket, `checkpoints/mcfrs-asr-1/<arm>/` (1.58 GB each in bfloat16, 3.15 GB in float32) |
| The run's timeline, GPU and CPU samples, driver scripts | the Mac, `corpus/rehearsal-mcfrs-asr-1/` (ignored by git, not backed up) |
| To score again | on the Pi, `mcfrs_transcribe.score --days arms` over the arm folders |
