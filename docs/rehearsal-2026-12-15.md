# The second rehearsal, 2026-12-15 (run `mcfrs-asr-2`): the reference recipe on a 48 GB card

One hour's run, the day after the first rehearsal (`docs/rehearsal-2026-12-14.md`). It
tested what that day decided and built: the reference recipe, the `g6e.xlarge`, the kept
image on that card, and the scripts written since. Times are US Eastern.

- **Decisions live in ADR 0013,** "Decided 2026-12-14, after the rehearsal" (item 8 asks
  for this run) and "As run 2026-12-15".
- **The data** is on the Pi under `corpus/label/train-runs/mcfrs-asr-2/` and in the
  backup; both checkpoints are in the labels bucket under `checkpoints/mcfrs-asr-2/`.
  No transcript or audio is in this file.

## In short

- **Every step passed, with nothing repeated by hand:** the gates for the reference
  recipe, a baseline, and one reference arm, in 28 minutes from launch.
- **The kept image works on `g6e.xlarge`** (ADR 0012 decision 8 asked for this test).
- **The reference recipe needs this card:** its longest batch peaks at 27.5 GB.
- **The audio came from our own bucket in 33 seconds,** against 6 to 8 minutes through
  the Mac the day before.
- **The same starting model transcribed 17 of 49 calls differently on this card than on
  the L4 the day before.** Arms are only comparable within one card type.
- **The GPU was a third busy over the training stage.** A fifth of that stage was writing
  checkpoints nobody read; corrected 2026-12-16, see "GPU use".
- **Cost:** 35 minutes of one `g6e.xlarge`, about $1.10.

## Setup

| | |
|---|---|
| Machine | one `g6e.xlarge` (L40S, 46 GB), from the kept image `mcfrs-gpu-2026-12-13`, cap 90 minutes, zone us-east-1c |
| Commit | `8e29b8e` |
| Build | `rehearsal-2-fold-2026-12-04` (`--fold-day 2026-12-04`): 1,059 training calls, 3.85 hours; the other dev day trains |
| Scored | the 49 gold calls of 2026-12-04: 70 gold units, 40 fully heard calls, 896 words |
| Recipe | nothing frozen, float32 weights, rate 2e-5, batch 8, no accumulation, 300 steps, seed 1 |
| Driver | `infra/aws/train-run.sh` with a three-step plan, detached |

## Timeline

| Time | Event |
|---|---|
| 08:30 | launched; the driver starts |
| 08:32 | SSH answers (1.5 min) |
| 08:33 | the instance's own shutdown timer is set, by its first-boot script, for 10:03 |
| 08:32 to 08:41 | `setup-gpu.sh` from the image, 9.4 min |
| 08:41 to 08:43 | `setup-train.sh`, 1.7 min |
| 08:43 | audio from the bucket, 33 s; then the build alone from the Pi, 1 s |
| 08:44 to 08:49 | the three gates, 5.4 min; GATES OK |
| 08:49 to 08:52 | baseline: JOB OK, checkpoint kept |
| 08:52 to 08:58 | reference arm: 4.5 min training, 1.5 min transcribing; JOB OK, checkpoint kept |
| 08:58 to 09:05 | the driver ends the instance; AWS takes 6.5 minutes to finish shutting it down |
| 09:05 | driver's last line and notification: FINISHED |

## The gates, for the reference recipe

782,426,112 trainable parameters (nothing frozen), float32, batch 8.

| Gate | Result |
|---|---|
| A call's loss alone and inside a padded batch | pass |
| Longest batch through three optimizer steps | 21.6 GB after the first step, **27.5 GB peak**; limit 35.6 GB (four fifths of the card) |
| Ten calls learned by heart | 40 steps, loss 0.945 to 0.041 |

Memory grows after the first optimizer step, by 6 GB here. That is what the first
rehearsal's one-step gate missed when float32 ran out of memory at step 3.

## The two arms

One seed, one fold. Intervals are 95 %, from the scorer.

| Arm | Unit precision | Unit coverage | Word errors | Box area | Time |
|---|---|---|---|---|---|
| baseline (starting model) | 89.1 % (78.6 to 97.6), 41 of 46 | 58.6 % (44.4 to 71.0) | 20.1 % (16.5 to 24.1) | 17 of 34 | 7 of 26 |
| reference | 98.6 % (95.2 to 100), 69 of 70 | 98.6 % (95.2 to 100) | 9.2 % (6.7 to 11.6) | 25 of 34 | 21 of 26 |

- **Reference against baseline, paired by call:** unit precision +9.4 points (+0.7 to
  +20.6), unit coverage +40.0 (+27.1 to +54.4), word errors -10.9 (-14.8 to -7.3).
- **Dev loss:** 0.377, 0.291, 0.291, 0.274, 0.254, 0.255 at steps 50 to 300. It was
  still falling at step 250; the frozen arms of the first rehearsal were lowest at
  their midpoint. With nothing frozen a 150-step arm may be too short.
- **Weights:** every value outside the audio encoder changed; 70.8 % stay changed once
  rounded to bfloat16, as served.
- **Token limit:** 0 of 49 transcripts near it; the longest was 71 tokens.
- This is one seed on 49 calls. It shows the recipe runs and helps, not how it ranks.

## The same model, two cards

The two rehearsals' baselines are the same weights: both report 0.0 % of values
changed from the starting model. On the 49 calls both transcribed:

- **17 transcripts differ,** in 27 word spans;
- on this day the L4 baseline scored 93.8 % unit precision and 19.5 % word errors, the
  L40S baseline 89.1 % and 20.1 %.

The two runs differ in the card, the session and the weights' path to disk (float32
here, bfloat16 there, the same values). Which of these moves the transcripts was not
separated. **So:** arms are compared only against a baseline of the same session and
card type, as `score.py --days arms` already assumes; and the bake-off should transcribe
one checkpoint twice in one session, to learn how much two identical models differ
before reading any difference between arms.

## The image on the new card

ADR 0012 decision 8 kept the image to `g6.xlarge` "until another type is tested".

- **It boots and works:** SSH in 1.5 minutes; driver 620.70.10 sees an NVIDIA L40S with
  46,068 MiB; the engines' environments, models and builds are in place; all three
  steps ran on them.
- **Setup from it took 9.4 minutes,** as on the L4 (8 to 8.5). ADR 0012 already found
  why: a volume restored from a snapshot reads slowly the first time, so the GPU check
  that loads PyTorch takes most of it. A newer image would not change that; warming the
  volume is the open idea there.
- **The training environment is still not in the image** (1.7 minutes at each launch).
- **No new image was made.** The existing one serves both types. If one is made later it
  must first be shown to work on `g6.xlarge`, where labeling runs, before the old one
  goes (Frank, 2026-12-15), and `--own-image` would need a way to name which image.

## The scripts' first real run

| Built on | What | On the instance |
|---|---|---|
| 2026-12-14 | memory gate: three steps, limit a share of the card | found the growth after step one |
| 2026-12-15 | `apt-wait.sh` before the first package step | setup did not fail on the lock |
| 2026-12-15 | `--gates-only` asks only for freeze and weights | ran with no steps, seed or rate |
| 2026-12-15 | inputs copied once per instance | steps two and three copied nothing |
| 2026-12-15 | the clips in the raw bucket; `--audio-from-s3` | 33 s, then matched the Pi's listing |
| 2026-12-15 | `train-run.sh` | ran the plan, kept both checkpoints, ended the instance, notified |

## GPU use

Sampled every 5 seconds by the driver.

| Stage | GPU busy, median | Peak | Memory shown | Power, median |
|---|---|---|---|---|
| reference arm, training | 36 % | 100 % | 43.9 GB | 127 W |
| transcribing | 20 to 21 % | 22 % | 2.6 GB | about 80 W |

- **Corrected 2026-12-16: the data loading is not a single process.** This file first said
  so and proposed loader workers. The fine-tuning script starts four by default
  (`--num_workers`), and `train-job.sh` never changed that, so there is no such speed-up to
  try. What was measured stands: the 4 vCPUs were 24 to 25 % busy, about one core. Which
  work holds that core during a step is not known.
- **Checkpoints took about 45 of the arm's 222 seconds.** The step times in `train.log` stop
  for 5 to 13 seconds after each evaluation but the last, and the GPU reads 0 % there. Those
  five checkpoints were never used; since 2026-12-16 only the last step is saved
  (`infra/aws/train_qwen.py`), not yet run on a GPU. Steps ran at about 2 a second.
- **The 43.9 GB is PyTorch's reserve, not need;** the gate's 27.5 GB is the need. It is
  near the card's 46 GB all the same, so batch 8 stays until a larger one is measured.

## Lessons

1. **The shutdown timer appears about two minutes after launch,** when the first-boot
   script runs. "No scheduled shutdown" before that is not a fault; check again.
2. **AWS can take six minutes to finish ending a GPU instance.** The driver waits for
   it, so its last line comes that much after the work.
3. **Compare only within a card type and a session.**
4. **Measure two identical models before reading a difference between arms.**
5. **The bucket pull is worth it for the laptop it removes from the path,** more than
   for the minutes.
6. **A dropped connection can strand a labeling instance** (the same morning, run
   `mcfrs-asr-label-6`): `run-job.sh` runs its engines attached to the Mac's SSH
   session. The engines had finished; the transcripts were copied by hand and compared.
   Owed: that step runs detached and is polled, as `train-run.sh` does for training.

## Not done

Seeds, the other two folds, the departures (frozen, bfloat16, 5e-6, 150 steps), the
test days, the probes, the context-word baseline, the audio variants, the word-for-word
check of a zero-step checkpoint against the starting model in one session.
