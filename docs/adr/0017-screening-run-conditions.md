# ADR 0017 — `mcfrs-asr-3` runs as an exploratory screen, under conditions set before the launch

Status: ACCEPTED 2026-12-21 (Frank). Amends ADR 0015 section 4 (the protocol of `mcfrs-asr-3`)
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

4. **Every launch still needs Frank's word,** with its cap and its estimate. This ADR approves
   none.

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

- **Size:** 40 steps, about 330 minutes and $10.20 at $1.861 an hour; at the cap of 420
  minutes, $13.03. If the session runs long the driver skips from the end of the plan, where M2
  is.
- **A result of this session is reported,** not adopted: in three parts, with the reading
  without the 17 calls beside it, and with the manifest of what was run.
- **No labeling update may run on the Pi while the session does.** Each step compares the
  instance's audio with the Pi's, and `bakeoff select` changes the Pi's.
- **The preflight costs every gate step its time,** which is not measured yet: the two tests
  have not run on a GPU.
- **The test days stay as they are** until the final model: their top-up is still owed then.
- **M1 and M2 are read as trained with full attention.** If S5 gains more than the floor, a
  later round owes the arm that trains with the windows.

## Open

- **Whether a gold-only arm at 300 steps joins this session** (Claude's recommendation: yes,
  about 12 minutes and $0.37; it needs a step count the plan can state apart from passes).
  Silver-only is left for a later round.
- **When the session is launched.** Frank's standing preference is a morning launch.
- **The reading rule for L3 and the rule for more seeds** (amendment, items 2 and 12) were
  written by Claude to Frank's conditions; they stand unless he changes them before the launch.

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
  1,028 tests, OK, 3 skipped (they need torch); `uv run pytest -q` 307 passed.
