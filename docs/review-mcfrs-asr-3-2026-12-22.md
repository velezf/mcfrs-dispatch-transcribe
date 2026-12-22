# Independent scientific review of experiment `mcfrs-asr-3`

Reviewer: Claude (Fable 5.2), in a session opened for this review on 2026-12-22, 14:41 to about 15:35 US Eastern.
Status: a review, not a decision. It adopts nothing, names no model for use and proposes no launch without Frank's word.

## How this review was made

- **Read-only.** No tracked file, label, transcript, build, checkpoint or bucket object was changed. Nothing was launched on AWS, nothing was trained, no GPU was used. The Pi's checkout was left at `b78589c`.
- **Dev days only.** Every number here is from the four dev days (2026-12-04, -09, -15, -18). My extraction script takes its calls from the scorer's own `_gold` with the dev days and stops if a day is a test day; the one count made on training lines stops if a line is on a held-out day. No test call was opened, transcribed or scored.
- **Order of reading.** The design first (ADRs 0009, 0013, 0014, 0015 section 4 and its amendment, 0016, 0017; `plan.txt`; the manifests; `infra/aws/train_qwen.py`), then the session's logs, then the scorer's raw JSON and each run's `trainer_state.json`. My own per-call table and statistics were fixed and saved before I opened `docs/mcfrs-asr-3-2026-12-22.md`. Section 3.6 says where the two agree and differ. One exception: the request arrived with a screenshot of that account's headline table, so its headline numbers were seen first.
- **What "my per-call table" is.** A script run on the Pi (`.venv/bin/python`, the repository's own `score.score_call`, `wer.normalize` and `wer.align`) wrote, for each of the 281 dev gold calls and each of the 26 scored systems, counts only: substitutions, deletions, insertions, units, box area, time, a category code for every reference token, and the number of tokens the model generated. No transcript or label text left the Pi. It was taken at 14:51 Eastern at gold hash `f5c8c253…e17a36a`, the hash the scorer's reports carry, and it reproduces the scorer's word errors and unit counts exactly for all 26 systems.
- **Statistics** were computed on the Mac from that table with the standard library: paired bootstrap over calls within shift day (10,000 resamples), over repeated-dispatch clusters, and over day-by-hour blocks; sign-flip permutation tests on per-call error differences; exact McNemar tests for paired yes/no fields; a variance decomposition of the three reference seeds.
- **Evidence classes** used below: **Demonstrated** (holds on these data beyond chance and seed noise, with no known confound that could produce it), **Supported but preliminary** (the data point that way; one seed, one dev set or a known confound remains), **Inconclusive**, **Contradicted**, **Untested hypothesis**.
- **Primary and exploratory.** The primary analysis is the session's pre-stated one: the plan's scoring command, read on the 225 full-length calls with speech, against `a0-s1`. Everything I add (the comparison with the three-seed mean, token categories, generated-token counts, the limit-call exclusions, the cut probe read against a system's own transcript) is exploratory and is marked so.

## 1. Executive summary: the ten findings that matter most

1. **The experiment is interpretable, and its headline holds.** One commit, one card, one session; identical runs are identical bytes (I re-ran the `diff`); my recomputation matches the scorer everywhere. The reference recipe cuts word errors on full-length speech from 24.72 % (1,201 of 4,858) for untrained qwen3-asr-p25-0.6B to 7.74 to 8.11 % (376 to 394), on each of the four dev days. *Demonstrated.*
2. **No arm is better than the reference, and the screen's two "numbers" signals are what chance produces.** Six arms sit within ±0.35 points of `a0-s1`. L3's and A1's gains in times right (+6 and +7 calls of 146) have exact paired p-values of 0.15 and 0.04 before any correction; the rule's seed floor for that measure is one call, while two runs of the same recipe differ by about ±6 calls by chance, and with eight arms about one false signal is expected. *Demonstrated* for "no arm better"; the numbers signals are *Inconclusive*.
3. **The starting model does not matter after local fine-tuning.** M1, from stock Qwen/Qwen3-ASR-0.6B, ends at the same 394 word errors as `a0-s1` (difference 0.00 points, 95 % interval −0.63 to +0.62), with equal units, box areas and times, though untrained it is 11.05 points behind qwen3-asr-p25-0.6B. Its training loss matches the reference's by optimizer step 30. *Supported but preliminary* (one seed).
4. **Human-corrected training labels add nothing measurable on top of the checked silver; the silver adds a great deal on top of the gold.** LS (no gold) is +0.29 points (−0.63 to +1.33), and the whole of that is one decoding loop on one call. LG (gold alone, same steps) is +4.82 points (+3.78 to +5.90). The reference these are scored against leans toward the drafts the silver is made of (finding 8), so the first is *Inconclusive* as an equivalence and the second *Supported* in size.
5. **Ten times the optimization on the same gold changes nothing in word errors.** L1 (30 steps) and LG (300 steps) read 12.88 % and 12.82 % (618 and 615 of 4,798) once the calls on which a trained arm looped are set aside for both; L1's own loop is one of them and carries 359 of its 992 errors. What changes is where the errors are: LG is better on words its 230 lines contain and much worse on words they lack (50.8 % against 38.3 % wrong), while its dev loss rises from 0.33 to 0.51. *Supported but preliminary.*
6. **Fine-tuning makes the model worse on words it never saw in training.** On the 156 reference tokens absent from the training labels, the reference's three seeds are wrong 57.3 % of the time, untrained qwen3-asr-p25-0.6B 45.5 % (difference +11.8 points, 95 % interval +5.3 to +18.1, p = 0.0007); M1 shows the same against its own start (+10.3, p = 0.0003). Rare and unseen words are 9 % of the tokens and 49 % of the reference's remaining substitutions and deletions. Aggregate word error rate hides it. *Demonstrated* on dev.
7. **Fine-tuning turns detectable unit errors into undetectable ones.** Untrained, 3 of 28 wrong units are on the roster; for the three reference seeds 8 of 11, 14 of 19 and 10 of 11 are. Wrong units fall, roster-valid wrong units rise from 3 to 8, 14 and 10, and those are the ones every later check passes. *Supported but preliminary* (small counts).
8. **The reference is mostly the draft.** 118 of the 225 full-length dev golds are the merged draft unchanged, and 3.4 % of words (187 of 5,564) differ between draft and gold overall. Arms trained on such drafts make 0.56 to 0.69 times as many word errors on the unchanged-draft calls as on the edited ones; the two gold-only arms 0.81 and 0.85; the untrained models 0.74 to 0.87. Every level, and every silver-against-gold comparison, is conditional on that. *Demonstrated* as a fact about the reference; its effect on rankings is an *Untested hypothesis* with one indication.
9. **The count of transcripts at the token limit in the record is too low.** It reads the text after the library has collapsed repetition, which ADR 0015 (R9) had warned of. The raw token lists show eight more runs to 512 tokens, in six trained steps (`a0-s2`, `l2-s1` three times, `ls-s1`, `lg-s1`, `t1-s1`, `a1-s1`): periodic loops of digits and punctuation, written with high confidence, about 15 seconds each. No untrained system without context has one. The eleven trained arms loop on 9 of 3,091 transcriptions, about one in 340. *Demonstrated.*
10. **Training compute is not the constraint, so "compute multipliers" are the wrong lens here.** All eleven models together took 30.8 minutes of training (82 Wh) in a 7-hour session; one 300-step model is 2.6 minutes and 7 Wh. More steps (T1), a domain-adapted start (M1 against A0) and human labels (LS against A0) each bought nothing measurable. What limits the result is which words the labels contain and what the reference can be trusted to show.

Two smaller results change how existing numbers should be read: the one call "without speech" on which every trained arm writes text is very probably mislabeled (all three labeling engines and every model wrote 21 or 22 words there), and the cut probe's "wrote past the cut" count (17 against 7) is an artifact of measuring against the gold (against each system's own full transcript it is 14 against 13).

## 2. Experimental integrity assessment

**Overall: scientifically interpretable as the exploratory screen it was declared to be.** Nothing found is invalidating. Three issues are material: the reference's lean toward its drafts, the undercounted limit events, and a seed floor that is too small for count measures. All three are recoverable without retraining.

| # | Area | What I checked | Finding | Class |
|---|---|---|---|---|
| 1 | Train, dev and test independence | Builds' `stats.json`; my own nearest-text search of every dev call against the 2,120 training texts | Split by shift day. No training text equals a dev text (time and capitals apart). 2 of 225 dev calls have a training text at 0.9 similarity or more, 17 at 0.8 or more. Audio duplicates are dropped by hash in the build. The test days were not touched by the session or by this review | Sound |
| 2 | What the dev days are a sample of | Calls by shift hour | 140 of 225 full-length dev calls fall in six shift hours (the first three of each half-shift); the reference reads 7.36 % there and 8.82 % in the other hours. Four days, one annotator. Dev days are interleaved with training days, so crews and ongoing incidents are shared | Minor limitation (levels run about half a point optimistic; differences between arms are little affected) |
| 3 | Repeated dispatches inside dev | Same day, within 20 minutes, token overlap 0.6 or more | 1 pair among 225 calls. Resampling clusters instead of calls changes no interval | Sound |
| 4 | Configuration of each arm | Manifest, `arm.txt`, `trainer_state.json`, logged rates | Every trained run has the plan's start, build, steps, batch, accumulation, seed and schedule (2 % warmup, linear to zero from 2e-5). M1 and `a0-s1` report the same operation count, so they saw the same batches | Sound |
| 5 | The manifest's five discrepancies | `infra/aws/train_qwen.py:374-376` | The launcher sets `save_steps` to the step count unless an arm keeps its checkpoints; the tool compares that field with the plan's evaluation interval. Four of the five are that, the fifth a one-step run with no logged rate. None is a departure | Operational only |
| 6 | Arms that saved mid-run against arms that did not | Code | Seven arms wrote the model at every evaluation, four only at the end. Saving the model alone uses no random numbers, so the trajectory should be the same. No pair of runs tests it | Minor limitation (untested assumption) |
| 7 | Seeds and reproducibility | ADR 0015 F21; identity checks | A seed sets the order of the data only (read in the code by the earlier review; not re-verified here). One checkpoint served twice gives the same bytes. Two trainings with one seed were never compared, so run-to-run training noise is not separated from data order | Minor limitation |
| 8 | Effective batch and accumulation | A1's log | A1's first logged loss is 0.569 against 0.559 to 0.575 for the reference's seeds: the trainer divides the loss as intended. A1's two half-batches are padded apart, so it is not the same arithmetic as A0, only the same lines per step | Sound |
| 9 | Optimizer exposure | Plan and logs | Arms at equal passes differ in steps (L2 390, L3 336, T1 660, L1 30), each with its own schedule. L2 and L3 therefore differ from A0 in steps as well as data, as the ADRs say | By design; stated with each comparison |
| 10 | Checkpoint selection | Launcher | Always the last step. Dev loss is logged and never used to choose. The recipe itself (300 steps, 2e-5) was settled on earlier runs scored on two of these dev days | Sound; minor adaptive risk |
| 11 | Decoding and scoring | Server entries, scorer, my recomputation | One server, greedy, English forced (but S4), 512 new tokens, bfloat16, for every system; one scoring invocation; my totals equal the scorer's for 26 systems | Sound |
| 12 | Transcripts at the token limit | `infra/aws/token_ceiling.py:38` against the raw token lists | The count tokenizes the tidied text. The library collapses loops before the text is written (`bakeoff/serve.py:32`; ADR 0015 R9: "Count them"). Eight limit events in six trained steps are missing from the record | **Material, recoverable** (the token lists are kept) |
| 13 | Missing or failed evaluations | Folders, counts | 281 of 281 transcripts for every scored system. `m2-s1` failed in training; the model-size question has no trained answer | Material for that one question |
| 14 | M2's failure | `m2-s1.failed/train.log`, `gates-m2/gates.json`, `infra/aws/rehearsal_gates.py:217-242` | Out of memory in the backward pass of the third optimizer step: 41.63 GiB allocated, 754 MiB more asked, on 44.44 GiB. The gate had read 39.31 GiB at the peak of three steps on one repeated batch of four, without accumulation, against a limit raised for this arm from four fifths to nine tenths of the card. On 2026-12-14 an arm had already failed at its third step after its gate passed; the spare fifth was the guard, and it was waived. Cause of the extra 3 GiB not established | Operational; foreseeable |
| 15 | Memory in the 0.6B arms | GPU samples | `nvidia-smi` shows up to 44,367 MiB held during 0.6B training where the gate reads 29.3 GiB allocated. No arm failed. Allocator reserve or need: not established | Operational |
| 16 | The runtime extension | `extend.sh`, `extend.log`, `state.log` | The first driver was ended during stage 0's last probe and a second ran the rest under a later cap, on Frank's word at 08:57. Same instance, same commit, no step restarted; every step's results were compared by hash on both sides. The instance ended about 421 minutes after launch, one minute past the first cap | Operational only |
| 17 | The Mac, the network, the disk | Logs, `vmstat` | Network lost 09:46 to 09:54 (a probe waited and passed). Hashing `lg-s1`'s checkpoints read at about 4.7 MB/s with a quarter of the CPU waiting on the disk, against 128 MB/s for `a0-s1`: the volume was throttled. Durations are affected; no result is | Operational only |
| 18 | The reference and its drafts | Label histories | 118 of 225 full-length golds equal their last draft; 3.4 % of words differ overall. On fully heard calls (99 unchanged, 90 edited, limit calls set aside), silver-trained arms' word error rate on the unchanged-draft calls is 0.56 to 0.69 of their rate on the edited ones; for the two gold-only arms the ratio is 0.81 and 0.85, for the untrained models 0.74 to 0.87 (A0 against LG: ratio of ratios 0.77, 95 % interval 0.63 to 0.93) | **Material, not recoverable from these data** (needs references made another way) |
| 19 | Where drafts came from | Label records | 1,711 of the 1,890 silver training lines carry two or more silver revisions; one `model` value covers 1,889 of them, so the record does not say how a revision was drafted. On the dev side, 17 calls are listed as corrected from a draft made another way than the plain merge; 16 more (2026-12-04 and -09) were corrected from a draft that differs from the first merge, by a route the record does not name | **Material for any publication**, recoverable by recording the route |
| 20 | The calls without speech | Per-call readings | All 11 trained arms, the untrained models and all three labeling engines write 21 or 22 words on the same one of the 12 calls. That gold is very probably wrong | Minor; one call to hear again |
| 21 | The seed floor of the screening rule | Paired tests | Defined as the most three seeds differ. For times right that is one call, while pairs of seeds disagree on 9 to 13 individual calls. The floor is far below the noise for count measures | **Material for the list of candidates**, recoverable (section 5) |
| 22 | One seed as the baseline | Seeds on each part | On short speech `a0-s1` is the best of its three seeds by 8 and 11 errors of 304 words. Read against it, every arm looks worse there | Material for short-speech readings; recoverable by reading against the three-seed mean |
| 23 | The cut probe's measure | `bakeoff/probes.py:337-395`, per-call re-reading | "Past the cut" is read against the gold, so a system that transcribes the end of a call correctly reads as reaching further. Against its own full transcript the trained model is no different from the untrained one | Minor; the published count should not be read as a regression |
| 24 | Training seconds in the record | Clock lines | The manifest's and the account's "training seconds" include checkpoint saving for the seven arms that kept checkpoints (`a0-s1`: 208 s, of which 159 s is training). A1, which saved once, looks faster than A0 there and is 12 % slower per step | Minor; recoverable from the clock lines |

## 3. Complete quantitative results matrix

Word errors are counted on fully heard calls only (the scorer's rule): 192 of the 225 full-length calls (4,858 reference words), 35 of the 44 short calls (304 words). Units, box areas and times are counted on every call that has one. Each percentage carries its counts. "A0 mean" is the mean of the three seeds, call by call.

### 3.1 Full-length calls with speech (225): the part the ranking measure is read on

**Words** (primary: the first two columns; the rest exploratory)

| System | Word errors / words | WER | Subst. | Del. | Ins. | Sub / del / ins rate | WER, digits split | Transcripts exactly right | At the 512-token limit (generated tokens) |
|---|---|---|---|---|---|---|---|---|---|
| A0 seed 1 (reference) | 394 / 4858 | 8.11 % | 270 | 62 | 62 | 5.6 % / 1.3 % / 1.3 % | 6.01 % | 35/192 (18.2 %) | 0 |
| A0 seed 2 | 376 / 4858 | 7.74 % | 253 | 54 | 69 | 5.2 % / 1.1 % / 1.4 % | 5.80 % | 43/192 (22.4 %) | 0 |
| A0 seed 3 | 385 / 4858 | 7.93 % | 260 | 69 | 56 | 5.4 % / 1.4 % / 1.2 % | 6.00 % | 33/192 (17.2 %) | 0 |
| M1 from stock Qwen/Qwen3-ASR-0.6B | 394 / 4858 | 8.11 % | 275 | 68 | 51 | 5.7 % / 1.4 % / 1.0 % | 6.06 % | 38/192 (19.8 %) | 0 |
| T1 660 steps | 390 / 4858 | 8.03 % | 261 | 82 | 47 | 5.4 % / 1.7 % / 1.0 % | 6.07 % | 38/192 (19.8 %) | 0 |
| A1 batch 4 x accumulation 2 | 385 / 4858 | 7.93 % | 262 | 63 | 60 | 5.4 % / 1.3 % / 1.2 % | 5.97 % | 38/192 (19.8 %) | 1 |
| L3 with short empties | 377 / 4858 | 7.76 % | 254 | 71 | 52 | 5.2 % / 1.5 % / 1.1 % | 5.85 % | 39/192 (20.3 %) | 0 |
| L2 every draft + gold | 395 / 4858 | 8.13 % | 254 | 97 | 44 | 5.2 % / 2.0 % / 0.9 % | 6.15 % | 44/192 (22.9 %) | 2 |
| LS checked silver alone | 408 / 4858 | 8.40 % | 271 | 89 | 48 | 5.6 % / 1.8 % / 1.0 % | 6.39 % | 37/192 (19.3 %) | 1 |
| LG gold alone, 300 steps | 628 / 4858 | 12.93 % | 457 | 98 | 73 | 9.4 % / 2.0 % / 1.5 % | 9.82 % | 10/192 (5.2 %) | 0 |
| L1 gold alone, 30 steps | 992 / 4858 | 20.42 % | 454 | 112 | 426 | 9.3 % / 2.3 % / 8.8 % | 15.15 % | 19/192 (9.9 %) | 1 |
| B0 qwen3-asr-p25-0.6B untrained | 1201 / 4858 | 24.72 % | 877 | 130 | 194 | 18.1 % / 2.7 % / 4.0 % | 18.58 % | 4/192 (2.1 %) | 0 |
| S1 Qwen/Qwen3-ASR-0.6B untrained | 1738 / 4858 | 35.78 % | 1243 | 337 | 158 | 25.6 % / 6.9 % / 3.3 % | 24.72 % | 0/192 (0.0 %) | 0 |
| S2 Qwen/Qwen3-ASR-1.7B untrained | 1392 / 4858 | 28.65 % | 983 | 301 | 108 | 20.2 % / 6.2 % / 2.2 % | 19.69 % | 2/192 (1.0 %) | 0 |
| S3 B0 + ten context units | 1197 / 4858 | 24.64 % | 873 | 132 | 192 | 18.0 % / 2.7 % / 4.0 % | 18.63 % | 3/192 (1.6 %) | 0 |
| S4 B0, language not forced | 1219 / 4858 | 25.09 % | 888 | 127 | 204 | 18.3 % / 2.6 % / 4.2 % | 18.81 % | 3/192 (1.6 %) | 0 |
| S5 S1 with encoder windows | 1730 / 4858 | 35.61 % | 1269 | 292 | 169 | 26.1 % / 6.0 % / 3.5 % | 24.93 % | 0/192 (0.0 %) | 0 |
| S5 S2 with encoder windows | 1395 / 4858 | 28.72 % | 995 | 297 | 103 | 20.5 % / 6.1 % / 2.1 % | 19.62 % | 3/192 (1.6 %) | 0 |
| S3 control: B0 + whole roster | 1538 / 4858 | 31.66 % | 859 | 130 | 549 | 17.7 % / 2.7 % / 11.3 % | 28.18 % | 5/192 (2.6 %) | 5 |
| S3 on A0: ten context units | 974 / 4858 | 20.05 % | 434 | 98 | 442 | 8.9 % / 2.0 % / 9.1 % | 19.86 % | 28/192 (14.6 %) | 1 |

**Structured fields** (the scorer's own counts; "unit set exactly right" and "every scored field right" are mine, per call, on the 177 fully heard calls that name a unit, a box area or a time)

| System | Units right / reported / in gold | Precision | Recall | F1 | Wrong | Unjudged | Unit set exactly right (fully heard calls) | Number tokens right | Box area right | Time right | Every scored field right | False box areas, times |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 seed 1 (reference) | 333 / 342 / 345 | 97.4 % | 96.5 % | 96.9 | 9 | 5 | 168/177 (94.9 %) | 1115/1187 (93.9 %) | 161/179 (89.9 %) | 125/146 (85.6 %) | 139/177 (78.5 %) | 4, 0 |
| A0 seed 2 | 327 / 341 / 345 | 95.9 % | 94.8 % | 95.3 | 14 | 7 | 162/177 (91.5 %) | 1120/1187 (94.4 %) | 163/179 (91.1 %) | 126/146 (86.3 %) | 136/177 (76.8 %) | 6, 0 |
| A0 seed 3 | 334 / 341 / 345 | 97.9 % | 96.8 % | 97.4 | 7 | 6 | 168/177 (94.9 %) | 1111/1187 (93.6 %) | 160/179 (89.4 %) | 126/146 (86.3 %) | 136/177 (76.8 %) | 4, 2 |
| M1 from stock Qwen/Qwen3-ASR-0.6B | 334 / 344 / 345 | 97.1 % | 96.8 % | 97.0 | 10 | 3 | 166/177 (93.8 %) | 1112/1187 (93.7 %) | 164/179 (91.6 %) | 129/146 (88.4 %) | 139/177 (78.5 %) | 4, 0 |
| T1 660 steps | 335 / 343 / 345 | 97.7 % | 97.1 % | 97.4 | 8 | 6 | 168/177 (94.9 %) | 1107/1187 (93.3 %) | 161/179 (89.9 %) | 128/146 (87.7 %) | 140/177 (79.1 %) | 6, 1 |
| A1 batch 4 x accumulation 2 | 329 / 339 / 345 | 97.1 % | 95.4 % | 96.2 | 10 | 5 | 163/177 (92.1 %) | 1116/1187 (94.0 %) | 164/179 (91.6 %) | 132/146 (90.4 %) | 139/177 (78.5 %) | 5, 1 |
| L3 with short empties | 333 / 343 / 345 | 97.1 % | 96.5 % | 96.8 | 10 | 8 | 167/177 (94.4 %) | 1119/1187 (94.3 %) | 161/179 (89.9 %) | 131/146 (89.7 %) | 141/177 (79.7 %) | 4, 1 |
| L2 every draft + gold | 324 / 332 / 345 | 97.6 % | 93.9 % | 95.7 | 8 | 5 | 164/177 (92.7 %) | 1109/1187 (93.4 %) | 160/179 (89.4 %) | 126/146 (86.3 %) | 137/177 (77.4 %) | 4, 0 |
| LS checked silver alone | 328 / 338 / 345 | 97.0 % | 95.1 % | 96.0 | 10 | 5 | 163/177 (92.1 %) | 1098/1187 (92.5 %) | 161/179 (89.9 %) | 128/146 (87.7 %) | 137/177 (77.4 %) | 6, 1 |
| LG gold alone, 300 steps | 325 / 343 / 345 | 94.8 % | 94.2 % | 94.5 | 18 | 4 | 158/177 (89.3 %) | 1062/1187 (89.5 %) | 152/179 (84.9 %) | 116/146 (79.5 %) | 117/177 (66.1 %) | 4, 3 |
| L1 gold alone, 30 steps | 316 / 326 / 345 | 96.9 % | 91.6 % | 94.2 | 10 | 5 | 154/177 (87.0 %) | 1053/1187 (88.7 %) | 154/179 (86.0 %) | 113/146 (77.4 %) | 121/177 (68.4 %) | 4, 1 |
| B0 qwen3-asr-p25-0.6B untrained | 221 / 246 / 345 | 89.8 % | 64.1 % | 74.8 | 25 | 6 | 91/177 (51.4 %) | 923/1187 (77.8 %) | 78/179 (43.6 %) | 57/146 (39.0 %) | 35/177 (19.8 %) | 0, 1 |
| S1 Qwen/Qwen3-ASR-0.6B untrained | 136 / 171 / 345 | 79.5 % | 39.4 % | 52.7 | 35 | 4 | 46/177 (26.0 %) | 797/1187 (67.1 %) | 57/179 (31.8 %) | 55/146 (37.7 %) | 12/177 (6.8 %) | 0, 4 |
| S2 Qwen/Qwen3-ASR-1.7B untrained | 174 / 203 / 345 | 85.7 % | 50.4 % | 63.5 | 29 | 5 | 64/177 (36.2 %) | 868/1187 (73.1 %) | 72/179 (40.2 %) | 59/146 (40.4 %) | 24/177 (13.6 %) | 0, 1 |
| S3 B0 + ten context units | 226 / 250 / 345 | 90.4 % | 65.5 % | 76.0 | 24 | 6 | 93/177 (52.5 %) | 919/1187 (77.4 %) | 75/179 (41.9 %) | 56/146 (38.4 %) | 35/177 (19.8 %) | 0, 1 |
| S4 B0, language not forced | 222 / 245 / 345 | 90.6 % | 64.3 % | 75.3 | 23 | 6 | 92/177 (52.0 %) | 921/1187 (77.6 %) | 78/179 (43.6 %) | 57/146 (39.0 %) | 36/177 (20.3 %) | 0, 1 |
| S5 S1 with encoder windows | 131 / 164 / 345 | 79.9 % | 38.0 % | 51.5 | 33 | 6 | 35/177 (19.8 %) | 826/1187 (69.6 %) | 66/179 (36.9 %) | 54/146 (37.0 %) | 12/177 (6.8 %) | 0, 2 |
| S5 S2 with encoder windows | 177 / 205 / 345 | 86.3 % | 51.3 % | 64.4 | 28 | 6 | 62/177 (35.0 %) | 857/1187 (72.2 %) | 73/179 (40.8 %) | 51/146 (34.9 %) | 23/177 (13.0 %) | 0, 0 |
| S3 control: B0 + whole roster | 233 / 370 / 345 | 63.0 % | 67.5 % | 65.2 | 137 | 168 | 100/177 (56.5 %) | 910/1187 (76.7 %) | 78/179 (43.6 %) | 55/146 (37.7 %) | 39/177 (22.0 %) | 0, 0 |
| S3 on A0: ten context units | 314 / 456 / 345 | 68.9 % | 91.0 % | 78.4 | 142 | 35 | 135/177 (76.3 %) | 1044/1187 (88.0 %) | 141/179 (78.8 %) | 112/146 (76.7 %) | 110/177 (62.1 %) | 4, 0 |

"Every scored field right" means: the unit set exact, the box area right where the gold has one, the time right where it has one. It is a proxy for a dispatch whose structured part would come out right before any matching. The reference gets 136 to 139 of 177 such calls right (77 to 79 %): at 8 % word errors, about one dispatch in five still has a field wrong.

### 3.2 Short calls with speech (44)

| System | Word errors / words | WER | Subst. | Del. | Ins. | Units right / reported / in gold | Box area right | Time right | Calls with words left empty | At the limit (generated tokens) |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 seed 1 (reference) | 41 / 304 | 13.49 % | 23 | 12 | 6 | 24 / 24 / 25 | 14/15 | 16/17 | 0/43 | 0 |
| A0 seed 2 | 52 / 304 | 17.11 % | 26 | 18 | 8 | 22 / 25 / 25 | 14/15 | 16/17 | 0/43 | 1 |
| A0 seed 3 | 49 / 304 | 16.12 % | 32 | 14 | 3 | 20 / 22 / 25 | 14/15 | 16/17 | 0/43 | 0 |
| M1 from stock Qwen/Qwen3-ASR-0.6B | 53 / 304 | 17.43 % | 33 | 14 | 6 | 21 / 21 / 25 | 14/15 | 15/17 | 0/43 | 0 |
| T1 660 steps | 53 / 304 | 17.43 % | 31 | 13 | 9 | 18 / 24 / 25 | 14/15 | 16/17 | 0/43 | 1 |
| A1 batch 4 x accumulation 2 | 51 / 304 | 16.78 % | 31 | 10 | 10 | 21 / 24 / 25 | 14/15 | 17/17 | 0/43 | 0 |
| L3 with short empties | 59 / 304 | 19.41 % | 36 | 16 | 7 | 22 / 24 / 25 | 14/15 | 15/17 | 0/43 | 0 |
| L2 every draft + gold | 47 / 304 | 15.46 % | 25 | 16 | 6 | 23 / 23 / 25 | 14/15 | 16/17 | 0/43 | 1 |
| LS checked silver alone | 66 / 304 | 21.71 % | 32 | 19 | 15 | 21 / 22 / 25 | 14/15 | 17/17 | 0/43 | 0 |
| LG gold alone, 300 steps | 59 / 304 | 19.41 % | 38 | 15 | 6 | 22 / 23 / 25 | 14/15 | 13/17 | 0/43 | 1 |
| L1 gold alone, 30 steps | 63 / 304 | 20.72 % | 42 | 14 | 7 | 20 / 21 / 25 | 13/15 | 14/17 | 0/43 | 0 |
| B0 qwen3-asr-p25-0.6B untrained | 96 / 304 | 31.58 % | 69 | 14 | 13 | 12 / 14 / 25 | 7/15 | 6/17 | 0/43 | 0 |
| S1 Qwen/Qwen3-ASR-0.6B untrained | 144 / 304 | 47.37 % | 105 | 22 | 17 | 3 / 5 / 25 | 3/15 | 3/17 | 0/43 | 0 |
| S2 Qwen/Qwen3-ASR-1.7B untrained | 114 / 304 | 37.50 % | 76 | 27 | 11 | 4 / 7 / 25 | 3/15 | 6/17 | 0/43 | 0 |
| S3 B0 + ten context units | 97 / 304 | 31.91 % | 68 | 14 | 15 | 14 / 15 / 25 | 6/15 | 6/17 | 0/43 | 0 |
| S4 B0, language not forced | 98 / 304 | 32.24 % | 69 | 15 | 14 | 11 / 13 / 25 | 7/15 | 6/17 | 0/43 | 0 |
| S5 S1 with encoder windows | 142 / 304 | 46.71 % | 104 | 21 | 17 | 3 / 5 / 25 | 3/15 | 4/17 | 0/43 | 0 |
| S5 S2 with encoder windows | 113 / 304 | 37.17 % | 79 | 25 | 9 | 6 / 9 / 25 | 4/15 | 6/17 | 0/43 | 0 |
| S3 control: B0 + whole roster | 394 / 304 | 129.61 % | 71 | 9 | 314 | 14 / 106 / 25 | 6/15 | 6/17 | 0/43 | 6 |
| S3 on A0: ten context units | 142 / 304 | 46.71 % | 65 | 18 | 59 | 23 / 58 / 25 | 8/15 | 12/17 | 0/43 | 0 |

No arm trains on short speech. With 304 words, two runs of the same recipe differ by ±3.7 points by chance (section 5), so this table resolves only the largest effects.

### 3.3 Calls without speech (12), and all 281 dev calls

| System | Calls without speech given text (of 12) | Without the one call every system writes on (of 11) | Units named there | All 281 calls: word errors / words | WER, all 281 | Units right / reported / in gold, all 281 | Limit events, all 281 |
|---|---|---|---|---|---|---|---|
| A0 seed 1 (reference) | 1 | 0 | 2 | 435 / 5162 | 8.43 % | 357 / 368 / 370 | 0 |
| A0 seed 2 | 1 | 0 | 2 | 428 / 5162 | 8.29 % | 349 / 368 / 370 | 1 |
| A0 seed 3 | 1 | 0 | 2 | 434 / 5162 | 8.41 % | 354 / 365 / 370 | 0 |
| M1 from stock Qwen/Qwen3-ASR-0.6B | 1 | 0 | 2 | 447 / 5162 | 8.66 % | 355 / 367 / 370 | 0 |
| T1 660 steps | 1 | 0 | 2 | 443 / 5162 | 8.58 % | 353 / 369 / 370 | 1 |
| A1 batch 4 x accumulation 2 | 1 | 0 | 2 | 436 / 5162 | 8.45 % | 350 / 365 / 370 | 1 |
| L3 with short empties | 1 | 0 | 2 | 436 / 5162 | 8.45 % | 355 / 369 / 370 | 0 |
| L2 every draft + gold | 1 | 0 | 2 | 442 / 5162 | 8.56 % | 347 / 357 / 370 | 3 |
| LS checked silver alone | 1 | 0 | 2 | 474 / 5162 | 9.18 % | 349 / 362 / 370 | 1 |
| LG gold alone, 300 steps | 1 | 0 | 2 | 687 / 5162 | 13.31 % | 347 / 368 / 370 | 1 |
| L1 gold alone, 30 steps | 1 | 0 | 2 | 1055 / 5162 | 20.44 % | 336 / 349 / 370 | 1 |
| B0 qwen3-asr-p25-0.6B untrained | 12 | 11 | 1 | 1297 / 5162 | 25.13 % | 233 / 261 / 370 | 0 |
| S1 Qwen/Qwen3-ASR-0.6B untrained | 7 | 6 | 1 | 1882 / 5162 | 36.46 % | 139 / 177 / 370 | 0 |
| S2 Qwen/Qwen3-ASR-1.7B untrained | 12 | 11 | 1 | 1506 / 5162 | 29.17 % | 178 / 211 / 370 | 0 |
| S3 B0 + ten context units | 12 | 11 | 1 | 1294 / 5162 | 25.07 % | 240 / 266 / 370 | 0 |
| S4 B0, language not forced | 12 | 11 | 1 | 1317 / 5162 | 25.51 % | 233 / 259 / 370 | 0 |
| S5 S1 with encoder windows | 7 | 6 | 0 | 1872 / 5162 | 36.27 % | 134 / 169 / 370 | 0 |
| S5 S2 with encoder windows | 12 | 11 | 1 | 1508 / 5162 | 29.21 % | 183 / 215 / 370 | 0 |
| S3 control: B0 + whole roster | 12 | 11 | 749 | 1932 / 5162 | 37.43 % | 247 / 1225 / 370 | 22 |
| S3 on A0: ten context units | 1 | 0 | 2 | 1116 / 5162 | 21.62 % | 337 / 516 / 370 | 1 |

The 12 are a challenge set, most of them picked because untrained qwen3-asr-p25-0.6B fails on them, so its 12 of 12 is by construction. On 11 of them the untrained model writes the same 17-word sentence; stock Qwen/Qwen3-ASR-0.6B writes one word on 6; stock Qwen/Qwen3-ASR-1.7B one word on 11; every trained arm nothing. On the twelfth (9.5 s, 2026-12-15) every system and every labeling engine writes 21 or 22 words (section 6.5). The 12 generated noise clips: untrained 12 of 12 written, `a0-s1` 0 of 12.

### 3.4 Sensitivity populations (full-length, word errors / words)

| System | All 225 | Without the 17 (208) | Without the control's 22 (220) | Without the 7 calls on which any trained system ran to the limit (221) |
|---|---|---|---|---|
| A0 seed 1 (reference) | 394 / 4858 = 8.11 % | 343 / 4419 = 7.76 % | 390 / 4835 = 8.07 % | 382 / 4798 = 7.96 % |
| A0 seed 2 | 376 / 4858 = 7.74 % | 326 / 4419 = 7.38 % | 371 / 4835 = 7.67 % | 367 / 4798 = 7.65 % |
| A0 seed 3 | 385 / 4858 = 7.93 % | 336 / 4419 = 7.60 % | 381 / 4835 = 7.88 % | 373 / 4798 = 7.77 % |
| M1 from stock Qwen/Qwen3-ASR-0.6B | 394 / 4858 = 8.11 % | 341 / 4419 = 7.72 % | 390 / 4835 = 8.07 % | 383 / 4798 = 7.98 % |
| T1 660 steps | 390 / 4858 = 8.03 % | 335 / 4419 = 7.58 % | 386 / 4835 = 7.98 % | 380 / 4798 = 7.92 % |
| A1 batch 4 x accumulation 2 | 385 / 4858 = 7.93 % | 326 / 4419 = 7.38 % | 382 / 4835 = 7.90 % | 376 / 4798 = 7.84 % |
| L3 with short empties | 377 / 4858 = 7.76 % | 321 / 4419 = 7.26 % | 374 / 4835 = 7.74 % | 368 / 4798 = 7.67 % |
| L2 every draft + gold | 395 / 4858 = 8.13 % | 331 / 4419 = 7.49 % | 393 / 4835 = 8.13 % | 369 / 4798 = 7.69 % |
| LS checked silver alone | 408 / 4858 = 8.40 % | 355 / 4419 = 8.03 % | 404 / 4835 = 8.36 % | 382 / 4798 = 7.96 % |
| LG gold alone, 300 steps | 628 / 4858 = 12.93 % | 555 / 4419 = 12.56 % | 623 / 4835 = 12.89 % | 615 / 4798 = 12.82 % |
| L1 gold alone, 30 steps | 992 / 4858 = 20.42 % | 903 / 4419 = 20.43 % | 981 / 4835 = 20.29 % | 618 / 4798 = 12.88 % |
| B0 qwen3-asr-p25-0.6B untrained | 1201 / 4858 = 24.72 % | 1037 / 4419 = 23.47 % | 1189 / 4835 = 24.59 % | 1185 / 4798 = 24.70 % |
| S1 Qwen/Qwen3-ASR-0.6B untrained | 1738 / 4858 = 35.78 % | 1517 / 4419 = 34.33 % | 1725 / 4835 = 35.68 % | 1709 / 4798 = 35.62 % |
| S2 Qwen/Qwen3-ASR-1.7B untrained | 1392 / 4858 = 28.65 % | 1190 / 4419 = 26.93 % | 1381 / 4835 = 28.56 % | 1367 / 4798 = 28.49 % |
| S3 B0 + ten context units | 1197 / 4858 = 24.64 % | 1033 / 4419 = 23.38 % | 1185 / 4835 = 24.51 % | 1181 / 4798 = 24.61 % |
| S4 B0, language not forced | 1219 / 4858 = 25.09 % | 1054 / 4419 = 23.85 % | 1207 / 4835 = 24.96 % | 1203 / 4798 = 25.07 % |
| S5 S1 with encoder windows | 1730 / 4858 = 35.61 % | 1517 / 4419 = 34.33 % | 1716 / 4835 = 35.49 % | 1701 / 4798 = 35.45 % |
| S5 S2 with encoder windows | 1395 / 4858 = 28.72 % | 1197 / 4419 = 27.09 % | 1382 / 4835 = 28.58 % | 1374 / 4798 = 28.64 % |
| S3 control: B0 + whole roster | 1538 / 4858 = 31.66 % | 1374 / 4419 = 31.09 % | 1199 / 4835 = 24.80 % | 1522 / 4798 = 31.72 % |
| S3 on A0: ten context units | 974 / 4858 = 20.05 % | 923 / 4419 = 20.89 % | 970 / 4835 = 20.06 % | 962 / 4798 = 20.05 % |

- **Without the 17** (the dev calls of 2026-12-15 whose reference was corrected from a draft made another way than the plain merge): no reading changes. Those 17 are hard for every system (untrained 37.4 %, 164 of 439; A0 mean 11.4 %), in about the same proportion as the rest.
- **Without the control's 22** (the calls on which the whole-roster control ran to the limit): only the control moves.
- **Without the 7 calls on which any trained system ran to the limit** (exploratory, mine; 4 full-length of which 3 are scored, 3 short): LS reads exactly as `a0-s1` (382 of 4,798 each); L1 and LG read alike (618 and 615).

### 3.5 Paired comparisons with the reference (full-length; points of word error rate)

| Arm | Against `a0-s1`: difference, 95 % interval (calls resampled within day) | The same interval at the level Holm asks of 8 arms | Sign-flip p (calls that differ) | Against the three-seed mean: difference, 95 % interval |
|---|---|---|---|---|
| M1 from stock Qwen/Qwen3-ASR-0.6B | +0.00 (−0.63 to +0.62) | −0.85 to +0.91 | 1.00 (88) | +0.19 (−0.36 to +0.75) |
| T1 660 steps | −0.08 (−0.67 to +0.52) | −0.90 to +0.79 | 0.85 (107) | +0.10 (−0.47 to +0.67) |
| A1 batch 4 x accumulation 2 | −0.19 (−0.79 to +0.43) | −1.05 to +0.69 | 0.60 (85) | +0.00 (−0.51 to +0.51) |
| L3 with short empties | −0.35 (−1.11 to +0.44) | −1.41 to +0.79 | 0.42 (92) | −0.16 (−0.78 to +0.50) |
| L2 every draft + gold | +0.02 (−0.91 to +1.12) | −1.26 to +1.67 | 1.00 (95) | +0.21 (−0.65 to +1.22) |
| LS checked silver alone | +0.29 (−0.63 to +1.33) | −0.92 to +1.87 | 0.62 (92) | +0.47 (−0.37 to +1.49) |
| LG gold alone, 300 steps | +4.82 (+3.78 to +5.90) | +3.39 to +6.34 | <0.0001 (133) | +5.00 (+4.03 to +6.01) |
| L1 gold alone, 30 steps | +12.31 (+4.18 to +28.00) | +3.59 to +36.30 | <0.0001 (136) | +12.49 (+4.40 to +28.21) |
| A0 seed 2 | −0.37 (−0.97 to +0.26) | | 0.27 (94) | |
| A0 seed 3 | −0.19 (−0.80 to +0.45) | | 0.61 (95) | |

Resampling repeated-dispatch clusters gives the same intervals (one pair of calls in 225). Resampling day-by-hour blocks (66 blocks) moves the arms' intervals by under 0.2 points at either end (L1 apart, whose interval is one call) and widens the untrained baselines' by a third to a half.

Other pairs, same method: stock Qwen/Qwen3-ASR-0.6B against untrained qwen3-asr-p25-0.6B +11.05 (+9.46 to +12.65); stock 1.7B against stock 0.6B −7.12 (−8.59 to −5.63); encoder windows −0.16 (−1.37 to +1.01) on the 0.6B and +0.06 (−0.98 to +1.15) on the 1.7B; language not forced +0.37 (+0.04 to +0.72); ten context units on the untrained model −0.08 (−0.47 to +0.28) and on A0's checkpoint +11.94 (+6.06 to +21.29); LG against LS +4.53 (+3.21 to +5.81); LG against L1 −7.49 (−23.11 to +0.54).

**Word error rate by dev day** (errors / words)

| System | 2026-12-04 | 2026-12-09 | 2026-12-15 | 2026-12-18 |
|---|---|---|---|---|
| A0 seeds 1, 2, 3 | 8.30 %, 8.36 %, 7.96 % (145, 146, 139 of 1,746) | 6.14 %, 5.72 %, 6.80 % (103, 96, 114 of 1,677) | 10.62 %, 9.53 %, 9.42 % (97, 87, 86 of 913) | 9.39 %, 9.00 %, 8.81 % (49, 47, 46 of 522) |
| M1 | 8.93 % (156) | 5.90 % (99) | 10.08 % (92) | 9.00 % (47) |
| T1 | 8.76 % (153) | 6.14 % (103) | 10.51 % (96) | 7.28 % (38) |
| A1 | 8.08 % (141) | 6.20 % (104) | 10.84 % (99) | 7.85 % (41) |
| L3 | 7.96 % (139) | 6.50 % (109) | 9.97 % (91) | 7.28 % (38) |
| L2 | 7.85 % (137) | 6.80 % (114) | 11.61 % (106) | 7.28 % (38) |
| LS | 8.02 % (140) | 6.74 % (113) | 12.16 % (111) | 8.43 % (44) |
| LG | 12.03 % (210) | 12.40 % (208) | 15.55 % (142) | 13.03 % (68) |
| L1 | 11.63 % (203) | 12.64 % (212) | 56.41 % (515) | 11.88 % (62) |
| Untrained qwen3-asr-p25-0.6B | 23.02 % (402) | 23.14 % (388) | 31.11 % (284) | 24.33 % (127) |
| Stock Qwen/Qwen3-ASR-0.6B | 32.07 % (560) | 33.15 % (556) | 45.78 % (418) | 39.08 % (204) |
| Stock Qwen/Qwen3-ASR-1.7B | 25.09 % (438) | 27.91 % (468) | 37.57 % (343) | 27.39 % (143) |

The reference beats the untrained model by 14.7 to 20.5 points on every day. LG is behind the reference on every day (+3.8 to +6.2 against the seed mean). No other arm has a consistent sign across the four days.

### 3.6 Transcripts that ran to the limit of 512 new tokens

| System | In the session's table (tokens of the tidied text) | By generated tokens (raw token lists) | Where (full-length / short / no speech) | Word errors those calls carry (scored calls) | Inference seconds on them |
|---|---|---|---|---|---|
| A0 seed 1 (reference) | 0 | 0 | 0 / 0 / 0 | 0 | 0 |
| A0 seed 2 | 0 | 1 | 0 / 1 / 0 | 3 | 15 |
| A0 seed 3 | 0 | 0 | 0 / 0 / 0 | 0 | 0 |
| M1 from stock Qwen/Qwen3-ASR-0.6B | 0 | 0 | 0 / 0 / 0 | 0 | 0 |
| T1 660 steps | 0 | 1 | 0 / 1 / 0 | 0 | 15 |
| A1 batch 4 x accumulation 2 | 0 | 1 | 1 / 0 / 0 | 2 | 16 |
| L3 with short empties | 0 | 0 | 0 / 0 / 0 | 0 | 0 |
| L2 every draft + gold | 0 | 3 | 2 / 1 / 0 | 20 | 46 |
| LS checked silver alone | 0 | 1 | 1 / 0 / 0 | 20 | 15 |
| LG gold alone, 300 steps | 0 | 1 | 0 / 1 / 0 | 0 | 16 |
| L1 gold alone, 30 steps | 1 | 1 | 1 / 0 / 0 | 359 | 15 |
| B0 qwen3-asr-p25-0.6B untrained | 0 | 0 | 0 / 0 / 0 | 0 | 0 |
| S1 Qwen/Qwen3-ASR-0.6B untrained | 0 | 0 | 0 / 0 / 0 | 0 | 0 |
| S2 Qwen/Qwen3-ASR-1.7B untrained | 0 | 0 | 0 / 0 / 0 | 0 | 0 |
| S3 B0 + ten context units | 0 | 0 | 0 / 0 / 0 | 0 | 0 |
| S4 B0, language not forced | 0 | 0 | 0 / 0 / 0 | 0 | 0 |
| S5 S1 with encoder windows | 0 | 0 | 0 / 0 / 0 | 0 | 0 |
| S5 S2 with encoder windows | 0 | 0 | 0 / 0 / 0 | 0 | 0 |
| S3 control: B0 + whole roster | 22 | 22 | 5 / 6 / 11 | 650 | 338 |
| S3 on A0: ten context units | 1 | 1 | 1 / 0 / 0 | 189 | 15 |

Generated-token counts come from the token lists kept beside every transcript. They are bimodal: of the 9,871 transcripts of every served step, none has between 153 and 511 generated tokens. Every event outside the context arms is a periodic loop (period 1 to 12 tokens) of digits and punctuation that starts within the first 40 tokens, written at a mean token log-probability of −0.008 to −0.04. The library collapses the loop, so the text on file is 1 to 18 words. L1's is the exception: its loop is of words (period 7), survives the collapse, and reaches the transcript as 341 insertions.

### 3.7 Where this matrix and the session's account agree and differ

- **Agree, to the count:** every word-error, unit, box-area and time figure; the identity of repeated runs; L1's 13.09 % without its own limit call (633 of 4,835); the roster control's 22 calls; the screening table's differences and seed floors; the readings without the 17 and without the 22.
- **Differ:** (a) the count of transcripts at the limit (section 3.6: eight are missing from the account's table); (b) "training seconds" (finding 24 of section 2); (c) the account reads "wrote past the cut: 17 against 7" without a caveat (finding 23); (d) the account treats the one no-speech call with text as a false report of every trained arm (finding 20).
- **Not in the account:** the comparison with the three-seed mean; the per-call disagreement between seeds; token categories; the unseen-word regression; the roster-valid share of wrong units as a trend; the draft share of the reference; LS and A0 being equal apart from one loop; L1 and LG being equal apart from one loop.

## 4. Hypothesis-by-hypothesis assessment

Each comparison is read first as pre-stated (against `a0-s1`, full-length speech), then with what I add. "Causal" is used only where the design changes one thing.

### 4.1 A0 across seeds: reproducibility and resolution

- **Level.** 8.11 %, 7.74 %, 7.93 % (394, 376, 385 of 4,858). Standard deviation 9.0 errors, 0.19 points. With three seeds that estimate is weak by itself: the 95 % interval for the standard deviation is 0.10 to 1.17 points.
- **A sharper estimate from the calls.** The three seeds give different error counts on 133 of the 192 scored calls (69 %), yet their totals agree. Summing each call's variance across seeds predicts a standard deviation of 11.3 errors (0.23 points) for a seed's total from call-level disagreement alone; 9.0 was observed. So there is no sign of a seed effect beyond call-by-call disagreement, and the noise can be estimated from 192 calls instead of 3 totals.
- **Resolution.** Two single-seed runs of the same recipe differ by 0.33 points (one standard deviation), so ±0.64 points covers 95 % of such pairs. An arm read against the three-seed mean: ±0.53. The pre-stated least difference of 1.0 point is about 3 standard deviations of same-recipe noise, which is a sound threshold for word errors.
- **Stability.** Loss curves are smooth in all three; dev loss 0.258, 0.265, 0.256. One seed (`a0-s2`) has a decoding loop on a short call. Units: 9, 14 and 7 wrong; unit set exactly right on 168, 162 and 168 of 177 calls.
- **Reading.** The reference recipe is reproducible to about a quarter of a point of word errors across data orders on this dev set. *Demonstrated* for data order; whether two trainings with one seed agree is *untested*.

### 4.2 A0 against M1: what the community's P25 adaptation is worth

- **Design.** M1 differs from `a0-s1` in its start alone (stock Qwen/Qwen3-ASR-0.6B at its pinned revision); the same build, seed and batches.
- **Result.** 394 word errors each. Difference 0.00 points (−0.63 to +0.62); against the seed mean +0.19 (−0.36 to +0.75). Units 334 right of 344 reported against 333 of 342; box areas 164 against 161 of 179; times 129 against 125 of 146; every field right on 139 of 177 calls, as `a0-s1`. Short speech 53 errors against 41, 52 and 49 for the seeds. Unseen words 59.0 % wrong against 57.3 %.
- **Before training** the starts differ by 11.05 points (35.78 % against 24.72 %) and in what they write on silence (one word on 6 of 11 calls, against a 17-word sentence on 11 of 11).
- **During training** M1's loss is 0.796 at step 10 against 0.575, 0.298 against 0.305 at step 30, and its dev loss is already the lower at step 50 (0.369 against 0.382). The head start is spent within about 30 optimizer steps, 240 training lines.
- **Reading.** After one pass over 7.6 hours, prior radio-domain adaptation contributes nothing that these measures can see. *Supported but preliminary:* one seed of M1; the one-sided 95 % bound of M1 minus `a0-s1` is about +0.5 points, inside the 1.0-point margin, but a bound over calls is not a bound over seeds. Not shown: that this holds with less local data, where a head start should matter more.
- **Consequence.** ADR 0009 decision 1 (start from qwen3-asr-p25-0.6B) is not contradicted and not supported. For another county, and for a paper, the stock model is the cleaner start: its provenance is documented, and it does not bring the 17-word sentence.

### 4.3 A0 against LS: what the 230 human-corrected lines add to 1,890 checked silver lines

- **Result.** LS +0.29 points (−0.63 to +1.33); against the seed mean +0.47 (−0.37 to +1.49). 20 of its 408 errors are one call on which it looped (19 deletions). Without the limit calls LS and `a0-s1` have 382 errors each of 4,798.
- **Elsewhere.** Dev loss 0.298 against 0.256 to 0.265, outside the seeds' range: LS has never seen a human-corrected line, and the dev loss is measured on human-corrected text. Short speech: 66 errors against a seed mean of 47.3 (+6.1 points, +0.9 to +12.0, before any correction for eight arms). Unseen words: 57.7 % against 57.3 %.
- **Shared provenance.** The silver is the merged draft that passed its checks; the dev reference is the merged draft with 3.4 % of its words changed. A model trained on silver alone is scored against a reference of its own kind. That can hide a benefit of gold. It cannot create LS's result on calls a person did edit, where LS reads 9.69 % against 9.77 % for the seed mean.
- **Reading.** No benefit of the gold lines is detectable on full-length speech, with an upper bound of about 1.3 to 1.5 points. A benefit on short speech is possible. *Inconclusive* as "the gold is not needed"; LS is a candidate that needs seeds and a reference made another way (section 11).

### 4.4 A0 against LG: what the silver adds to the gold at equal steps

- **Result.** LG +4.82 points (+3.78 to +5.90; at Holm's level for eight arms +3.39 to +6.34), behind on every day, with 18 wrong units against 9, the unit set exact on 158 against 168 of 177 calls (p = 0.021), box areas 152 against 161 (p = 0.035).
- **Where the difference is.** By reference-token category (section 6), 55 % of LG's extra substitutions and deletions are on words seen 1 to 99 times in the reference build. On the 256 tokens whose word is in the full training set and in none of the 230 gold lines, LG is wrong 50.8 % of the time (130) against 18 to 19.5 % for the reference and 32.4 % for the untrained model.
- **Confounds.** Data and repetition change together (230 lines 10.4 times against 2,120 lines 1.13 times). The reference's lean (finding 18) favors the silver-trained side: on a crude bound it could be about 1 of the 4.8 points.
- **Reading.** Machine-labeled examples add what repetition of the human-corrected ones does not: vocabulary. *Demonstrated* in direction on this dev set; *supported* in size.

### 4.5 L1 against LG: more optimization on the same gold

- **Raw.** LG −7.49 points against L1 (−23.11 to +0.54; sign-flip p = 0.33). The interval is one call.
- **With that call set aside for both** (and the other limit calls): 12.88 % (618 of 4,798) and 12.82 % (615). Ten times the steps, the same word errors.
- **What did change.** Training loss 0.31 to 0.0003; dev loss 0.333 to 0.507; errors on words the gold lines contain 226 to 193 (8.9 % to 7.6 %); errors on words they lack 98 to 130 (38.3 % to 50.8 %). LG writes fewer exact transcripts than L1 on unchanged-draft calls (9 against 15 of 99).
- **The schedules** differ as the steps do: both warm up over 2 % and fall in a line to zero, so LG's sum of rate over steps is ten times L1's. This is "more optimization" as the recipe defines it; a run at L1's steps with ten times the rate was not made.
- **Reading.** No improvement, and no overfitting that word error rate can see; memorization that it cannot see, visible in the loss and in the vocabulary split. *Supported but preliminary* (one seed each; one call decides the raw reading). The dev loss would have ranked these two arms the wrong way round.

### 4.6 A0 against L2: is the filter on silver worth the calls it discards?

- **Design.** L2 adds the 628 drafts that failed their checks (30 % more lines and, at equal passes, 30 % more steps).
- **Result.** +0.02 points (−0.91 to +1.12). 20 of its 395 errors are one loop; without the limit calls it is 13 errors below `a0-s1` (369 against 382 of 4,798). Lowest dev loss of any arm (0.250). Unit recall 93.9 % (324 of 345) against 96.5 %, deletions 97 against 62 (78 without the loop). Three limit events, the most of any arm.
- **Reading.** Filtering neither helps nor hurts word errors detectably. Two weak signs point against dropping the filter: lower unit recall, and more loops. Whether drafts that failed their checks teach looping is an *untested hypothesis* worth one look at what those 628 texts contain. *Inconclusive.*

### 4.7 A0 against L3: do short empty calls reduce invented text without hurting speech?

- **Text where there is none.** Identical: the same one call of 12, which is probably mislabeled, and nothing on the other 11. There was nothing left for L3 to reduce: LS reaches the same with a single empty line in 1,890, L1 with 11 in 230.
- **Genuine speech.** Full-length −0.35 points (−1.11 to +0.44). Short speech 59 errors against a seed mean of 47.3 (+3.8 points, 0.0 to +8.5): more substitutions (36 against 23, 26, 32), not more deletions (16 against 12, 18, 14), and no short call with words left empty (0 of 44).
- **Pre-stated reading** (ADR 0015's amendment, item 2): builds keep leaving the short empties out unless L3 writes text on fewer calls without speech. It does not. I concur.
- **Reading.** The feared mechanism (short means silent) did not appear; the hoped-for benefit had no room to appear. Empty-target examples are not what stops the 17-word sentence: any local fine-tuning does. *Supported but preliminary;* the challenge set is 11 picked calls, so "never invents text" is bounded only at about 24 % (one-sided 95 %).

### 4.8 A0 against T1: more passes

- **Result.** −0.08 points (−0.67 to +0.52) for 2.1 times the training time (336 s against 159 s). Dev loss worse (0.288 against 0.258; lowest at its fourth evaluation, 1.66 passes). Third-pass training loss 0.04.
- **Reading.** Word errors have converged by 1.13 passes; a further 1.36 passes buy at most about 0.7 points and probably nothing. No overfitting in word errors, clear overfitting in loss. *Supported but preliminary.* Whether fewer than 300 steps would do is *untested*: no shorter annealed run on the reference's data exists.

### 4.9 A0 against A1: gradient accumulation

- **Result.** −0.19 points (−0.79 to +0.43); 0.00 against the seed mean. First logged loss 0.569 against 0.559 to 0.575, so the loss is on the right scale. Times right 132 against 125 of 146 (p = 0.039 uncorrected, 0.07 against the seeds' majority).
- **Hardware.** 12 % slower per optimizer step (0.593 s against 0.531 s), about a fifth less memory held (34,421 MiB against 42,309 to 44,367 MiB by `nvidia-smi`), the same energy (7.2 Wh).
- **Reading.** Splitting a step's eight lines in two changes nothing measurable. *Supported but preliminary.* It was run as M2's control, and M2 did not train.

### 4.10 M1 against M2: model size

- **No trained evidence.** `m2-s1` did not train.
- **Untrained only.** Stock 1.7B is 7.12 points better than stock 0.6B (−8.59 to −5.63) and still 3.9 points worse than untrained qwen3-asr-p25-0.6B and about 20 points worse than the fine-tuned 0.6B arms that train on silver. It is the best of the systems compared here on unseen words (42.3 % wrong), where the fine-tuned 0.6B models are worst. Served one call at a time it costs the same 30.5 ms per token as the 0.6B.
- **Reading.** Whether a fine-tuned 1.7B beats a fine-tuned 0.6B is *untested*. The one place the data suggest it could matter is unseen words.

### 4.11 Stage 0, briefly

- **Context units (S3).** Nothing on the untrained model (−0.08 points; 25 calls differ). On the trained one, harm: +11.94 points, 142 wrong units against 9, one loop; 16.25 % without that loop. The trained model recites what it is shown. *Demonstrated* for this way of giving context.
- **Language not forced (S4).** Slightly worse (+0.37, +0.04 to +0.72), the same sentence on the same 11 calls. *Demonstrated:* forcing English is not what causes it.
- **Encoder windows (S5).** No effect on either stock model. The deferred rule (train M1 and M2 with windows if they help) is moot.

## 5. Statistical uncertainty and limitations

### 5.1 Two sources of uncertainty, kept apart

| Source | What it answers | Size on full-length speech (4,858 words) | Size on short speech (304 words) |
|---|---|---|---|
| Evaluation examples, for a level | How far could this arm's word error rate be from its rate on all such calls? | A0 mean 7.93 %, 95 % interval 7.03 to 8.86 | 15.57 %, 11.24 to 20.78 |
| Evaluation examples, for a paired difference | Given these two trained models, how far could their difference be from the difference on all such calls? | standard error 0.30 to 0.52 points for the arms within a point of A0 | 1.6 to 3.3 points |
| Seeds (data order), for a level | How far would another training of this recipe land? | standard deviation 0.19 points from 3 totals (95 % interval 0.10 to 1.17); 0.23 from call-level disagreement | 1.9 points from 3 totals; 1.3 from call-level disagreement |
| Seeds, for a difference of two single-seed arms | How large a difference do two runs of one recipe show? | standard deviation 0.33 points; 95 % band ±0.64 | 1.9 points; ±3.7 |

The paired interval over calls and the seed band are not independent quantities to be added: two runs of one recipe disagree on 69 % of calls, and that disagreement is most of what the paired interval measures. For an arm with one seed, the honest statement is the paired interval over calls, with the note that the arm's own seed could move it by about another quarter of a point.

### 5.2 Clustering

- **Calls within a unit count.** Unit errors come in pairs: of the 9 calls on which `a0-s1` has a unit error, 7 have exactly two (one unit written for another). Tests on units are therefore made per call here (unit set exact or not), not per unit.
- **Repeated incidents.** One pair of dev calls in 225 is a repeat within 20 minutes; cluster resampling changes nothing.
- **Shift day.** Four days. Resampling is within day, so no interval here covers how much days differ. The per-day table (section 3.5) is the only evidence: the reference ranges from 5.7 to 10.6 % by day, the untrained model from 23.0 to 31.1 %. A level quoted for "a day not yet seen" is uncertain by several points, whatever the intervals over calls say.
- **Hours.** Day-by-hour blocks widen the baselines' intervals by a third to a half and leave the arms' nearly unchanged.

### 5.3 Multiplicity

- **Word errors.** Eight arms against one reference. After Holm's correction LG and L1 are beyond zero and no other arm is (section 3.5). The plan's own command corrects over 25 comparisons; no reading differs.
- **The screening rule** reads eight arms on about nine quantities each. It asks for a difference "larger than the seed floor", the most three seeds differ. For word errors that floor (0.37 points) is close to the real noise. For counts it is not:

| Measure | Seed floor in the rule | Calls on which two seeds disagree | Chance band for the net difference of two runs |
|---|---|---|---|
| Times right (of 146) | 1 call (0.68 points) | 13 and 9 | about ±6 calls (±4 points) |
| Box areas right (of 179) | 3 calls (1.68 points) | 6 and 9 | about ±5 calls (±3 points) |
| Wrong units | 7 | | already wide |

  Under the rule's numbers row (3.0 points, 5 calls of 146 for times), an arm that is the reference recipe with another seed meets it by chance with probability about 0.11 for times and 0.04 for box areas, taking 11 and 8 discordant calls as typical. Among eight arms about 1.1 such signals are expected, and two or more with probability about 0.3. Two were seen (L3, A1). Exact paired tests: L3 +9 and −3 calls, p = 0.15; A1 +8 and −1, p = 0.039 uncorrected, which no correction over 16 tests leaves standing.
- **Guards.** "No guard worse" is read against `a0-s1` alone. By that reading `a0-s2`, the reference itself, fails (14 wrong units against 9, 6 false box areas against 4). LS is kept from the annotation row by guard values (10 wrong units, 6 false box areas, 1 false time) that all lie inside the seeds' own range.

### 5.4 What counts as a practically meaningful effect

- **Word errors:** 1.0 point, as pre-stated. It is 3 standard deviations of same-recipe noise and about 12 % of the reference's errors.
- **Fields:** the rule's 3.0 points for times and box areas is below what this dev set can resolve (about 4 points for one seed). A threshold of 5 points, or three seeds, is needed.
- **Unseen words:** the difference found (+11.8 points on 156 tokens) is large against its interval (+5.3 to +18.1) and repeats in every seed and in M1.

### 5.5 Not equivalence

No arm has been shown equivalent to the reference. M1, T1, A1 and L3 have one-sided 95 % bounds under +1.0 point over calls; with one seed each that is "not shown worse by a point", and the seed spread of three runs of A0 is not a margin. LS and L2 do not have even that.

### 5.6 What needs more seeds, more data or independent confirmation

| Conclusion | Needs |
|---|---|
| The stock start is as good as the P25 start | 2 more seeds of M1; then the paired interval over seeds and calls |
| Gold lines add nothing to checked silver | 2 more seeds of LS, and a reference not corrected from a merged draft |
| More passes do not help | nothing more; a shorter annealed run is the open side |
| L3 and A1 improve times | nothing: not worth a seed (section 9) |
| Fine-tuning hurts unseen words | confirmation on the test days when they are opened, and by field after matching |
| Loops occur about once in 340 transcriptions | a count over a larger held-out set (the training-day archive would do: no gold is needed to count loops) |
| Any level (7.9 %, 78 % of dispatches with every field right) | references made another way for a sample; the test days |

### 5.7 Limitations of this review

- I did not listen to any audio. "Probably mislabeled" and "loop" are inferences from counts.
- Token categories are mine: "unseen" means absent from the reference build's 2,120 training texts after the scorer's normalization; a gold spelling a model could not know from sound counts as an error for every system alike.
- The exclusion of limit calls is defined by the trained systems' own behavior, so it is a sensitivity reading, never a primary one.
- The upstream fine-tuning script was not re-read; statements about it rest on ADR 0015's two readings.
- One seed fixed my bootstraps; intervals move in the second decimal with another.

## 6. Error taxonomy and failure-mode analysis

All of this section is exploratory. It uses the 192 fully heard full-length calls (4,858 reference tokens) and the alignment the scorer's own rule gives. Examples are invented; no real call is quoted.

### 6.1 What the models learned, by kind of word

Every reference token was given one category: a unit's number, a unit's type word, a phonetic letter, the digits of a box area, the closing time, another number, or an ordinary word by how often the reference build's training text contains it.

| Reference tokens | Count | Wrong, untrained qwen3-asr-p25-0.6B | Wrong, A0 (mean of 3 seeds) | Change | Share of the gain in substitutions and deletions |
|---|---|---|---|---|---|
| Unit type words | 523 | 21.6 % (113) | 1.1 % (5.7) | −95 % | 15.7 % |
| Phonetic letters | 206 | 10.2 % (21) | 0.3 % (0.7) | −97 % | 3.0 % |
| Unit numbers | 368 | 7.3 % (27) | 2.4 % (8.7) | −68 % | 2.7 % |
| Other numbers | 554 | 19.1 % (106) | 3.2 % (18.0) | −83 % | 12.9 % |
| Closing time | 104 | 64.4 % (67) | 13.5 % (14.0) | −79 % | 7.7 % |
| Box-area digits | 161 | 39.8 % (64) | 19.3 % (31.0) | −52 % | 4.8 % |
| Words seen 100 times or more | 1,915 | 16.8 % (322) | 2.5 % (47.3) | −85 % | 40.1 % |
| Words seen 10 to 99 times | 577 | 19.2 % (111) | 6.5 % (37.7) | −66 % | 10.7 % |
| Words seen 1 to 9 times | 294 | 35.7 % (105) | 23.9 % (70.3) | −33 % | 5.1 % |
| **Words never seen in training** | 156 | 45.5 % (71) | **57.3 % (89.3)** | **+26 %** | −2.7 % |

- **Local vocabulary and dispatch grammar** account for most of the gain: frequent words, unit type words and phonetic letters together are 59 % of it. The model has learned how a dispatch is worded.
- **Numbers** are 28 % of the gain. Splitting every number into single digits, which removes any effect of how digits are grouped or punctuated, leaves the ratio of untrained to trained errors unchanged (3.09 against 3.05), so the gain is not a formatting artifact of the normalization.
- **Insertions** fall from 194 to 62 (16 % of the total gain). The untrained model's are spread thin: at most 7 in a call, none pathological. So on full-length speech none of the improvement from untrained to trained is the suppression of pathological insertions. Those occur only in arms this session added: the roster control, context on the trained model, and L1's one loop.
- **Acoustic recognition as such** cannot be separated with these data. That the stock model reaches the same result from a start 11 points worse (section 4.2), and that an earlier frozen-encoder arm still halved errors (ADR 0015), both point to the text side.

### 6.2 The regression that the aggregate hides: words not seen in training

| System | Wrong on the 156 unseen-word tokens (105 calls) | Against untrained qwen3-asr-p25-0.6B: difference, 95 % interval, sign-flip p |
|---|---|---|
| Stock Qwen/Qwen3-ASR-1.7B, untrained | 42.3 % (66) | |
| qwen3-asr-p25-0.6B, untrained | 45.5 % (71) | |
| Stock Qwen/Qwen3-ASR-0.6B, untrained | 48.7 % (76) | |
| A0 seed 2 | 53.8 % (84) | +8.3 points (+0.6 to +15.9), p = 0.050 |
| T1 | 54.5 % (85) | |
| A0, mean of 3 seeds | 57.3 % (89.3) | +11.8 points (+5.3 to +18.1), p = 0.0007 |
| LS | 57.7 % (90) | |
| A0 seed 3 | 58.3 % (91) | +12.8 points (+5.3 to +20.3), p = 0.0012 |
| M1 | 59.0 % (92) | against its own start: +10.3 points (+5.4 to +15.6), p = 0.0003 |
| A0 seed 1 | 59.6 % (93) | +14.1 points (+7.2 to +20.9), p = 0.0002 |
| LG | 61.5 % (96) | +16.0 points (+9.0 to +23.1), p = 0.0001 |

- 105 of the 192 calls (55 %) contain at least one such word; they occur on all four days.
- On words seen 1 to 9 times the trained model is better (23.9 % against 35.7 %), so across rare and unseen words together it is not significantly better than the untrained one: −3.6 points (−7.9 to +0.5) on 450 tokens.
- Those 450 tokens are 9.3 % of the reference and carry 49 % of the reference recipe's remaining substitutions and deletions (159.7 of 322.7). Box-area digits and closing times carry another 14 %.
- More passes do not make it worse (T1 against the seed mean −2.8 points, −8.6 to +3.0), and leaving the gold out does not change it (LS +0.4).
- **What replaces them.** Of the untrained model's 71 errors on these tokens, 20 are a word from the training text, 44 some other string, 5 deletions and 2 a number or unit token. For the reference's three seeds: 24 to 30 a training-text word, 44 to 52 some other string, 9 to 10 deletions, 3 to 7 a number or unit token. So the fitted model does write a known word for an unknown one more often, and that is under half of its extra errors: it also drops and misspells such words more.
- **What it means.** For a product whose third output is an address, the words most likely to be new on any given day (a street, a business, a complex) are the ones the fitted model handles worst, and worse than the model it started from.

### 6.3 Errors that would change a dispatch event

Calling unit, box-area, time and other number tokens, and rare or unseen words, "material", and frequent words "ordinary":

| System | Material tokens wrong (of 2,366) | Ordinary tokens wrong (of 2,492) | Material share of all errors, insertions included |
|---|---|---|---|
| Untrained qwen3-asr-p25-0.6B | 24.3 % (574) | 17.4 % (433) | 57 % |
| A0 seeds 1, 2, 3 | 10.0 %, 9.9 %, 10.2 % (237, 235, 241) | 3.8 %, 2.9 %, 3.5 % (95, 72, 88) | 67 %, 71 %, 69 % |
| M1 | 10.2 % (242) | 4.1 % (101) | 66 % |
| LS | 11.3 % (267) | 3.7 % (93) | 70 % |
| LG | 15.4 % (364) | 7.7 % (191) | 63 % |

Fine-tuning removes ordinary-word errors faster (about 80 %) than material ones (about 59 %). The 8 % word error rate is 10 % on the tokens a dispatch event is built from, and per dispatch it means 77 to 79 % with every scored field right (section 3.1).

### 6.4 Units: fewer wrong, and more of the wrong ones plausible

| System | Wrong units (239 judged calls) | Of them on the roster |
|---|---|---|
| Untrained qwen3-asr-p25-0.6B | 28 | 3 |
| Stock Qwen/Qwen3-ASR-0.6B, 1.7B | 38, 33 | 6, 6 |
| A0 seeds 1, 2, 3 | 11, 19, 11 | 8, 14, 10 |
| M1, T1, A1, L3, L2, LS | 12, 16, 15, 14, 10, 13 | 8, 12, 10, 9, 9, 11 |
| LG, L1 | 21, 13 | 12, 9 |
| Context units on A0 | 179 | 176 |

(The session's own readings. Two of each trained arm's wrong units are on the probably mislabeled call.) A roster check would remove 25 of the untrained model's 28 wrong units and 3, 5 and 1 of the reference's. After such a check the untrained model reports 233 right and 3 wrong (98.7 % precision at 63 % recall), the reference's seeds 357, 349 and 354 right with 8, 14 and 10 wrong (97.8 %, 96.1 %, 97.3 % at 94 to 96 % recall). The fitted model is far more useful and slightly less trustworthy per reported unit, and no list can tell which of its units are the wrong ones. In 7 of the 9 calls where `a0-s1` errs on units, it writes one unit for another (one wrong, one missed).

### 6.5 Invented text, loops and termination

- **On silence.** Every fine-tuned arm writes nothing on 11 of 11 genuine no-speech calls and (for `a0-s1`, the one arm probed) on 12 of 12 generated noise clips. This needs no empty-target examples (LS has one). The set is picked, not sampled, and 11 calls bound the true rate only at about 24 %.
- **The twelfth call.** 9.5 seconds on 2026-12-15, marked no speech on its only gold revision. Every trained arm writes 21 words and names 2 units; both stock models write 21 words; the labeling engines wrote 22, 21 and 21. Three drafts preceded the gold and none passed its checks. It should be heard again; if it holds speech, the trained arms have no false report in this set, and two "wrong units" per arm disappear.
- **Loops** (section 3.6): 9 in the 11 trained arms' 3,091 transcriptions of the dev calls (about one in 340), none in 1,686 by the six untrained systems without context. So termination is not improved by training; a rare new failure is introduced. A loop is written with high confidence (mean token log-probability −0.008 to −0.04), so a confidence threshold will not catch it; its length will (512 tokens against at most 152 for any normal transcript). When the loop starts at the first token, the call's whole content is lost (19 of 20 words deleted on one call, for LS and L2 alike); when it starts after the transcript, the collapse hides it entirely (A1's: 2 word errors and 16 seconds).
- **Past a cut.** Against the gold, `a0-s1` "writes past" a cut at three quarters on 17 of 220 calls and the untrained model on 7 (paired p = 0.006). Against each system's own transcript of the whole call, it is 14 and 13 (p = 1.0). The first measure rewards accuracy at the end of a call: `a0-s1`'s whole-call transcript reaches the gold's last word on 176 of 220 calls, the untrained model's on 104. Neither model invents a closing time on cut audio (0 and 1 of 113).
- **Empty output on speech.** None, for any system, on 225 full-length and 44 short calls.

### 6.6 What word error rate conceals, in one list

1. The unseen-word regression (6.2).
2. The shift of unit errors from detectable to plausible (6.4).
3. Loops whose text is collapsed (6.5), and their latency.
4. That about one dispatch in five still has a scored field wrong (3.1).
5. That an arm's whole difference from the reference can be one call (LS, L2, L1).
6. Memorization that leaves the total unchanged (LG against L1, section 4.5).

## 7. Compute multiplier and efficiency assessment

### 7.1 What was measured

Training seconds here are from each run's clock lines with evaluation and checkpoint saving taken out; power and use are the GPU's 5-second samples inside those training segments. (The manifest's "training seconds" include saving for the seven arms that kept checkpoints.)

| Arm | Optimizer steps | Training-only seconds | Seconds per step | Evaluation s | Saving s | Audio put through (h) | GPU use while training | Mean power (W) | Energy, training only (Wh) | Peak memory, nvidia-smi (MiB) | Trainer's operation count (library estimate) | WER, full-length |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 seed 1 (reference) | 300 | 159.2 | 0.531 | 78.6 | 60.4 | 8.57 | 70 % | 165 | 7.28 | 44367 | 2.88e+15 | 8.11 % |
| A0 seed 2 | 300 | 157.0 | 0.523 | 79.9 | 32.4 | 8.57 | 62 % | 160 | 6.97 | 42445 | 2.87e+15 | 7.74 % |
| A0 seed 3 | 300 | 157.6 | 0.525 | 80.0 | 60.1 | 8.57 | 65 % | 164 | 7.18 | 42309 | 2.88e+15 | 7.93 % |
| M1 from stock Qwen/Qwen3-ASR-0.6B | 300 | 158.9 | 0.530 | 80.9 | 43.1 | 8.57 | 63 % | 157 | 6.92 | 44367 | 2.88e+15 | 8.11 % |
| T1 660 steps | 660 | 336.2 | 0.509 | 80.5 | 15.2 | 18.85 | 59 % | 161 | 15.07 | 44367 | 6.32e+15 | 8.03 % |
| A1 batch 4 x accumulation 2 | 300 | 177.8 | 0.593 | 80.5 | 3.3 | 8.57 | 58 % | 146 | 7.19 | 34421 | 2.65e+15 | 7.93 % |
| L3 with short empties | 336 | 166.6 | 0.496 | 77.9 | 3.8 | 8.76 | 62 % | 166 | 7.69 | 43759 | 3.16e+15 | 7.76 % |
| L2 every draft + gold | 390 | 194.6 | 0.499 | 77.3 | 3.5 | 11.02 | 60 % | 165 | 8.95 | 38609 | 3.79e+15 | 8.13 % |
| LS checked silver alone | 300 | 156.4 | 0.521 | 77.9 | 44.9 | 8.59 | 59 % | 163 | 7.09 | 37985 | 2.86e+15 | 8.40 % |
| LG gold alone, 300 steps | 300 | 161.8 | 0.539 | 77.6 | 51.5 | 8.36 | 51 % | 160 | 7.19 | 42335 | 2.98e+15 | 12.93 % |
| L1 gold alone, 30 steps | 30 | 19.7 | 0.658 | 77.0 | 3.3 | 0.84 | 32 % | 87 | 0.48 | 42335 | 3.00e+14 | 20.42 % |

- **The whole session:** 418 sampled minutes, 602 Wh at the GPU (86 W mean; 67 W with nothing loaded), about $13.0 at $1.861 an hour (the bill was not read). Training itself: 1,846 seconds for all eleven models, 30.8 minutes, 82 Wh, about $0.95. One 300-step model: 2.6 minutes, 7 Wh, about 8 cents.
- **Where the time went:** gates 28 minutes; serving and probes 201; the trained arms' steps 181, of which training 31, transcribing the dev calls about 81, evaluating 14, the rest saving, hashing, archiving and copying.
- **Serving:** 395 seconds of inference for 281 calls (3,071 seconds of audio), 30.5 ms per generated token, a median of 1.5 seconds a call, the GPU at about 17 % use. Stock Qwen/Qwen3-ASR-1.7B takes the same 30.5 ms per token as the 0.6B models, so one call at a time the cost is the token loop, not the model. A loop to the limit takes 15 to 16 seconds.
- **Not measured:** supervised tokens; host CPU energy; the last minute (M2's failure); the labeling pipeline's cost; anything upstream.

### 7.2 The six kinds of efficiency

| Kind | What the session shows | Class |
|---|---|---|
| **Algorithmic** (compute to reach a level, between independently annealed runs) | On the gold: L1 reaches LG's level (12.88 % against 12.82 %, limit calls aside) with 30 steps for 300, a tenth of the compute; but L1 as run reads 20.42 % because of one loop, a risk one seed cannot size. On the reference's data: T1's level is reached by A0 with 47 % of T1's training time (159 s for 336 s). Whether fewer than 300 steps suffice was not run | Supported but preliminary; the lower end untested |
| **Transfer** (what a domain-adapted start saves) | None at 300 steps: M1 from the stock model equals A0. From the training loss, the P25 start is ahead for about the first 30 optimizer steps, some 16 seconds and under 1 Wh of this training. Its own training cost is unknown and is not zero, so over the lifecycle it cannot be shown to have paid for itself here | Supported but preliminary |
| **Hardware** | Training runs at 51 to 70 % GPU use and about 195 times real time; batch 4 with accumulation 2 is 12 % slower and holds about a fifth less memory. Serving one call at a time uses 17 % of the GPU and is two thirds of the session. Batched serving is the one large saving available, and it would have to re-earn the same-bytes property | Demonstrated (as measurements) |
| **Data** | Untrained 24.72 %; 0.80 h of gold 12.9 %; 6.77 h of silver 8.0 to 8.4 %; 7.57 h of both 7.9 %; 9.71 h with the failed drafts 7.7 to 8.1 %. The first 0.8 h buys 70 % of the gain; the last 2.1 h, of drafts that failed their checks, nothing measurable | Supported but preliminary (one seed per point; quality and quantity vary together) |
| **Human annotation** | 230 corrected training lines against none: no detectable difference on full-length speech (upper bound about 1.3 to 1.5 points), a possible one on short speech. Correction time is not logged anywhere I found, so points per annotation hour cannot be computed | Inconclusive; evidence missing |
| **Lifecycle and energy** | Of about $13, training is 7 %. A second pass of the same data (T1) costs 7.8 Wh more for −0.08 ± 0.6 points. What the labels cost (three engines and a merge per call) and what the start cost upstream are outside this session's records | Lifecycle not computable from the artifacts |

### 7.3 Fixed-performance multipliers, with their assumptions

| Statement | Multiplier | Rests on |
|---|---|---|
| Steps to gold-alone's level | about 10 (30 steps do what 300 do) | one seed each; one loop set aside; LG's own schedule |
| Training time to T1's level | at least 2.1 (A0 is already there) | one seed of T1 against three of A0; interval ±0.6 points |
| Start from qwen3-asr-p25-0.6B instead of stock, at 300 steps | 1.0 | one seed of M1; interval ±0.6 points |
| Audio to reach 8 %: silver against gold | not computable | no gold-alone point above 0.8 h |

None of these is an "effective compute multiplier" in the sense of a method that reaches a fixed result with less compute than the standard one. They are three ways of saying that this task, at this size, is not compute-limited: the reference recipe is already past the point where more compute, a better start or more passes help.

### 7.4 What the kept checkpoints can and cannot give

- **Reconstructable now, with no GPU:** training loss every 10 steps and dev loss at six points for all eleven runs; training, evaluation and saving time for each segment; GPU power and use for each segment; the trainer's operation count at each checkpoint.
- **Not reconstructable without transcribing:** any curve of word errors, units or unseen-word errors against steps. The dev loss cannot stand in for them: it puts L1 well ahead of LG, and LS and T1 well behind A0, and word errors show none of those differences.
- **In the bucket:** 35 mid-schedule checkpoints (steps 50 to 250 of `a0-s1`, `a0-s2`, `a0-s3`, `lg-s1`, `ls-s1`, `m1-s1`; 110 to 550 of `t1-s1`) and every arm's last. They move to cold storage 45 days after upload.
- **The checkpoint readings that would answer something:**

| Reading | Servings | Answers | About |
|---|---|---|---|
| `m1-s1` and `a0-s1` at steps 50, 100, 150, 200, 250 | 10 | by which step the stock start has caught up in word errors, not only in loss | 80 min, $2.50 |
| `lg-s1` at 50 to 250 | 5 | whether gold-alone's word errors are flat from 1.7 passes on while its dev loss rises, and where unseen-vocabulary errors start to climb | 40 min, $1.25 |
| `t1-s1` at 110 to 550 | 5 | whether anything moves between 0.4 and 2.5 passes | 40 min, $1.25 |

  On the same card type and commit, since transcripts differ across cards. Each is a point on one run's way, written at a rate that is not yet zero, so it bounds "at most this much compute reaches this level" and nothing closer.
- **What a compute claim needs instead:** independently annealed short runs. A0 and M1 at 75 and 150 steps are four runs, about 50 minutes and $1.50 with their transcription.

## 8. Unexpected scientific findings

Prior hypotheses and what was found after looking are kept apart.

| # | Finding | Stated before the run? | Class |
|---|---|---|---|
| 1 | The stock start equals the P25 start after 300 steps, on every measure | Yes: ADR 0015 predicted "under 1 point". Found: 0.00, and equal training loss by step 30 | Supported but preliminary |
| 2 | Checked silver alone equals gold plus silver on full-length speech | Partly: section 4 asked whether silver "earns its keep"; that the gold might not was not a stated hypothesis | Inconclusive (reference lean) |
| 3 | Fine-tuning worsens unseen words (57 % against 46 % wrong) | Not as a hypothesis of this run. ADR 0015 had counted that 45 % of dev street mentions name an unseen street and warned of plausible errors | Demonstrated on dev; found after looking |
| 4 | Roster-valid wrong units rise with fine-tuning | Anticipated from 5 errors in ADR 0015; now 32 of 41 for the three seeds against 3 of 28 untrained | Supported but preliminary |
| 5 | The 17-word sentence disappears with any local fine-tuning, even with one empty example | No. ADR 0014 expected empty examples to be needed, and L3 to test it | Supported but preliminary |
| 6 | Fine-tuned models loop; untrained ones do not; the library hides it | R9 said loops are hidden and should be counted; that training introduces them was not expected | Demonstrated; found after looking |
| 7 | Ten passes over the gold change the mix of errors and not their number | No | Supported but preliminary; found after looking |
| 8 | Dev loss misorders the arms | "Reported, never used to decide" was the rule; the size of the disagreement was not expected | Demonstrated |
| 9 | Context units harm the trained model far more than the untrained one | The roster control was expected to fail; ten units on A0 were hoped to help | Demonstrated for this method |
| 10 | The seeds disagree on 69 % of calls and agree in total | No | Demonstrated |

On the questions this review was asked to look into:

- **Does initialization matter less than expected?** Yes, within what one seed and 192 calls can show. The difference between starts is 11 points untrained and 0.0 after training.
- **Are human labels worth more for some kinds of error?** There is one indication: short speech (LS +6 points against the seed mean), where gold is the only training text that is not a complete, typical dispatch. L2, which adds the drafts that failed their checks, is the one arm level with the reference there. It is a hypothesis that atypical training text, human or not, is what short speech needs.
- **Does more training degrade something?** Not on these measures for 2.5 passes of the full set. Ten passes over the gold degrade words outside it.
- **Do aggregate gains hide subgroup losses?** Yes: unseen words, and roster-valid wrong units.
- **Is the small model near a ceiling for this domain?** The data cannot say. All the 0.6B arms that train on silver land within 0.7 points of each other as run, and within 0.3 with the limit calls set aside, whatever is varied, which is what a ceiling set by the labels or the reference would look like, and also what a 3.4 % draft-to-gold distance plus real errors would look like. The only pointer to model size is that the untrained 1.7B is best on unseen words.
- **Is the constraint label quality, diversity or optimization?** Not optimization (T1, LG against L1). Not label quality in the sense of human correction (LS). Diversity of vocabulary is the strongest candidate: it is what silver adds over gold, and unseen and rare words are half of what is left.

### Literature context (the strongest findings only)

- **Loss overfits before error does.** Guo et al. (2017) show a network's negative log-likelihood rising while its error still falls; LG and T1 are the same picture. It is why ADR 0013's rule (never choose by loss) was right.
- **Fine-tuning forgets.** "Updating Only Encoders Prevents Catastrophic Forgetting of End-to-End ASR Models" (arXiv 2207.00216) and work on robust fine-tuning (WiSE-FT; Vander Eeckt and Van hamme, 2023, both in ADR 0015's register as E48 and E49) show adaptation costing what lay outside the adaptation data, and weight averaging with the start recovering some of it. The unseen-word regression is that effect inside one domain: the model forgets how to spell what its county's labels do not contain.
- **Rare entities are where speech models fail** (ADR 0015's E54: 44 % of US street names wrong across 15 models; E78: entity errors 1.5 to 3 times the overall rate). The 45 to 57 % here is in line with it.
- **Pseudo-labels train well** (noisy student training, E68; ensemble and language-model fusion for labels, E24, E26). LS repeats that on a small scale. Lamel et al. (2002) is the classical statement that light supervision from side information is enough to train on.
- **References made from a system's output favor that system** (E29 for translation, E64 for speech). The unchanged-draft ratio in section 2 is the same effect seen from inside.
- **Greedy decoding loops** ("Learning to Break the Loop: Analyzing and Mitigating Repetitions for Neural Text Generation", arXiv 2206.02369, on repetition as a property of maximization-based decoding). What is specific here is that fine-tuning introduced it and a library post-process concealed it.
- **Context lists get recited** (E20: Qwen3-ASR-1.7B's errors on biased words double with 250 distractors; E22). S3 on A0 is consistent, and stronger.

## 9. Independent candidate ranking

### 9.1 The pre-stated criteria, applied exactly as written

ADR 0017, "What moves an arm on", against `a0-s1`, with the seed floors the three seeds give (word errors 0.37 points; unit precision 2.05; recall 2.03; wrong units 7; box areas 1.68; times 0.68; false box areas and times together 2):

| Row | Meets it | Why |
|---|---|---|
| Word errors, 1.0 point lower | none | best is L3 at −0.35 |
| Unit recognition | none | no precision gain of 1.0 beyond the floor, no recall gain of 2.0, no arm with fewer wrong units beyond the floor |
| Numbers, 3.0 points | **L3** (times +4.11, box areas +0.00) and **A1** (times +4.79, box areas +1.68) | M1's +2.74 and T1's and LS's +2.05 fall short |
| Writing what is not there | none | every trained arm has text on the same 1 of 12; no arm has 3 fewer false box areas and times |
| Annotation, within 1.0 point with no guard worse | **L2** | LS is within 1.0 point but has 1 more wrong unit, 2 more false box areas and 1 more false time than `a0-s1`; L1 and LG are not within 1.0 |
| Computation, at most half the steps and within 1.0 | none | L1 is 12.31 points behind (4.98 without its loop) |

By the rule's order, confirmation would go to L3 and A1 (numbers) and list L2 as a candidate still to confirm. That agrees with the session's account. Nothing is adopted on one seed, and where evidence is inconclusive the reference recipe stands.

### 9.2 My reading, and where it departs from the rule

| Question | Answer | Basis |
|---|---|---|
| Strongest overall | **The reference recipe.** No arm beats it on any measure beyond noise | sections 3.5, 4 |
| Its equal on everything measured | **M1**, the same recipe from stock Qwen/Qwen3-ASR-0.6B | section 4.2 |
| Most computationally efficient | No cheaper arm qualifies. Among arms at the reference's level the cheapest are the 300-step ones; T1 is dominated (2.1 times the training for nothing) | section 7 |
| Most annotation-efficient | **LS**, if it confirms: no human-corrected training line, the same word errors apart from one loop, a possible cost on short speech | sections 4.3, 5.6 |
| Most promising for generalization to another county | **Stock start with checked silver** (M1's start with LS's labels): the two ingredients that cost most to obtain or to vouch for, a domain-adapted checkpoint and human-corrected training labels, are the two that made no measurable difference. That arm was not run | sections 4.2, 4.3 |
| Need more seeds | M1 and LS (two more each), because each carries a claim of "as good as" that one seed cannot carry | section 5.6 |
| Should be dropped as recipes | L1 and LG (gold alone); T1 (more passes); ten context units and the whole roster as given here; language not forced; encoder windows at serving. L3 as pre-stated: builds keep leaving the short empties out | section 4 |
| Is keeping the reference recipe justified? | Yes. Nothing displaced it, and the tie rule keeps it | |

**Three disagreements with the pre-stated rule:**

1. **The numbers candidates are most likely noise.** I would not spend confirmation seeds on L3 or A1 for their times: paired p-values 0.15 and 0.04, about one false signal expected among eight arms, and no mechanism (L3 adds empty short calls; A1 changes how a batch is split). The rule's seed floor is not a noise estimate for counts.
2. **LS is kept out of the annotation row by one seed's luck.** Its guard counts are inside the range of the reference's own seeds, and `a0-s2` fails the same test. LS and L2 are the same kind of candidate. Of the two LS asks the more valuable question.
3. **The rule has no row for where the results are.** Unseen words, roster-valid wrong units and loops are not in it, and they are what distinguishes a fitted model from an unfitted one.

No arm is declared a winner. The evidence supports keeping the reference recipe and testing two simplifications of it (stock start; no gold in training), not replacing it.

## 10. Publication readiness assessment

### 10.1 The strongest defensible contribution

A carefully instrumented case study, with code, of what in-domain fine-tuning of an LLM-based speech model on a few hours of one county's public-safety radio buys and costs, in which the popular ingredients are ablated and mostly do not matter. Its claims, in the order the evidence supports them:

1. Fine-tuning on about 8 hours of machine-labeled local audio cuts word errors threefold (24.7 % to 7.9 %) and removes invented text on silence, in under 3 minutes of GPU time. *(Reproduces established practice; the scale is the interest.)*
2. It does so while making unseen words worse and wrong units more plausible, and it introduces rare decoding loops that a common library hides. *(The most novel part, and the best supported.)*
3. After that fine-tuning, a community checkpoint adapted to the same radio standard is no better a start than the stock model. *(Novel for this model family as far as the project's own literature search goes; one seed.)*
4. Human-corrected training labels are not shown to add to checked machine labels. *(Would be challenged; see below.)*
5. A methods contribution: how to read a one-seed screen. Seed noise estimated from call-level disagreement; a floor from three seeds is not a noise estimate for counts; one call can be an arm's whole difference; dev loss misorders arms; a probe read against the reference rewards accuracy.

### 10.2 Novel, reproduced, and what a reviewer would challenge

| Finding | Standing |
|---|---|
| Pseudo-labels train a strong domain model | Reproduces noisy student training and ensemble-label work (E24, E26, E68) |
| Loss overfits before error | Reproduces Guo et al. (2017) |
| Context lists are recited | Reproduces E20, E22 and an upstream issue |
| Entity errors exceed word errors | Reproduces E54, E78 |
| Domain-adapted start equals stock start after local training | Potentially novel as a measured result; needs seeds |
| Fine-tuning worsens unseen words inside the target domain, with the split by training frequency | Potentially novel in this form; forgetting across domains is known |
| Errors move from off-list to on-list | Potentially novel as a measured shift; small counts |
| Fine-tuning introduces loops that the library's post-processing hides | A caution worth publishing; specific to one library version |

**What would be challenged, most serious first:**

1. **The reference.** 52 % of the full-length dev references are an unchanged machine draft and the rest differ from it by a few words; one person corrected all of them; the arms are trained on drafts of the same kind. Any claim about silver against gold, and any absolute level, meets this first.
2. **How each label was made.** The label records do not say what a silver draft was drafted from or checked against: one `model` value covers 1,889 of the 1,890 silver training lines, and 1,711 of them carry two or more silver revisions. No arm isolates silver made by the plain merge alone. A paper has to state, for every training and reference label, exactly what information reached it, so the records need to carry the route. Claims 2, 3 and 5 of 10.1 do not depend on this; claim 4 does.
3. **One seed** for every arm but the reference.
4. **Four dev days, six hours over-represented, one county, one talkgroup.** No test-set number exists yet.
5. **No trained large model.**
6. **Word error rate after a house normalization,** and fields scored before matching, where the product's measure is after matching.
7. **Audio that cannot be released,** so nobody can re-run it.

### 10.3 What is missing

- References made another way for a sample (not corrected from a merged draft), to size item 1.
- Seeds for M1 and LS.
- The test days, opened once, with the top-up that is still owed.
- The address field scored after matching, for the untrained and the trained model (it needs no GPU).
- A count of loops on a few thousand unlabeled calls.
- Correction time per call, for any statement about annotation efficiency.
- A second jurisdiction, or at the least the sealed week of January as a test separated in time.

### 10.4 Does one jurisdiction support a transferable method?

It supports a transferable **protocol** and transferable **hypotheses**, not transferable numbers. The protocol (shift-day splits, three engines and a merge, checks, one pass of full fine-tuning, the probes, the manifest) can be repeated anywhere. The two results that bear most on transfer (the start does not matter; gold training labels do not matter) say that another county would need neither a domain checkpoint nor a labeling budget for training data, and each is one seed deep. The air-traffic corpora that ADR 0015 names (E16 to E18) remain the cheapest way to show the protocol on audio that can be shared.

### 10.5 Experiments by value per dollar and per hour of listening

| Rank | Experiment | Cost | What it buys |
|---|---|---|---|
| 1 | Score the address field after matching, untrained against trained, on existing transcripts | no GPU, no listening | whether the unseen-word regression reaches the product |
| 2 | Count loops from the raw token lists in every past and future run; cap new tokens by audio length | no GPU for the count | closes finding 9 |
| 3 | Two more seeds each of M1 and LS, and three of the arm that combines them | about 90 min, $3 | the two transfer claims, with intervals over seeds |
| 4 | A dev day whose drafts come from a route that shares nothing with the arms (ADR 0016, Q11's second test), corrected as usual | Frank's normal correction time for about 60 calls | sizes the reference's lean without the blind typing that was dropped |
| 5 | Weight averaging between a trained checkpoint and its start, three mixes, served | about 25 min, $1 | whether unseen-word accuracy can be bought back, and at what price in word errors |
| 6 | The checkpoint readings of section 7.4 | $2.50 to $5 | the convergence figure |
| 7 | A fine-tuned 1.7B model on a card that fits it | about $4 plus launcher and policy work | the size question, and whether size helps unseen words |

### 10.6 Figures and tables the evidence supports today

1. **Forest plot:** each arm's paired difference from the reference with its interval, the seed band shaded (section 3.5).
2. **Error rate by token category, untrained against fine-tuned,** with the crossing at unseen words (section 6.1). This is the paper's central figure.
3. **Loss against word errors:** dev loss and word error rate for L1, LG, A0 and T1 on one pair of axes (sections 4.5, 4.8).
4. **Two starts converging:** training loss of M1 and A0 over the first 100 steps, same batches (section 4.2).
5. **Seeds:** per-call disagreement (69 % of calls) beside the totals; the chance band for counts against the rule's floor (section 5.3).
6. **Wrong units on and off the roster,** before and after (section 6.4).
7. **Generated tokens per transcript,** showing two modes and where the text-based count misses them (section 3.6).
8. **Tables:** the design (arms, lines, steps, passes); the results matrix; where the session's time and energy went.

### 10.7 The question the results actually answer

Not "which recipe is best": the recipes that matter are indistinguishable. The results answer: **once machine labels exist for a few hours of local audio, what still matters?** Not the starting checkpoint, not human correction of the training labels, not more optimization, not model-side context. What matters is which words the labels contain, and how the result is measured: the fitted model is better on everything it has seen and worse on what it has not, in ways that a word error rate against a draft-derived reference does not show.

## 11. Prioritized proposal for the next session

(The brief for this review calls the next session `mcfrs-asr-4`. That name is taken: it is the first session, run on 2026-12-19, `docs/first-session-2026-12-19.md`. The next free name is `mcfrs-asr-5`.)

Nothing here is a launch. Each GPU item needs Frank's word, a cap and an estimate, as every launch does; costs are at $1.861 an hour for one `g6e.xlarge`, the card type of this session, because transcripts differ across card types.

### 11.1 Before any GPU time (no cost)

| # | Work | Why | Effort |
|---|---|---|---|
| P1 | Count limit events from the raw token lists (`tokens.id` in `<clip>.scores.json`), in `token_ceiling.py` or the scorer, and print them beside every score | finding 9; R9's "count them" | small, test first |
| P2 | Cap new tokens by audio length when serving, as a stated serving option (30 plus 12 a second would have cut none of this session's 6,991 normal dev transcripts; the longest is 152 tokens on a 31.5-second call), and show on one served checkpoint that no other transcript changes | a loop then costs 2 seconds, not 15, and cannot bury a call; it changes decoding, so it is an arm, not a patch | small; one serving step later |
| P3 | Hear the one "no speech" dev call again | finding 20 | one minute of listening |
| P4 | Record in each silver label which route drafted it and what it was checked against | finding 19; a paper cannot be written without it | small |
| P5 | Score the address field (house number, street) after matching to the county's list, for untrained qwen3-asr-p25-0.6B and `a0-s1`, on the existing transcripts | tells whether the unseen-word regression survives the step the product already has | medium; no GPU |
| P6 | Screening rule: read arms against the three-seed mean; replace the seed floor for counts by an exact paired test; add rows for unseen words, roster-valid wrong units and limit events | findings 21 and 22; section 9.2 | an ADR amendment |
| P7 | Log seconds spent per corrected call on the correction page | annotation efficiency cannot be computed without it | small |
| P8 | The cut probe reports reach against the system's own whole-call transcript beside reach against the gold | finding 23 | small |
| P9 | The memory gate runs batches of several shapes with the arm's own accumulation and reads what the allocator reserves; no arm's margin is waived | M2 | already listed in `docs/after-mcfrs-asr-3.md` |

### 11.2 One GPU session, about 3 hours and $6, in this order

| # | Steps | Runs | Question | Reading stated beforehand |
|---|---|---|---|---|
| G1 | B0 pair; `a0-s1`'s checkpoint served again | 3 servings | does the new session reproduce the old one's bytes on this card type? | if not, every comparison below is made inside the new session only |
| G2 | **Stock start, checked silver alone**, seeds 1, 2, 3 (new arm "MS") | 3 trainings | can the result be had with no domain checkpoint and no human training label? | "as good as" the reference if the one-sided 95 % bound of MS minus A0, over seeds and calls, is under +1.0 point on full-length speech, with unseen words, roster-valid wrong units, limit events and short speech reported beside it |
| G3 | M1 seeds 2 and 3; LS seeds 2 and 3 | 4 trainings | which of the two simplifications costs something, if MS does | the same bound, each against A0's three seeds |
| G4 | `a0-s1` and its start averaged at 0.25, 0.5, 0.75; served | 3 servings | can unseen-word accuracy be bought back? | reported as a curve: word errors and unseen-word errors at each mix; no adoption |
| G5 | `a0-s1` served with the token cap of P2 | 1 serving | does the cap remove loops and change nothing else? | same bytes on every call that did not loop |

Seven trainings at about 15 minutes with their transcription, seven servings at about 8, and about half an hour of setup and gates: roughly 3 hours 10 minutes, about $6. G4 needs a small script that averages two checkpoints, written test first. If time is short, G3 goes first, then G4.

### 11.3 Listening, in order of value

1. The one call of P3.
2. A new dev day drafted by a route that shares nothing with the arms' start or their training labels (ADR 0016, Q11), corrected as usual: about 60 calls. This is the only item here that can show how much the reference leans.
3. The test days' top-up, before any test number is read.

### 11.4 Left out, with the reason

- **More arms on recipe details** (rate, steps, batch, passes): the recipes are indistinguishable at this dev size, and section 7 says compute is not the constraint.
- **L3 and A1 seeds for their times:** section 9.2.
- **M2 on this card:** it does not fit with a safe margin. It comes back on a larger card only if P5 shows that unseen-word errors reach the product, since that is the one place size might help.
- **Context words on a trained model,** as given here: harmful. A different way of giving context would be a new idea, not a repeat.
- **Transcribing all 35 kept checkpoints:** the curves are worth having for a paper (section 7.4) and change no decision now. They go cold 45 days after 2026-12-22.

## 12. Evidence register

### 12.1 Artifacts read

| Artifact | Where | Used for |
|---|---|---|
| ADRs 0009, 0013, 0014, 0015 (section 4, "The word given", "Amended 2026-12-21", R9, evidence register), 0016, 0017 | `docs/adr/` | the design, the pre-stated readings, the earlier findings cited |
| The plan as launched, and its second part | `corpus/bakeoff-mcfrs-asr-3/plan.txt`, `plan-rest.txt` (Mac, untracked) | arms, steps, order |
| Driver, watch and extension logs | same folder: `state.log`, `driver.out`, `driver-2.out`, `watch.log`, `extend.sh`, `extend.log` | what ran when; the cap |
| Manifests | `manifest-planned.json`, `manifest-after-a0.json`, `manifest-final.json` and their `.out` | configuration held to plan; the five discrepancies |
| GPU and CPU samples | `gpu-part1.csv`, `gpu.csv`, `vmstat.txt`, `telemetry.json` | section 7; the slow disk |
| Each run's folder | Pi: `corpus/label/train-runs/mcfrs-asr-3/<step>/` (`arm.txt`, `train.log`, `trainer_state.json`, `transcripts/`, `transcripts/out/*.scores.json`, `server-logs/`, `ceiling.txt`) | losses, clock lines, token lists, window logging |
| M2's failure and the gates | Pi: `m2-s1.failed/train.log`, `gates-m2/gates.json`, `gates-ref/gates.json` | finding 14 |
| The scorer's reports | Pi: `score.json`, `score-full-length.json`, `score-short-speech.json`, `score-no-speech.json`, `score-without-17.json`, `score-full-length-without-17.json`, `score-without-22.json`, `score-full-length-without-22.json` | the primary numbers; reconciliation |
| Probe readings | Pi: `*.reading.json` | cut, noise, no speech, short speech, wrong units |
| The three parts and the 17 | Pi: `corpus/label/strata/mcfrs-asr-3/`; the sensitivity lists named in ADR 0015's amendment, item 11 | populations |
| Label records, dev days and training days | Pi: `corpus/label/labels/` through `bakeoff/labels.py` | drafts, revisions, engines' transcripts (counts only) |
| Builds | Pi: `corpus/label/datasets/mcfrs-asr-3-{a0,l1,ls}/` (`train.jsonl`, `stats.json`) | training vocabulary; nearest training text |
| Checkpoint inventory | `corpus/bakeoff-mcfrs-asr-3/checkpoints-in-bucket.json` | section 7.4 |
| The session's account and data | `docs/mcfrs-asr-3-2026-12-22.md`, `docs/results/mcfrs-asr-3.json`, `docs/after-mcfrs-asr-3.md` (on `main` at `1ff227d`) | read last; section 3.7 |

### 12.2 Code references

| Reference | What it establishes |
|---|---|
| `infra/aws/train_qwen.py:374-376` | steps and seed are applied; evaluation one call at a time; the model alone is saved; `save_steps` is the step count unless checkpoints are kept (the manifest's four "discrepancies") |
| `infra/aws/token_ceiling.py:38` | the limit count tokenizes the text on file |
| `bakeoff/serve.py:23-33` | the token lists hold what the model wrote "before the library tidies it", loops included |
| `infra/aws/train-job.sh:137`, `infra/aws/engines-stage0.json` | 512 new tokens for every served step |
| `infra/aws/rehearsal_gates.py:198-242` | the memory gate: three steps on one batch, peak of allocated memory, a share of the card; no accumulation |
| `mcfrs_transcribe/score.py:326-347`, `387-394`, `450-488` | per-call scoring; resampling within day; the reading and its margin |
| `bakeoff/wer.py:37` and `normalize` | numbers are cut at pause marks; both sides normalized alike |
| `bakeoff/probes.py:337-395` | the cut probe's reach is measured against the gold |
| `bakeoff/dataset.py` (`build`) | what trains: checked silver, never from a held-out day; duplicates by audio hash; the leak counts |

### 12.3 This review's own computations

Kept with the review's working files, outside the tracked tree (they hold clip IDs and counts, no text).

| File | What it does |
|---|---|
| `scripts/extract_percall.py` | on the Pi: the per-call table (counts and category codes only) |
| `scripts/extract_tokens.py`, `scripts/events.py` | generated-token counts, inference seconds; the shape of each limit event by token class |
| `scripts/extract_cut.py`, `scripts/a7_cut.py` | the cut probe per call, against the gold and against the system's own transcript |
| `scripts/extract_mech.py` | what replaces an unseen word |
| `scripts/a1_matrix.py`, `scripts/tables.py` | the results matrix and every table of section 3 |
| `scripts/a3_stats.py` | seeds; paired bootstrap (calls, clusters, blocks); sign-flip tests; days |
| `scripts/a4_more.py` | limit-call exclusions; paired field tests; no speech |
| `scripts/a5_anatomy.py`, `scripts/a8_unseen.py`, `scripts/a9_draft.py` | token categories; subgroups; the reference's drafts |
| `scripts/a6_compute.py` | training-only seconds, power and energy from clock lines and GPU samples |
| `data/percall.json`, `data/tokens.json`, `data/cut.json` | the extracted tables (clip IDs and numbers; no text) |

### 12.4 Literature

Checked for this review (title, authors, venue found by search on 2026-12-22):

- Guo, Pleiss, Sun, Weinberger. "On Calibration of Modern Neural Networks." ICML 2017. arXiv 1706.04599.
- Gillick, Cox. "Some statistical issues in the comparison of speech recognition algorithms." ICASSP 1989, 532-535.
- Lamel, Gauvain, Adda. "Lightly supervised and unsupervised acoustic model training." Computer Speech & Language 16(1), 2002, 115-129.
- "Qwen3-ASR Technical Report." arXiv 2601.21337 (2026).
- "Learning to Break the Loop: Analyzing and Mitigating Repetitions for Neural Text Generation." arXiv 2206.02369.
- "Updating Only Encoders Prevents Catastrophic Forgetting of End-to-End ASR Models." arXiv 2207.00216.

Taken from ADR 0015's evidence register, by its numbers, as opened there and not re-opened here: E20, E22 (context lists), E24, E26, E68 (machine labels), E29, E64 (references made from a system's output), E37 (seeds and data order), E38, E39 (bootstrap for speech recognition), E48, E49 (forgetting and weight averaging), E54, E78 (entities).

## 13. Five questions, answered directly

**1. What did we actually learn?**
That the reference recipe works and is reproducible (24.7 % to 7.9 % word errors, every dev day, a quarter of a point across seeds); that nothing tried improves on it; that gold alone is clearly worse than gold with silver; that context words given this way harm a trained model; that fine-tuned models write nothing on silence without being taught to; that they are worse than the untrained model on words they never saw; and that they sometimes loop in a way the record's count missed.

**2. What do we think we learned but have not demonstrated?**
That the P25 start is unnecessary (one seed). That human-corrected training labels add nothing (one seed, and a reference made of the same drafts as the silver). That short empty calls are harmless (44 short calls cannot say). That L3 and A1 improve times (chance explains it). That 7.9 % and "97 % unit precision" are levels a new day would show (four days, six hours over-represented, a reference that is mostly the draft). And nothing at all about a larger model.

**3. What was the most surprising result?**
That fitting the model to the county makes it worse at the county's new words: 57 % wrong against 46 % for the model it started from, in every seed and from either start, while every other kind of word improves by between 33 % and 97 %. Close behind: the two starting models, 11 points apart untrained, end on the same count of 394 errors.

**4. What is the strongest potential contribution to the scientific literature?**
A measured anatomy of what closed-domain fine-tuning of an LLM-based speech model changes: large gains on seen vocabulary, units and numbers from minutes of compute and machine labels, with no benefit from a domain-adapted start, paid for in unseen-word accuracy, list-valid errors and hidden decoding loops, none of which the word error rate shows. With it, a short methods note on reading one-seed screens. It needs references made another way for a sample, seeds for two arms, and a full statement of how every label was made.

**5. If we could fund only one additional experiment, what should it be and why?**
Three seeds of one new arm: the reference recipe from **stock Qwen/Qwen3-ASR-0.6B on checked silver alone**, read against A0's three seeds on the existing dev calls and on about 60 calls of a dev day whose references were drafted by a route that shares nothing with the arms. It costs about 45 minutes of GPU for the three runs (about $1.50, beside a session's setup) and one normal correction session. It tests, in one step, the two results everything else turns on (the start does not matter; gold training labels do not matter), with the two weaknesses that make them preliminary today removed (one seed; a draft-derived reference). If it holds, the method needs no domain checkpoint and no labeling budget for training, which is what would let another county repeat it and what a paper could claim. If it fails, the failure says which of the two ingredients carries weight. Either way the unseen-word result should be read on the same runs, because it is the limit that will remain.
