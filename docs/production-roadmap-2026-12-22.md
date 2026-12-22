# From screen to service: assessment and roadmap for a usable county dispatch transcription system

Written 2026-12-22 (US Eastern) by Claude at Frank's request. Status: a proposal. It decides nothing, launches nothing and changes no ADR; every launch, commit and purchase in it still needs Frank's word.

## What changed, and what this is

- **The objective** (Frank, 2026-12-22): the primary aim is now a highly accurate, usable county-specific dispatch transcription system for his own scanner and incident dashboard, as soon as practical. Publication, further ablations and compute research are deprioritized. Every research artifact and result stays as it is.
- **The working baseline** is the A0 reference recipe of `mcfrs-asr-3` unless compelling evidence turns up against it. Nothing found here does.
- **What this document is:** a measurement of where the system stands end to end today, a ranking of what is still wrong, and a prioritized plan in three columns: deploy now, needs training, needs engineering.
- **What it is not:** a validation. Every number is from the four dev days, on 192 fully heard full-length calls and 35 short ones, one annotator, a reference that is mostly a corrected machine draft (the review of 2026-12-22, finding 18). **The system is not operationally validated and must not be presented as such.** The frozen test days were not opened. No cloud speech service is used or proposed. Nothing was launched on AWS today.
- **What was run today for it:** read-only scripts on the Pi over the dev calls and the corpus (counts only), and the existing matcher (`mcfrs_transcribe/match.py`, `claude-haiku-5-5`) on the dev speech calls, twice: 538 requests for section 1 and about 1,600 for the prompt probe of section 13. Transcript text and talkgroup name only, as ADR 0005 allows; about $0.50 together by the documented price (the bill was not read). No file in the repository was changed by either.

## The roadmap in one table

Priority runs top to bottom inside each column. "Now" means with what exists today and no new training.

| | Deploy now | Needs training | Needs engineering |
|---|---|---|---|
| 1 | **Daily shadow transcription:** serve `a0-s1`'s checkpoint over each day's calls inside the labeling session that already runs, and keep its transcripts and token lists. No new machine, about a quarter of an hour of the GPU a day | **Next run (`mcfrs-asr-5`): the A0 recipe on the grown corpus, with short calls that have words in training for the first time.** When the readiness rule of section 3 fires, about a week out | **An inference host that is not the Pi,** with a queue and a worker (section 10). This is the one purchase or assignment decision that gates "live" |
| 2 | **The bucket census and the readiness line** in the routine that follows each labeling update (section 3): pure code, no GPU | **Street coverage:** the corpus alone will not close it (15 % of the county's streets seen; section 5). A synthetic street set or constrained rescoring has to be tried as one arm | **The dispatch event:** a deterministic reader for transcripts in the guide's form, the matcher as fallback, and the event format this repo owns and has not written (section 7) |
| 3 | **A serving guard:** new tokens capped by audio length, and loops counted from the raw token lists (section 6) | **A second checkpoint for agreement** (another seed of the same build), served beside the first for critical fields (section 8) | **County validation:** address points, cross streets, box areas, roster, clock, as a service that marks each field verified, unverified or suspect and never replaces (section 7) |
| 4 | **Validation from parts that exist:** the county street list, the recorder's clock, agreement between the three seeds already trained, token confidence. Applied to stored transcripts, they already sort fields well (section 8) | | **Stitching:** fragments joined to their neighbor, short calls classified, more than one incident split (section 9) |
| 5 | **Three definitions in the matcher's prompt** (section 13): measured today, 15 more dispatches in 192 with every field agreeing, and half the run-to-run variation. A small code change, test first | | **Shadow store, daily report, warnings** (sections 10 and 11), then the unverified feed into the incidents dashboard |
| 6 | **Housekeeping that protects the above:** copy the chosen checkpoint to `models/` before `checkpoints/` goes cold; refresh the roster (28 of 31 units the checks call off-roster were right); hear one dev call again | | |

## 1. Where the system stands end to end today

"End to end" here means: the fine-tuned model's transcript, then field extraction, compared with the same extraction run on the human-corrected text of the same call. Two extractions were measured: the existing matcher, and a plain reading of the guide's fixed form (commas, "cross street", "box area", the closing time) written for this measurement.

**Fully heard full-length dev calls (192), `a0-s1` with the existing matcher**

| Field | Right, of calls where the reference has it |
|---|---|
| Level (ALS 1, ALS 2, BLS) | 121/122 (99.2 %) |
| Assigned talkgroup | 165/167 (98.8 %) |
| Units (the whole set) | 161/178 (90.4 %) |
| Time | 90/103 (87.4 %) |
| Box area | 136/157 (86.6 %) |
| Call type | 151/183 (82.5 %) |
| Cross street | 126/177 (71.2 %) |
| Address | 97/180 (53.9 %) |
| **Every field of the dispatch** | **48/192 (25.0 %)** |
| Units, address, call type and box area together | 70/192 (36.5 %) |
| Everything but the two streets | 112/192 (58.3 %) |

**The same calls, plain reading of the guide's form, three seeds of A0 and the untrained model**

| Field | A0 seeds 1, 2, 3 | Untrained qwen3-asr-p25-0.6B |
|---|---|---|
| Unit set | 168, 162, 168 of 177 (94.9 %, 91.5 %, 94.9 %) | 91 (51.4 %) |
| Address, number and street | 107, 115, 115 of 172 (62.2 %, 66.9 %, 66.9 %) | 53 (30.8 %) |
| of which the number / the street | 157, 162, 154 / 117, 122, 126 | 78 / 110 |
| Cross street | 118, 115, 108 of 161 (73.3 %, 71.4 %, 67.1 %) | 86 (53.4 %) |
| Call type item | 155, 153, 154 of 179 (86.6 %, 85.5 %, 86.0 %) | 14 (7.8 %) |
| Level | 121 of 121 each | 87 (71.9 %) |
| Talkgroup | 164 of 165 each | 131 (79.4 %) |
| Box area | 139, 140, 136 of 153 (90.8 %, 91.5 %, 88.9 %) | 65 (42.5 %) |
| Time | 106, 107, 106 of 125 (84.8 %, 85.6 %, 84.8 %) | 47 (37.6 %) |
| **Every field** | **68, 65, 62 of 192 (35.4 %, 33.9 %, 32.3 %)** | 3 (1.6 %) |

- **Reading.** About one full dispatch in three comes out with every field exactly as the corrected text has it; with the existing matcher, one in four. Units, level and talkgroup are in good shape. Streets are not: the address is right on 54 to 67 % of calls and the cross street on 67 to 73 %.
- **The matcher adds noise on addresses** (54 % against 62 to 67 % for the plain reading): it rewrites free text, and the two rewrites of nearly the same words do not always agree. It costs almost nothing (about 10,100 cached and 100 new input tokens and 235 output tokens a call, roughly $0.0002), so cost is no reason to drop it; consistency is a reason to read the guide's form with code first.
- **Measured again later the same day** (section 13): a second run of the same prompt, counted the same way but for small details, gave 53 of 192 where the table above has 48, and the same corrected text asked twice came back different on 25 of 192 calls. With three definitions rewritten it gave 68 of 192 (35.4 %), level with the plain reading.
- **Short calls (35 fully heard):** every field right on 25, 23 and 22 for the three seeds, 19 with the matcher. Most short calls are fragments with few fields to get wrong (section 9).
- **What validation exists today.** The matcher checks units against known unit types, the call type against the county's table, the level, the talkgroup and the form of the time. **Address, cross street and box area are "unchecked" in it.** The county street check (`street_check.py`) exists as a hint for the correction page. The general checks that admit silver (a unit on the roster, a time near the clock) pass 122 of `a0-s1`'s 192 transcripts, and they also fail 63 of the 192 corrected texts themselves, so they are an admission rule for training, not a validity signal for a live event.
- **A caution on these numbers.** Exact agreement with the corrected text is strict: a street spelled one letter off is wrong, as it would be on a map. It is also generous in another way: the corrected text is mostly the machine draft the model was trained to imitate.

## 2. What is still wrong, ranked by how many dispatches it breaks

A0, mean of the three seeds, on the 227 fully heard dev calls with speech (192 full-length, 35 short). A call counts under every field it gets wrong.

| Rank | Field | Calls it breaks | Share of the calls that have it | Calls where it is the only field wrong |
|---|---|---|---|---|
| 1 | Address (number and street) | 64.7 | 35.7 % of 181 | 32.0 |
| 2 | Cross street | 51.0 | 30.5 % of 167 | 20.7 |
| 3 | Call type item | 29.0 | 15.6 % of 186 | 12.3 |
| 4 | Time | 26.7 | 19.6 % of 136 | 9.0 |
| 5 | Box area | 20.3 | 12.4 % of 164 | 7.3 |
| 6 | Unit set | 13.0 | 6.7 % of 193 | 3.7 |
| 7 | Talkgroup | 5.0 | 2.9 % of 174 | 1.3 |
| 8 | Level | 1.0 | 0.8 % of 125 | 0.0 |

138.7 of the 227 calls (61 %) have at least one field wrong; 86.3 of them exactly one.

**What is behind each, and what can be done about it**

| Field | What the errors are (`a0-s1`) | Detectable today? | Fix |
|---|---|---|---|
| Streets | 59 of 183 address streets wrong: 47 are not on the county's list at all, 5 are on it without that house number, 7 are real streets that were not said. House number wrong on 17 | **Yes, mostly:** "not on the list" catches 47 of 59, and only 3 of the 50 streets it flags were right | validation (7), acoustic verification (8), coverage (5) |
| Call type | free wording; the matcher maps 90 % of transcripts to the county's table | partly: "unmatched" is right 10 of 18 times, "matched" 141 of 166 | the county table in the reader; more data |
| Time | a wrong or missing closing time | **Yes:** a time within the clock's slack is right 99 of 101 times, outside it 17 of 36 | take the event's time from the recorder; keep the spoken one as a check |
| Box area | digits misheard; 14 written where none was said (three seeds) | partly: right 143 of 156 when both other seeds agree, 6 of 12 when they do not | box area against the address on the map (7) |
| Units | 9 wrong of 313 written; 11 missed | partly: token confidence catches 6 of the 9 at a cost of flagging 7 % | second decode (8); roster refresh |

By kind of word (the review's section 6): words seen fewer than ten times in training, or never, are 9 % of the reference and carry 49 % of the remaining substitutions and deletions. Street names are most of them.

## 3. Sorting calls into training buckets, and knowing when to train again

This is the part Frank asked for on the way: how the daily routine could sort every call by code, so that "are we ready to train again" is a line it prints, not a judgment made each time.

### 3.1 How it runs today

- **The labeling update** (a GPU session, Frank's word each time) transcribes new archive calls of 8 seconds or more with three engines and merges them into a draft.
- **Free checks** then mark which drafts may train, and a routine on the Pi, with no GPU, prepares the correction page's list and backs up.
- **A call's fate is already decided by code in four places** that do not know of each other: the label's `checks` flag, the correction page's list, the dataset build's exclusions (`stats.json`), and the short-call rules. No one place says how much of each kind exists or what changed since the last build.

### 3.2 The buckets

Every call of the corpus falls in exactly one, by rules that need no listening. Counted on the Pi today (2026-12-22, 16:35), training days only for the T, H and X rows:

| Bucket | Rule | Calls | Hours | In the last build |
|---|---|---|---|---|
| **T0** gold with words | a person's label, no marker, not unsure, 60 s or less | 219 | 0.76 | all |
| **T1** checked silver | a machine draft that passed its checks | 1,889 | 6.76 | all |
| **T-empty**, full length | no speech, gold or by rule, 8 s or more | 12 | 0.04 | all |
| **T-empty**, short | no speech, under 8 s | 264 | 0.20 | none (left out by rule since ADR 0015 action 6) |
| **H** waiting | a machine draft that fails its checks | 1,741 | 5.77 | none |
| **X** not usable as is | gold with a marker or unsure | 26 | 0.08 | none |
| Held out, dev days | gold / not gold | 281 / 1,213 | 0.85 / 4.07 | never |
| Held out, test days | not opened here | 993 | 3.21 | never |

- **The whole corpus:** 6,638 calls, 21.74 hours. **Train-ready: 2,120 calls, 7.57 hours** (exactly the reference build). **Waiting on training days: 1,741 calls, 5.77 hours,** more than three quarters of the size of the training set.
- **Why they fail,** for the 1,578 judged by the general checks alone: a marker alone 509; marker with unit or time 530; unit 234; time 168; unit and time 137. So 1,039 of them are drafts where the three engines left the merge unsure. (The other 163 are drafts made another way than the plain merge, with their own check.)
- **What is in the waiting buckets that the model has never seen:** 886 word types new to the last build, in 715 of the 1,741 calls. Some are misspellings; the rest are the streets and places the model is worst at.
- **Not in the corpus at all:** calls of 2 to 8 seconds with speech. The archive takes in about 292 of them a day (0.37 hours), a separate short-call corpus on the Pi holds 5,530 (6.99 hours) with no label, and no model has ever trained on one.

Two buckets do not exist yet and are the most valuable (section 4): **E, the model was wrong and the label is verified** (it needs the deployed model's transcript of each call, which daily shadow transcription gives), and **S, short calls with words**.

### 3.3 Where the sort belongs

One module, run on the Pi after each labeling update's merge and checks and before the correction page's list is written, that:

1. assigns every call its bucket from the manifest, the label in force, the check results and the splits file;
2. writes one small file a day (bucket, calls, hours, and the same for calls not in the last build);
3. writes the correction page's list (the file `bakeoff label --first` takes) from bucket H by the order of section 4;
4. prints the readiness line of 3.4.

It follows the pattern the repo already uses for the page's list and for S3's context boxes: the tracked part takes lists as input files and says nothing of where a list comes from. The dataset build can then take "T0 + T1 + T-empty (full length) + S" by name, and its `stats.json` and the census agree by construction.

### 3.4 Ready to train again

Training is not the scarce thing: one model is 2.6 minutes of GPU. What is scarce is the evidence that a new model is better and Frank's attention for a launch. So the rule is about **whether a new build would differ enough to be worth a look**, and it is stated in quantities the census prints:

| Trigger (any one) | Threshold | Today | Why this one |
|---|---|---|---|
| Train-ready hours since the last build | +50 % (11.4 h) | +0 % (7.57 h; update 12 has two days waiting) | each doubling of the training text has cut unseen words on dev by about a quarter (12.9 %, 9.7 %, 6.9 %, 5.3 % at 265, 530, 1,060, 2,120 lines) |
| New street names in train-ready labels, on the county's list, not in the last build | 150 | 0 | streets are ranks 1 and 2 of section 2 |
| Bucket E: calls the deployed model got wrong whose label is verified | 300 | not counted yet | these are the examples that teach; the rest mostly confirm |
| Bucket S: short calls with words, train-ready | 300 | 0 | a kind of audio the model has never trained on and meets 290 times a day |

**And two conditions that must hold before any of them counts:** the last model's shadow numbers are in hand to compare against, and no labeling update is half done (a build is made after the routine that follows an update, never before).

- **Cadence.** At about one train-ready hour a day (section 5) the first trigger fires roughly every four to five days at first and then more slowly. A sensible ceiling is one training session a week, about 40 minutes and $1.25 on the card `mcfrs-asr-3` used, each with Frank's word.
- **What "better" means when it runs** is section 12: the same dev calls, the same paired reading, plus the shadow store's numbers on calls no one chose.

## 4. Active learning: which calls a person should correct

The correction page already takes a list of calls to serve first. The proposal leaves everything about held-out days as it is (a held-out call must never be chosen by what is in it) and orders the training days' part of the list by a score.

**For training days, in this order:**

| Rank | Calls | Why they are worth a correction | Signal |
|---|---|---|---|
| 1 | Bucket H calls the deployed model also fails (the model is wrong and no machine label is trusted) | a correction here is the only way this call ever trains, and it is known to be a call the model fails | the model's transcript fails the draft's checks too; fewest failed checks first |
| 2 | A street on the county's list that no training label contains | one confirmation adds a street to the model's vocabulary; usually the draft is right, so it takes seconds | street check plus the last build's vocabulary |
| 3 | A street not on the county's list, written with low confidence | 47 of 50 such streets were wrong on dev; the correction teaches the spelling | street check; lowest token log-probability on the street |
| 4 | Unit or number in doubt: seeds or engines disagree, or a low-confidence unit number, house number or box area | the fields a dispatch event is built from | agreement and token confidence (section 8) |
| 5 | High disagreement among the engines and the model with none of the above | general difficulty | pairwise word distance |
| never | Confident, verified, typical calls | they train as silver unheard | |

- **What the data say about the signals:** `a0-s1`'s calls sorted by mean token log-probability have word error rates of 17.9 %, 10.5 %, 6.7 % and 2.7 % by quartile, lowest confidence first. A street whose lowest token log-probability is above −0.05 was right 74 of 75 times; below it, 50 of 108.
- **A budget, not a backlog.** The page shows the top 25 a day and the census says how many of each rank are waiting. Seconds spent per call should be logged by the page, so that the value of an hour of listening can be measured.
- **Machine help before a person's:** drafts in bucket H can be merged again with the fine-tuned model's transcript beside the three engines'. It is by far the best of the four on this audio (8 % against 25 to 32 % word errors), so many markers should resolve and the draft may pass its checks with no listening. That makes a label partly the model's own output, so the route is recorded with the label and such labels are never used on a held-out day.
- **Held-out days** keep their random draw. Dev gold also needs the one call marked "no speech" that every system transcribes heard again.

## 5. Growing the corpus, unseen words, and plausible units

### 5.1 Toward 30 to 50 hours

| Source | Rate or size | Note |
|---|---|---|
| Calls of 8 to 60 s arriving | 335 a day, 1.16 h | no call over 60 s in 22 days |
| Train-ready yield | 0.22 to 1.34 h a training day | it follows the share of a day's drafts that pass their checks; about 1 h on the four best days |
| The waiting buckets | 5.77 h once | re-merge with the model's transcript, then the correction page |
| Calls of 2 to 8 s | 292 a day, 0.37 h; 6.99 h already selected | new kind; needs its own rule for what is trustworthy |
| Dev-day calls that are not gold | 4.07 h | stay held out |

- **Arithmetic.** From 7.57 hours, at about one train-ready hour per training day (the rate of the better days), with between a fifth and a third of days held out (a third so far: 7 of 21), 30 hours is 28 to 34 calendar days away (2027-01-19 to 01-25) and 50 hours 53 to 64 (mid to late February). At the rate of the other days (0.45 hours) both take twice as long. The waiting bucket and short calls could bring 30 hours forward by a week.
- **A date that matters:** collecting stops by itself on **2027-01-29** (ADR 0009, a hard stop Frank set on 2026-12-11). By then the corpus would hold about 33 to 38 train-ready hours at the better rate, a few more if the waiting calls are recovered. Reaching 50, and running anything live afterwards, needs that decision revisited: a live system has to read new audio, though it need not keep all of it.
- **Storage.** The Pi's card has 8.9 GB free of 29; the archive grows about 0.1 GB a day and the label corpus with it. It lasts to the stop date with little to spare and should be watched by the daily routine.
- **Cost of labeling** as done now: three engines on a GPU plus a merge by a large model at about $0.015 a call (ADR 0009's figure), near $5 a day at 335 calls. Daily shadow transcription makes most of that avoidable later: where the fine-tuned model's transcript passes its checks and a second decode agrees, no merge is needed, and only the rest go to the three engines and the merge.

### 5.2 Unseen words will not be closed by hours alone

- The training text names **1,760 of the county's 11,453 streets (15.4 %)**, 1,188 of them once.
- **133 of 357 street mentions on dev (37 %)** name a street on the county's list that no training label contains.
- Unseen words fall by about a quarter per doubling of the text. From 5.3 % of words now: about 3.9 % at 15 hours, 2.9 % at 30, 2.4 % at 50. For streets specifically the tail is longer: roughly one mention in five would still be new at 30 hours.
- So three things are needed together, in order of readiness:
  1. **Detect and hold** (now): a street not on the county's list is flagged and shown as heard, never replaced (section 7).
  2. **Verify acoustically** (engineering): candidates from the map near the box area, accepted only on acoustic evidence (section 8).
  3. **Teach** (training): prioritized corrections of new streets (section 4, ranks 2 and 3), and one arm that tries a synthetic set (the county's street names spoken by a speech synthesizer inside dispatch sentences and passed through the P25 voice codec). Whether synthetic audio helps or teaches the wrong voice is unknown; it is an experiment, costed with section 12.
- The cheap experiment from the review still stands: averaging the fine-tuned weights with the start's at three mixes, served, to see whether accuracy on unseen words can be bought back and at what price. It needs no training.

### 5.3 Plausible but wrong units

- **Size:** `a0-s1` writes 313 units on fully heard dev calls and 9 are wrong; across the three seeds 32 of 41 wrong units are on the roster, against 3 of 28 for the untrained model. A roster check therefore cannot find them. It also misfires: 28 of the 31 units it calls off-roster were right, so the pinned roster is stale and should be refreshed from its public source before it is used for anything.
- **What does find them** (section 8 has the table): the lowest token log-probability on the unit's number (6 of 9 wrong units caught while keeping 93 % of units as confident); agreement of a second fine-tuned checkpoint; a second engine naming the same unit (142 of 142 right when two or more of the labeling engines agree).
- **What to do with a doubtful unit:** show it, mark it unverified, never drop or swap it. Units missed are as costly as units wrong: of 11 the gold names and `a0-s1` does not, another seed has 4 and a labeling engine 5, so a second decode recovers some.

## 6. Detecting loops, truncation, invented text and failed transcription

Every check below runs on what a transcription already returns (text, the raw token list with log-probabilities, seconds of audio, seconds of inference). None needs a second model.

| Failure | What was measured | Detector | Action |
|---|---|---|---|
| **Loop to the token limit** | 9 loops in 3,091 transcriptions by the trained arms; each wrote 45 to 190 tokens per second of audio, where 2,941 normal transcripts wrote at most 10.3 (median 4.3) | generated tokens per second of audio above 12, or the limit reached; counted from the raw token list, never from the tidied text | mark the transcription failed; keep the raw tokens; retry once with the second checkpoint; show "not transcribed", never the collapsed text |
| **The same, prevented** | a cap of 30 tokens plus 12 per second of audio would have cut none of 6,991 normal dev transcripts | the cap itself, as a serving option | a loop then ends in about 2 seconds instead of 15 |
| **Text on a call without speech** | the fine-tuned model writes one token (the end) on 11 of 11 genuine no-speech dev calls and 12 of 12 noise clips; the untrained one writes its 17-word sentence | the tone detector that exists (`bakeoff/tones.py`) and a transcript on a call it marks as tone only; the untrained model's sentence as a literal string to refuse | flag; never an event from a tone |
| **Truncation or a dropped call** | rare: 9 transcripts over 11 arms lost half or more of a reference of six words or more without looping, and their token rates look normal, so rate does not find them | a dispatch that does not end in a time or a box area (the existing check); disagreement with the second checkpoint; a mean token log-probability in the lowest quarter (word error rate 17.9 % there against 2.7 % in the highest) | mark the event incomplete; queue for the correction page |
| **Empty output on speech** | none in 269 dev speech calls for any system | empty text on a call of 2 seconds or more that is not a tone | retry once; then "not transcribed" |
| **The service itself** | a serving step lost its network for 8 minutes on 2026-12-22 and recovered | request timeout, queue age, heartbeat (section 10) | retry with backoff; warn when the oldest waiting call is older than a few minutes |

Two rules that follow from the review: the count of loops comes from generated tokens (the session's own count missed 8 of 9), and a confidence threshold cannot find a loop (loops are written at a mean log-probability of −0.008 to −0.04).

## 7. County validation: verified, unverified, suspect, and never replaced

### 7.1 What exists

- **In the matcher:** unit type known, call type in the county's table, level, talkgroup in the table, a time of the right form. Address, cross street and box area are marked "unchecked".
- **Beside it:** the county's street list with house-number ranges (11,453 streets; `street_check.py`), a list of box areas, the apparatus roster and nomenclature (in `mcfrs-incidents`), the recorder's clock check (in `silver_checks.py`).
- **Not built:** address points, which streets cross where, which box area an address lies in, anything across calls.

### 7.2 The design

One service takes the fields of a dispatch and returns, for each, a state and its reasons. It never changes a value.

| Field | Checked against | Verified when | Suspect when |
|---|---|---|---|
| Street | the county's street list | on the list **and** an acoustic signal agrees (section 8) | not on the list (47 of 50 such streets were wrong on dev) |
| House number | the street's ranges, then address points | a real address on that street, and an acoustic signal agrees | no such number on the street (right 6 of 16 times as a whole address) |
| Cross street | intersections near that address | it crosses or adjoins the address street near that number | on the list but nowhere near |
| Box area | the box-area list; the address's box on the map | the address lies in that box, or the two readings of the box agree | the address lies in another box |
| Units | nomenclature; roster | a known unit type, and an acoustic signal agrees | unknown unit type. **Off-roster alone is not suspect:** 28 of 31 such units were right |
| Call type, level | the county's table | in the table, level consistent with the type | not in the table |
| Talkgroup | the talkgroup table | in the table | not in it |
| Time | the recorder's clock | within the clock's slack (right 99 of 101 times) | outside it (right 17 of 36): the event then carries the recorder's time, and the spoken time is shown as heard |

- **Three states, shown as such:** *verified* (a list supports it and the audio does, by section 8), *unverified* (nothing against it, nothing independent for it), *suspect* (a list contradicts it). The dashboard shows the value as heard in every state.
- **Suggestions are a separate thing.** For a suspect street the service may list the nearest names on the county's list that lie in the stated box area. A suggestion is displayed as a suggestion. It becomes the value only through section 8 or through a person.
- **Across fields:** the address, the cross street and the box area check one another, which is evidence no single field has. Three that agree on the map are far less likely to be wrong together than one that is on a list.
- **Across time:** two dispatches within a few minutes to the same address are one incident with an update, not two; a unit sent to two incidents minutes apart is flagged; a fragment inherits the incident of its neighbor (section 9).
- **What it needs that does not exist in tracked code:** address points and box-area shapes from the county's public map data (ADR 0010 covers streets and places), an intersection table derived from them, a refreshed roster, and a small store of recent events for the checks across time.
- **Where it runs:** beside the event builder, on the inference host. It is lookups in local tables: no network, no model.

### 7.3 What validation alone already buys

Applied to `a0-s1`'s stored dev transcripts with only the street list:

| Address group | Share of the 183 addresses written | Right |
|---|---|---|
| Street on the county's list | 117 (63.9 %) | 105 (89.7 %) |
| Street not on the list | 50 (27.3 %) | 3 (6.0 %) |
| House number not on that street | 16 (8.7 %) | 6 (37.5 %) |

So with nothing new trained, the dashboard can already say which two thirds of addresses to trust at about 90 % and which quarter are almost certainly wrong.

## 8. Independent acoustic verification of uncertain critical fields

**The rule Frank set:** an uncertain field is never replaced because another value is geographically or roster-plausible. Plausibility can raise a flag or propose a candidate. Only evidence from the audio can verify a value or choose between candidates.

**Four kinds of acoustic evidence, with what each is worth on the dev calls** (`a0-s1`'s own fields, fully heard calls):

| Evidence | Units (313 written, 304 right) | Address (183 written, 114 right) | Box area (168, 149 right) | Time (137, 116 right) |
|---|---|---|---|---|
| **Token confidence** (lowest log-probability on the field's tokens; ranks right above wrong with probability) | 0.85 | 0.88; street alone 0.92 | 0.63 | 0.91 |
| at a threshold of −0.05: kept, and right among kept | 291 kept, 288 right (99.0 %); 6 of 9 wrong ones caught | street: 75 kept, 74 right; 58 of 59 wrong streets caught | weak: 89 kept, 83 right | 104 kept, 101 right; 18 of 21 wrong caught |
| **A second fine-tuned checkpoint agrees** (the two other seeds) | both: 291 of 296 right (98.3 %) | both: 98 of 112 (87.5 %); neither: 3 of 42 (7.1 %) | both: 143 of 156 (91.7 %) | both: 107 of 109 (98.2 %) |
| **An independent engine agrees** (the three labeling engines) | two or more: 142 of 142; none: 75 of 82 | all three wrote the street: 82 of 88 streets right; none did: 15 of 55 | one or more: 117 of 121 (96.7 %); none: 32 of 47 | not measured |
| **Rescoring candidates against the audio** (the model scores each candidate reading of the same audio) | not built | not built | not built | not needed (the clock) |

**Combined with the list checks of section 7, for the address:**

| Rule | Addresses it verifies | Right among them | Wrong addresses left unverified |
|---|---|---|---|
| Street on the list | 117 of 183 (63.9 %) | 105 (89.7 %) | 57 of 69 |
| On the list, and both other seeds agree | 96 (52.5 %) | 92 (95.8 %) | 65 of 69 |
| On the list, both seeds agree, and a labeling engine wrote the street | 83 (45.4 %) | 81 (97.6 %) | 67 of 69 |

- **What this supports now:** a "verified" tier that covers about half of addresses at 96 to 98 %, nearly all units at 98 to 99 %, and times at 98 %, built from one extra decode and tables. The other half stays "unverified" or "suspect" and says so.
- **Cost of the second decode:** a second checkpoint doubles inference (about 1.5 s more a call on the card measured). Another seed of the same build is the cheap choice. An engine of a different family is more independent and less accurate; stock Qwen/Qwen3-ASR-1.7B is the candidate worth one test because it is the best of all systems on unseen words.
- **Rescoring is the piece that could raise coverage, and it is unproven.** For a suspect street, take the candidates the map offers inside the stated box area, have the model score the transcript with each candidate in place against the same audio, and accept a candidate only when it beats what was first heard and the runner-up by a margin set on held-out calls. It needs a scoring path in the server and an evaluation before it is trusted. Until then a suspect street stays suspect.
- **A caution on these numbers:** thresholds read off 183 addresses and 9 wrong units will move. They are for building the first version; shadow mode (section 11) is where they get set.

## 9. Short transmissions, fragments and more than one incident

**What the channel carries** (17 full archive days): about 443 transmissions a day under 2 seconds, 292 of 2 to 8 seconds and 335 of 8 to 60 seconds. None ran over 60 seconds in the 22 days the archive covers.

**What the dev gold says about their shape:**

| | Full-length (225 with speech) | Short (44 with speech) |
|---|---|---|
| A whole dispatch (address, units, and a box area or time) | 155 | 1 |
| Opens late (units, no address) | 33 | 18 |
| Stops early (address, no units) | 15 | 7 |
| Neither (other traffic) | 22 | 18 |
| Marked incomplete / clipped | 89 / 34 | 27 / 22 |
| Two or more box areas in one transmission | 0 | 0 |

So 70 of 225 full-length calls and nearly every short one are not a whole dispatch. No transmission with two dispatches was seen in 269.

**Handling:**

1. **Under 2 seconds:** not transcribed. Counted, and passed to the tone detector, since the box-alarm tone matters by itself.
2. **Every call of 2 seconds or more is transcribed,** short or not. The model has never trained on short speech and reads it at about 15.6 % word errors against 7.9 %; section 12 changes that first.
3. **Classify before building an event:** tone or no speech; whole dispatch; opening fragment; closing fragment; other traffic (acknowledgements, units calling). The classes fall out of which fields are present, as in the table.
4. **Stitch fragments:** an opening and a closing fragment on the same talkgroup within 30 seconds become one event, marked as stitched, with both recordings attached. A fragment with no partner within the window is shown as a fragment and makes no incident by itself unless it carries both an address and units.
5. **Other traffic is kept as transcript and makes no event.**
6. **More than one incident in a transmission:** a second address or call type after a closing time or box area starts a second event; both are marked for review. With none seen yet, this stays a guard, and the count of times it fires is a line in the daily report.
7. **Repeats:** a dispatch read twice is one incident; the second reading is a chance to verify the first (two decodes of different audio agreeing is the strongest evidence in section 8).

## 10. Deployment: where inference runs, what it costs, and how it fails safely

### 10.1 The load

| | Per day | Note |
|---|---|---|
| Transmissions | about 1,070 | 443 under 2 s (not transcribed) |
| Calls to transcribe (2 s or more) | about 630, 1.5 hours of audio | one every 2 to 3 minutes on average, in bursts |
| Inference on the card measured (one call at a time) | 1.5 s a call median, 2.1 s at the 95th percentile, 7.3 s the slowest of 281 | 30.5 ms a token, the GPU at about 17 % use: the token loop is the cost, not the card. About 3 GB of GPU memory while serving (samples between 2 and 3.5 GB) |
| Matching, if every call went to the matcher | about 10,200 input tokens (10,100 cached) and 235 output a call | about 15 cents a day at the documented price of `claude-haiku-5-5` while the cache holds, up to about twice that with lapses in quiet hours |

A dispatch is over in 12 seconds and nothing here needs more than a few seconds a call, so **any host that runs the model near real time is fast enough; the question is which host.**

### 10.2 The Pi stays the scanner

- The Pi (4 cores, 8 GB, load about 0.6, 8.9 GB of 29 free) decodes the control channel, records calls, streams audio and hosts other projects' services.
- **No model runs on it.** A four-thread engine browned it out once (its supply is limited) and the reboot handed the dongle to another service; the C engine for this model family needs all four cores at 1.25 times real time and 2.7 GB. Frank's instruction is the same: do not compete with decoding.
- **What the Pi does for inference is hand over files.** When the recorder closes a call, a small job pushes the audio and its recorder record to the inference host over the home network (or the host pulls them). That is a file copy: negligible processor, no new service that touches the dongle, and it lives in this repo, not in the scanner's.

### 10.3 Hosts, compared

| Option | Latency | Money | What it needs | Verdict |
|---|---|---|---|---|
| **A. Daily batch inside the labeling session** | a day | about a quarter hour more of the GPU session that already runs | an engine entry for the checkpoint; Frank's word, as for every launch | **Now.** It is shadow mode without a host |
| **B. A small always-on machine at home with an NVIDIA GPU** (6 GB of GPU memory holds one checkpoint with room, 8 GB two) | seconds | the machine, once; a few dollars a month of electricity at tens of watts | a purchase or a spare machine; Linux; a place on the home network that the Pi can reach | **The target for live.** Price it before deciding; I have not |
| **C. The PowerSpec PC** (6 cores, an AMD GPU without CUDA, Windows, on an isolated network) | several seconds a call on its processor with the C engine, if the fine-tuned checkpoint loads there | none | a home-network decision, a Linux environment on a family PC, a conversion of the checkpoint, and a test that it is fast enough | possible with no purchase; fragile |
| **D. A GPU instance on AWS, always on** | seconds | at the $1.861 an hour of the card `mcfrs-asr-3` used, about $1,340 a month; a smaller GPU instance is still several hundred | a long-lived instance declared as such (the compute rule of `~/code/CLAUDE.md`) | not for a personal system |
| **E. AWS in bursts** (a launch every hour or so) | up to the interval, plus minutes to start | a launch's minimum many times a day | automation of launches that today need Frank's word each time | not worth it beyond A |

The checkpoint has to leave cold storage's path first: `checkpoints/` in the labels bucket goes cold 45 days after upload (ADR 0013), so the one to serve is copied to `models/`. That is a bucket write and needs Frank's word.

### 10.4 The service, on whichever host

1. **Inbox.** Calls arrive as files named by clip ID. Arrival is idempotent: a clip already transcribed is skipped.
2. **Queue.** First in, first out by the call's end time. When the oldest waiting call is more than two minutes old, the worker takes the newest first and works the backlog behind it, so the live view stays live after an outage.
3. **Worker.** One process, the model loaded once, one call at a time (the same-bytes property was shown that way). Token cap by audio length; 30-second timeout; one retry.
4. **Checks of section 6,** then the second decode for calls that carry critical fields.
5. **Event builder and validation** (sections 7 and 9).
6. **Store.** One row per call: clip ID, model and checkpoint hash, transcript, raw token list, the checks' results, each field's state and reasons, seconds of inference, time received and time done.
7. **Out.** To the incidents dashboard through its own ingest, every event marked unverified until the bar of ADR 0009 is met on the test days.

**Failure recovery**

| What fails | What happens |
|---|---|
| The host is down | the Pi keeps recording as now; files wait; on return the worker goes newest first, then backfills |
| The Pi cannot reach the host | the push retries; nothing on the Pi blocks on it |
| The model server dies | the supervisor restarts it; calls in flight are retried once |
| A call loops or times out | failed, logged, shown as "not transcribed" |
| The matcher or the network to it is down | the deterministic reader still builds the event; the matcher's part is marked pending and retried |
| The disk fills | audio older than the retention window is removed first; the store is small |

**Monitoring:** a heartbeat that `infra/status.sh` reads; queue depth and the age of the oldest call; calls a day against the archive's count; loops, failures and retries; seconds per call; share of fields verified, unverified and suspect; the store's size and free disk on both machines. A warning when the oldest call is older than five minutes or the heartbeat is missed, by whatever channel Frank already reads.

### 10.5 Ongoing AWS cost, as things are run now

- **Labeling sessions:** one GPU session per update (60 to 85 minutes each for updates 9 to 11), plus merges at about $0.015 a call, near $5 a day at 335 calls. Section 5.1 says how daily shadow transcription cuts both.
- **Training:** about $1.25 a session at most once a week.
- **Storage:** 47 checkpoints, 148 GB, until they go cold; the two buckets.
- **The stop date** of 2027-01-29 ends the first item unless it is changed.

## 11. Shadow mode: private, unverified, and built to improve itself

- **Private.** Nothing leaves the home network except what ADR 0005 already allows to the matcher. The store and any page over it listen on the loopback address and are reached by tunnel, as the correction page is. Nothing is published, and the public dashboard shows nothing from it until Frank says so.
- **Unverified, in so many words.** Every record and every screen carries that it is from an unvalidated system, with each field's own state beside it.
- **Starts as a batch** (option A), with exactly the record of 10.4, so that going live later changes where it runs and nothing else.
- **What it gives each day, by code:**
  1. the census and readiness line of section 3, now with buckets E and S filled;
  2. a quality report: calls, failures, loops, and the shares of fields verified, unverified and suspect;
  3. the correction page's list in the order of section 4;
  4. the new street names heard that day, on and off the county's list;
  5. drift: the same numbers against the last seven days.
- **What it settles that the dev days cannot:** the thresholds of section 8 on thousands of calls; how often loops really occur; what fragments look like in bulk; whether a new model is better on calls no one chose.
- **Promotion out of shadow** is a decision, not a date: the bar of ADR 0009 read on the frozen test days, once, after the top-up they are still owed.

## 12. The next training run

**Recommendation: `mcfrs-asr-5`, the A0 recipe unchanged, on the corpus as it stands when the readiness rule fires, with one new kind of data.** It is chosen for what should move practical accuracy, not for what it would prove.

| | |
|---|---|
| **Recipe** | A0 as run: start qwen3-asr-p25-0.6B, 2e-5, 2 % warmup, linear to zero, batch 8, nothing frozen, float32 weights, about 1.13 passes (steps follow the lines), last step served |
| **Data** | every train-ready call (T0, T1, full-length empties), plus **bucket S: short calls with words** whose label is verified, plus what the re-merge of bucket H with the model's own transcript recovers. No held-out day; the route of each label recorded |
| **Serving** | with the token cap, and loops counted from tokens |
| **Seeds** | two of the new build. With A0's three seeds on the old build as the comparison, that is enough to see a difference of about half a point and costs 30 minutes |
| **Controls in the same session** | `a0-s1`'s checkpoint served again (does the session reproduce the old one?), and the same checkpoint with the token cap (does the cap change any other transcript?) |
| **Read on** | the dev calls as before (word errors, fields, unseen words, roster-valid wrong units, loops, short speech), plus the shadow store's numbers on calls no one chose (failures, loops, shares of fields verified and suspect). The test days stay closed |
| **Size** | two trainings and about six servings: roughly 80 minutes and $2.50 on the card `mcfrs-asr-3` used |
| **When** | at +50 % train-ready hours or 300 short calls with words, whichever first: on present rates about a week after labeling update 12 |

**What to expect, honestly**

| Measure | Now (A0) | Expectation | Basis |
|---|---|---|---|
| Short speech | 15.6 % word errors | the largest gain | no short call with words has ever trained |
| Unseen words | 5.3 % of words on dev | about 4.4 % at 1.5 times the text, 3.9 % at twice | a quarter fewer per doubling |
| Address right | 62 to 67 % | a few points | follows unseen words; streets have a longer tail |
| Full-length word errors | 7.9 % | half a point to a point better at 1.5 to 2 times the text, if the trend of the screen's two data sizes holds (12.9 % at 230 lines, 7.9 % at 2,120). Two points are not a curve, and they differ in kind of label as well as in size | the screen; seeds differ by ±0.6 |
| Units, level, talkgroup | 91 to 100 % | unchanged | already near the reference's own noise |

**Not in this run, and why**

- **A larger model, more passes, another start, another recipe detail:** the screen found none of them to matter, and the objective no longer asks.
- **A synthetic street set:** worth one arm in the run after, once someone has listened to what the synthesizer and codec produce. It is the only training-side idea aimed at rank 1 of section 2.
- **A use model trained on the dev days too:** tempting for accuracy, but it would leave nothing to measure with. Shadow mode is the better source of more data.

## 13. The prompts sent to Claude: review and one measured change

Frank invited a review of the prompts the code loads into Claude, with probing allowed. Two prompts exist: the matcher's (`mcfrs_transcribe/match.py`, `claude-haiku-5-5`, effort low, structured output, a cached system prompt of about 10,100 tokens: instructions, the county's unit types and incident types) and the merge's (`mcfrs_transcribe/merge.py`, `claude-opus-5-5`, effort medium, structured output, a cached system prompt: instructions, the style guide, the same lists and the roster). Both were read against the pattern tables of Anthropic's prompt-audit guide, and the matcher's was probed on the dev speech calls: 1,614 requests in six passes, all answered, about $0.38 at the documented price (the bill was not read). Nothing in the repository was changed; the probe swapped the prompt in memory.

### 13.1 Findings

| # | Where | Finding | Kind | Confidence |
|---|---|---|---|---|
| 1 | `match.py`, the `address`, `cross_street` and `box_area` definitions in `_INSTRUCTIONS` | **Underspecified for what a dispatch holds.** "The address ... leave out the cross street" does not say what to do with a place name, "in front of", an apartment or a floor, and the box area's "as digits, as said" does not say how to write "26 dash 1". The model resolves each case its own way each time | the prompt has been outgrown by the style guide | high: measured below |
| 2 | the matcher as a whole | **The same text, asked twice, gets a different answer on 13 % of calls** (25 of 192): the address on 5, the call type on 13, the units on 5. An extraction step that is not repeatable adds noise to every comparison made through it, including this document's first table | a deterministic step done by a model | high |
| 3 | the matcher's place in the pipeline | **Most inputs now fully determine the output.** The fine-tuned model writes the guide's fixed form; a plain reader of that form agrees with itself always and reaches the same end-to-end agreement as the improved prompt (32 to 35 % over the three seeds, against 35 %) at no cost | the guide's "count the model calls" check | high |
| 4 | `match.py`, the opening paragraph ("Speech-to-text garbles numbers and street names ...") | written when the input was a raw engine's text. Still true of some inputs, and context is worth keeping; what it lacks is a sentence that names are copied, not repaired | stale framing | medium |
| 5 | `match.py` `SCHEMA` | no place for a place name, an apartment or floor, "routine response", or the county in a mutual-aid call, all of which the style guide defines. They end up in the address or nowhere | missing fields | medium; belongs with the event format |
| 6 | both requests | nothing dated: structured outputs, no prefill, no sampling parameters, no thinking budget, effort set explicitly, the system prompt byte-identical so the cache hits (16.4 million cached tokens read against 62 thousand written in the probe) | clean | |
| 7 | `merge.py` `_INSTRUCTIONS` | nothing dated. Its prohibitions are the project's own rule (write only what an engine supports) and stay. Two things to revisit when the pipeline changes, neither a defect now: it treats the engines as equals, which stops being right when the fine-tuned model's transcript joins them; and it carries the pinned roster, which is stale | clean, with two notes | |
| 8 | `config/match.env.example` | `MERGE_MODEL=claude-opus-5-5` is one release behind the current Opus at the same price. **Left as it is:** nothing measured says the merge would improve; the newer one is not offered under zero data retention, which matters if this account's retention terms ever change (these requests carry real addresses and patient detail); and a new merge model changes how labels are made, which is a decision to record, not a tune-up | flag only | |
| 9 | cache lifetime | the default five-minute cache will lapse in quiet hours once calls arrive live; each lapse rewrites about 10,000 tokens. The cost is cents a day; a one-hour lifetime is available if it ever matters | note | low |

### 13.2 The change tested

Only the three definitions of finding 1 were rewritten (variant B). The text tested, each replacing the line under its field name in `_INSTRUCTIONS`:

```
address:
- normalized: the house number and the street name only, copied as the transcript writes them, with number words as digits ("twelve oh four" is 1204) and the street type spelled out (Road, Avenue). Leave out everything else: the name of a place or business, words such as "in front of" or "in the area of", an apartment, unit or floor, and the cross street. Copy a street name letter for letter; do not correct its spelling. If the dispatcher gave no house number, write the street name alone.

cross_street:
- normalized: the cross street's name only, copied letter for letter as the transcript writes it, without the words "cross street". Number words as digits.

box_area:
- normalized: the box area's digits as said. When it is read as two numbers with "dash" ("twenty six dash one"), write them with a hyphen: 26-1.
```

The hyphen is one way to make the model write a box the same way each time. The style guide counts "25 dash 1", "251" and "2501" as one box (`same_box` in `mcfrs_transcribe/score.py`), so the event format should bring a box to one form in code whatever the prompt says.

Fully heard full-length dev calls (192). "Agrees" compares the matcher's fields on `a0-s1`'s transcript with its fields on the corrected text.

| | Prompt as it stands (A) | Variant B | Paired |
|---|---|---|---|
| Every field agrees | 53 (27.6 %) | **68 (35.4 %)** | |
| Address agrees | 98/181 (54.1 %) | 109/182 (59.9 %) | 10 calls gained, 0 lost, p = 0.002 |
| Box area agrees | 136/158 (86.1 %) | 143/157 (91.1 %) | 8 gained, 1 lost, p = 0.039 |
| Units agree | 161/181 (89.0 %) | 165/179 (92.2 %) | 4 gained, 0 lost |
| Call type agrees | 149/184 (81.0 %) | 159/185 (85.9 %) | 17 gained, 7 lost, p = 0.064 (not touched by the change: this is the matcher's own variation) |
| Cross street, level, talkgroup, time | 71.3 %, 98.4 %, 97.6 %, 86.5 % | 71.3 %, 98.4 %, 97.1 %, 86.5 % | unchanged |
| Same corrected text, two runs, every field identical | 167 (87.0 %) | 179 (93.2 %) | |
| Address on the corrected text equals the plain reader's | 145/179 (81.0 %) | 157/179 (87.7 %) | |

- **Reading.** Three sentences of definition recover 15 dispatches in 192 and halve the matcher's disagreement with itself. The gain is in exactly the fields that were redefined.
- **It is one probe on the dev calls,** written once and not tuned against them. It should be confirmed in shadow mode, where the plain reader gives a second opinion on every call.
- **Section 1's first table was made with prompt A** on an earlier run that gave 48 of 192; this run gave 53. That spread is finding 2.

### 13.3 Proposed, not applied

1. **Replace the three definitions** in `match.py` with the text above. It is a behavior change, so it goes test first on its own branch, with Frank's word before any commit, like everything else.
2. **Put the plain reader first** and call the matcher for what the reader cannot do: transcripts that are not in the guide's form, and call types that do not match the county's table word for word. On the dev calls that would send a minority of calls to the model and make the rest repeatable.
3. **Add the missing fields** when the dispatch event format is written.
4. **For the merge,** when the fine-tuned transcript joins the three engines: say which transcript is the fine-tuned model's and that it is usually the more reliable, keep the rule that nothing is written without support, and measure on gold before trusting it. Merges made for labels can go through the Message Batches interface at half price; `merge.py` already builds the request for it.
5. **Leave the models and the request settings as they are.**

## 14. What does not change

- **The frozen test days** stay closed until the final reading, with their top-up still owed. Nothing in this document opened them.
- **Privacy:** audio, radio IDs and control-channel data stay on compute the deployment controls; only what ADR 0005 and the repo's rules name goes to Claude; no cloud speech service.
- **Approvals:** every commit, merge, push and AWS launch is Frank's, each time. This document asks for none.
- **The research record:** the ADRs, the account of `mcfrs-asr-3`, the review, the checkpoints and the scores stay as they are. An ADR recording the change of objective is owed, in Frank's words, before the roadmap's first code lands.
- **The claim:** shadow mode output is unverified. The system is not operationally validated.

## 15. Evidence

| What | How it was made |
|---|---|
| Sections 1 and 2 | the stored transcripts of `mcfrs-asr-3` on the dev calls; a plain reader of the guide's form (`e2e.py`); the existing matcher run on corrected text and on `a0-s1`'s transcript (`match_dev.py`) |
| Section 3 | a census of the label corpus, the label records, the check results and the archive's recorder records (`census.py`), 2026-12-22 16:35 Eastern; `infra/status.sh` at 16:31: all parts answered, nothing alive on AWS |
| Sections 5 and 9 | the same extraction; the county's street list on the Pi (`streets.py`); nested subsets of the reference build's training text |
| Sections 6 and 8 | the raw token lists kept beside every transcript; the three seeds of A0, M1 and the labeling engines' transcripts in the label records (`e2e.py`, `p2_signals.py`, `p4_detect.py`) |
| Section 10 | the session's GPU samples and per-call inference seconds (the review, section 7); ADR 0001's timing of the C engine on the Pi; the Pi's own counters today |
| Section 13 | `match_ab.py` and `p5_ab.py`; Anthropic's prompt-audit guide; the model's documentation page for its price |
| Everything about `mcfrs-asr-3` itself | `docs/review-mcfrs-asr-3-2026-12-22.md` |

The scripts and the extracted counts are kept with the working files of this assessment, outside the tracked tree. The data files hold counts and category codes for each call, no transcript text.
