# bakeoff: the speech-to-text bake-off harness

Runs the bake-off in `docs/adr/0001-speech-to-text-engine.md` (Decision): pick a
corpus of dispatch transmissions from the recorder's spool, run each candidate
engine over it with wall time and peak RSS measured per clip, score the transcripts
and the matched fields, and write a report.
It also keeps 7A2 dispatch past the recorder's prune for training (ADR 0009;
see "Archive").

Stdlib only, Python 3.11 or newer, no venv: it runs on the Pi's system Python.
Run it from the repo root as `python3 -m bakeoff ...`.

## Privacy

- Everything the harness writes goes into the **corpus directory** (default
  `corpus/`, gitignored). Every command refuses a corpus directory inside a git
  work tree unless `git check-ignore` confirms git ignores it
  (`check_private` in `bakeoff/corpus.py`).
- **No radio IDs are written anywhere.** The recorder's file names and sidecars
  carry `srcaddr`/`srcaddrs`; the harness gives each clip a new ID (UTC start to the
  millisecond, then the talkgroup, e.g. `20261202T004512345Z_<tgid>`), copies the
  audio under that ID, and copies only an allowlist of sidecar fields
  (`KEEP_FIELDS` in `bakeoff/corpus.py`) into the manifest.
- Tests use invented transcripts and synthetic WAVs only.

## Steps

1. **Copy a spool out of the box** (Frank or the main thread; this harness never
   touches the Pi's services). The recorder's format is owned by
   `mcfrs-scanner/docs/adr/0004-per-call-audio-tap.md`, decision 3: per UTC day
   folder, `<stem>.wav` plus `<stem>.json`, the JSON being the ready marker.
2. **Select:**

   ```
   python3 -m bakeoff select /path/to/spool-copy --tg <ID> [--tg <ID>,<ID>] \
       [--min-s 1] [--max-s 30] [--corpus corpus]
   ```

   Talkgroup IDs: `mcfrs-scanner/config/mcfrs.tsv`. Takes only WAVs whose JSON
   exists, checks each WAV against its sidecar (mono, 16-bit, sample count), and
   filters by talkgroup and by the sidecar's `duration_s`. The source can be the
   spool root or one day folder. It prints how many clips it skipped and why.
   `manifest.json` is **replaced** on every select (it lists this selection only);
   clip audio is copied; reference files are created empty and never touched once
   they exist.
3. **Type the reference transcripts** by ear:

   ```
   python3 -m bakeoff refs [--corpus corpus] [--port N]
   ```

   serves a page that plays each clip and saves what is typed to
   `corpus/refs/<clip>.txt`. It listens on loopback only; from another machine,
   use the SSH tunnel in the `bakeoff/refs_page.py` docstring. An untyped clip
   opens with one engine's transcript as a draft to correct. Engines take turns by
   manifest position, and the page does not say which one drafted. The first save
   records it in `refs/<clip>.draft.json` (`draft_record` in `bakeoff/corpus.py`),
   and the report does not score an engine on the references it drafted, because a
   correction leans toward the draft's wording. Changing a reference deletes its
   `.fields.json`, so the next match redoes it. Empty references are left out of
   WER: "not transcribed yet", or skipped when a draft record exists.
4. **Write the engine config.** Start from `bakeoff/engines.example.json` (unverified
   templates; see "Engine config") and keep the filled-in copy in the corpus
   directory, since it holds local paths.
5. **Run** on `apogee-gs` with OP25 running (ADR 0001, Decision 3):

   ```
   python3 -m bakeoff run --config corpus/engines.json [--engine NAME] [--corpus corpus]
   ```

   Exits 1 if any engine transcribed no clip at all (for example a wrong path), 2 on
   a config or corpus error.
6. **Match** every transcript (ADR 0005): for each `refs/<clip>.txt` and each
   `runs/<engine>/<clip>.txt`, the matching step writes `<clip>.fields.json` beside
   it ("Matched fields"). The harness does not call the matching step.
7. **Report:**

   ```
   python3 -m bakeoff report [--corpus corpus]
   ```

   writes `corpus/report.md`.

## Corpus layout

```
corpus/
  manifest.json                  clips selected, without radio IDs
  clips/<clip>.wav               audio, copied unchanged
  refs/<clip>.txt                reference transcript (typed by Frank)
  refs/<clip>.fields.json        matched fields of the reference (matching step)
  refs/<clip>.draft.json         engine whose draft the reference page offered, or null
  runs/<engine>/results.json     per clip: status, exit code, wall_s, peak_rss_bytes, error
  runs/<engine>/<clip>.txt       transcript (only when the clip's status is ok)
  runs/<engine>/<clip>.fields.json   matched fields of that transcript (matching step)
  runs/<engine>/out/             the engine's own files, stdout and stderr per clip
  runs/<engine>/out/<clip>.scores.json   the model's token scores for that transcript, where the
                                 engine was run to keep them ("Resident-model engines")
  labels/<clip>.jsonl            label records: engine transcripts and label revisions,
                                 appended, never rewritten (format: bakeoff/labels.py)
  datasets/<build>/              one dataset build: Qwen JSONL, NeMo manifests, stats.json
  report.md
```

A re-run of an engine deletes each clip's old transcript and `.fields.json` before
running it, so stale fields are never scored against a new transcript.

## Engine config

```json
{"engines": [
  {"name": "whisper-base.en",
   "command": ["/path/to/binary", "--flag", "{wav}"],
   "transcript": "stdout",
   "timeout_s": 600,
   "verified": false,
   "notes": "free text"}
]}
```

- `name`: letters, digits, `.`, `_`, `-`; it names `runs/<name>/`.
- `command`: argv list, run without a shell. Placeholders (the list is `PLACEHOLDERS`
  in `bakeoff/engines.py`): `{wav}` the clip's audio, absolute path; `{out}` an output
  path stem for this clip under `runs/<name>/out/`; `{out_dir}` that directory;
  `{clip}` the clip ID; `{corpus}` the corpus folder, for a file that goes with the
  corpus. Any other `{lowercase}` is a config error; other braces are
  left alone. For environment variables or a pipeline, put them in a wrapper script.
- `transcript`: `"stdout"` (default), or a path template such as `"{out}.txt"` for an
  engine that writes a file. The file is deleted before each clip runs; if the engine
  exits 0 without writing it, the clip is `failed`.
- `timeout_s`: default `DEFAULT_TIMEOUT_S` in `bakeoff/engines.py`. On timeout the
  engine's whole process group is killed and the run goes on.
- `verified`, `notes`: documentation only. Unknown keys are errors.
- **Input sample rate:** clips keep the recorder's rate (manifest field `rate`).
  Check what each engine accepts; if one needs another rate, resample in a wrapper
  script (its time then counts in the wall time, as it would in production).

## Measurement

Each clip is one child process in its own session. Wall time runs from just before
the spawn to the moment `os.wait4` reaps the child; peak RSS is that child's
`ru_maxrss` from the same call (Linux reports KiB, macOS bytes; both are converted
to bytes). `ru_maxrss` is the largest single process (the child or a descendant it
waited for), not the sum of a process tree. Clip statuses: `ok`, `failed` (non-zero
exit, killed, or no transcript file), `timeout`, `error` (could not start, or the
clip audio is missing).

### Resident-model engines (GPU machines)

On a GPU, loading a model takes longer than transcribing a clip, so there the
model stays loaded in a local server and the engine command is a thin client
(ADR 0007, decision 4). `python3 -m bakeoff.serve` keeps a NeMo or `qwen-asr`
model loaded (`BACKENDS` in `bakeoff/serve.py`), resamples each clip to 16 kHz
mono, and transcribes one request at a time on 127.0.0.1. whisper.cpp's
`whisper-server` answers the same request. The engine command is then:

```json
"command": ["python3", "-m", "bakeoff.client", "http://127.0.0.1:<port>/inference", "{wav}"]
```

Wall time is then client start, upload and transcription, which is what a
running service would see. Peak RSS covers only the client, so read GPU
memory with `nvidia-smi` during the run. The server's own transcription time
for each clip is in its reply (`infer_s`), and `GET /health` counts the clips
it has transcribed.

What stage 0 of the training bake-off needs (ADR 0015 action 14); each is off unless
asked for, and without them the server, the client and the transcripts are as before.
The docstrings of `bakeoff/serve.py` and `bakeoff/client.py` are the statement of each:

- **Context words for a call.** `python3 -m bakeoff.client URL {wav} --context-file
  FILE --clip {clip}` sends the words FILE gives for the clip (JSON, clip ID to a list of
  words; `"*"` for every other clip). The qwen backend gives them to the model as
  context: words, never an instruction. A clip the file does not cover fails, and so
  does a server that does not answer that it used them. Which words is decided where
  the file is made.
- **The language not forced.** Start the server without `--language`.
- **Token scores.** `python3 -m bakeoff.serve ... --token-scores` returns each token's
  log-probability and the entropy of the model's choice; the client's `--scores
  {out}.scores.json` files them under `runs/<engine>/out/`. The transcript files do
  not change. The file holds the call's words: it is as private as the transcript.
- **A cap on new tokens.** `--token-cap BASE PER_SECOND` lets a call write BASE tokens and
  PER_SECOND more for each second of its audio, never more than `--max-new-tokens`, so
  that a model that loops is stopped early; the reply's `at_token_cap` says when a call
  wrote that many without ending, and with `--scores` it is filed with the token scores.
  Tested with stand-ins; not yet run on a GPU.
- **The encoder's windows.** `--encoder-windows` applies the qwen audio encoder's
  windows by the library's own block mask (ADR 0015 F18). Read in the library's code
  and tested with stand-ins; not yet run on a GPU.

In a machine's engine list (`bakeoff/machine_run.py`) a server engine's `client` key
holds those client arguments; `infra/aws/engines-stage0.json` is the list for stage 0.

## Probes

`python3 -m bakeoff.probes` asks what a model writes where there is nothing to hear
(ADR 0013 decision 12; ADR 0015 action 14). Its docstring is the statement of what each
probe counts and of its limits.

```
python3 -m bakeoff.probes cut --corpus corpus/label --manifest corpus/label/datasets/v1/dev.manifest.json --at 0.5 --out corpus/probe-cut50
python3 -m bakeoff.probes subset --corpus corpus/label --set no-speech --set short --out corpus/probe-quiet
python3 -m bakeoff.probes noise --out corpus/probe-noise
python3 -m bakeoff.probes read cut --labels corpus/label --side corpus/probe-cut50 --run corpus/probe-cut50/runs/<engine>
python3 -m bakeoff.probes read no-speech --labels corpus/label --run <folder of transcripts>
python3 -m bakeoff.probes read short-speech --labels corpus/label --run <folder of transcripts>
uv run python -m bakeoff.probes read wrong-units --labels corpus/label --run <folder of transcripts>
uv run python -m bakeoff.probes context roster --form words --out corpus/label/context/roster.json
uv run python -m bakeoff.probes context ten --labels corpus/label --manifest corpus/label/datasets/v1/dev.manifest.json --engine <engine> --box-areas <the county's box areas, a JSON list> --form words --out corpus/label/context/ten.json
python3 -m bakeoff.probes context check corpus/label/context/roster.json --manifest corpus/label/datasets/v1/dev.manifest.json
```

- **The first three make side corpora** (a manifest and clips) that the harness
  transcribes like any corpus: every clip cut at a share of its length; the clips
  without speech or the short ones; generated noise. They hold real calls, so they go
  under the gitignored corpus and are refused elsewhere.
- **The readings print counts and rates only,** never a transcript: text past a cut,
  text on calls without speech, short calls with words left empty, and how many of the
  wrong units are on the roster. A transcript a reading needs and does not find is
  refused.
- **The short-speech reading** reads gold label records of calls under `SHORT_SECONDS`
  (`bakeoff/dataset.py`). The set itself is corrected by a person (ADR 0015 action 5), and
  `short-set` makes it: `draw` writes every short call of the dev days once, in an order no
  engine and no label has a say in; `bring` puts the next ones into the label corpus, with
  no draft and no engine's transcript (with `--transcripts`, used since 2026-12-21, the
  engines' transcripts come along and the next merge drafts them), `SHORT_OPEN` waiting on
  the page at a time; the set
  is the first `SHORT_SET` a person finds words in. A labeling update takes the short calls
  out of the manifest again, so `bring` is run after each; `count` says how far it is.

  ```
  python3 -m bakeoff.probes short-set draw --short corpus/label-short --splits config/splits.json --out corpus/label/short-speech.txt
  python3 -m bakeoff.probes short-set bring --corpus corpus/label --short corpus/label-short --list corpus/label/short-speech.txt --first corpus/label/first.txt
  python3 -m bakeoff.probes short-set count --corpus corpus/label --list corpus/label/short-speech.txt
  ```
- **The wrong-units reading** uses the scorer's unit reader and the pinned roster, so it
  needs `uv run`.
- **The context files** (`bakeoff/client.py`, `--context-file`) are inputs to a run.
  `context roster` writes one list for every call, the whole pinned roster, in a stated
  form: the style guide's words ("Ambulance 708 Bravo") or the roster's own ("A708B"). It
  needs `uv run` and replaces no file. `context ten` writes each call's ten or fewer
  units: those of the first-due station its box area names, on the pinned roster, in the
  same stated form (Frank, 2026-12-18). The box area is the one `--engine`'s transcript
  in the call's label record names, since a call's box is not known before it is
  transcribed; `--boxes FILE` gives a call's box from elsewhere and wins. A box is said
  as its two numbers, so what is written ("251") may be 0251 or 2501: it names a station
  only when every box on the county's list (`--box-areas`) that is said that way has the
  same one. A call whose box names no station gets no words on purpose. `context check` says whether a file
  gives every clip of a manifest its words, and with `--at-most N` that no call's list is
  longer. Each prints counts, never a word.

## Scoring

**Fields** (what decides, ADR 0001 Decision 3): the fields matched from the
reference transcript are the truth.

- Call type, address: `correct` (same matched value, compared case-insensitively),
  `wrong` (a different matched value, or a value where the reference has none),
  `missing` (the reference has a matched value, the engine none). Left out of
  accuracy: `n/a` (neither side has the field) and `unscored` (matching failed on
  the reference itself, a matching problem counted separately in the report).
  Accuracy = correct / (correct + wrong + missing).
- Units: set overlap of matched values. Recall = tp / (tp + fn), precision =
  tp / (tp + fp), summed over the corpus; exact set = clips whose unit sets are
  equal, out of clips with a unit on either side.
- A clip that failed, timed out or was not run has no transcript and no fields:
  every reference field counts as missing.

**WER**: Levenshtein over normalised tokens (ties prefer substitution); corpus WER =
total edits / total reference words over clips with a non-empty reference. Failed,
timed-out and not-run clips count as empty transcripts.

**Timing**: over `ok` clips only: median and p90 (inclusive interpolation) of wall
time per clip; RTF = total wall time / total audio duration; peak RSS = the largest
per-clip peak.

### Matched fields

The shape the matching step writes (`bakeoff/fields.py` is the authority; extra keys
are ignored):

```json
{"units":     [{"matched": true, "value": "<unit as in the closed list>"},
               {"matched": false, "value": null}],
 "call_type": {"matched": true, "value": "<call type as in the closed list>"},
 "address":   null}
```

`null` means the transcript does not contain the field; `{"matched": false}` means
it does, but matching could not snap it to the closed list. A matched field must have
a non-empty string value. For the address, the value should be the address point it
geocoded to (ADR 0001: it passes when it geocodes to the right point).

### Normalisation

Applied to both sides before WER, so every rule is symmetric. The word lists are in
`bakeoff/wer.py`.

1. Unicode NFKC and case folding.
2. Apostrophes removed (`don't` → `dont`); thousands separators removed (`1,234` →
   `1234`).
3. The text is cut at its pause marks (`PAUSE` in `bakeoff/wer.py`: comma, period,
   semicolon, colon, exclamation and question mark). Rules 4 to 6 work inside one piece, so
   no number runs across a mark (ADR 0015 F7). Every other non-alphanumeric character
   becomes a space (hyphens, slashes).
4. Letters and digits split (`E708` → `e 708`, `21st` → `21 st`).
5. Fillers dropped (`uh`, `um`, ...).
6. Numbers: a run of number words and numerals becomes one digit string.
   - Digit words and `oh`/`o` (zero, but only next to another number) concatenate:
     `seven oh eight` → `708`.
   - Each group is one number: `twelve thirty four` → `12` `34` → `1234`;
     `twenty oh four` → `2004`; tens take a following unit (`seventy five` → `75`).
   - `hundred` and `thousand` compose: `seven hundred eight` → `708`,
     `two thousand four hundred` → `2400`.
   - Adjacent numerals join too (`7 0 8` → `708`), but only with nothing but spaces or
     hyphens between them: `708, 712` is `708` `712`, two words, and a wrong digit in
     each is two errors. Before ADR 0015 F7 the comma was dropped first and both became
     `708712`, one word; word error rates from before and after are not comparable.
   - A transcript without the comma still joins: `seven oh eight seven twelve` →
     `708712`, which is two errors against `708, 712` (one substitution, one deletion).
   - Ordinals become digits and suffix: `twenty first`, `21st` → `21st`.
7. Street types expanded: `st` → `street`, `rd` → `road`, `ave` → `avenue`, ...

Known quirks, all symmetric: `seven hundred oh eight` → `70008`; `one second` →
`12th`; a time written with a colon is two words (`10:00` → `10` `00`), as is a decimal
(`7.5` → `7` `5`); a comma with no space before exactly three digits is still a thousands
separator (`708,712` → `708712`).

## Archive

The recorder keeps 7 days. ADR 0009 (decision 3) keeps 7A2 dispatch for training:

```
python3 -m bakeoff archive /var/lib/mcfrs-scanner/calls corpus/archive/7A2 --tg 4005
```

- **What it copies:** every ready transmission of the talkgroups into
  `<dest>/<UTC day>/`, unchanged and under the recorder's names, so `select`
  reads the archive like a spool copy.
- **The raw record stays on the Pi.** The names and sidecars carry radio IDs.
- **Three talkgroups, one folder each:** the timer's unit runs the command for 7A2
  dispatch and for 7A3 and 7A4, the box alarm tactical talkgroups, into
  `corpus/archive/7A2`, `7A3` and `7A4`. The labeling corpus is selected from 7A2 only.
- **Each run copies only what is new.** It prints counts only, never names.
- **Collecting has an end:** `--until YYYY-MM-DD` copies only shift days before that
  date and counts the rest as "after the stop date". The date in force is in
  `systemd/mcfrs-transcribe-archive.service`; nothing archived is ever removed.
- **Copy order:** WAV first, JSON last, so a copy cut short is finished by the
  next run.
- **Where it can write:** a git work tree is refused unless gitignored, as
  for `select`.

`systemd/mcfrs-transcribe-archive.{service,timer}` run it daily as a systemd
user unit. The login user must have lingering on (`loginctl show-user` shows
`Linger=yes`). Install on the Pi from this checkout:

```
mkdir -p ~/.config/systemd/user
cp systemd/mcfrs-transcribe-archive.service systemd/mcfrs-transcribe-archive.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now mcfrs-transcribe-archive.timer
systemctl --user start mcfrs-transcribe-archive.service      # one run now
```

To check it, read the files, not the log. A volatile journal (kept in memory,
as on the Pi) rolls over within hours, so a midnight run's counts are gone by
morning.

```
systemctl --user list-timers mcfrs-transcribe-archive.timer                 # last and next run
systemctl --user show mcfrs-transcribe-archive.service -p Result -p ExecMainStatus
for d in corpus/archive/7A2/*/; do echo "$d $(ls "$d" | grep -c '\.json$')"; done
journalctl --user-unit mcfrs-transcribe-archive -n 3     # counts, while the journal has them
```

`journalctl --user -u` shows nothing where the journal is volatile, because
per-user journal files need persistent storage.

## Labeling: drafts, then the correction page

**Sealed days.** `config/sealed-days.json` lists held-out shift days that nothing may use
until a model is frozen (ADR 0015 action 19; today the last full week of collecting).
`select` leaves their calls in the archive and counts them as "sealed day", so no engine,
merge or correction page sees them, and `dataset` accepts that they have no clips. A day is
unsealed by taking it out of that file.

ADR 0009, decisions 4 to 6. The labeling corpus is its own folder, `corpus/label`, selected
from the archive (`select corpus/archive/7A2 --tg 4005 --min-s 8 --corpus corpus/label`).

1. **Engines, on a GPU in AWS, never on the Pi.** A labeling batch follows the run
   checklist in `infra/aws/README.md` with `--run mcfrs-asr-label-<n>` (tags
   `Workload=labeling`), the clips of `corpus/label`, and `machine_run --engine` for the
   three engines ADR 0009 names. Their transcripts come back into `corpus/label/runs/`.
   The Pi's supply resets it under a 4-thread engine (papercuts 2026-12-05).
2. **Merge, on the Pi** (API calls only):
   `uv run python -m mcfrs_transcribe.corpus_merge --corpus corpus/label --engine <name> ...`
   stores each engine's transcript and Claude's one best guess as label records. The guess
   is a silver label with `checks: false`: a draft, never trained on. Its docstring is the
   statement of what it does.
   For a large run, add `--batch submit` and, once the batch has finished (most within an
   hour), run it again with `--batch collect`: the same requests at half the price. Collect
   within the time Anthropic keeps results, which the docstring states.
3. **Correct:** `python3 -m bakeoff label --corpus corpus/label` serves the correction page
   on loopback (the SSH tunnel is in the docstring of `bakeoff/label_page.py`). It opens
   each call with the guess, lists the engines' transcripts, has a key for each of the
   style guide's fields, and saves gold label records. The queue takes turns across shift
   days and day and night. With `--splits config/splits.json` the test and dev shift days
   come first, and the page's heading counts the gold labels on each: those are the
   labels the bar is measured on. `config/splits.json` is also the file for `dataset`.
   A held-out day from `DRAWN_FROM` in `bakeoff/label_page.py` on is drawn at random within
   each three-hour bin of the shift day, the bins with less gold first (ADR 0015 action 1).
   The held-out days before it get a top-up from their thin bins (actions 2 and 3):
   `python3 -m bakeoff.top_up draw`, `bring` and `count`; its docstring states the draw.

   **To check again:** `--review FILE` brings saved calls back with a note each, mixed into
   the list, until they are saved once more (the format: `bakeoff/label_page.py`).

   **Streets:** `uv run python -m mcfrs_transcribe.street_check --corpus corpus/label --streets
   corpus/county-streets.json --out corpus/label/hints.jsonl`, run after each merge, flags drafts
   naming a street the county's list lacks; `--hints FILE` shows each flag beside its draft. The
   list is what `bin/import-streets` in mcfrs-incidents writes, copied there.

   **Tactical:** the box is ticked for a call that sends units to a tactical talkgroup, so it
   can be joined with the 7A3 and 7A4 recordings; "tactical only" lists just those. The rule,
   and the function anything else should ask, are in `bakeoff/tactical.py`.

   **Open mic:** for a radio keyed by accident, background noise and no message. It ticks "no
   speech" too, so nothing downstream changes; the mark is there to tell the two apart. If
   words can be made out, untick "no speech" and type them.

   **Box alarm tone, attention tone:** three 1000 Hz beeps before a fire or rescue dispatch, and
   one steady tone before a dispatch, marked the same way. `bakeoff/tones.py` finds both in a
   recording and says what was measured.

   **The blind check of the gold** (ADR 0013 decision 2, ADR 0015 action 4):
   `uv run python -m mcfrs_transcribe.blind_check draw` copies some dev gold calls into a side
   corpus with no label, the page served over that folder on another port opens each with an
   empty box, and `blind_check score` compares what was typed with the corrected gold. The
   draw, the comparison and the rule it reads are in the module's docstring.

   To keep the page up across reboots on the Pi, as a systemd user unit:

   ```
   cp systemd/mcfrs-label-page.service ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now mcfrs-label-page.service
   ```

**When the archive has grown** (new calls since the last batch), in this order:

1. On the Pi, run the `select` line above again. It lists every archived call of 8 s or
   longer; clip IDs do not change, so label records stay with their calls. From then on
   the page shows the new calls without a guess, so do it just before the batch.
2. A labeling batch as in step 1 above, with the corpus's `runs/` folders sent along and
   `machine_run --resume`: clips an earlier batch finished are kept, only the new ones
   are transcribed.
3. The merge command, unchanged: it skips every call that already has a label.

**Shadow transcription** (`bakeoff/shadow.py`; the roadmap's sections 1 and 11). The
fine-tuned checkpoint can transcribe inside the same session, as one more engine whose
transcripts and token lists are kept in `corpus/label/runs/` beside the others. The merge
above never reads them: it reads the engines it is given by name (Frank, 2026-12-23).

- After step 1, on the Pi: `python3 -m bakeoff.shadow manifest --corpus corpus/label --splits
  config/splits.json --out corpus/label/shadow.manifest.json` writes the calls the checkpoint
  is to transcribe: the new ones, and on training days the drafts that have not passed their
  checks. Never a call of a test day. The module's docstring is the statement of the rule.
- In step 2, `infra/aws/run-job.sh --checkpoint NAME=s3://<labels bucket>/models/<run>/<arm>/checkpoint-<n>/`.
  NAME is the engine's name from then on, so it names the model and the run it came from; a
  run folder that holds another checkpoint's transcripts refuses the new one.
- At about 34 calls a minute (qwen3-asr-p25-0.6B, labeling update 11) a thousand calls are
  half an hour of the session: count them into the time cap. `manifest` prints how many.

`python3 -m bakeoff refs` is the older page of the bake-off: it writes `refs/<clip>.txt`
and knows nothing of label records.

**Which drafts may train.** A silver label trains only when its record says
`checks: true`. `uv run python -m mcfrs_transcribe.silver_checks --corpus corpus/label`
counts the unchecked drafts that pass the free checks (its header lists them);
`--write` marks them. What the checks are worth: ADR 0009, "As built".

**The second merge, for drafts that have not passed** (the roadmap's section 4, "Machine help
before a person's"). After the checks, `uv run python -m mcfrs_transcribe.corpus_merge --corpus
corpus/label --engine <the three> --fine-tuned <the model's run folder> --splits
config/splits.json` merges each such draft on a training day once more, with the fine-tuned
model's transcript named beside the engines'. Never a held-out day, never a new call. The new
draft says `route: fine-tuned:<name>` in its label record, because it is partly the output of
the model later trained on it. The free checks leave such a draft alone until
`silver_checks --route fine-tuned:<name>` names the route, which is how a model's second merge
is trusted or not. `--batch submit` and
`collect` work as for the plain merge. **Before a model's second merge is trusted, measure
it:** `uv run python -m mcfrs_transcribe.merge_trial submit` and `collect` ask both merges
about the dev gold, several times each, and write no label. Both modules' docstrings are the
statement of what they do.

## Dataset

ADR 0009 trains on the label records. One build, into a new folder:

```
python3 -m bakeoff dataset --splits splits.json --out corpus/datasets/v1
```

- **`splits.json`** names the held-out shift days: `{"test": ["2026-12-03"], "dev": ["2026-12-04"]}`.
  Every other day trains.
- **What goes where, what is left out and what is refused:** the docstring of
  `bakeoff/dataset.py` is the one statement of the rules.
- **Shift day:** where it starts is `SHIFT_START_HOUR` in `bakeoff/dataset.py`.
- **Audio paths** are relative to the corpus; `--audio-prefix` puts a folder in front for
  the machine that trains.
- **Training options** (ADR 0013): `--max-train-seconds`, `--gold-repeat`, `--no-silver`, `--no-gold` (silver only: ADR 0017),
  `--train-share` with `--share-draw`; and `--failed-drafts` (ADR 0015 section 4, arm L2).
  What each does is in the same docstring; `stats.json` records the ones used.
- **Short calls without speech are left out of training** until the short-speech probe is
  read (ADR 0015 action 6); `--short-empties` keeps them. The line is `SHORT_SECONDS` in
  `bakeoff/dataset.py`.
- **`dev.manifest.json` and `test.manifest.json`** list every gold call on the held-out days
  for a model to transcribe; `mcfrs_transcribe/score.py` scores the result.
- **It prints counts only.** `stats.json` holds them per split, shift day and day or night,
  with the sha256 of each file; the same inputs give the same bytes.
- **A build is never overwritten.** Build again into a new folder.

## Tests

```
python3 -m unittest discover -s bakeoff/tests -t .
```
