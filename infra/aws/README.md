# infra/aws — the bake-off on AWS

The protocol, the identity and the machines are `docs/adr/0007-aws-bakeoff-protocol.md`.

| File | What it is |
|---|---|
| `bakeoff-policy.json` | The IAM policy of the bake-off user, applied by Frank in IAM. It is the authority for what may be launched. |
| `backup-policy.json` | A second IAM policy for the same user, applied by Frank: add and read objects in the two backup buckets, never delete (`docs/adr/0011-s3-backup.md`). |
| `backup-setup-policy.json` | A third, needed only to create and configure the two buckets; no delete. Removable once they exist. |
| `stop-all.sh` | **Emergency stop.** Terminates every instance tagged `Project=mcfrs`, deletes leftover tagged volumes, and shows what is left. It asks first unless given `--yes`. |
| `status.sh` | Lists what is alive and changes nothing. |
| `versions.env` | Every pinned commit and model revision; both setup scripts read it. |
| `setup-gpu.sh`, `setup-arm.sh` | Set up a GPU machine (the DLAMI) or the Graviton machine (Ubuntu arm64): runtimes, models and versions, in `~/asr`. |
| `setup-train.sh`, `prep-audio.sh`, `train_qwen.py` | Training (ADR 0013): the training environment; the audio preparation the starting checkpoint was trained on; a launcher around Qwen's fine-tuning script, whose docstring lists what it changes (padding side, weight precision, step count and seed, the freeze, who divides the loss under accumulation), what it records (the attention path the loaded model reports) and what it refuses. `--freeze` is `audio` (the encoder frozen, its projector left to train), `audio+projector` (the whole audio part, which is what `audio` meant before ADR 0015) or `none`; the launcher's `FREEZES` is the authority. The changes of ADR 0015 F18 to F20 are tested with stand-ins and not yet run on a GPU. |
| `train-job.sh`, `engine-checkpoint.json` | One training arm as one command (ADR 0013 decision 16). Its header lists the steps and what "JOB OK" means; `--setup-only` is the state an image may be made from; `--steps 1 --save-steps 1` is the baseline arm; `--start` names the model an arm starts from, one of the Qwen models `setup-gpu.sh` fetches (ADR 0015 section 4, arms M1 and M2), and with `--gates-only` it is that model's gate. Every arm is served with token scores kept beside its transcripts (`out/<clip>.scores.json` in the run folder; ADR 0015 section 4), counted before anything comes back. `--serve-only` is a step that trains nothing: one entry of `engines-stage0.json` serves a model as it is, or a checkpoint an earlier arm kept, over the build's held-out calls, those calls cut at a share of their audio, or generated noise, with a context file from the Pi if the entry sends one; its folder comes back checked the way an arm's is (stage 0 of ADR 0015 section 4). Weights are deleted from the instance after each arm; `--keep-in-s3` first copies the last checkpoint to the labels bucket with a one-hour credential (ADR 0011, "Amended 2026-12-14"). Tested with a fake `ssh` and by running its remote command strings locally; not run on a GPU yet. |
| `train-run.sh` | A plan of `train-job.sh` steps on one instance as one detached process: waits for SSH, samples GPU and CPU use, skips steps the time cap would cut, stops at the first failure with the instance left up, ends the instance after the last step, and always tells someone how it ended (`TRAIN_RUN_NOTIFY`, or a macOS notification). A plan line may say `--optional` (a failure does not stop the run), `--needs STEP` (run only if that step passed) and `--takes MINUTES`; these never reach `train-job.sh`. A step may be a `--serve-only` one; like a gate it leaves no checkpoint to keep. Its header is the authority. |
| `apt-wait.sh` | Waits for the package locks before a setup script's first `apt-get`; the boot-time automatic update holds them for the first minutes. |
| `job_checks.py` | The checks the job makes, each of which can fail: a dataset build is whole and is the one built, there is one transcript per held-out call, a training log shows the stated arm finished. `schedule` reads the learning rates a run logged against the recipe's warmup and linear schedule (ADR 0015, amended 2026-12-21). |
| `checkpoint_record.py` | Every checkpoint of an arm that keeps them all (`train-job.sh --keep-checkpoints`; ADR 0017): its files, sizes, SHA-256 hashes, the time it was written and the trainer's state at that step, written on the instance before any of them leaves it. |
| `run_manifest.py` | One JSON record of a session: the builds' hashes, each model's pinned revision, each step's configuration, seed, effective batch, steps and exposure, the software pins, the machine and the decoding configuration; with `--results`, what each step left. Made before the launch and again after the session. |
| `rehearsal_gates.py` | Three gates on the real model before any arm trains, run by `train-job.sh --gates-only`: a call's loss is the same alone and in a padded batch (judged on calls with at least `PADDING_MIN_TOKENS` label tokens: a mean over a handful moves with the arithmetic alone, 2026-12-19), the longest batch fits through a few optimizer steps with a fifth of the card to spare, ten calls can be learned by heart. A batch that runs out of memory is a failed gate with the step it reached and the peak before it in `gates.json`, not a traceback, and the third gate is then not run. Needs torch and the model; first run on a GPU 2026-12-14 (ADR 0013, "As run"). |
| `token_ceiling.py` | How many of an arm's transcripts came within a few tokens of the limit on new tokens, counted from the tokens the model wrote (`out/<clip>.scores.json`), not from the text on file, which does not show a loop the library collapsed. Run by the job on every arm. |
| `weight_movement.py` | How far a checkpoint's weights moved from the starting model, the audio encoder, its projector and the rest apart, by the size of the starting weight, and how much of that survives rounding to bfloat16. Run by the job on every arm. Needs torch. |
| `run-job.sh` | Steps 2 to 5 of the run checklist as one command: setup, audio over, engines, transcripts back to the Pi, then counts and checksums compared on both sides. `--checkpoint NAME=S3_FOLDER` adds shadow transcription (`bakeoff/shadow.py`): once the engines' transcripts are verified on the Pi, a checkpoint kept in the labels bucket is fetched with a one-hour credential, recorded with its hashes, and served through `engine-checkpoint.json` over the calls of the corpus's `shadow.manifest.json`; its run folder goes home and is verified the same way. If that part fails the job says "SHADOW FAILED" and exits 4 with the engines' transcripts safe. Tested with a fake `ssh` and `aws`, and by running its remote command string locally; not run on a GPU yet. |
| `recipe_plan.py` | The run plan of ADR 0015 section 4 as commands: `builds` prints the five dataset builds to make on the Pi; `plan` reads their `stats.json` and prints one session's steps for `train-run.sh` (gates, stage 0, stage 1's nine runs, what stage 0 repeats on A0's checkpoint), with the time estimate for the launch's cap at the top and the one scoring command at the end; `stage2` prints a later session, seeds 2 and 3 for at most two arms. Steps are computed there from passes over each arm's own training lines (`steps_from_passes`). Its `ARMS`, `BUILDS` and `stage0` are the statement of the arms. Every step of stage 0 serves a model as it is (`train-job.sh --serve-only`); a probe that only reads a run another step made is a comment line with the `bakeoff.probes read` command for the Pi, never a step. Stage 0's time is the sum of its steps, printed beside the ADR's 45 minutes with what is measured and what is guessed. `--context-ten FILE` names the file of each call's ten or fewer context units, which is not made or decided there: without it the steps that need it are comment lines that say so, and the rest runs. `--context-given FILE` names a second such file, in which a box area was given for the calls that have one (`context ten --boxes`): S3's second arm, each of its steps (`s3-given`) right after the first arm's own and scored with it. `first` prints a short session to run before the run, under a run name of its own and from that run's reference build alone: the reference's gates, B0 twice, `b0-plain`, the noise probe, then the 1.7B model's gates at each batch of `LADDER`, every rung optional and none waiting on another. M2 trains at the largest batch whose gate passed (`--m2-batch`, `--m2-accum`), written into ADR 0015 first. Since 2026-12-19 (ADR 0016) that is batch `M2_BATCH` with accumulation `M2_ACCUM`: no batch passes the gates' own four fifths of the card, so M2's gate states `M2_MEMORY_SHARE` (`train-job.sh --memory-share`), and the plan adds A1, the reference trained at that batch and accumulation, as M2's control. `m2-s1` is optional as its gate is, so whatever the 1.7B model does the instance is ended and what ran before is on the Pi. It replaced ADR 0013's plan and launches nothing. |
| `remote-step.sh` | Sourced by `run-job.sh` and `train-job.sh`: long steps run detached on the instance, so a dropped connection delays a job and does not fail it. |
| `engines-gpu.json`, `engines-arm.json` | Each machine's engine list for `python3 -m bakeoff.machine_run`. |
| `engines-stage0.json` | What stage 0 of the training bake-off serves (ADR 0015 section 4 and action 14), as a template like `engine-checkpoint.json`: the model as it is, twice; with each call's context words and with one list for every call; with the language not forced; the two stock models, and the same with the encoder's windows applied. Fill in `STAGE0_NAME` and `STAGE0_MODEL` with sed and pick entries with `--engine`; `train-job.sh --serve-only` does that for one entry, and a test keeps what it knows of each entry (port, model, context file) equal to this file. Every entry keeps token scores beside its transcripts but `plain`, which is `run1` without them and exists to show that keeping them changes no transcript. The context files it reads from the corpus (`context/ten.json`, `context/roster.json`) are inputs: the roster is made by `bakeoff.probes context roster`, the other elsewhere. Tested with stand-ins; not run on a GPU yet. |
| `hf_fetch.py` | Downloads model files at a pinned revision (stdlib only). |

From the Mac:

```
infra/aws/status.sh --profile mcfrs-transcribe
infra/aws/stop-all.sh --profile mcfrs-transcribe           # asks; --yes to skip the question
```

From a browser, with no Mac: open AWS CloudShell in us-east-1 (it uses the
console sign-in's credentials), upload `stop-all.sh`, and run
`bash stop-all.sh`. Both scripts need only bash and the AWS CLI.

Exit codes: 0 means nothing tagged `Project=mcfrs` is left, 1 means something
is (or the answer was not `yes`), and 2 means bad arguments.

Day-to-day launching and terminating is `python3 -m bakeoff.aws` (its
docstring), which also refuses to start a second machine while one is alive.

## Run checklist (ADR 0007, decision 7)

One instance of each type at a time (ADR 0008). `g6.xlarge` goes first; the other
GPU machines once its setup has passed the GPU check; `c8g.4xlarge` at any time.
Each machine gets its own shell with its own `IP`. Commands run from the Mac in the repo,
except where a step says "on the instance". `<type>` is the instance type, `<id>`
its instance ID, `<ip>` its address. The run value for the first round is
`dispatch-2026-12`.

```
bk() { ssh -i ~/.ssh/mcfrs-bakeoff -o StrictHostKeyChecking=accept-new \
         -o UserKnownHostsFile=~/.ssh/known_hosts.mcfrs-bakeoff "ubuntu@$IP" "$@"; }
```

0. **Before:** `infra/aws/status.sh --profile mcfrs-transcribe` must say that
   nothing is alive. If the home address changed, run
   `python3 -m bakeoff.aws ssh-ip`.
1. **Launch:**
   - `python3 -m bakeoff.aws launch <type> --run dispatch-2026-12 | tee launch.<type>.json`
     (the file is a record, not committed; it goes to the Pi in step 7).
   - `python3 -m bakeoff.aws address <id>` until it gives an address, then
     `IP=<ip>`.
   - The instance terminates itself at its time cap.
   - **Start `run-job.sh` in the background as soon as the instance answers SSH**
     (its header has the options). It does steps 2 to 5 without waiting on anyone
     and prints `JOB OK` only when the Pi holds the same run folders as the
     instance. With `--terminate <id>` it then ends the instance, so billing
     stops when the transcripts are safe and not at the time cap; a failed job
     leaves the instance up for its logs. On 2026-12-13 a finished run lost its transcripts because the
     copy-back waited on a person and the time cap came first. The steps below
     are what it does, and what to do by hand when it stops.
2. **Setup, on the instance:**
   - Run `git clone https://github.com/velezf/mcfrs-dispatch-transcribe`,
     then `cd mcfrs-dispatch-transcribe` and `git checkout <commit>`.
   - Run `nohup infra/aws/setup-gpu.sh >/dev/null 2>&1 &`. On `c8g.4xlarge`
     it is `setup-arm.sh` instead.
   - Watch it with `tail -f ~/asr/setup.log` until it prints `done`. The GPU
     script stops early if an environment cannot see the GPU.
3. **Clips:** stream them from the Pi to the instance. Nothing is written on the
   Mac, and only the manifest and the audio go:
   `ssh apogee-gs 'tar -C ~/mcfrs-dispatch-transcribe/corpus -cf - manifest.json clips' | bk 'mkdir -p ~/corpus && tar -C ~/corpus -xf -'`
4. **Smoke test, then run, on the instance in the checkout:**
   - Run one engine first, add `--engine whisper-base.en`, and read a
     transcript or two.
   - Then run the rest:
     `nohup python3 -m bakeoff.machine_run --spec infra/aws/engines-gpu.json --asr ~/asr --corpus ~/corpus --prefix <type> > ~/machine-run.log 2>&1 &`
     (`engines-arm.json` on `c8g.4xlarge`).
   - An engine that fails gets one fix, then `--engine <name>` again.
5. **Copy back** to the Pi:
   - `bk 'cp -r ~/asr/versions ~/corpus/versions.<type> && tar -C ~/corpus -cf - runs logs versions.<type> engines.<type>.json machine-run.<type>.json' | ssh apogee-gs 'tar -C ~/mcfrs-dispatch-transcribe/corpus -xf -'`
   - Then check that each engine has 39 transcripts:
     `ssh apogee-gs 'cd ~/mcfrs-dispatch-transcribe/corpus/runs && for d in <type>.*; do echo "$d $(ls $d/*.txt | wc -l)"; done'`
6. **Terminate:** `python3 -m bakeoff.aws terminate <id>` waits until the
   instance is gone, then sweeps, and exits 1 if anything is left.
7. **Record:** `ssh apogee-gs 'cat > ~/mcfrs-dispatch-transcribe/corpus/launch.<type>.json' < launch.<type>.json && rm launch.<type>.json`

**At the end of the session:** `infra/aws/status.sh --profile mcfrs-transcribe`.
Then, on the Pi:
- match the new transcripts with `uv run python -m mcfrs_transcribe.corpus_match --corpus corpus`,
  with the matching settings in the environment (`config/match.env.example`);
- write the report with `python3 -m bakeoff report --corpus corpus`.

## A set-up GPU machine kept as an image (ADR 0012)

Needs `image-policy.json` attached to `mcfrs-transcribe-cli` as a second inline
policy (Frank does this).

- **Make one**, on a `g6.xlarge` whose setup has printed `done` and which has
  no audio on it yet:
  - on the instance: stop any engine server, then `sync`;
  - `python3 -m bakeoff.aws image-create <id> --name mcfrs-gpu-<date>`;
  - `python3 -m bakeoff.aws images` until its state is `available` (the
    instance can go on with its run meanwhile).
- **Use it:** `python3 -m bakeoff.aws launch g6.xlarge --run <run> --own-image`.
  Step 2 of the run checklist is then `git fetch`, `git checkout <commit>` and
  `setup-gpu.sh` in the checkout already on the machine; finished steps are
  skipped.
- **See it:** `infra/aws/status.sh` lists it on every run. It is billed for
  storage until deleted.
- **Delete it:** `python3 -m bakeoff.aws image-delete <ami>`, after a launch
  from its replacement has passed the GPU check.

## Backup (ADR 0011)

The Pi uploads; the Mac only hands it a one-hour credential on standard input. Nothing
is written to the Pi, and the audio does not pass through the Mac. From the Mac:

```
aws sts get-session-token --profile mcfrs-transcribe --duration-seconds 3600 \
    --query 'Credentials.[AccessKeyId,SecretAccessKey,SessionToken]' --output text | tr '\t' '\n' \
  | ssh apogee-gs 'read -r A; read -r S; read -r T;
      export AWS_ACCESS_KEY_ID="$A" AWS_SECRET_ACCESS_KEY="$S" AWS_SESSION_TOKEN="$T";
      cd ~/mcfrs-dispatch-transcribe && infra/pi/backup.sh'
```

- **Read the last line.** "backed up" appears only when a listing of both buckets matches
  the Pi file for file. The exit codes are in the header of `infra/pi/backup.sh`.
- **Run it after every labeling update,** once the new clips are selected: it is also what
  puts the label corpora's audio where a training instance pulls it from
  (`train-job.sh --audio-from-s3`; ADR 0011, "Amended 2026-12-15").
- **It adds and never deletes.** Removing anything from a bucket is Frank's, in the console.
- **Old training checkpoints go cold, then expire, by a rule on the bucket** (ADR 0013, "Added 2026-12-15",
  item 8). Set by Frank and read back on 2026-12-15. To set it again: S3 console, `mcfrs-transcribe-labels`, Management, Create
  lifecycle rule.
  - Name `age-out-training-checkpoints`; limit the scope to the prefix `checkpoints/`, with
    its slash. Never the whole bucket: the labels are in it.
  - Transition current versions to Glacier Deep Archive 45 days after creation; expire
    current versions after 365 days; permanently delete noncurrent versions after 7 days.
    Nothing else ticked.
  - To check it: `aws s3api get-bucket-lifecycle-configuration --bucket
    mcfrs-transcribe-labels --profile mcfrs-transcribe`.
- **Restoring** is the same hand-over with the sync turned round, one folder at a time:
  `aws s3 sync s3://mcfrs-transcribe-raw-data/archive/<talkgroup>/<UTC day> <folder>`.
