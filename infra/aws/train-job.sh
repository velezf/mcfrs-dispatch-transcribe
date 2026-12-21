#!/usr/bin/env bash
# One command from a launched instance to one trained arm's transcripts verified on the Pi
# (ADR 0013 decision 16). Run it from the Mac, in the background, right after launch, so
# that no step waits on a person: an instance ends itself at its time cap whether or not
# its results were copied back. Keep the Mac awake for it (`caffeinate -i`).
#
#   infra/aws/train-job.sh --ip IP --run mcfrs-asr-N --commit COMMIT --build NAME \
#       --arm NAME --freeze audio|audio+projector|none --weights bf16|fp32 --steps N --seed N --lr RATE \
#       [--start MODEL] [--batch 8] [--accum 1] [--save-steps 50] [--score dev|test] [--no-setup] [--keep-weights] \
#       [--keep-in-s3 [--keep-checkpoints]] [--audio-from-s3] \
#       [--terminate INSTANCE_ID]
#   infra/aws/train-job.sh ... --arm gates-NAME --gates-only
#   infra/aws/train-job.sh --ip IP --run mcfrs-asr-N --commit COMMIT --build NAME --arm NAME --serve-only \
#       --engine ENTRY [--model MODEL] [--corpus calls|cutNN|noise] [--context FILE] [--score dev|test] \
#       [--no-setup] [--audio-from-s3] [--terminate INSTANCE_ID]
#   infra/aws/train-job.sh --ip IP --commit COMMIT --setup-only
#
#   --commit    a commit ID (7 to 40 hex digits) the instance checks out; pushed to GitHub
#   --build     a dataset build on the Pi, corpus/label/datasets/NAME, made with
#               --audio-prefix /home/ubuntu/job/label/ (bakeoff/README.md, "Dataset")
#   --arm       names this run's folder and its transcripts: small letters, digits, dashes
#   --freeze, --weights, --steps, --seed, --lr   stated for every arm; none has a default
#               (--gates-only needs only --freeze and --weights of these)
#   --memory-share with --gates-only alone: the share of the card the longest batch may use,
#               in place of the gates' own (rehearsal_gates.py). For a model whose part that
#               does not depend on the batch is above that share (ADR 0016: M2's gate)
#   --freeze    audio: the audio encoder frozen, its projector left to train. audio+projector:
#               the whole audio part frozen, which is what audio meant before ADR 0015 (F20).
#               none: nothing frozen. train_qwen.py is the authority (FREEZES)
#   --start     the model the arm starts from, by its folder under ~/asr/models on the
#               instance (default qwen3-asr-p25-0.6b). One of the Qwen models setup-gpu.sh
#               fetches at the revisions pinned in versions.env: qwen3-asr-p25-0.6b,
#               qwen3-asr-0.6b (stock Qwen/Qwen3-ASR-0.6B) or qwen3-asr-1.7b (stock
#               Qwen/Qwen3-ASR-1.7B) (ADR 0015 section 4, arms M1 and M2). It is what trains,
#               what the gates load, what the weights are compared with, and it is in arm.txt
#   --accum     batches added up before one optimizer step (default 1): the effective
#               batch is --batch times this, and --steps counts optimizer steps. The
#               launcher has the trainer divide the loss over them (ADR 0015 F19)
#   --save-steps an evaluation every so many steps; must divide --steps, so that the last
#               step is evaluated. Only the last step is saved (train_qwen.py)
#   --score     which held-out calls the last checkpoint transcribes (default dev; test
#               once a round)
#   --no-setup  the instance already has both environments at COMMIT (a second arm)
#   --keep-weights leave the arm's checkpoints on the instance after JOB OK
#   --keep-in-s3 after JOB OK, copy the last checkpoint to the labels bucket under
#               checkpoints/RUN/ARM/, from the instance, with a one-hour credential made
#               on the Mac from the project's profile and sent on standard input (never
#               written on the instance, never in a command line). Its size is compared
#               on both sides before the instance's copy is deleted
#   --keep-checkpoints with --keep-in-s3: save a checkpoint at every evaluation and keep them all (ADR 0017:
#               learning curves read afterwards). Each is recorded with its hashes (checkpoints.json, which
#               goes home with the results); after the last checkpoint is kept, the earlier ones are copied
#               to the bucket one at a time, and each is deleted from the instance only once its size there
#               is its size here. All of it is secondary: a checkpoint that could not be archived is said
#               and the arm stands, exit 0. Without room on the instance the arm keeps its last step only
#   --audio-from-s3 when the instance lacks the audio, pull it there from the raw bucket
#               (clips/label/, put there by infra/pi/backup.sh) with a one-hour credential
#               sent the same way, so it does not pass through the Mac. If the bucket
#               cannot be read, or its audio is not the Pi's (no backup since the last
#               select), the audio is copied from the Pi as before
#   --terminate end this instance once the Pi provably holds the results
#   --gates-only steps 1 to 3, then the three gates of rehearsal_gates.py on the real model
#               with this arm's freeze, weights and batch (padding invariance, the longest
#               batch through a few optimizer steps with room left on the card, ten calls learned by heart), their
#               numbers back to the Pi, and "GATES OK". Nothing is trained. Run it before
#               the first arm of each precision and of each starting model: with --start
#               it is that model's gate (the 1.7B model must show it fits before M2 trains).
#   --setup-only set both environments up and stop, before any audio or label reaches the
#               instance: the state an image may be made from (ADR 0012)
#   --serve-only steps 1 to 3, then a model is served as it is and transcribes one corpus; nothing
#               is trained and no weights are written (ADR 0015 section 4, "Stage 0"). What it
#               serves is one entry of engines-stage0.json, with the step's name (--arm) and
#               the model filled in. The transcripts, their token scores, the logs and the
#               corpus's manifest come back to corpus/label/train-runs/RUN/ARM, checked the
#               way an arm's are, and "JOB OK". An arm's options are not its own: --freeze,
#               --weights, --steps, --seed, --lr, --keep-weights and --keep-in-s3 are refused
#   --engine    the entry: run1, run2 (the model as it is), plain (the same without token
#               scores: what shows that they change no transcript), context-ten,
#               context-roster (with context words), language-open (the language not
#               forced), or one that names its own model: s1-qwen3-asr-0.6b,
#               s2-qwen3-asr-1.7b, s5-qwen3-asr-0.6b-windows, s5-qwen3-asr-1.7b-windows
#   --model     what the entry serves, unless it names its own: a starting model as for
#               --start, or ARM/checkpoint-N, a checkpoint an earlier arm of this session
#               left on the instance with --keep-weights. It stays there
#   --corpus    calls (default): the build's held-out calls, as --score says. cutNN: the
#               first NN hundredths of each of those calls' audio (cut50, cut75), made on
#               the instance by `bakeoff.probes cut`, once for a build. noise: generated
#               clips without speech, by `bakeoff.probes noise`. Audio never comes back
#   --context   for the context entries: the file of each call's context words
#               (bakeoff/client.py), by its path under corpus/label on the Pi. It is copied
#               to the instance and must give every clip of the corpus its words
#               (`bakeoff.probes context check`) before the model is loaded
#
# The baseline arm is `--steps 1 --save-steps 1`: the first step's learning rate is 0, so
# its checkpoint is the starting model, saved and served the way every arm's is.
#
# Steps, each of which stops the job when it fails:
#   1. on the Pi: the build is whole and has the instance's audio prefix; no results for
#      this run and arm are there yet
#   2. setup at COMMIT (setup-gpu.sh, setup-train.sh); the checkout is at COMMIT
#   3. the build and the audio from the Pi, unless this instance already holds the same
#      (an earlier arm copied them); the build checked again on the instance; disk
#   4. training through train_qwen.py from the starting model, into an empty folder; its
#      log says this arm, its freeze by name, the loss setting, the attention path the
#      model reported (ADR 0015 F18 to F20) and a whole checkpoint of the last step; how
#      far the weights moved from the starting model (weight_movement.py)
#   5. that checkpoint transcribes the build's held-out calls; one transcript per call;
#      how many transcripts reached the limit on new tokens (ceiling.txt)
#   6. transcripts, logs, trainer_state.json, the build's stats.json and splits.json back
#      to corpus/label/train-runs/RUN/ARM on the Pi; one transcript per call there too
#   7. a count and checksum of that folder on both sides
# Whatever takes minutes on the instance runs detached there and is asked about, so a dropped
# connection or a sleeping Mac delays the job and does not fail it (remote-step.sh).
# Weights never leave the instance. From step 4 on, a failure first sends whatever logs
# exist to corpus/label/train-runs/RUN/ARM.failed on the Pi.
# A --serve-only step replaces steps 4 to 6 with: the corpus made on the instance; the context
# file, if any, from the Pi and checked; the entry's server on 127.0.0.1 transcribing the corpus;
# one transcript per clip and one file of token scores per transcript; the count at the token
# limit; the folder back to the Pi; one transcript per clip there too. Then step 7.
# Exit 0 and "JOB OK" only when every check held; 1 when a step failed; 2 for a bad command
# line. With --terminate the instance is ended after JOB OK and only then. Exit 3 when the
# results are safe but the instance could not be ended. Exit 4 when the results are safe
# but --keep-in-s3 could not keep the checkpoint whole: the weights stay on the instance,
# which is left up until its time cap.
set -uo pipefail

PI=apogee-gs
PI_LABEL='~/mcfrs-dispatch-transcribe/corpus/label'
CLONE=https://github.com/velezf/mcfrs-dispatch-transcribe
STARTS='qwen3-asr-p25-0.6b qwen3-asr-0.6b qwen3-asr-1.7b'    # the Qwen models setup-gpu.sh fetches; a test keeps them equal
JOB_LABEL=/home/ubuntu/job/label                   # the build's --audio-prefix, less the last slash
FREE_GB=15                                         # least free disk before training
CKPT_TENTHS=32                                     # tenths of a GB asked for each float32 checkpoint of a 0.6B model (3.15 GB in the bucket)
RESERVE_GB=36                                      # under this, an arm that stays on the instance gives up what was not archived:
                                                   # the next arm that keeps six checkpoints asks for 35
PORT=18020                                         # engine-checkpoint.json
MAX_TOKENS=512                                     # engine-checkpoint.json, --max-new-tokens
BUCKET=mcfrs-transcribe-labels                     # as LABELS_BUCKET in infra/pi/backup.sh
RAW_BUCKET=mcfrs-transcribe-raw-data               # as RAW_BUCKET in infra/pi/backup.sh
PROFILE=${MCFRS_AWS_PROFILE:-mcfrs-transcribe}     # the project's profile on the Mac
HERE=$(cd "$(dirname "$0")" && pwd)
IP= RUN= COMMIT= BUILD= ARM= FREEZE= WEIGHTS= STEPS= SEED= LR= BATCH=8 ACCUM=1 SAVE=50 SCORE=dev START=qwen3-asr-p25-0.6b
SETUP=1 SETUP_ONLY=0 GATES_ONLY=0 KEEP=0 KEEP_S3=0 AUDIO_S3=0 TERMINATE= SHARE= KEEP_ALL=0
SERVE_ONLY=0 ENGINE= MODEL= CORPUS= CONTEXT= ENTRY_PORT= ENTRY_MODEL= ENTRY_CONTEXT= ENTRY_SCORES=1 MODEL_DIR= SPEC_MODEL=
usage() { sed -n '2,124p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --no-setup) SETUP=0; shift; continue ;;
    --setup-only) SETUP_ONLY=1; shift; continue ;;
    --gates-only) GATES_ONLY=1; shift; continue ;;
    --serve-only) SERVE_ONLY=1; shift; continue ;;
    --keep-weights) KEEP=1; shift; continue ;;
    --keep-in-s3) KEEP_S3=1; shift; continue ;;
    --keep-checkpoints) KEEP_ALL=1; shift; continue ;;
    --audio-from-s3) AUDIO_S3=1; shift; continue ;;
  esac
  [ $# -ge 2 ] || usage
  case "$1" in
    --ip) IP=$2 ;;
    --run) RUN=$2 ;;
    --commit) COMMIT=$2 ;;
    --build) BUILD=$2 ;;
    --arm) ARM=$2 ;;
    --freeze) FREEZE=$2 ;;
    --weights) WEIGHTS=$2 ;;
    --steps) STEPS=$2 ;;
    --seed) SEED=$2 ;;
    --lr) LR=$2 ;;
    --start) START=$2 ;;
    --batch) BATCH=$2 ;;
    --memory-share) SHARE=$2 ;;
    --accum) ACCUM=$2 ;;
    --save-steps) SAVE=$2 ;;
    --score) SCORE=$2 ;;
    --terminate) TERMINATE=$2 ;;
    --engine) ENGINE=$2 ;;
    --model) MODEL=$2 ;;
    --corpus) CORPUS=$2 ;;
    --context) CONTEXT=$2 ;;
    *) usage ;;
  esac
  shift 2
done
whole() { [[ "$1" =~ ^[0-9]+$ ]]; }
# What --serve-only may serve: the entries of engines-stage0.json, by the part of their names after
# STAGE0_NAME- (or by their whole name, for those that name their own model). For each: the port
# it answers on, the model it names if it names one, the context file it reads from the corpus
# if it reads one, and whether it keeps token scores. A test keeps this equal to the file.
serve_entry() {
  ENTRY_PORT= ENTRY_MODEL= ENTRY_CONTEXT= ENTRY_SCORES=1
  case "$1" in
    run1) ENTRY_PORT=18031 ;;
    run2) ENTRY_PORT=18032 ;;
    context-ten) ENTRY_PORT=18033 ENTRY_CONTEXT=ten ;;
    context-roster) ENTRY_PORT=18034 ENTRY_CONTEXT=roster ;;
    language-open) ENTRY_PORT=18035 ;;
    s1-qwen3-asr-0.6b) ENTRY_PORT=18036 ENTRY_MODEL=qwen3-asr-0.6b ;;
    s2-qwen3-asr-1.7b) ENTRY_PORT=18037 ENTRY_MODEL=qwen3-asr-1.7b ;;
    s5-qwen3-asr-0.6b-windows) ENTRY_PORT=18038 ENTRY_MODEL=qwen3-asr-0.6b ;;
    s5-qwen3-asr-1.7b-windows) ENTRY_PORT=18039 ENTRY_MODEL=qwen3-asr-1.7b ;;
    plain) ENTRY_PORT=18040 ENTRY_SCORES=0 ;;
    *) return 1 ;;
  esac
}
[[ "$IP" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] || usage
[[ "$COMMIT" =~ ^[0-9a-f]{7,40}$ ]] || usage
[ "$SERVE_ONLY$SETUP_ONLY" != 11 ] || usage
if [ "$SETUP_ONLY" = 0 ]; then
  [[ "$RUN" =~ ^mcfrs-asr-[0-9]+$ ]] || usage
  [[ "$BUILD" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || usage
  [[ "$ARM" =~ ^[a-z0-9][a-z0-9-]*$ ]] || usage
  if [ "$SERVE_ONLY" = 1 ]; then                     # no training option, and what is served stated whole
    [ "$GATES_ONLY$KEEP$KEEP_S3$KEEP_ALL" = 0000 ] && [ -z "$FREEZE$WEIGHTS$STEPS$SEED$LR" ] || usage
    [[ "$ENGINE" =~ ^[a-z0-9][a-z0-9.-]*$ ]] && serve_entry "$ENGINE" || usage
    if [ -n "$ENTRY_MODEL" ]; then
      [ -z "$MODEL" ] || usage                       # the entry names its model: a second one would not be served
      MODEL=$ENTRY_MODEL
    fi
    if [[ "$MODEL" =~ ^[a-z0-9][a-z0-9-]*/checkpoint-[0-9]+$ ]]; then
      MODEL_DIR="~/train/$MODEL" SPEC_MODEL="\$HOME/train/$MODEL"
    else
      [[ "$MODEL" =~ ^[a-z0-9][a-z0-9.-]*$ ]] || usage
      case " $STARTS " in *" $MODEL "*) ;; *) usage ;; esac
      MODEL_DIR="~/asr/models/$MODEL" SPEC_MODEL="{asr}/models/$MODEL"
    fi
    CORPUS=${CORPUS:-calls}
    [ "$CORPUS" = calls ] || [ "$CORPUS" = noise ] || { [[ "$CORPUS" =~ ^cut[0-9][0-9]$ ]] && [ "$CORPUS" != cut00 ]; } || usage
    if [ -n "$ENTRY_CONTEXT" ]; then
      [[ "$CONTEXT" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)*\.json$ ]] || usage
    else
      [ -z "$CONTEXT" ] || usage                     # words for an entry that sends none
    fi
  else
    [ -z "$ENGINE$MODEL$CORPUS$CONTEXT" ] || usage   # they say what --serve-only serves, and nothing else
    [ "$FREEZE" = audio ] || [ "$FREEZE" = audio+projector ] || [ "$FREEZE" = none ] || usage
    [ "$WEIGHTS" = bf16 ] || [ "$WEIGHTS" = fp32 ] || usage
  fi
  [ "$KEEP_ALL" = 0 ] || { [ "$KEEP_S3" = 1 ] && [ "$GATES_ONLY" = 0 ]; } || usage     # a trained arm whose last checkpoint is kept
  [[ "$START" =~ ^[a-z0-9][a-z0-9.-]*$ ]] || usage
  case " $STARTS " in *" $START "*) ;; *) usage ;; esac
  [ "$SCORE" = dev ] || [ "$SCORE" = test ] || usage
  whole "$BATCH" && [ "$BATCH" -ge 1 ] || usage
  if [ -n "$SHARE" ]; then                            # the gates' option, and a share: 1, or 0.N above 0
    [ "$GATES_ONLY" = 1 ] && [[ "$SHARE" =~ ^(1|0\.[0-9]*[1-9][0-9]*)$ ]] || usage
  fi
  if [ "$GATES_ONLY" = 0 ] && [ "$SERVE_ONLY" = 0 ]; then   # the gates use the freeze, the weights and the batch only
    [[ "$LR" =~ ^[0-9]+(\.[0-9]+)?(e-?[0-9]+)?$ ]] || usage
    whole "$STEPS" && whole "$SEED" && whole "$ACCUM" && whole "$SAVE" || usage
    [ "$STEPS" -ge 1 ] && [ "$SAVE" -ge 1 ] && [ "$ACCUM" -ge 1 ] && [ $((STEPS % SAVE)) -eq 0 ] || usage
  fi
fi

START_MODEL="~/asr/models/$START"                  # where setup-gpu.sh puts it
B="$JOB_LABEL/datasets/$BUILD"
OUT="~/job/out/$RUN/$ARM"
SC="~/job/score/$ARM"
ENGINE_NAME=$ARM                                   # the engine in the run folder's name: an arm's own name,
if [ "$SERVE_ONLY" = 1 ]; then                     # or the entry's as the step's name fills it in
  if [ -n "$ENTRY_MODEL" ]; then ENGINE_NAME=$ENGINE; else ENGINE_NAME=$ARM-$ENGINE; fi
fi
CHECKS="python3 infra/aws/job_checks.py"
bk() { ssh -i ~/.ssh/mcfrs-bakeoff -o UserKnownHostsFile="$HOME/.ssh/known_hosts.mcfrs-bakeoff" -o BatchMode=yes \
           -o ConnectTimeout=15 -o ServerAliveInterval=30 "ubuntu@$IP" "$@"; }
pi() { ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 "$PI" "$@"; }
step() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
die() { echo "JOB FAILED: $*"; exit 1; }
. "$HERE/remote-step.sh"
salvage() {   # best effort: whatever logs exist, to the Pi, under a name that blocks no retry
  bk "mkdir -p $OUT && cd ~/job/out/$RUN && { cp ~/train/$ARM/checkpoint-*/trainer_state.json $ARM/ ; cp -r $SC/logs $ARM/server-logs ; cp $SC/runs/$RUN.$ENGINE_NAME/results.json $ARM/ ; } 2>/dev/null; rm -rf $ARM.failed && cp -r $ARM $ARM.failed && tar -C ~/job/out -cf - $RUN/$ARM.failed" </dev/null \
    | pi "mkdir -p $PI_LABEL/train-runs && tar -C $PI_LABEL/train-runs -xf - # the logs of a failed arm"
}
die_late() {
  echo "JOB FAILED: $*"
  if salvage; then echo "logs salvaged to corpus/label/train-runs/$RUN/$ARM.failed on the Pi"; else echo "logs NOT salvaged"; fi
  exit 1
}

if [ "$SETUP_ONLY" = 0 ]; then
  step "on the Pi: build $BUILD is whole, nothing yet for $RUN/$ARM"
  pi "cd $PI_LABEL && [ ! -e train-runs/$RUN/$ARM ] && python3 - build datasets/$BUILD --prefix $JOB_LABEL/ --score $SCORE" < "$HERE/job_checks.py" \
    || die "the build is not ready, or corpus/label/train-runs/$RUN/$ARM already exists on the Pi"
  if [ -n "$CONTEXT" ]; then
    pi "cd $PI_LABEL && [ -s $CONTEXT ]" </dev/null \
      || die "the context file corpus/label/$CONTEXT is not on the Pi, or is empty"
  fi
fi

if [ "$SETUP" = 1 ]; then
  step "setup at $COMMIT"
  long "[ -d ~/mcfrs-dispatch-transcribe ] || git clone -q $CLONE ~/mcfrs-dispatch-transcribe; cd ~/mcfrs-dispatch-transcribe && git fetch -q && git checkout -q $COMMIT && bash infra/aws/setup-gpu.sh > ~/setup.out 2>&1" \
    || die "setup (see ~/setup.out and ~/asr/setup.log on the instance)"
  step "training environment"
  long "cd ~/mcfrs-dispatch-transcribe && bash infra/aws/setup-train.sh > ~/setup-train.out 2>&1" \
    || die "training environment (see ~/setup-train.out on the instance)"
fi
step "the checkout is at $COMMIT"
ask "cd ~/mcfrs-dispatch-transcribe && case \$(git rev-parse HEAD) in $COMMIT*) ;; *) exit 1 ;; esac" \
  || die "the instance's checkout is not at $COMMIT"
if [ "$SETUP_ONLY" = 1 ]; then
  step "SETUP OK: no audio and no labels are on this instance"
  exit 0
fi

# The build by content and the audio by name and size, as two checksums. Equal and not empty
# on both sides: an earlier step on this instance already copied them.
INPUTS="{ find datasets/$BUILD -type f | LC_ALL=C sort | xargs cat | cksum; find clips -type f -printf '%f %s\\n' | LC_ALL=C sort | cksum; }"
have=$(bk "cd $JOB_LABEL 2>/dev/null && $INPUTS" </dev/null 2>/dev/null)
want=$(pi "cd $PI_LABEL && $INPUTS" </dev/null 2>/dev/null)
if [ -n "$want" ] && [ "$have" = "$want" ]; then
  step "build $BUILD and audio are already on the instance: not copied again"
else
  audio() { echo "$1" | sed -n 2p; }                 # the second line of each listing is the audio's
  same_audio() { [ -n "$want" ] && [ "$(echo "$want" | wc -l)" -eq 2 ] && [ "$(audio "$have")" = "$(audio "$want")" ]; }
  tried=
  if [ "$AUDIO_S3" = 1 ] && [ -n "$want" ] && ! same_audio; then
    step "audio from s3://$RAW_BUCKET/clips/label/"
    tried=" (the bucket could not be read, or its audio is not the Pi's: run the backup after a select)"
    if creds=$(aws sts get-session-token --profile "$PROFILE" --duration-seconds 3600 --query 'Credentials.[AccessKeyId,SecretAccessKey,SessionToken]' --output text) \
        && printf '%s\n' "$creds" | tr '\t' '\n' \
        | bk "read -r A; read -r S; read -r T; export AWS_ACCESS_KEY_ID=\$A AWS_SECRET_ACCESS_KEY=\$S AWS_SESSION_TOKEN=\$T AWS_DEFAULT_REGION=us-east-1; mkdir -p $JOB_LABEL/clips && aws s3 sync --only-show-errors s3://$RAW_BUCKET/clips/label/ $JOB_LABEL/clips/"; then
      have=$(bk "cd $JOB_LABEL 2>/dev/null && $INPUTS" </dev/null 2>/dev/null)
    fi
    unset creds
  fi
  WHAT="datasets/$BUILD clips"
  if same_audio; then
    WHAT="datasets/$BUILD"
    step "build $BUILD from the Pi; the audio is already on the instance"
  else
    step "build $BUILD and audio from the Pi$tried"
  fi
  copy_there() {
    pi "cd $PI_LABEL && tar -cf - $WHAT" </dev/null | bk "mkdir -p $JOB_LABEL && tar -C $JOB_LABEL -xf -"
  }
  again copy_there || die "copy to the instance"
fi
ask "cd ~/mcfrs-dispatch-transcribe && $CHECKS build $B --prefix $JOB_LABEL/ --score $SCORE && [ \$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) -ge $FREE_GB ]" \
  || die "the build on the instance is not the one on the Pi, or under $FREE_GB GB of disk is free"

# One file of token scores beside every transcript, and at least one transcript (ADR 0015 section 4,
# "Held fixed in every arm"): the client writes them under the run folder's out/, where nothing
# counts them as transcripts.
scored() {   # scored RUN_FOLDER: the test, as a command for the instance
  echo "[ \$(find $1 -maxdepth 1 -name '*.txt' | wc -l) -gt 0 ] && [ \$(find $1/out -name '*.scores.json' | wc -l) -eq \$(find $1 -maxdepth 1 -name '*.txt' | wc -l) ]"
}
verify() {
  step "verify"
  LIST="for r in $RUN/$ARM; do echo \"\$r \$(find \$r -type f | wc -l | tr -d ' ') \$(find \$r -type f | LC_ALL=C sort | xargs cat | md5sum | cut -c1-12)\"; done"
  there=$(ask "cd ~/job/out && $LIST") || die "listing on the instance"
  here=$(pi "cd $PI_LABEL/train-runs && $LIST" </dev/null) || die "listing on the Pi"
  echo "instance:"; echo "$there"; echo "Pi:"; echo "$here"
  [ -n "$there" ] && [ "$there" = "$here" ] || die "the results on the instance and the Pi differ"
}
finish() {
  if [ -n "$TERMINATE" ]; then
    step "terminate $TERMINATE"
    (cd "$HERE/../.." && "${PYTHON:-python3}" -m bakeoff.aws terminate "$TERMINATE") \
      || { echo "STILL ALIVE: $TERMINATE could not be ended. Run infra/aws/status.sh, then stop-all.sh."; exit 3; }
  fi
  exit 0
}

if [ "$GATES_ONLY" = 1 ]; then
  # The launcher's own tests that need the training environment (Frank, 2026-12-21: a preflight, before any gate).
  # "OK" alone on a line: a run in which a test was skipped prints "OK (skipped=N)" and is no pass.
  step "preflight: the launcher's own tests on this machine (preflight.log)"
  long "rm -rf $OUT && mkdir -p $OUT && cd ~/mcfrs-dispatch-transcribe && env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python -m unittest bakeoff.tests.test_weight_movement bakeoff.tests.test_gate_tools > $OUT/preflight.log 2>&1 && grep -qx OK $OUT/preflight.log" \
    || die_late "a preflight test failed or was skipped (preflight.log): no gate was run"
  step "gates on the real model $START: freeze $FREEZE, weights $WEIGHTS, batch $BATCH"
  long "mkdir -p $OUT && cd ~/mcfrs-dispatch-transcribe && echo 'run $RUN gates $ARM commit $COMMIT start $START build $BUILD freeze $FREEZE weights $WEIGHTS batch $BATCH${SHARE:+ memory share $SHARE}' > $OUT/arm.txt && env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python infra/aws/rehearsal_gates.py --script ~/asr/Qwen3-ASR/finetuning/qwen3_asr_sft.py --model $START_MODEL --train $B/train.jsonl --freeze $FREEZE --weights $WEIGHTS --batch $BATCH${SHARE:+ --memory-share $SHARE} --json $OUT/gates.json > $OUT/gates.log 2>&1" \
    || die_late "a gate failed, or could not run (gates.log)"
  step "the gates' numbers back"
  copy_back() {
    bk "tar -C ~/job/out -cf - $RUN/$ARM" </dev/null \
      | pi "mkdir -p $PI_LABEL/train-runs && tar -C $PI_LABEL/train-runs -xf -"
  }
  again copy_back || die "copy back"
  verify
  step "GATES OK"
  finish
fi

if [ "$SERVE_ONLY" = 1 ]; then
  RUN_DIR="$SC/runs/$RUN.$ENGINE_NAME"
  ON_PI="datasets/$BUILD/$SCORE.manifest.json"       # a cut keeps its clips' IDs, so the build's manifest names them too
  case "$CORPUS" in
    calls) MAKE="cp $B/$SCORE.manifest.json $SC/manifest.json && ln -s $JOB_LABEL/clips $SC/clips" ;;
    noise) SIDE="~/job/probes/noise"
           ON_PI="train-runs/$RUN/$ARM/manifest.json"   # generated on the instance: the manifest that came back
           MAKE="python3 -m bakeoff.probes noise --out $SIDE" ;;
    *)     SIDE="~/job/probes/$BUILD/$SCORE-$CORPUS"
           MAKE="python3 -m bakeoff.probes cut --corpus $JOB_LABEL --manifest $B/$SCORE.manifest.json --at 0.${CORPUS#cut} --out $SIDE" ;;
  esac
  # A side corpus is made once and then linked: its manifest is written last, so one without it stopped half way.
  [ "$CORPUS" = calls ] || MAKE="{ [ -f $SIDE/manifest.json ] || { rm -rf $SIDE && $MAKE > $OUT/corpus.log 2>&1; }; } && cp $SIDE/manifest.json $SC/manifest.json && ln -s $SIDE/clips $SC/clips"
  step "serve $MODEL (entry $ENGINE) on the $CORPUS corpus${CONTEXT:+, context words from $CONTEXT}: nothing is trained"
  ask "[ -f $MODEL_DIR/config.json ]" \
    || die "the model to serve, $MODEL_DIR, is not on the instance (a checkpoint is there only if its arm ran with --keep-weights)"
  long "rm -rf $SC $OUT && mkdir -p $SC $OUT && cd ~/mcfrs-dispatch-transcribe && echo 'run $RUN serve $ARM commit $COMMIT model $MODEL engine $ENGINE corpus $CORPUS build $BUILD scored $SCORE context ${CONTEXT:-none}' > $OUT/arm.txt && { df -h ~; nvidia-smi; } > $OUT/machine.txt 2>&1; $MAKE" \
    || die_late "making the $CORPUS corpus on the instance (corpus.log)"
  if [ -n "$CONTEXT" ]; then
    step "context words from corpus/label/$CONTEXT on the Pi"
    copy_context() {
      pi "cd $PI_LABEL && cat $CONTEXT" </dev/null | bk "mkdir -p $SC/context && cat > $SC/context/$ENTRY_CONTEXT.json"
    }
    again copy_context || die_late "copying the context file to the instance"
    ask "cd ~/mcfrs-dispatch-transcribe && python3 -m bakeoff.probes context check $SC/context/$ENTRY_CONTEXT.json --manifest $SC/manifest.json > $OUT/context.txt 2>&1 && cp $SC/context/$ENTRY_CONTEXT.json $OUT/context.json" \
      || die_late "the context file does not give every clip of the $CORPUS corpus its words (context.txt)"
  fi
  step "transcribe the $CORPUS corpus"
  long "! curl -s -m 2 -o /dev/null http://127.0.0.1:$ENTRY_PORT/health && cd ~/mcfrs-dispatch-transcribe && sed -e 's|STAGE0_NAME|$ARM|g' -e \"s|STAGE0_MODEL|$SPEC_MODEL|g\" infra/aws/engines-stage0.json > $SC/spec.json && python3 -m bakeoff.machine_run --spec $SC/spec.json --asr ~/asr --corpus $SC --prefix $RUN --engine $ENGINE_NAME > $OUT/transcribe.log 2>&1" \
    || die_late "transcribing (transcribe.log), or a server was already answering on port $ENTRY_PORT"
  ask "cd ~/mcfrs-dispatch-transcribe && $CHECKS transcripts $SC/manifest.json $RUN_DIR" \
    || die_late "not every clip has a transcript"
  if [ "$ENTRY_SCORES" = 1 ]; then
    ask "$(scored $RUN_DIR)" \
      || die_late "not every transcript has its token scores (out/<clip>.scores.json)"
  fi
  long "cd ~/mcfrs-dispatch-transcribe && env -u LD_LIBRARY_PATH ~/asr/venv-qwen/bin/python infra/aws/token_ceiling.py $MODEL_DIR $RUN_DIR --limit $MAX_TOKENS > $OUT/ceiling.txt 2>&1" \
    || die_late "counting transcripts at the token limit (ceiling.txt)"
  step "results back"
  copy_back() {
    bk "rm -rf $OUT/transcripts $OUT/versions $OUT/server-logs && cp -r $RUN_DIR $OUT/transcripts && cp -r $SC/logs $OUT/server-logs && cp -r ~/asr/versions $OUT/versions && cp $SC/manifest.json $SC/spec.json $SC/machine-run.$RUN.json $B/stats.json $B/splits.json $OUT/ && tar -C ~/job/out -cf - $RUN/$ARM" </dev/null \
      | pi "mkdir -p $PI_LABEL/train-runs && tar -C $PI_LABEL/train-runs -xf -"
  }
  again copy_back || die "copy back"
  pi "cd $PI_LABEL && python3 - transcripts $ON_PI train-runs/$RUN/$ARM/transcripts" < "$HERE/job_checks.py" \
    || die "the Pi does not hold a transcript for every clip"
  verify
  step "JOB OK"
  finish
fi

step "train $ARM from $START: freeze $FREEZE, weights $WEIGHTS, $STEPS steps, seed $SEED, lr $LR, batch $BATCH, accumulation $ACCUM"
# Every checkpoint, for learning curves read afterwards (ADR 0017), only where the disk has the room: the
# arm itself comes first, so without the room it trains as any other and says so.
LIMIT=2 KEEPWORD=
if [ "$KEEP_ALL" = 1 ]; then
  CKPTS=$((STEPS / SAVE))
  ROOM=$((FREE_GB + (CKPTS * CKPT_TENTHS + 9) / 10))
  if [ "$START" = qwen3-asr-1.7b ]; then
    echo "CHECKPOINTS NOT RETAINED: the room is reckoned for a 0.6B model; $ARM keeps its last step only"
    KEEP_ALL=0
  elif ask "[ \$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) -ge $ROOM ]"; then
    LIMIT=$CKPTS KEEPWORD=" --keep_checkpoints"
    step "all $CKPTS checkpoints of $ARM are saved and kept until archived ($ROOM GB free was asked for)"
  else
    echo "CHECKPOINTS NOT RETAINED: under $ROOM GB is free on the instance; $ARM keeps its last step only"
    KEEP_ALL=0
  fi
fi
long "rm -rf ~/train/$ARM $OUT && mkdir -p ~/train $OUT && cd ~/mcfrs-dispatch-transcribe && echo 'run $RUN arm $ARM commit $COMMIT start $START build $BUILD freeze $FREEZE weights $WEIGHTS steps $STEPS seed $SEED lr $LR batch $BATCH accum $ACCUM save_steps $SAVE scored $SCORE' > $OUT/arm.txt && { df -h ~; nvidia-smi; } > $OUT/machine.txt 2>&1; env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python infra/aws/train_qwen.py --script ~/asr/Qwen3-ASR/finetuning/qwen3_asr_sft.py --freeze $FREEZE --weights $WEIGHTS --max_steps $STEPS --seed $SEED --model_path $START_MODEL --train_file $B/train.jsonl --eval_file $B/dev.jsonl --output_dir ~/train/$ARM --batch_size $BATCH --grad_acc $ACCUM --lr $LR --save_steps $SAVE --save_total_limit $LIMIT$KEEPWORD > $OUT/train.log 2>&1" \
  || die_late "training (train.log)"
ask "cd ~/mcfrs-dispatch-transcribe && $CHECKS trainlog $OUT/train.log --freeze $FREEZE --steps $STEPS --seed $SEED --weights $WEIGHTS" \
  || die_late "the training log does not show this arm finished as stated"
long "cd ~/mcfrs-dispatch-transcribe && env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python infra/aws/weight_movement.py $START_MODEL ~/train/$ARM/checkpoint-$STEPS --json $OUT/weights.json > $OUT/weights.txt 2>&1" \
  || die_late "comparing the checkpoint with the starting model (weights.txt)"

step "transcribe the $SCORE calls with checkpoint-$STEPS"
long "! curl -s -m 2 -o /dev/null http://127.0.0.1:$PORT/health && rm -rf $SC && mkdir -p $SC && cp $B/$SCORE.manifest.json $SC/manifest.json && ln -s $JOB_LABEL/clips $SC/clips && cd ~/mcfrs-dispatch-transcribe && sed -e 's|ARM_NAME|$ARM|' -e \"s|CHECKPOINT_DIR|\$HOME/train/$ARM/checkpoint-$STEPS|\" infra/aws/engine-checkpoint.json > $SC/spec.json && python3 -m bakeoff.machine_run --spec $SC/spec.json --asr ~/asr --corpus $SC --prefix $RUN > $OUT/transcribe.log 2>&1" \
  || die_late "transcribing (transcribe.log), or a server was already answering on port $PORT"
ask "cd ~/mcfrs-dispatch-transcribe && $CHECKS transcripts $SC/manifest.json $SC/runs/$RUN.$ARM" \
  || die_late "not every held-out call has a transcript"
ask "$(scored $SC/runs/$RUN.$ARM)" \
  || die_late "not every transcript has its token scores (out/<clip>.scores.json)"
long "cd ~/mcfrs-dispatch-transcribe && env -u LD_LIBRARY_PATH ~/asr/venv-qwen/bin/python infra/aws/token_ceiling.py ~/train/$ARM/checkpoint-$STEPS $SC/runs/$RUN.$ARM --limit $MAX_TOKENS > $OUT/ceiling.txt 2>&1" \
  || die_late "counting transcripts at the token limit (ceiling.txt)"

if [ "$KEEP_ALL" = 1 ]; then
  step "record every checkpoint of $ARM: its files, sizes, hashes and the time it was written (checkpoints.json)"
  long "cd ~/mcfrs-dispatch-transcribe && python3 infra/aws/checkpoint_record.py ~/train/$ARM --out $OUT/checkpoints.json > $OUT/checkpoints.log 2>&1" \
    || echo "CHECKPOINT RECORD FAILED (checkpoints.log): reported, the arm stands"
fi

step "results back"
copy_back() {
  bk "rm -rf $OUT/transcripts $OUT/versions $OUT/server-logs && cp -r $SC/runs/$RUN.$ARM $OUT/transcripts && cp -r $SC/logs $OUT/server-logs && cp -r ~/asr/versions $OUT/versions && cp ~/train/$ARM/checkpoint-$STEPS/trainer_state.json $SC/machine-run.$RUN.json $B/stats.json $B/splits.json $OUT/ && tar -C ~/job/out -cf - $RUN/$ARM" </dev/null \
    | pi "mkdir -p $PI_LABEL/train-runs && tar -C $PI_LABEL/train-runs -xf -"
}
again copy_back || die "copy back"
pi "cd $PI_LABEL && python3 - transcripts datasets/$BUILD/$SCORE.manifest.json train-runs/$RUN/$ARM/transcripts" < "$HERE/job_checks.py" \
  || die "the Pi does not hold a transcript for every held-out call"

verify
step "JOB OK"
echo "Score it on the Pi, the baseline arm first; more folders under one name are seeds or folds:"
echo "  uv run python -m mcfrs_transcribe.score --corpus corpus/label --splits config/splits.json --days arms --system BASELINE=corpus/label/train-runs/$RUN/BASELINE_ARM --system $ARM=corpus/label/train-runs/$RUN/$ARM"

if [ "$KEEP_S3" = 1 ]; then
  DEST="s3://$BUCKET/checkpoints/$RUN/$ARM/checkpoint-$STEPS/"
  step "keep checkpoint-$STEPS in $DEST"
  kept=0 here=
  if creds=$(aws sts get-session-token --profile "$PROFILE" --duration-seconds 3600 --query 'Credentials.[AccessKeyId,SecretAccessKey,SessionToken]' --output text); then
    if printf '%s\n' "$creds" | tr '\t' '\n' \
        | bk "read -r A; read -r S; read -r T; export AWS_ACCESS_KEY_ID=\$A AWS_SECRET_ACCESS_KEY=\$S AWS_SESSION_TOKEN=\$T AWS_DEFAULT_REGION=us-east-1; aws s3 cp --recursive --only-show-errors ~/train/$ARM/checkpoint-$STEPS $DEST"; then
      there=$(bk "find ~/train/$ARM/checkpoint-$STEPS -type f -exec cat {} + | wc -c" </dev/null | tr -dc 0-9)
      here=$(aws s3 ls "$DEST" --recursive --summarize --profile "$PROFILE" --region us-east-1 | awk '/Total Size/ {print $3}')
      [ -n "$there" ] && [ "$there" -gt 0 ] && [ "$there" = "$here" ] && kept=1
    fi
  fi
  unset creds
  if [ "$kept" = 1 ]; then
    echo "checkpoint kept: $here bytes in $DEST"
  else
    echo "CHECKPOINT NOT KEPT in $DEST: the results are safe on the Pi; the weights are still on the instance, which is left up until its time cap."
    exit 4
  fi
fi
if [ "$KEEP_ALL" = 1 ]; then
  # Secondary to the arm: its results are on the Pi and its last checkpoint is kept. Whatever happens here is
  # reported and changes neither. One checkpoint at a time; each is deleted from the instance only once its
  # size in the bucket is its size here.
  step "archive the earlier checkpoints of $ARM, one at a time"
  archived= failed=
  n=$SAVE
  while [ "$n" -lt "$STEPS" ]; do
    DEST="s3://$BUCKET/checkpoints/$RUN/$ARM/checkpoint-$n/"
    ok=0 here= there=
    if creds=$(aws sts get-session-token --profile "$PROFILE" --duration-seconds 3600 --query 'Credentials.[AccessKeyId,SecretAccessKey,SessionToken]' --output text); then
      if printf '%s\n' "$creds" | tr '\t' '\n' \
          | bk "read -r A; read -r S; read -r T; export AWS_ACCESS_KEY_ID=\$A AWS_SECRET_ACCESS_KEY=\$S AWS_SESSION_TOKEN=\$T AWS_DEFAULT_REGION=us-east-1; aws s3 cp --recursive --only-show-errors ~/train/$ARM/checkpoint-$n $DEST"; then
        there=$(bk "find ~/train/$ARM/checkpoint-$n -type f -exec cat {} + | wc -c" </dev/null | tr -dc 0-9)
        here=$(aws s3 ls "$DEST" --recursive --summarize --profile "$PROFILE" --region us-east-1 | awk '/Total Size/ {print $3}')
        [ -n "$there" ] && [ "$there" -gt 0 ] && [ "$there" = "$here" ] && ok=1
      fi
    fi
    unset creds
    if [ "$ok" = 1 ]; then
      archived="$archived $n"
      echo "checkpoint-$n archived: $here bytes in $DEST"
      bk "rm -rf ~/train/$ARM/checkpoint-$n" </dev/null || echo "checkpoint-$n is archived but could not be deleted from the instance"
    else
      failed="$failed $n"
      echo "CHECKPOINT NOT ARCHIVED: checkpoint-$n of $ARM (instance ${there:-?} bytes, bucket ${here:-?}); reported, the arm stands"
    fi
    n=$((n + SAVE))
  done
  echo "checkpoints archived:${archived:- none}${failed:+; NOT ARCHIVED:$failed}"
  if [ -n "$failed" ] && [ "$KEEP" = 1 ]; then       # this arm's folder stays: what was not archived stays only while there is room
    gone=
    for n in $failed; do gone="$gone checkpoint-$n"; done
    bk "[ \$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) -ge $RESERVE_GB ] || { cd ~/train/$ARM && rm -rf$gone && echo removed; }" </dev/null | grep -q removed \
      && echo "under $RESERVE_GB GB was free: the checkpoints not archived were removed from the instance"
  fi
  list() { echo "$*" | tr ' ' ','; }
  # shellcheck disable=SC2086
  printf '{"arm": "%s", "bucket": "s3://%s/checkpoints/%s/%s/", "archived": [%s], "not_archived": [%s], "at": "%s"}\n' \
      "$ARM" "$BUCKET" "$RUN" "$ARM" "$(list $archived)" "$(list $failed)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    | pi "cat > $PI_LABEL/train-runs/$RUN/$ARM.archive.json" || echo "the archive's record could not be written on the Pi"
fi
if [ "$KEEP" = 0 ]; then
  bk "rm -rf ~/train/$ARM" </dev/null || echo "the arm's checkpoints could not be deleted from the instance"
fi
finish
