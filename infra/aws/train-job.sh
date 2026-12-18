#!/usr/bin/env bash
# One command from a launched instance to one trained arm's transcripts verified on the Pi
# (ADR 0013 decision 16). Run it from the Mac, in the background, right after launch, so
# that no step waits on a person: an instance ends itself at its time cap whether or not
# its results were copied back. Keep the Mac awake for it (`caffeinate -i`).
#
#   infra/aws/train-job.sh --ip IP --run mcfrs-asr-N --commit COMMIT --build NAME \
#       --arm NAME --freeze audio|audio+projector|none --weights bf16|fp32 --steps N --seed N --lr RATE \
#       [--start MODEL] [--batch 8] [--accum 1] [--save-steps 50] [--score dev|test] [--no-setup] [--keep-weights] \
#       [--keep-in-s3] [--audio-from-s3] \
#       [--terminate INSTANCE_ID]
#   infra/aws/train-job.sh ... --arm gates-NAME --gates-only
#   infra/aws/train-job.sh --ip IP --commit COMMIT --setup-only
#
#   --commit    a commit ID (7 to 40 hex digits) the instance checks out; pushed to GitHub
#   --build     a dataset build on the Pi, corpus/label/datasets/NAME, made with
#               --audio-prefix /home/ubuntu/job/label/ (bakeoff/README.md, "Dataset")
#   --arm       names this run's folder and its transcripts: small letters, digits, dashes
#   --freeze, --weights, --steps, --seed, --lr   stated for every arm; none has a default
#               (--gates-only needs only --freeze and --weights of these)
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
PORT=18020                                         # engine-checkpoint.json
MAX_TOKENS=512                                     # engine-checkpoint.json, --max-new-tokens
BUCKET=mcfrs-transcribe-labels                     # as LABELS_BUCKET in infra/pi/backup.sh
RAW_BUCKET=mcfrs-transcribe-raw-data               # as RAW_BUCKET in infra/pi/backup.sh
PROFILE=${MCFRS_AWS_PROFILE:-mcfrs-transcribe}     # the project's profile on the Mac
HERE=$(cd "$(dirname "$0")" && pwd)
IP= RUN= COMMIT= BUILD= ARM= FREEZE= WEIGHTS= STEPS= SEED= LR= BATCH=8 ACCUM=1 SAVE=50 SCORE=dev START=qwen3-asr-p25-0.6b
SETUP=1 SETUP_ONLY=0 GATES_ONLY=0 KEEP=0 KEEP_S3=0 AUDIO_S3=0 TERMINATE=
usage() { sed -n '2,85p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --no-setup) SETUP=0; shift; continue ;;
    --setup-only) SETUP_ONLY=1; shift; continue ;;
    --gates-only) GATES_ONLY=1; shift; continue ;;
    --keep-weights) KEEP=1; shift; continue ;;
    --keep-in-s3) KEEP_S3=1; shift; continue ;;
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
    --accum) ACCUM=$2 ;;
    --save-steps) SAVE=$2 ;;
    --score) SCORE=$2 ;;
    --terminate) TERMINATE=$2 ;;
    *) usage ;;
  esac
  shift 2
done
whole() { [[ "$1" =~ ^[0-9]+$ ]]; }
[[ "$IP" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] || usage
[[ "$COMMIT" =~ ^[0-9a-f]{7,40}$ ]] || usage
if [ "$SETUP_ONLY" = 0 ]; then
  [[ "$RUN" =~ ^mcfrs-asr-[0-9]+$ ]] || usage
  [[ "$BUILD" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || usage
  [[ "$ARM" =~ ^[a-z0-9][a-z0-9-]*$ ]] || usage
  [ "$FREEZE" = audio ] || [ "$FREEZE" = audio+projector ] || [ "$FREEZE" = none ] || usage
  [ "$WEIGHTS" = bf16 ] || [ "$WEIGHTS" = fp32 ] || usage
  [[ "$START" =~ ^[a-z0-9][a-z0-9.-]*$ ]] || usage
  case " $STARTS " in *" $START "*) ;; *) usage ;; esac
  [ "$SCORE" = dev ] || [ "$SCORE" = test ] || usage
  whole "$BATCH" && [ "$BATCH" -ge 1 ] || usage
  if [ "$GATES_ONLY" = 0 ]; then                     # the gates use the freeze, the weights and the batch only
    [[ "$LR" =~ ^[0-9]+(\.[0-9]+)?(e-?[0-9]+)?$ ]] || usage
    whole "$STEPS" && whole "$SEED" && whole "$ACCUM" && whole "$SAVE" || usage
    [ "$STEPS" -ge 1 ] && [ "$SAVE" -ge 1 ] && [ "$ACCUM" -ge 1 ] && [ $((STEPS % SAVE)) -eq 0 ] || usage
  fi
fi

START_MODEL="~/asr/models/$START"                  # where setup-gpu.sh puts it
B="$JOB_LABEL/datasets/$BUILD"
OUT="~/job/out/$RUN/$ARM"
SC="~/job/score/$ARM"
CHECKS="python3 infra/aws/job_checks.py"
bk() { ssh -i ~/.ssh/mcfrs-bakeoff -o UserKnownHostsFile="$HOME/.ssh/known_hosts.mcfrs-bakeoff" -o BatchMode=yes \
           -o ConnectTimeout=15 -o ServerAliveInterval=30 "ubuntu@$IP" "$@"; }
pi() { ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 "$PI" "$@"; }
step() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
die() { echo "JOB FAILED: $*"; exit 1; }
. "$HERE/remote-step.sh"
salvage() {   # best effort: whatever logs exist, to the Pi, under a name that blocks no retry
  bk "mkdir -p $OUT && cd ~/job/out/$RUN && { cp ~/train/$ARM/checkpoint-*/trainer_state.json $ARM/ ; cp -r $SC/logs $ARM/server-logs ; cp $SC/runs/$RUN.$ARM/results.json $ARM/ ; } 2>/dev/null; rm -rf $ARM.failed && cp -r $ARM $ARM.failed && tar -C ~/job/out -cf - $RUN/$ARM.failed" </dev/null \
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
  step "gates on the real model $START: freeze $FREEZE, weights $WEIGHTS, batch $BATCH"
  long "rm -rf $OUT && mkdir -p $OUT && cd ~/mcfrs-dispatch-transcribe && echo 'run $RUN gates $ARM commit $COMMIT start $START build $BUILD freeze $FREEZE weights $WEIGHTS batch $BATCH' > $OUT/arm.txt && env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python infra/aws/rehearsal_gates.py --script ~/asr/Qwen3-ASR/finetuning/qwen3_asr_sft.py --model $START_MODEL --train $B/train.jsonl --freeze $FREEZE --weights $WEIGHTS --batch $BATCH --json $OUT/gates.json > $OUT/gates.log 2>&1" \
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

step "train $ARM from $START: freeze $FREEZE, weights $WEIGHTS, $STEPS steps, seed $SEED, lr $LR, batch $BATCH, accumulation $ACCUM"
long "rm -rf ~/train/$ARM $OUT && mkdir -p ~/train $OUT && cd ~/mcfrs-dispatch-transcribe && echo 'run $RUN arm $ARM commit $COMMIT start $START build $BUILD freeze $FREEZE weights $WEIGHTS steps $STEPS seed $SEED lr $LR batch $BATCH accum $ACCUM save_steps $SAVE scored $SCORE' > $OUT/arm.txt && { df -h ~; nvidia-smi; } > $OUT/machine.txt 2>&1; env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python infra/aws/train_qwen.py --script ~/asr/Qwen3-ASR/finetuning/qwen3_asr_sft.py --freeze $FREEZE --weights $WEIGHTS --max_steps $STEPS --seed $SEED --model_path $START_MODEL --train_file $B/train.jsonl --eval_file $B/dev.jsonl --output_dir ~/train/$ARM --batch_size $BATCH --grad_acc $ACCUM --lr $LR --save_steps $SAVE --save_total_limit 2 > $OUT/train.log 2>&1" \
  || die_late "training (train.log)"
# job_checks.py knows a freeze as frozen or not. Which freeze it was, that the trainer divides the
# loss, and the attention path are the launcher's own lines (ADR 0015 F18 to F20; apply_freeze).
FROZEN=audio SAYS="[train_qwen] frozen $FREEZE ("
if [ "$FREEZE" = none ]; then FROZEN=none SAYS="[train_qwen] nothing frozen:"; fi
ask "cd ~/mcfrs-dispatch-transcribe && $CHECKS trainlog $OUT/train.log --freeze $FROZEN --steps $STEPS --seed $SEED --weights $WEIGHTS && grep -qF '$SAYS' $OUT/train.log && grep -qF '[train_qwen] accepts_loss_kwargs False' $OUT/train.log && grep -qF '[train_qwen] attention path: ' $OUT/train.log" \
  || die_late "the training log does not show this arm finished as stated"
long "cd ~/mcfrs-dispatch-transcribe && env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python infra/aws/weight_movement.py $START_MODEL ~/train/$ARM/checkpoint-$STEPS --json $OUT/weights.json > $OUT/weights.txt 2>&1" \
  || die_late "comparing the checkpoint with the starting model (weights.txt)"

step "transcribe the $SCORE calls with checkpoint-$STEPS"
long "! curl -s -m 2 -o /dev/null http://127.0.0.1:$PORT/health && rm -rf $SC && mkdir -p $SC && cp $B/$SCORE.manifest.json $SC/manifest.json && ln -s $JOB_LABEL/clips $SC/clips && cd ~/mcfrs-dispatch-transcribe && sed -e 's|ARM_NAME|$ARM|' -e \"s|CHECKPOINT_DIR|\$HOME/train/$ARM/checkpoint-$STEPS|\" infra/aws/engine-checkpoint.json > $SC/spec.json && python3 -m bakeoff.machine_run --spec $SC/spec.json --asr ~/asr --corpus $SC --prefix $RUN > $OUT/transcribe.log 2>&1" \
  || die_late "transcribing (transcribe.log), or a server was already answering on port $PORT"
ask "cd ~/mcfrs-dispatch-transcribe && $CHECKS transcripts $SC/manifest.json $SC/runs/$RUN.$ARM" \
  || die_late "not every held-out call has a transcript"
long "cd ~/mcfrs-dispatch-transcribe && env -u LD_LIBRARY_PATH ~/asr/venv-qwen/bin/python infra/aws/token_ceiling.py ~/train/$ARM/checkpoint-$STEPS $SC/runs/$RUN.$ARM --limit $MAX_TOKENS > $OUT/ceiling.txt 2>&1" \
  || die_late "counting transcripts at the token limit (ceiling.txt)"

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
if [ "$KEEP" = 0 ]; then
  bk "rm -rf ~/train/$ARM" </dev/null || echo "the arm's checkpoints could not be deleted from the instance"
fi
finish
