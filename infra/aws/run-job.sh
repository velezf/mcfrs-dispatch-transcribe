#!/usr/bin/env bash
# One command from a launched instance to transcripts verified on the Pi (run checklist
# steps 2 to 5 in README.md). Run it from the Mac, in the background, right after launch,
# so that no step waits on a person: an instance ends itself at its time cap whether or
# not its transcripts were copied back.
#
#   infra/aws/run-job.sh --ip IP --type TYPE --label LABEL --commit COMMIT \
#       --corpus NAME [--corpus NAME ...] [--engine NAME ...] [--no-setup] \
#       [--checkpoint NAME=S3_FOLDER] [--terminate INSTANCE_ID]
#
#   --corpus   a folder under corpus/ on the Pi, e.g. label; repeat for more
#   --engine   only this engine of the machine's list; repeat for more (default: all)
#   --label    names the versions folder filed with the transcripts: versions.TYPE.LABEL
#   --no-setup the instance is already set up at COMMIT
#   --terminate end this instance once the Pi provably holds the transcripts
#   --checkpoint once the engines' transcripts are verified on the Pi, fetch this checkpoint
#              (s3://bucket/folder/, a model train-job.sh kept) with a one-hour credential made
#              on the Mac and let it transcribe, as one more engine called NAME, the calls of
#              each corpus's shadow.manifest.json (python3 -m bakeoff.shadow manifest, on the
#              Pi, before the session; a corpus without one is passed over). Its run folder
#              goes home and is verified like the others. Nothing here merges it into a draft.
#
# Setup and the engines run detached on the instance and are asked about, so a dropped
# connection or a sleeping Mac delays the job and does not fail it (remote-step.sh).
#
# Steps: setup at COMMIT, audio and earlier transcripts from the Pi, the engines with
# --resume, transcripts back to the Pi, then a count and checksum of every run folder on
# both sides. Stops at the first failure. Exit 0 and "JOB OK" only when both sides match;
# 1 when a step failed; 2 for a bad command line. With --terminate the instance is ended
# after JOB OK and only then: a failed job leaves it up, until its time cap, for its logs.
# Exit 3 when the transcripts are safe but the instance could not be ended. Exit 4 and
# "SHADOW FAILED" when the engines' transcripts are verified on the Pi and the checkpoint's
# part failed: the merge can go on, and the instance is left up like after any failure.
set -uo pipefail

PI=apogee-gs
PI_CORPUS='~/mcfrs-dispatch-transcribe/corpus'
CLONE=https://github.com/velezf/mcfrs-dispatch-transcribe
PROFILE=${MCFRS_AWS_PROFILE:-mcfrs-transcribe}     # the project's profile on the Mac
CK_PORT=18020                                      # engine-checkpoint.json
IP= TYPE= LABEL= COMMIT= SETUP=1 TERMINATE= CKPT= CK_NAME= CK_URL=
CORPORA=() ENGINES=()
usage() { sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --ip) IP=${2:-}; shift 2 ;;
    --type) TYPE=${2:-}; shift 2 ;;
    --label) LABEL=${2:-}; shift 2 ;;
    --commit) COMMIT=${2:-}; shift 2 ;;
    --corpus) CORPORA+=("${2:-}"); shift 2 ;;
    --engine) ENGINES+=("--engine ${2:-}"); shift 2 ;;
    --no-setup) SETUP=0; shift ;;
    --terminate) TERMINATE=${2:-}; shift 2 ;;
    --checkpoint) CKPT=${2:-}; [ -n "$CKPT" ] || usage; shift 2 ;;
    *) usage ;;
  esac
done
[ -n "$IP" ] && [ -n "$TYPE" ] && [ -n "$LABEL" ] && [ -n "$COMMIT" ] && [ ${#CORPORA[@]} -gt 0 ] || usage
if [ -n "$CKPT" ]; then
  CK_NAME=${CKPT%%=*} CK_URL=${CKPT#*=}
  name_re='^[A-Za-z0-9][A-Za-z0-9._-]*$' url_re='^s3://[A-Za-z0-9._/-]+/$'
  case "$CKPT" in *=*) ;; *) usage ;; esac
  [[ "$CK_NAME" =~ $name_re ]] && [[ "$CK_URL" =~ $url_re ]] || usage
fi

case "$TYPE" in c8g.*) KIND=arm ;; *) KIND=gpu ;; esac
E=${ENGINES[*]:-}
VERSIONS="versions.$TYPE.$LABEL"
bk() { ssh -i ~/.ssh/mcfrs-bakeoff -o UserKnownHostsFile="$HOME/.ssh/known_hosts.mcfrs-bakeoff" \
           -o ConnectTimeout=15 -o ServerAliveInterval=30 "ubuntu@$IP" "$@"; }
step() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
die() { echo "JOB FAILED: $*"; exit 1; }
. "$(dirname "$0")/remote-step.sh"

if [ "$SETUP" = 1 ]; then
  step "setup at $COMMIT"
  long "[ -d ~/mcfrs-dispatch-transcribe ] || git clone -q $CLONE ~/mcfrs-dispatch-transcribe; cd ~/mcfrs-dispatch-transcribe && git fetch -q && git checkout -q $COMMIT && bash infra/aws/setup-$KIND.sh > ~/setup.out 2>&1" \
    || die "setup (see ~/setup.out and ~/asr/setup.log on the instance)"
fi

SHADOW_LIST=; [ -z "$CK_NAME" ] || SHADOW_LIST=shadow.manifest.json     # the checkpoint's calls, made on the Pi
for c in "${CORPORA[@]}"; do
  step "audio and earlier transcripts: $c"
  copy_there() {
    ssh "$PI" "cd $PI_CORPUS/$c && tar -cf - manifest.json clips \$(ls -d runs $SHADOW_LIST 2>/dev/null)" \
      | bk "mkdir -p ~/job/$c && tar -C ~/job/$c -xf -"
  }
  again copy_there || die "copy to the instance: $c"
done

for c in "${CORPORA[@]}"; do
  step "engines: $c"
  long "cd ~/mcfrs-dispatch-transcribe && python3 -m bakeoff.machine_run --spec infra/aws/engines-$KIND.json --asr ~/asr --corpus ~/job/$c --prefix $TYPE $E --resume > ~/machine-run.$c.log 2>&1" \
    || die "engines: $c (see ~/machine-run.$c.log on the instance)"
done

# Every run folder to the Pi, then a count and checksum of each on both sides. Run once for
# the engines and, with --checkpoint, once more for what the checkpoint wrote.
home() {
  for c in "${CORPORA[@]}"; do
    step "transcripts back: $c"
    copy_back() {
      bk "rm -rf ~/job/$c/$VERSIONS && cp -r ~/asr/versions ~/job/$c/$VERSIONS && cd ~/job/$c && tar -cf - runs logs $VERSIONS engines.$TYPE.json machine-run.$TYPE.json \$(ls engines.$TYPE.*.json machine-run.$TYPE.*.json 2>/dev/null)" </dev/null \
        | ssh "$PI" "tar -C $PI_CORPUS/$c -xf -"
    }
    again copy_back || die "copy back: $c"
  done

  step "verify"
  ONLY=$(printf '%s ' "${CORPORA[@]}")
  LIST="for c in $ONLY; do for r in \$c/runs/*; do echo \"\$r \$(find \$r -type f | wc -l) \$(find \$r -type f | sort | xargs cat | md5sum | cut -c1-12)\"; done; done"
  there=$(ask "cd ~/job && $LIST") || die "listing on the instance"
  here=$(ssh "$PI" "cd $PI_CORPUS && $LIST") || die "listing on the Pi"
  echo "instance:"; echo "$there"; echo "Pi:"; echo "$here"
  [ -n "$there" ] && [ "$there" = "$here" ] || die "the run folders on the instance and the Pi differ"
}
home

if [ -n "$CK_NAME" ]; then
  shadow_failed() {
    echo "SHADOW FAILED: $*. The engines' transcripts are verified on the Pi, so the merge can go on; the instance is left up for its logs, until its time cap."
    exit 4
  }
  step "the engines' transcripts are verified on the Pi; checkpoint $CK_NAME from $CK_URL"
  got=0 size_there= size_here=
  if creds=$(aws sts get-session-token --profile "$PROFILE" --duration-seconds 3600 --query 'Credentials.[AccessKeyId,SecretAccessKey,SessionToken]' --output text); then
    if printf '%s\n' "$creds" | tr '\t' '\n' \
        | bk "read -r A; read -r S; read -r T; export AWS_ACCESS_KEY_ID=\$A AWS_SECRET_ACCESS_KEY=\$S AWS_SESSION_TOKEN=\$T AWS_DEFAULT_REGION=us-east-1; mkdir -p ~/kept/$CK_NAME && aws s3 sync --delete --only-show-errors $CK_URL ~/kept/$CK_NAME/"; then
      size_there=$(bk "find ~/kept/$CK_NAME -type f -exec cat {} + | wc -c" </dev/null | tr -dc 0-9)
      size_here=$(aws s3 ls "$CK_URL" --recursive --summarize --profile "$PROFILE" --region us-east-1 | awk '/Total Size/ {print $3}')
      [ -n "$size_there" ] && [ "$size_there" -gt 0 ] && [ "$size_there" = "$size_here" ] && got=1
    fi
  fi
  unset creds
  [ "$got" = 1 ] || shadow_failed "the checkpoint did not arrive whole from $CK_URL (on the instance ${size_there:-no} bytes, in the bucket ${size_here:-unknown})"

  served=0
  for c in "${CORPORA[@]}"; do
    if ! ask "[ -f ~/job/$c/shadow.manifest.json ]" > /dev/null; then
      echo "no shadow.manifest.json in $c: the checkpoint passes it over"
      continue
    fi
    step "checkpoint $CK_NAME transcribes: $c"
    SD="~/job/$c.shadow"                           # the list as a manifest of its own; clips, runs and logs are the corpus's
    long "! curl -s -m 2 -o /dev/null http://127.0.0.1:$CK_PORT/health && rm -rf $SD && mkdir -p $SD ~/job/$c/runs ~/job/$c/logs && cp ~/job/$c/shadow.manifest.json $SD/manifest.json && ln -s ~/job/$c/clips $SD/clips && ln -s ~/job/$c/runs $SD/runs && ln -s ~/job/$c/logs $SD/logs && cd ~/mcfrs-dispatch-transcribe && python3 -m bakeoff.shadow record --checkpoint ~/kept/$CK_NAME --source $CK_URL --run $SD/runs/$TYPE.$CK_NAME && sed -e 's|ARM_NAME|$CK_NAME|' -e \"s|CHECKPOINT_DIR|\$HOME/kept/$CK_NAME|\" infra/aws/engine-checkpoint.json > $SD/spec.json && python3 -m bakeoff.machine_run --spec $SD/spec.json --asr ~/asr --corpus $SD --prefix $TYPE --resume > ~/machine-run.$c.$CK_NAME.log 2>&1 && cp $SD/engines.$TYPE.json ~/job/$c/engines.$TYPE.$CK_NAME.json && cp $SD/machine-run.$TYPE.json ~/job/$c/machine-run.$TYPE.$CK_NAME.json" \
      || shadow_failed "the checkpoint's engine on $c (see ~/machine-run.$c.$CK_NAME.log on the instance)"
    served=$((served + 1))
  done
  [ "$served" -gt 0 ] || shadow_failed "no corpus has a shadow.manifest.json (python3 -m bakeoff.shadow manifest, on the Pi, before the session)"
  home
fi
step "JOB OK"

if [ -n "$TERMINATE" ]; then
  step "terminate $TERMINATE"
  (cd "$(dirname "$0")/../.." && "${PYTHON:-python3}" -m bakeoff.aws terminate "$TERMINATE") \
    || { echo "STILL ALIVE: $TERMINATE could not be ended. Run infra/aws/status.sh, then stop-all.sh."; exit 3; }
fi
