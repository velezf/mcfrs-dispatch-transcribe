#!/usr/bin/env bash
# One command from a launched instance to transcripts verified on the Pi (run checklist
# steps 2 to 5 in README.md). Run it from the Mac, in the background, right after launch,
# so that no step waits on a person: an instance ends itself at its time cap whether or
# not its transcripts were copied back.
#
#   infra/aws/run-job.sh --ip IP --type TYPE --label LABEL --commit COMMIT \
#       --corpus NAME [--corpus NAME ...] [--engine NAME ...] [--no-setup] \
#       [--terminate INSTANCE_ID]
#
#   --corpus   a folder under corpus/ on the Pi, e.g. label; repeat for more
#   --engine   only this engine of the machine's list; repeat for more (default: all)
#   --label    names the versions folder filed with the transcripts: versions.TYPE.LABEL
#   --no-setup the instance is already set up at COMMIT
#   --terminate end this instance once the Pi provably holds the transcripts
#
# Setup and the engines run detached on the instance and are asked about, so a dropped
# connection or a sleeping Mac delays the job and does not fail it (remote-step.sh).
#
# Steps: setup at COMMIT, audio and earlier transcripts from the Pi, the engines with
# --resume, transcripts back to the Pi, then a count and checksum of every run folder on
# both sides. Stops at the first failure. Exit 0 and "JOB OK" only when both sides match;
# 1 when a step failed; 2 for a bad command line. With --terminate the instance is ended
# after JOB OK and only then: a failed job leaves it up, until its time cap, for its logs.
# Exit 3 when the transcripts are safe but the instance could not be ended.
set -uo pipefail

PI=apogee-gs
PI_CORPUS='~/mcfrs-dispatch-transcribe/corpus'
CLONE=https://github.com/velezf/mcfrs-dispatch-transcribe
IP= TYPE= LABEL= COMMIT= SETUP=1 TERMINATE=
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
    *) usage ;;
  esac
done
[ -n "$IP" ] && [ -n "$TYPE" ] && [ -n "$LABEL" ] && [ -n "$COMMIT" ] && [ ${#CORPORA[@]} -gt 0 ] || usage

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

for c in "${CORPORA[@]}"; do
  step "audio and earlier transcripts: $c"
  copy_there() {
    ssh "$PI" "cd $PI_CORPUS/$c && tar -cf - manifest.json clips \$(ls -d runs 2>/dev/null)" \
      | bk "mkdir -p ~/job/$c && tar -C ~/job/$c -xf -"
  }
  again copy_there || die "copy to the instance: $c"
done

for c in "${CORPORA[@]}"; do
  step "engines: $c"
  long "cd ~/mcfrs-dispatch-transcribe && python3 -m bakeoff.machine_run --spec infra/aws/engines-$KIND.json --asr ~/asr --corpus ~/job/$c --prefix $TYPE $E --resume > ~/machine-run.$c.log 2>&1" \
    || die "engines: $c (see ~/machine-run.$c.log on the instance)"
done

for c in "${CORPORA[@]}"; do
  step "transcripts back: $c"
  copy_back() {
    bk "rm -rf ~/job/$c/$VERSIONS && cp -r ~/asr/versions ~/job/$c/$VERSIONS && tar -C ~/job/$c -cf - runs logs $VERSIONS engines.$TYPE.json machine-run.$TYPE.json" </dev/null \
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
step "JOB OK"

if [ -n "$TERMINATE" ]; then
  step "terminate $TERMINATE"
  (cd "$(dirname "$0")/../.." && "${PYTHON:-python3}" -m bakeoff.aws terminate "$TERMINATE") \
    || { echo "STILL ALIVE: $TERMINATE could not be ended. Run infra/aws/status.sh, then stop-all.sh."; exit 3; }
fi
