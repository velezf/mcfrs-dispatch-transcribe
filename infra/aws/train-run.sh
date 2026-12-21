#!/usr/bin/env bash
# A plan of train-job.sh steps on one launched instance, as one process that needs no
# session and tells someone when it stops (ADR 0013, "As run 2026-12-14"). Start it from
# the Mac right after launch, detached, with the Mac kept awake:
#
#   PYTHON=/usr/bin/python3 nohup caffeinate -i infra/aws/train-run.sh --id INSTANCE_ID --ip IP \
#       --cap-epoch SECONDS --run mcfrs-asr-N --commit COMMIT --build NAME --plan FILE --out DIR \
#       [--no-keep] > DIR.out 2>&1 &
#
#   --cap-epoch when the instance's own shutdown timer fires, in seconds since 1970
#               (its launch time plus its cap)
#   --plan      a file with one step per line: an arm name, then that step's train-job.sh
#               options. Empty lines and lines starting with # are skipped. For example:
#                   gates-fp32 --gates-only --freeze none --weights fp32
#                   ref-s1 --freeze none --weights fp32 --steps 300 --seed 1 --lr 2e-5
#               --ip, --run, --commit, --build and --arm are added here; the first step sets
#               the instance up and the others get --no-setup. Three words in a step are for
#               this driver and never reach train-job.sh (ADR 0015 section 4: M2 trains only
#               if the 1.7B model's own gate passes, and its time is an estimate):
#                   --optional      if this step fails the run goes on, and says so
#                   --needs STEP    run only if STEP, an earlier step, passed
#                   --takes MINUTES skip this step and the rest unless that much time is left
#                   --retain-if-left MINUTES  keep every checkpoint of this arm (train-job.sh
#                                   --keep-checkpoints) if that much time is left before the cap when
#                                   it starts; with less, the arm runs as any other (ADR 0017)
#               For example:
#                   gates-m2 --optional --gates-only --start qwen3-asr-1.7b --freeze none --weights fp32
#                   m2-s1 --needs gates-m2 --takes 30 --start qwen3-asr-1.7b --freeze none ...
#               The first step cannot be optional: it sets the instance up.
#               A step may be train-job.sh's --serve-only: a model served as it is over one
#               corpus, nothing trained (stage 0 of ADR 0015 section 4). For example:
#                   b0-1 --serve-only --engine run1 --model qwen3-asr-p25-0.6b
#                   probe-cut50-b0 --optional --serve-only --engine run1 --model qwen3-asr-p25-0.6b --corpus cut50
#   --out       a folder on the Mac for state.log (one line per event), each step's log,
#               the GPU and CPU samples, and DONE (the last line, whatever happened)
#   --no-keep   use no bucket at all. Without it every step gets --audio-from-s3 and every
#               trained arm --keep-in-s3 (Frank, 2026-12-14: everything is kept; a gate and a
#               step that only serves leave no checkpoint), and the
#               run stops before its first step if the instance has no `aws` command
#
# What it does:
#   - waits for SSH; starts sampling GPU use every 5 s and CPU every 15 s on the instance,
#     and copies the samples here every minute, so they outlive the instance;
#   - runs the steps in order, each one train-job.sh call, so a finished step is on the Pi
#     and verified before the next starts;
#   - before each step compares the time left before the cap with what the last step took
#     (20 minutes for the first) and with the step's own --takes, and skips the rest
#     sooner than let the cap cut a step;
#   - stops at the first step that fails, unless it is optional, and leaves the instance up
#     for its logs; a checkpoint that could not be kept (train-job.sh exit 4) is such a
#     failure, optional or not;
#   - after the last step ends the instance;
#   - always, last: writes DONE and tells someone. TRAIN_RUN_NOTIFY, if set, is a command
#     run with the one-line result as its argument; otherwise a macOS notification is
#     shown when `osascript` exists. A notifier that fails changes nothing else.
#
# Exit 0 when every step ran, was skipped for time, was optional and failed, or needed a
# step that did not pass, and the instance is ended; 1 when another
# step failed (the instance is left up until its cap); 2 for a bad command line or plan;
# 3 when the steps are done but the instance could not be ended ("STILL ALIVE": run
# infra/status.sh; `bakeoff.aws terminate` also says so while another instance is up).
# It still needs the Mac awake and online: the data passes through it.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
JOB=${TRAIN_JOB:-$HERE/train-job.sh}
SSH_TRIES=${TRAIN_RUN_SSH_TRIES:-40}
SSH_PAUSE=${TRAIN_RUN_SSH_PAUSE:-10}
PULL_PAUSE=${TRAIN_RUN_PULL_PAUSE:-60}
FIRST_MIN=${TRAIN_RUN_FIRST_MIN:-20}              # what the first step is assumed to need
ID= IP= CAP= RUN= COMMIT= BUILD= PLAN= OUT= KEEP=--keep-in-s3 AUDIO=--audio-from-s3
usage() { sed -n '2,62p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in --no-keep) KEEP= AUDIO=; shift; continue ;; esac
  [ $# -ge 2 ] || usage
  case "$1" in
    --id) ID=$2 ;; --ip) IP=$2 ;; --cap-epoch) CAP=$2 ;; --run) RUN=$2 ;; --commit) COMMIT=$2 ;;
    --build) BUILD=$2 ;; --plan) PLAN=$2 ;; --out) OUT=$2 ;;
    *) usage ;;
  esac
  shift 2
done
[[ "$ID" =~ ^i-[0-9a-f]+$ ]] && [[ "$IP" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] && [[ "$CAP" =~ ^[0-9]+$ ]] || usage
[[ "$RUN" =~ ^mcfrs-asr-[0-9]+$ ]] && [[ "$COMMIT" =~ ^[0-9a-f]{7,40}$ ]] || usage
[[ "$BUILD" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] && [ -n "$OUT" ] && [ -f "$PLAN" ] || usage
NAMES=() OPTS=() OPTIONAL=() NEEDS=() TAKES=() RETAIN=()
bad() { echo "plan: $*"; exit 2; }
while IFS= read -r line || [ -n "$line" ]; do
  line=${line#"${line%%[![:space:]]*}"}
  case "$line" in ''|'#'*) continue ;; esac
  name=${line%%[[:space:]]*}
  [[ "$name" =~ ^[a-z0-9][a-z0-9-]*$ ]] || bad "'$name' is not an arm name (small letters, digits, dashes)"
  # The words for this driver are taken out here; the rest is train-job.sh's.
  # shellcheck disable=SC2206
  words=(${line#"$name"})
  rest= optional=0 needs= takes=0 retain= j=0
  while [ "$j" -lt "${#words[@]}" ]; do
    w=${words[$j]}
    case "$w" in
      --optional)
        [ "${#NAMES[@]}" -gt 0 ] || bad "$name: the first step sets the instance up, so it cannot be optional"
        optional=1 ;;
      --needs)
        j=$((j + 1)); needs=${words[$j]:-}
        [ -n "$needs" ] || bad "$name: --needs names an earlier step"
        case " ${NAMES[*]:-} " in *" $needs "*) ;; *) bad "$name needs '$needs', which is no earlier step" ;; esac ;;
      --takes)
        j=$((j + 1)); takes=${words[$j]:-}
        [[ "$takes" =~ ^[0-9]+$ ]] || bad "$name: --takes is a whole number of minutes, not '$takes'" ;;
      --retain-if-left)
        j=$((j + 1)); retain=${words[$j]:-}
        [[ "$retain" =~ ^[0-9]+$ ]] || bad "$name: --retain-if-left is a whole number of minutes, not '$retain'" ;;
      *) rest="$rest $w" ;;
    esac
    j=$((j + 1))
  done
  NAMES+=("$name"); OPTS+=("$rest"); OPTIONAL+=("$optional"); NEEDS+=("$needs"); TAKES+=("$takes"); RETAIN+=("$retain")
done < "$PLAN"
[ "${#NAMES[@]}" -ge 1 ] || { echo "plan: no step in $PLAN"; exit 2; }

mkdir -p "$OUT" || exit 2
say() { echo "$(date '+%F %T %Z') $*" | tee -a "$OUT/state.log"; }
left() { echo $(( (CAP - $(date +%s)) / 60 )); }
bk() { ssh -i ~/.ssh/mcfrs-bakeoff -o UserKnownHostsFile="$HOME/.ssh/known_hosts.mcfrs-bakeoff" -o BatchMode=yes \
           -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 "ubuntu@$IP" "$@"; }
pull() {
  local f
  for f in gpu.csv vmstat.txt; do
    bk "cat ~/usage/$f" > "$OUT/$f.new" 2>/dev/null </dev/null && [ -s "$OUT/$f.new" ] && mv "$OUT/$f.new" "$OUT/$f"
  done
  rm -f "$OUT"/*.new
}
notify() {
  if [ -n "${TRAIN_RUN_NOTIFY:-}" ]; then "$TRAIN_RUN_NOTIFY" "$1" >/dev/null 2>&1
  elif command -v osascript >/dev/null; then
    osascript -e 'on run argv' -e 'display notification (item 1 of argv) with title "train-run" sound name "Glass"' -e 'end run' "$1" >/dev/null 2>&1
  fi
  return 0
}
RESULT="ENDED EARLY (the driver itself stopped)" PULLER=
last_words() {
  [ -n "$PULLER" ] && kill "$PULLER" 2>/dev/null
  pull
  say "DONE: $RUN: $RESULT"
  echo "$RUN: $RESULT" > "$OUT/DONE"
  notify "$RUN: $RESULT"
}
trap last_words EXIT
fail() {   # fail WHAT: the instance stays up for its logs
  bk 'tail -n 200 ~/setup.out ~/setup-train.out ~/asr/setup.log 2>&1' > "$OUT/setup-logs.txt" 2>&1 </dev/null
  RESULT="FAILED at $1; instance $ID left up for its logs, $(left) min before its cap"
  exit 1
}

say "start: $RUN on $ID at $IP, ${#NAMES[@]} steps, $(left) min before the cap"
n=0
until bk true </dev/null 2>/dev/null; do
  n=$((n + 1))
  [ "$n" -lt "$SSH_TRIES" ] || { RESULT="FAILED waiting for SSH on $ID; it is left up until its cap, $(left) min away"; exit 1; }
  sleep "$SSH_PAUSE"
done
say "SSH answers"
if [ -n "$KEEP" ] && ! bk 'command -v aws' </dev/null >/dev/null 2>&1; then
  fail "the start: no aws command on the instance, so no checkpoint could be kept (--no-keep runs without)"
fi
bk 'mkdir -p ~/usage && nohup sh -c "nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 5 > ~/usage/gpu.csv 2>&1 & vmstat -t 15 > ~/usage/vmstat.txt 2>&1 &" > /dev/null 2>&1' </dev/null \
  || say "usage sampling did not start; the run goes on without it"
( while :; do sleep "$PULL_PAUSE"; pull; done ) &
PULLER=$!

NEED=$FIRST_MIN DONE_STEPS= SKIPPED= SETUP= PASSED_OVER= NOT_RUN=
for i in "${!NAMES[@]}"; do
  name=${NAMES[$i]}
  if [ -n "${NEEDS[$i]}" ]; then
    case " $DONE_STEPS " in
      *" ${NEEDS[$i]} "*) ;;
      *) NOT_RUN="$NOT_RUN${NOT_RUN:+, }$name (needs ${NEEDS[$i]})"
         say "SKIP $name: it needs ${NEEDS[$i]}, which did not pass"
         continue ;;
    esac
  fi
  [ "${TAKES[$i]}" -le "$NEED" ] || NEED=${TAKES[$i]}
  if [ "$(left)" -lt "$NEED" ]; then
    SKIPPED="${NAMES[*]:$i}"
    say "SKIP from $name: $(left) min left, a step needs $NEED"
    break
  fi
  # shellcheck disable=SC2206
  opts=(${OPTS[$i]})
  keep=$KEEP
  case " ${opts[*]} " in *" --gates-only "*|*" --serve-only "*) keep= ;; esac     # neither leaves a checkpoint
  if [ -n "$keep" ] && [ -n "${RETAIN[$i]}" ]; then                                # every checkpoint, while the time allows (ADR 0017)
    if [ "$(left)" -ge "${RETAIN[$i]}" ]; then
      keep="$keep --keep-checkpoints"
      say "$name: all its checkpoints are kept: $(left) min left, ${RETAIN[$i]} asked"
    else
      say "$name: its last checkpoint only: $(left) min left, ${RETAIN[$i]} asked"
    fi
  fi
  t0=$(date +%s)
  # shellcheck disable=SC2086
  "$JOB" --ip "$IP" --run "$RUN" --commit "$COMMIT" --build "$BUILD" --arm "$name" $SETUP $AUDIO $keep "${opts[@]}" \
      > "$OUT/$name.log" 2>&1 </dev/null
  rc=$?
  SETUP=--no-setup
  took=$(( ($(date +%s) - t0) / 60 + 1 ))
  say "$name: exit $rc after $took min, $(left) min left: $(grep -E 'JOB OK|GATES OK|JOB FAILED|NOT KEPT|checkpoint kept' "$OUT/$name.log" | tail -2 | tr '\n' ' ')$(grep -E '^checkpoints archived:|NOT RETAINED|RECORD FAILED' "$OUT/$name.log" | tail -2 | tr '\n' ' ')"
  case $rc in
    0) DONE_STEPS="$DONE_STEPS $name" ;;
    4) fail "$name: its results are safe on the Pi but its checkpoint was not kept and is still on the instance" ;;
    *) [ "${OPTIONAL[$i]}" = 1 ] || fail "$name"
       PASSED_OVER="$PASSED_OVER $name"
       say "$name failed and is optional: the run goes on, without the steps that need it" ;;
  esac
  NEED=$(( took * 13 / 10 + 3 ))
done

SUMMARY="done:${DONE_STEPS:- none}${PASSED_OVER:+; failed and passed over:$PASSED_OVER}${NOT_RUN:+; not run: $NOT_RUN}${SKIPPED:+; skipped for time: $SKIPPED}"
if (cd "$REPO" && "${PYTHON:-python3}" -m bakeoff.aws terminate "$ID") > "$OUT/terminate.log" 2>&1; then
  say "instance $ID terminated"
  RESULT="FINISHED: $SUMMARY; instance ended"
  exit 0
fi
RESULT="STILL ALIVE: $SUMMARY; $ID could not be ended (terminate.log). Run infra/status.sh"
exit 3
