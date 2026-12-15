# Steps on an instance that outlive the SSH connection. Sourced by run-job.sh and
# train-job.sh after they define `bk`, their ssh to the instance. Works in bash 3.2.
#
# On 2026-12-15 the Mac's connection dropped during a labeling job: the engines finished,
# the job reported failure, and the instance idled toward its time cap.
#
#   long COMMAND   run COMMAND on the instance detached from this connection, ask about it
#                  every STEP_POLL seconds until it ends, and return its exit status. A lost
#                  connection is asked again, STEP_TRIES times running, before giving up
#                  (the step itself goes on). A start whose reply was lost is never started
#                  twice. COMMAND is sent as written; its output that it does not redirect
#                  itself is in ~/steps/<id>/out on the instance.
#   ask COMMAND    a short question whose repetition does no harm: repeated only when the
#                  connection failed (ssh's own status, 255), not when the answer was no.
#   again FUNCTION a copy that may be repeated whole: up to three times, whatever failed.
STEP_POLL=${STEP_POLL:-15}
STEP_TRIES=${STEP_TRIES:-240}          # an hour or more; the instance's time cap still ends it
STEP_N=0

ask() {
  local tries=0 rc said
  while :; do
    said=$(bk "$1" </dev/null); rc=$?      # held back: half an answer, then a whole one, is no answer
    [ "$rc" -eq 255 ] || { [ -z "$said" ] || printf '%s\n' "$said"; return "$rc"; }
    tries=$((tries + 1))
    [ "$tries" -lt "$STEP_TRIES" ] || { echo "the instance is out of reach after $tries tries" >&2; return 255; }
    sleep "$STEP_POLL"
  done
}

again() {
  local n
  for n in 1 2 3; do
    "$1" && return 0
    [ "$n" = 3 ] || { echo "$1 failed, trying again" >&2; sleep "$STEP_POLL"; }
  done
  return 1
}

long() {
  local id d state rc
  STEP_N=$((STEP_N + 1))
  id=$(date -u +%Y%m%dT%H%M%S)-$$-$STEP_N
  d="~/steps/$id"
  # The folder `started` is made by one caller only, so a repeated start launches nothing.
  ask "mkdir -p $d && cat > $d/cmd.sh <<'END_OF_REMOTE_STEP'
$1
END_OF_REMOTE_STEP
if mkdir $d/started 2>/dev/null; then
  nohup bash -c 'bash $d/cmd.sh > $d/out 2>&1; echo \$? > $d/rc.new; mv $d/rc.new $d/rc' > /dev/null 2>&1 < /dev/null &
  echo \$! > $d/pid
fi"
  rc=$?
  [ "$rc" -eq 0 ] || { echo "the step could not be started (status $rc)" >&2; return 1; }
  while :; do
    # rc is looked for again after the process is found gone: it may have just ended
    state=$(ask ": step-state; if [ -f $d/rc ]; then echo exit \$(cat $d/rc); elif kill -0 \$(cat $d/pid) 2>/dev/null; then echo running; elif sleep 1; [ -f $d/rc ]; then echo exit \$(cat $d/rc); else echo gone; fi") || {
      echo "lost sight of the step; it may still be running: $d on the instance" >&2; return 1; }
    case "$state" in
      "exit "[0-9]*) return "${state#exit }" ;;
      running) sleep "$STEP_POLL" ;;
      *) echo "the step ended without an exit status ($d on the instance)" >&2; return 1 ;;
    esac
  done
}
