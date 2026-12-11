#!/usr/bin/env bash
# After a reboot of the Pi: is everything this repo depends on back? Changes nothing.
#
# Run it on the Pi, from the checkout:
#
#   infra/pi/after-reboot.sh [--max-age MINUTES] [--spool DIR]
#   infra/pi/after-reboot.sh --print-spool        the spool it would look in
#
# It checks the power supply (the Pi 5's own record of this boot), the scanner and its
# per-call recorder, that a call was recorded in the last MINUTES (default 30), and
# this repo's two user units. It never switches the dongle: that is mcfrs-scanner's
# `sdr-mode`, and this repo only reads (CLAUDE.md, "What must never happen").
#
# Exit: 0 everything is back; 1 something is not (each problem is listed); 2 bad
# arguments; 3 something could not be asked (not a Pi 5, no systemd user session, no
# spool), so nothing is known. 3 outranks 1.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ARCHIVE_UNIT=$HERE/../../systemd/mcfrs-transcribe-archive.service
# The Pi 5 firmware's record of the supply and of why this boot happened.
POWER_DIR=${AFTER_REBOOT_POWER_DIR:-/proc/device-tree/chosen/power}
NEED_MA=5000        # below this the supply cannot carry a speech-to-text job (papercuts 2026-12-05)
MAX_AGE=30
SPOOL=""
PRINT_SPOOL=no

# Unit names: the scanner's are mcfrs-scanner's (its systemd/), ours are this repo's systemd/.
SCANNER_UNITS="mcfrs-scanner.service mcfrs-calltap.service"
OUR_UNITS="mcfrs-transcribe-archive.timer mcfrs-label-page.service"

usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --max-age)
      [ $# -ge 2 ] || { echo "--max-age needs minutes" >&2; exit 2; }
      case "$2" in ''|*[!0-9]*) echo "--max-age needs whole minutes, got: $2" >&2; exit 2 ;; esac
      MAX_AGE=$2
      shift ;;
    --spool)
      [ $# -ge 2 ] || { echo "--spool needs a folder" >&2; exit 2; }
      SPOOL=$2
      shift ;;
    --print-spool) PRINT_SPOOL=yes ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

# The spool is the one the archive unit reads, so the check and the archive cannot disagree.
if [ -z "$SPOOL" ]; then
  SPOOL=$(sed -n 's/^ExecStart=.* archive \([^ ]*\) .*/\1/p' "$ARCHIVE_UNIT" 2>/dev/null | sort -u)
  [ "$(printf '%s\n' "$SPOOL" | wc -l)" -eq 1 ] || { echo "the archive unit names more than one spool: $ARCHIVE_UNIT" >&2; exit 3; }
  [ -n "$SPOOL" ] || { echo "could not read the spool path from $ARCHIVE_UNIT" >&2; exit 3; }
fi
if [ "$PRINT_SPOOL" = yes ]; then
  echo "$SPOOL"
  exit 0
fi

PROBLEMS=0
UNKNOWN=0
ok()      { printf 'ok       %s\n' "$1"; }
problem() { printf 'PROBLEM  %s\n' "$1"; PROBLEMS=$((PROBLEMS + 1)); }
unknown() { printf 'UNKNOWN  %s\n' "$1"; UNKNOWN=$((UNKNOWN + 1)); }  # never "ok"

# A 4-byte big-endian device-tree cell as a decimal number; empty when it cannot be read.
cell() {
  local hex
  hex=$(od -An -tx1 "$1" 2>/dev/null | tr -d ' \n')
  [ ${#hex} -eq 8 ] && echo $((16#$hex))
}

# --- power ---
ma=$(cell "$POWER_DIR/max_current")
if [ -z "$ma" ]; then
  unknown "supply: cannot read $POWER_DIR/max_current (is this the Pi 5?)"
elif [ "$ma" -lt "$NEED_MA" ]; then
  problem "supply gives $ma mA, under $NEED_MA mA: do not run engines on it"
else
  ok "supply gives $ma mA"
fi

reset=$(cell "$POWER_DIR/power_reset")
if [ -z "$reset" ]; then
  unknown "boot cause: cannot read $POWER_DIR/power_reset"
elif [ $((reset & 2)) -ne 0 ]; then
  problem "this boot followed an under-voltage reset (power_reset=$reset)"
else
  ok "this boot was not an under-voltage reset"
fi

throttled=$(vcgencmd get_throttled 2>/dev/null | sed -n 's/^throttled=//p')
if [ -z "$throttled" ]; then
  unknown "throttling: vcgencmd get_throttled gave no answer"
elif [ "$throttled" != 0x0 ]; then
  problem "throttled=$throttled since boot (under-voltage or heat)"
else
  ok "throttled=0x0"
fi

# --- units ---
# is-active prints one word and exits non-zero for anything but "active"; no word at
# all means systemd was not reached, which is not the same as "inactive".
unit() {  # unit <hint> <unit> [--user]
  local hint=$1 name=$2 state
  shift 2
  state=$(systemctl "$@" is-active "$name" 2>/dev/null)
  if [ -z "$state" ]; then
    unknown "$name: systemctl ${*:+$* }gave no answer"
  elif [ "$state" = active ]; then
    ok "$name is active"
  else
    problem "$name is $state$hint"
  fi
}

for u in $SCANNER_UNITS; do
  unit ": from mcfrs-scanner run \`sdr-mode scanner\` (it takes the dongle from the I-Gate)" "$u"
done
for u in $OUR_UNITS; do
  unit ": systemctl --user start $u (bakeoff/README.md)" "$u" --user
done

# --- is audio arriving? ---
if [ ! -d "$SPOOL" ] || [ ! -r "$SPOOL" ]; then
  unknown "spool: cannot read $SPOOL"
else
  recent=$(find "$SPOOL" -type f -mmin "-$MAX_AGE" 2>/dev/null | wc -l | tr -d ' ')
  if [ "$recent" -gt 0 ]; then
    ok "$recent files recorded in the last $MAX_AGE minutes in $SPOOL"
  else
    problem "no recording in the last $MAX_AGE minutes in $SPOOL"
  fi
fi

echo
if [ "$UNKNOWN" -gt 0 ]; then
  echo "$UNKNOWN could not be asked, $PROBLEMS problems: nothing is known until they can."
  exit 3
fi
if [ "$PROBLEMS" -gt 0 ]; then
  echo "$PROBLEMS problems."
  exit 1
fi
echo "Everything is back."
