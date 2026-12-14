#!/usr/bin/env bash
# Where everything stands, asked now. Run it from the Mac at the start of a session and
# before stating any count: gold labels, the newest call, the last backup and what is alive
# on AWS all change without this checkout knowing.
#
#   infra/status.sh
#
# Three parts, each reported even when another fails:
#   this checkout  branch, commits against GitHub's main, uncommitted files
#   AWS            infra/aws/status.sh with the project's profile (what is alive, kept images)
#   the Pi         its checkout, `python3 -m bakeoff status` on the label corpus (labels by
#                  shift day, gold saved in the last 24 hours, the archive, builds, training
#                  runs, the last backup), free disk, and whether the correction page is up
# Exit 0 and "ALL PARTS ANSWERED" only when every part answered and AWS has nothing alive;
# otherwise non-zero, naming the part. It prints counts and times, never a transcript.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 3
PI=apogee-gs
PROFILE=${MCFRS_AWS_PROFILE:-mcfrs-transcribe}
AWS_STATUS=${STATUS_AWS:-infra/aws/status.sh}
failed=()

echo "== this checkout ($(date '+%a %b %d %H:%M %Z'))"
[ -n "${STATUS_NO_FETCH:-}" ] || git fetch -q origin || failed+=("GitHub (fetch)")
echo "branch $(git branch --show-current) at $(git rev-parse --short HEAD); GitHub main at $(git rev-parse --short origin/main); $(git rev-list --count origin/main..HEAD) ahead, $(git rev-list --count HEAD..origin/main) behind; $(git status --short | wc -l | tr -d ' ') uncommitted files"

echo
echo "== AWS"
AWS_MAX_ATTEMPTS=2 "$AWS_STATUS" --profile "$PROFILE" || failed+=("AWS (something is alive, or it could not be asked)")

echo
echo "== the Pi"
ssh -o BatchMode=yes -o ConnectTimeout=15 "$PI" 'cd ~/mcfrs-dispatch-transcribe && echo "checkout $(git branch --show-current) at $(git rev-parse --short HEAD), $(git status --short | wc -l) uncommitted files" && python3 -m bakeoff status --corpus corpus/label --splits config/splits.json --archive corpus/archive/7A2 && echo "disk: $(df -h ~ | tail -1 | awk "{print \$4 \" free of \" \$2}")" && echo "correction page: $(systemctl --user is-active mcfrs-label-page 2>/dev/null || true)"' </dev/null \
  || { echo "COULD NOT ASK: the Pi"; failed+=("the Pi"); }

echo
if [ ${#failed[@]} -eq 0 ]; then
  echo "ALL PARTS ANSWERED"
else
  echo "NOT ALL: $(IFS=';'; echo "${failed[*]}")"
  exit 1
fi
