#!/usr/bin/env bash
# Wait until no process holds the package locks, so that a setup script's first apt-get
# does not fail on them. In the first minutes after boot Ubuntu's automatic update holds
# them (2026-12-14: setup-gpu.sh failed there; 25 seconds later the lock was free).
#
#   bash infra/aws/apt-wait.sh || exit 1
#
# Exit 0 when the locks are free, having said how long it waited if it did. Exit 1 when
# they are still held after APT_WAIT_TRIES checks (default 120) APT_WAIT_PAUSE seconds
# apart (default 5), or when `fuser` is missing: without it nothing was checked.
set -uo pipefail
TRIES=${APT_WAIT_TRIES:-120}
PAUSE=${APT_WAIT_PAUSE:-5}
LOCKS="/var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock"
command -v fuser >/dev/null || { echo "apt-wait: no fuser command, so the package lock cannot be checked"; exit 1; }
n=0
while [ "$n" -lt "$TRIES" ]; do
  n=$((n + 1))
  # shellcheck disable=SC2086
  if ! sudo fuser $LOCKS >/dev/null 2>&1; then
    [ "$n" -gt 1 ] && echo "apt-wait: package lock free after $((n - 1)) checks, $PAUSE s apart"
    exit 0
  fi
  [ "$n" -lt "$TRIES" ] && sleep "$PAUSE"
done
echo "apt-wait: the package lock is still held after $TRIES checks, $PAUSE s apart"
exit 1
