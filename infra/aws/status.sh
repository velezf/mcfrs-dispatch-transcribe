#!/usr/bin/env bash
# List everything tagged Project=mcfrs that is alive on AWS (ADR 0007); changes nothing.
#
#   infra/aws/status.sh [--profile NAME]
#
# Exit 0 when nothing is alive, 1 when something is, 3 when AWS could not be asked.
# The listing is stop-all.sh's.
exec bash "$(dirname "$0")/stop-all.sh" --status "$@"
