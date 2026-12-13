#!/usr/bin/env bash
# Emergency stop for the MCFRS bake-off on AWS (docs/adr/0007-aws-bakeoff-protocol.md).
#
# Terminates every EC2 instance tagged Project=mcfrs in us-east-1, waits until they are
# gone, deletes any leftover volume tagged Project=mcfrs, and shows what is left. Asks
# first unless --yes. Needs only bash and the AWS CLI, so it also runs in AWS CloudShell
# (upload this file, then: bash stop-all.sh).
#
#   infra/aws/stop-all.sh [--yes] [--profile NAME]   NAME e.g. mcfrs-transcribe
#   infra/aws/stop-all.sh --status [--profile NAME]  list only (what status.sh runs)
#
# Without --profile the CLI's usual credentials apply (AWS_PROFILE, or CloudShell's).
# Exit: 0 nothing tagged Project=mcfrs is left; 1 something is, or the answer was not
# yes; 2 bad arguments; 3 AWS could not be asked (credentials refused, no network), so
# nothing is known. Any other refused AWS call stops the script with its error.
# Images the project keeps (ADR 0012) are listed every time and are never terminated or
# deleted here; `python3 -m bakeoff.aws image-delete` removes one.
set -euo pipefail

REGION=us-east-1
FILTER=Name=tag:Project,Values=mcfrs
ALIVE=Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down
PROFILE=""
YES=no
STATUS_ONLY=no

usage() { sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --yes) YES=yes ;;
    --status) STATUS_ONLY=yes ;;
    --profile)
      [ $# -ge 2 ] || { echo "--profile needs a name" >&2; exit 2; }
      PROFILE=$2
      shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

# Global options go last, after the command and its arguments.
awsq() { command aws "$@" --region "$REGION" --output text ${PROFILE:+--profile "$PROFILE"}; }

instances() {
  awsq ec2 describe-instances --filters "$FILTER" "$ALIVE" \
    --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name,LaunchTime,Tags[?Key==`Name`]|[0].Value]'
}

volumes() {
  awsq ec2 describe-volumes --filters "$FILTER" --query 'Volumes[].[VolumeId,State,Size]'
}

images() {
  awsq ec2 describe-images --owners self --filters "$FILTER" --query 'Images[].[ImageId,Name,State,CreationDate]'
}

kept() {  # images cost storage every month and are kept on purpose (ADR 0012): always shown, never "alive"
  local m
  m=$(images) || unknown "list images"
  if [ -z "$m" ]; then echo "No image is kept."; return 0; fi
  echo "Images kept on purpose, billed for storage until deleted (id, name, state, created):"
  echo "$m" | sed 's/^/  /'
}

unknown() {  # an answer AWS did not give is never "nothing is alive"
  echo "could not ask AWS ($1): nothing is known about what is alive." >&2
  echo "Check the credentials (--profile NAME; an MFA profile needs a fresh session)." >&2
  exit 3
}

show() {  # print what is alive; return 0 only when nothing is
  local i v
  i=$(instances) || unknown "list instances"
  v=$(volumes) || unknown "list volumes"
  if [ -z "$i" ] && [ -z "$v" ]; then
    echo "Nothing tagged Project=mcfrs is alive in $REGION."
    return 0
  fi
  if [ -n "$i" ]; then echo "Instances (id, type, state, launched, name):"; echo "$i" | sed 's/^/  /'; fi
  if [ -n "$v" ]; then echo "Volumes (id, state, GiB):"; echo "$v" | sed 's/^/  /'; fi
  return 1
}

arn=$(awsq sts get-caller-identity --query Arn) || unknown "who am I"
echo "Acting as: $arn"
kept
if show; then exit 0; fi
if [ "$STATUS_ONLY" = yes ]; then exit 1; fi

listed=$(instances) || unknown "list instances"
ids=$(printf '%s\n' "$listed" | cut -f1 | tr '\n' ' ')
if [ "$YES" != yes ]; then
  printf 'Terminate every instance and delete every leftover volume listed above? Type yes: '
  read -r answer || answer=""
  if [ "$answer" != yes ]; then echo "Nothing changed."; exit 1; fi
fi

if [ -n "${ids// /}" ]; then
  echo "Terminating: $ids"
  # $ids is deliberately unquoted: one argument per instance ID.
  awsq ec2 terminate-instances --instance-ids $ids >/dev/null
  echo "Waiting until they are terminated..."
  awsq ec2 wait instance-terminated --instance-ids $ids
fi

# Root volumes go with their instances (DeleteOnTermination); delete any left detached.
left=$(volumes) || unknown "list volumes"
for vid in $(printf '%s\n' "$left" | awk -F'\t' '$2 == "available" {print $1}'); do
  echo "Deleting volume $vid"
  awsq ec2 delete-volume --volume-id "$vid" >/dev/null
done

echo "--- After:"
show
