#!/usr/bin/env bash
# Copy the archive and the label files to the two backup buckets, then compare (ADR 0011).
#
#   infra/pi/backup.sh [--corpus DIR] [--config DIR]
#
# Run on the Pi, from the checkout, with AWS credentials in the environment for this run
# only (nothing is written to the Pi). It adds and never deletes: no --delete, and the
# project's policy (infra/aws/backup-policy.json) allows none.
#
#   raw bucket     archive/<talkgroup>/<UTC day>/<stem>.wav and .json
#                  clips/label/ and clips/label-short/ (if any): the label corpora's audio,
#                  the same recordings under names with no radio ID, which a training
#                  instance pulls from here (train-job.sh --audio-from-s3)
#   labels bucket  label/labels/, label/manifest.json, label/merge-batches/ (if any),
#                  label/config/splits.json, label/runs/ (the engines' transcripts),
#                  label-short/manifest.json and label-short/runs/ (if any),
#                  label/datasets/ and label/train-runs/ (dataset builds and each training
#                  arm's transcripts and logs; never weights, which stay on the instance),
#                  label/short-speech.txt and label/top-up-*.txt (if any): the lists of
#                  drawn calls, each made once (bakeoff.probes short-set, bakeoff.top_up)
#
# After copying it lists both buckets and compares every file's size with the Pi's.
# "backed up" is printed only when that comparison finds no difference.
#
# Exit 0 backed up; 1 a copy failed or the buckets differ from the Pi; 2 bad usage or
# nothing to back up; 3 AWS could not be asked (no aws command, refused credentials, a
# bucket that cannot be listed).
set -u

RAW_BUCKET="${RAW_BUCKET:-mcfrs-transcribe-raw-data}"
LABELS_BUCKET="${LABELS_BUCKET:-mcfrs-transcribe-labels}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}"

corpus="corpus"
config="config"
while [ $# -gt 0 ]; do
  case "$1" in
    --corpus) corpus="${2:?--corpus needs a folder}"; shift 2 ;;
    --config) config="${2:?--config needs a folder}"; shift 2 ;;
    *) echo "usage: infra/pi/backup.sh [--corpus DIR] [--config DIR]" >&2; exit 2 ;;
  esac
done

archive="$corpus/archive"
label="$corpus/label"
short="$corpus/label-short"
started="$corpus/.backup-started"    # becomes .last-backup, with this moment's time, only if the comparison holds
if [ ! -d "$archive" ] || [ ! -d "$label/labels" ]; then
  echo "nothing to back up: $archive and $label/labels must both exist" >&2
  exit 2
fi

if ! command -v aws >/dev/null 2>&1; then
  echo "no aws command on PATH: AWS could not be asked, nothing was copied." >&2
  exit 3
fi
if ! who=$(aws sts get-caller-identity --query Arn --output text); then
  echo "could not ask AWS (who am I): nothing was copied. Check the credentials in the environment." >&2
  exit 3
fi
echo "Acting as: $who"
: > "$started" || exit 3

copy_failed=0
step() {      # step WHAT aws-arguments...
  local what="$1"; shift
  echo "copying $what"
  if ! aws "$@" --only-show-errors; then
    echo "copy failed: $what" >&2
    copy_failed=1
  fi
}

step "the archive" s3 sync "$archive" "s3://$RAW_BUCKET/archive"
for c in label label-short; do            # audio stays in the raw bucket
  if [ -d "$corpus/$c/clips" ]; then
    step "the clips of $c" s3 sync "$corpus/$c/clips" "s3://$RAW_BUCKET/clips/$c"
  fi
done
step "the label records" s3 sync "$label/labels" "s3://$LABELS_BUCKET/label/labels"
if [ -f "$label/manifest.json" ]; then
  step "the manifest" s3 cp "$label/manifest.json" "s3://$LABELS_BUCKET/label/manifest.json"
fi
if [ -d "$label/merge-batches" ]; then
  step "the merge batches" s3 sync "$label/merge-batches" "s3://$LABELS_BUCKET/label/merge-batches"
fi
# The engines' transcripts can be made again from the audio, but only with a GPU run.
for extra in datasets train-runs; do      # dataset builds and training results (ADR 0013)
  if [ -d "$label/$extra" ]; then
    step "label/$extra" s3 sync "$label/$extra" "s3://$LABELS_BUCKET/label/$extra"
  fi
done
for list in "$label"/short-speech.txt "$label"/top-up-*.txt; do      # a draw is made once: its list is the only record
  if [ -f "$list" ]; then
    step "the drawn calls of ${list##*/}" s3 cp "$list" "s3://$LABELS_BUCKET/label/${list##*/}"
  fi
done
if [ -d "$label/runs" ]; then
  step "the engines' transcripts" s3 sync "$label/runs" "s3://$LABELS_BUCKET/label/runs"
fi
if [ -f "$short/manifest.json" ]; then
  step "the short corpus's manifest" s3 cp "$short/manifest.json" "s3://$LABELS_BUCKET/label-short/manifest.json"
fi
if [ -d "$short/runs" ]; then
  step "the short corpus's transcripts" s3 sync "$short/runs" "s3://$LABELS_BUCKET/label-short/runs"
fi
if [ -f "$config/splits.json" ]; then
  step "the splits" s3 cp "$config/splits.json" "s3://$LABELS_BUCKET/label/config/splits.json"
fi
if [ "$copy_failed" -ne 0 ]; then
  echo "NOT backed up: a copy failed." >&2
  exit 1
fi

listing=$(mktemp -d) || exit 3
trap 'rm -rf "$listing"' EXIT
if ! aws s3 ls "s3://$RAW_BUCKET/archive/" --recursive > "$listing/raw"; then
  echo "could not list s3://$RAW_BUCKET/archive/: nothing is known about the backup." >&2
  exit 3
fi
: > "$listing/clips"
if [ -d "$label/clips" ] || [ -d "$short/clips" ]; then
  if ! aws s3 ls "s3://$RAW_BUCKET/clips/" --recursive > "$listing/clips"; then
    echo "could not list s3://$RAW_BUCKET/clips/: nothing is known about the backup." >&2
    exit 3
  fi
fi
if ! aws s3 ls "s3://$LABELS_BUCKET/label/" --recursive > "$listing/labels"; then
  echo "could not list s3://$LABELS_BUCKET/label/: nothing is known about the backup." >&2
  exit 3
fi
if [ -f "$short/manifest.json" ] || [ -d "$short/runs" ]; then
  if ! aws s3 ls "s3://$LABELS_BUCKET/label-short/" --recursive >> "$listing/labels"; then
    echo "could not list s3://$LABELS_BUCKET/label-short/: nothing is known about the backup." >&2
    exit 3
  fi
fi

# The comparison: every file on the Pi must be in the listing with the same size.
python3 - "$archive" "$label" "$config" "$listing/raw" "$listing/labels" "$short" "$started" "$listing/clips" <<'PY'
import os, sys
archive, label, config, raw_listing, labels_listing, short, started, clips_listing = sys.argv[1:9]

def listed(path):
    """{key: bytes} from `aws s3 ls --recursive` (date, time, size, key)."""
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split(None, 3)
            if len(parts) == 4 and parts[2].isdigit():
                out[parts[3]] = int(parts[2])
    return out

def tree(folder, prefix):
    out = {}
    for root, _, files in os.walk(folder):
        for name in files:
            path = os.path.join(root, name)
            out[prefix + "/" + os.path.relpath(path, folder).replace(os.sep, "/")] = os.path.getsize(path)
    return out

def compare(name, here, there, group):
    """Print one line per group that differs; return (files, bytes, differing groups)."""
    bad = {}
    for key, size in here.items():
        if key not in there:
            bad.setdefault(group(key), []).append("missing %s" % key)
        elif there[key] != size:
            bad.setdefault(group(key), []).append("%s is %d bytes here, %d in the bucket" % (key, size, there[key]))
    for g in sorted(bad):
        print("DIFFERENT %s %s: %d file(s); first: %s" % (name, g, len(bad[g]), bad[g][0]))
    return len(here), sum(here.values()), len(bad)

raw_here = tree(archive, "archive")
labels_here = tree(os.path.join(label, "labels"), "label/labels")
for path, key in ((os.path.join(label, "manifest.json"), "label/manifest.json"),
                  (os.path.join(short, "manifest.json"), "label-short/manifest.json"),
                  (os.path.join(config, "splits.json"), "label/config/splits.json")):
    if os.path.isfile(path):
        labels_here[key] = os.path.getsize(path)
for name in os.listdir(label):                             # the lists of drawn calls
    if name == "short-speech.txt" or (name.startswith("top-up-") and name.endswith(".txt")):
        labels_here["label/" + name] = os.path.getsize(os.path.join(label, name))
batches = os.path.join(label, "merge-batches")
if os.path.isdir(batches):
    labels_here.update(tree(batches, "label/merge-batches"))
for folder, prefix in ((os.path.join(label, "runs"), "label/runs"), (os.path.join(short, "runs"), "label-short/runs"),
                       (os.path.join(label, "datasets"), "label/datasets"),
                       (os.path.join(label, "train-runs"), "label/train-runs")):
    if os.path.isdir(folder):
        labels_here.update(tree(folder, prefix))

day = lambda key: "/".join(key.split("/")[1:3])            # <talkgroup>/<UTC day>
n1, b1, bad1 = compare("archive", raw_here, listed(raw_listing), day)
n2, b2, bad2 = compare("label files", labels_here, listed(labels_listing), lambda key: os.path.dirname(key))
clips_here = {}
for folder, prefix in ((os.path.join(label, "clips"), "clips/label"), (os.path.join(short, "clips"), "clips/label-short")):
    if os.path.isdir(folder):
        clips_here.update(tree(folder, prefix))
n3, b3, bad3 = compare("clips", clips_here, listed(clips_listing), lambda key: os.path.dirname(key))
if bad1 or bad2 or bad3:
    print("NOT the same as the Pi: %d archive day folder(s), %d label folder(s) and %d clip folder(s) differ." % (bad1, bad2, bad3))
    sys.exit(1)
os.replace(started, os.path.join(os.path.dirname(started), ".last-backup"))    # read by `bakeoff status`
print("backed up: archive %d files, %d bytes; label files %d files, %d bytes; clips %d files, %d bytes. Both buckets match the Pi."
      % (n1, b1, n2, b2, n3, b3))
PY
