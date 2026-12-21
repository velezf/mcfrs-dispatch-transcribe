# ADR 0011 — Back up the archive and the labels to S3

Status: ACCEPTED 2026-12-12 (Frank: "run the S3 backups as well", "you create
the buckets"); proposed 2026-12-11. Changes ADR 0009 decision 3 ("Data stays
on the Pi") in one respect: a copy also lives in Frank's own AWS account.
Built and first run 2026-12-12: "As built" below.

## Context

- **Frank, 2026-12-11:** back the data up to S3 at the next AWS session; "i
  know those sd cards are flaky". Two buckets, one for raw data and one for
  labels.
- **The archive and the labels exist only on the Pi's SD card.** The
  scanner prunes its spool after 7 days (`mcfrs-scanner` ADR 0004, decision
  4), so an archived call older than that has no other copy. The gold labels
  are Frank's hours of correcting; nothing can regenerate them.
- **Measured on the Pi, 2026-12-11:** `corpus/archive` 830 MB, growing about
  90 MB a day until collecting ends (ADR 0009, "As built", decision 3);
  `corpus/label/labels` 4 MB; 13 GB free on a 29 GB card.
- **The repo's rule allows it** (`CLAUDE.md`, "What must never happen"):
  audio and radio IDs stay on compute the deployment controls, which
  includes the deploying organization's own AWS account.
- **The Pi has no AWS tools** (no AWS CLI, no boto3), and this project's
  AWS identity is used from the Mac (ADR 0007). Its profile is a plain
  access key with no MFA device; the proposal wrongly said MFA (corrected
  2026-12-12).

## Decision

1. **Two private buckets in `us-east-1`,** created with the project's
   identity under `infra/aws/backup-setup-policy.json` (Frank, 2026-12-12;
   the proposal had Frank create them in the console):
   - **`mcfrs-transcribe-raw-data`:** the archive as it is on the Pi,
     `archive/<talkgroup>/<UTC day>/<stem>.wav` and `.json` (7A2, and 7A3
     and 7A4 since 2026-12-11). Written once, never
     changed. A lifecycle rule moves objects to Glacier Instant Retrieval
     after 30 days.
   - **`mcfrs-transcribe-labels`:** `labels/` (the label records),
     `manifest.json`, `merge-batches/` and `config/splits.json`, under a
     prefix per corpus (`label/`). **Versioning on,** so a bad sync or a
     damaged file can be rolled back.
   - Both: Block Public Access on (all four settings), default encryption
     (SSE-S3), a bucket policy that refuses requests without TLS, object
     ownership "bucket owner enforced" (no ACLs), tags `Project=mcfrs`.
   - The setup policy allows creating and configuring these two buckets
     and nothing else, with no delete. It can be removed once they exist.
2. **The project's identity may add and read, never delete or reconfigure**
   (`infra/aws/backup-policy.json`, pasted by Frank as a second policy on
   the same user): list the two buckets, put and get objects. No delete, no
   bucket settings, no other bucket. A bug or a failing card cannot remove
   the backup; removing anything is Frank's, in the console.
3. **The Pi uploads directly.** The audio does not pass through the Mac.
   - The AWS CLI is installed on the Pi from Debian's package.
   - Credentials are temporary ones, valid one hour, that the Mac asks AWS
     for from the project's key (`aws sts get-session-token`). They reach
     the Pi on standard input, live in that run's environment and are never
     written there. The long-lived key never leaves the Mac.
   - So a backup runs by hand from the Mac, in a development session:
     `infra/aws/README.md`, "Backup". An automatic daily backup
     would need a standing upload-only credential on the Pi; that is a
     later decision.
4. **One command, written test-first,** `infra/pi/backup.sh`: sync the
   archive to the raw bucket and the label files to the labels bucket,
   copying only what is new or changed and deleting nothing.
5. **A check that can fail** (`~/code/CLAUDE.md`, "a check that looked like
   it was checking"): after the sync the command lists both buckets and
   compares file count and total bytes with the Pi, per day folder for the
   archive. It exits non-zero on any difference, and 3 when AWS could not
   be asked. "Backed up" is only ever said from that comparison.
6. **Not backed up:** `corpus/label/clips` and `runs` (both can be rebuilt
   from the archive and a GPU batch), the bake-off corpus, model weights,
   and anything outside `corpus/`.
7. **Restoring** is `aws s3 sync` in the other direction, documented with
   the command; it is tried once on one day folder before the backup is
   relied on.

## Alternatives considered

- **One bucket with two prefixes:** simpler, but raw audio and labels want
  different settings: write-once and cheap storage against versioning.
- **Frank creates the buckets in the console** (the proposal): no extra
  policy, but more clicks to get wrong. Frank chose the setup policy.
- **Stream through the Mac** (`ssh pi tar | aws s3 cp -`): nothing to
  install on the Pi, but the audio passes through the Mac, and a per-file
  comparison afterwards is awkward.
- **An external SSD on the Pi:** protects against the card, not against
  the Pi's supply or the house. It can be added beside S3.
- **A standing credential on the Pi for a daily backup:** deferred, see
  decision 3.

## Consequences

- ADR 0009 decision 3 now reads: the data stays on the Pi and in Frank's
  AWS account, nowhere else.
- Cost is negligible: about 6 GB at the end of collecting, under a dollar
  a month, inside the `Project=mcfrs` budget.
- Between sessions the newest days are still only on the card.

## Open

- **A standing upload-only credential** for an automatic daily backup.
- **How long the raw audio is kept** after training ends.
- **The bake-off corpus** (`corpus/` outside `archive` and `label`, with
  the 39 references): whether it joins the backup.

## As built (2026-12-12)

- **Buckets:** `mcfrs-transcribe-raw-data` and `mcfrs-transcribe-labels`,
  each setting of decision 1 applied and read back.
- **The Pi:** `awscli` 2.23.6 from Debian's package. No `~/.aws` folder.
- **`infra/pi/backup.sh`** with `bakeoff/tests/test_backup.py`. Its header
  states what it copies, what it compares and its exit codes.
- **First run:** archive 22,598 files, 977,752,250 bytes; label files 940
  files, 2,265,682 bytes; the script's comparison found no difference. A
  separate count from the Mac agreed per talkgroup (7A2 19,712, 7A3 640,
  7A4 2,246 files).
- **Restore, tried once** (decision 7): one day folder of 7A3 synced back to
  a temporary folder on the Pi was identical to the original (`diff -r`).
  It held one call, so bulk restore speed is not measured.
- **No `merge-batches` folder exists yet** on the Pi; the script copies it
  when there is one.

## Amended 2026-12-13 (Frank): the engines' transcripts are backed up too

The backup also copies `label/runs/`, and the short corpus's `label-short/manifest.json`
and `label-short/runs/`, to the labels bucket, and the comparison covers them.

The decision above left them out because they can be made again from the audio. That
is true, but only with a GPU run: on 2026-12-13 a finished run's transcripts were lost
when the copy-back waited on a person and the instance reached its time cap, and
making them again cost a second launch. They are about 9 MB in some 60,000 small
files. The policy
needed no change, since it already allows adding any object to the two buckets.

First run with them, 2026-12-13: `backed up: archive 26296 files, 1153357253 bytes;
label files 63035 files, 15429071 bytes. Both buckets match the Pi.`

## Amended 2026-12-14: training results, and checkpoints kept for a while

- **The backup also copies `label/datasets/` and `label/train-runs/`** (dataset
  builds, and each training arm's transcripts, logs and numbers), and the
  comparison covers them. After an instance ends, the Pi's card held the only
  copy.
- **Decision 6 changes for model weights** (Frank, 2026-12-14: keep each
  precision arm's final checkpoint for a while, for later numerical analysis).
  `infra/aws/train-job.sh --keep-in-s3` copies an arm's last checkpoint to the
  labels bucket under `checkpoints/<run>/<arm>/`, from the instance. This is
  not the backup command: `infra/pi/backup.sh` neither copies nor checks that
  prefix, and weights never pass through the Pi.
  - **The instance gets a one-hour credential,** made on the Mac from the
    project's profile and sent on standard input, as the Pi does for a backup.
    Nothing long-lived is on the instance and no policy changed: the project's
    user may add objects to the bucket and may not delete them.
  - **The size is compared on both sides** before the instance's copy is
    deleted. If the copy is not whole the job says so, exits 4, and leaves the
    instance up.
  - **Removing them is Frank's to do,** in the console: this identity cannot
    delete, and the bucket keeps versions. One checkpoint is about 3 GB in
    float32 by estimate, a few cents a month.

## Amended 2026-12-15: the label corpora's audio, for training instances to pull

Frank, 2026-12-15, after the rehearsal showed that each session's first step spent 6 to
8 minutes copying 670 MB of audio from the Pi through the Mac to the instance.

- **The backup also copies `label/clips/` and `label-short/clips/`** to the raw bucket
  under `clips/label/` and `clips/label-short/`, and the comparison covers them. They
  are the archive's recordings, bytes unchanged, selected by length and named without
  a radio ID. It is a second copy of audio already in that bucket (about 1 GB on this
  day), kept because an instance needs the clip names the dataset builds use.
- **Audio stays in the raw bucket.** The labels bucket still holds no audio.
- **`infra/aws/train-job.sh --audio-from-s3` pulls `clips/label/` on the instance,**
  with the one-hour credential `--keep-in-s3` already uses, sent the same way. The
  audio then does not pass through the Mac or the Pi's uplink.
- **The Pi stays the authority.** The job compares the instance's audio with the Pi's
  by name and size after the pull. If the bucket could not be read, or holds other
  audio than the Pi (no backup since the last `select`), the audio is copied from the
  Pi as before and the job says so.
- **So the backup is the sync:** run it after every labeling update, once the new
  clips are selected. The Pi has no credentials of its own, so nothing can sync by
  itself; the hand-over in `infra/aws/README.md`, "Backup", is the one way.
- **No policy changed.** The project's user could already add and read objects in
  both buckets.
- **Known limit:** the backup never deletes, so a clip removed on the Pi stays in the
  bucket and the pulled audio would no longer match; the job then falls back to the
  Pi copy every time. No clip has been removed so far.

## Amended 2026-12-21: the lists of drawn calls

The backup also copies `label/short-speech.txt` and `label/top-up-*.txt`, where they exist,
to the labels bucket under the same names, and the comparison covers them.

- **Why:** each is the list a draw wrote once (ADR 0015 actions 2, 3 and 5;
  `bakeoff.probes short-set`, `bakeoff.top_up`). The top-up's draw leaves out the calls that
  were gold when it was made, so it cannot be made again the same way, and its list is the
  record of which gold is top-up. Until this day the lists were on the Pi only.
- **Not copied:** the correction page's other lists (`first.txt`, `review.jsonl`,
  `hints.jsonl`), which are rewritten from the label records.
