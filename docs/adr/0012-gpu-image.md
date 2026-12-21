# ADR 0012 — Keep a set-up GPU machine as an image

Status: ACCEPTED 2026-12-13 (Frank). Amends ADR 0007's run protocol (step 2, setup) for
the GPU machines; everything else in ADR 0007 and ADR 0008 stands.

## Context

- **Frank, 2026-12-13:** "it took 40 minutes of our 3 hours to set up the GPU
  ... im looking for ways to get going using the compute ASAP not setting up
  everytime".
- **Measured, run `mcfrs-asr-label-2` (2026-12-12, `g6.xlarge`):** setup took
  about 40 minutes of the 3-hour cap; the engines then ran 75 and 51 minutes
  and ended 12 minutes before the cap.
- **What setup does** (`infra/aws/setup-gpu.sh`): system packages, a CUDA build
  of whisper.cpp, every model at its pinned revision, two Python environments,
  a GPU check. None of it depends on the run.
- **Every launch must still end itself** (ADR 0007; `~/code/CLAUDE.md`,
  "Shared AWS account: compute that ends itself"). The shutdown timer is set
  by user data at first boot and does not survive a reboot.

## Decision

1. **One image of a set-up `g6.xlarge` is kept**, made with
   `python3 -m bakeoff.aws image-create`, and later launches use it with
   `launch --own-image`. A launch from the image carries the same tags, the
   same time cap and the same self-termination as any other.
2. **The image is made right after setup prints `done`, before any audio is
   copied to the instance.** An image never holds call audio or transcripts.
3. **The image is made without a reboot** (`--no-reboot`), so the instance
   being imaged keeps its shutdown timer. The engine servers are stopped and
   `sync` is run first.
4. **The image and its snapshot carry `Project=mcfrs`, `Workload=image`.**
   They cost storage every month until deleted, on purpose. So
   `infra/aws/status.sh` lists them on every run, apart from what is alive,
   and exits 3 if it cannot list them. They are never touched by
   `stop-all.sh`; `python3 -m bakeoff.aws image-delete` removes one and its
   snapshots.
5. **One image at a time.** A new one is made when `infra/aws/versions.env`
   or `setup-gpu.sh` changes; the old one is deleted once a launch from the
   new one has passed the GPU check.
6. **A launch from the image still runs `setup-gpu.sh`**, after checking out
   the run's commit. Finished steps are skipped, so it takes minutes, checks
   the GPU and writes the versions record for that run. The image saves time;
   it is not trusted to be current.
7. **Access:** `infra/aws/image-policy.json`, a second inline policy on
   `mcfrs-transcribe-cli`, which Frank attaches. It allows creating an image
   only from the project's instances, tagging only at creation, launching
   from and deleting only resources tagged `Project=mcfrs`.
8. **Only `g6.xlarge` until another type is tested** from the image. The
   fractional G6f types load a different driver at boot.

## Cost and benefit (estimates until the first image exists)

- **Saved per launch:** about 35 minutes, about $0.50 of `g6.xlarge` time, and
  that much more of the cap for transcribing.
- **Cost:** snapshot storage for the blocks in use on the root volume, at
  $0.05 per GB-month. Estimated 50 to 70 GB, so $2.50 to $3.50 a month. The
  real size is recorded here when the image exists.
- On money alone it pays for itself at about six launches a month. The reason
  to do it is the time.

## Alternatives

- **A tarball of the models and builds in S3**, unpacked at launch: about a
  tenth of the storage cost, but the system packages and the Python
  environments' paths must still be made on every launch. More steps to go
  wrong for $3 a month.
- **A stopped instance kept between runs:** its 125 GB volume costs about $10
  a month, and it is exactly the forgotten instance the account rule forbids.
- **A longer time cap:** costs nothing extra, and saves no time.

## As built (2026-12-13)

- **The image:** `ami-0cab51866e03a5881`, `mcfrs-gpu-2026-12-13`, made from a
  `g6.xlarge` set up at `17b394c`. Checked first: both Python environments saw
  the GPU and ran cuDNN, whisper `large-v3-turbo` transcribed its bundled
  sample on the GPU, and no corpus folder or call audio was on the machine.
  The snapshot started before any audio was copied.
- **Real size:** the snapshot holds 102 GB of the 125 GB volume, not the 50 to
  70 GB estimated. At $0.05 per GB-month that is about $5 a month (the rate
  was not rechecked). About 6 GB is two models no run uses; the rest of the
  excess is the base image's own software.
- **Real saving,** one launch each way on the same day:

  | | bare machine | from the image |
  |---|---|---|
  | launch to SSH | about 2 min | about 2 min |
  | `setup-gpu.sh` | 41 min (36 building whisper.cpp) | 8 min |

  Of the 8 minutes, 6.5 were the GPU check: a volume restored from a snapshot
  reads slowly the first time, so loading PyTorch took minutes. The first
  engine of the run was slower for the same reason: the three engines took 37
  minutes over the long corpus from the image and 20 on the bare machine.
  **The net saving that day was about 15 minutes, not 33.**
- On money alone the image does not pay for itself at this project's launch
  rate. It stays for the time, and because the saving grows if a run is short.
  Open: a slimmer image, and warming the volume (reading the model files once)
  as a setup step.
- **A time cap for one launch:** `launch --cap-min N`, 10 to 360 minutes, in
  the launch record. (To 420 minutes since 2026-12-21: ADR 0007's amendment of that day.)
- **The first run after the image lost its transcripts:** the engines finished
  and the copy-back waited on a person; the instance reached its cap first. A
  second launch, from the image, made them again. Since then
  `infra/aws/run-job.sh` does setup, audio, engines and copy-back as one
  command, compares both sides, and with `--terminate` ends the instance once
  they match (`infra/aws/README.md`, run checklist).
- **Both setup scripts exited non-zero before their "done" step** on every
  run: the metadata token has no trailing newline. Fixed in `3147516`.

## Tested 2026-12-15 on `g6e.xlarge`

Decision 8 kept the image to `g6.xlarge` until another type was tested. Run
`mcfrs-asr-2` launched a `g6e.xlarge` (one L40S) from `mcfrs-gpu-2026-12-13`:

- SSH in 1.5 minutes; the driver sees the L40S; the engines' environments, models and
  builds work; the training gates, a baseline and one arm ran on it.
- `setup-gpu.sh` took 9.4 minutes, as on the L4, for the reason under "As built": the
  first read of a restored volume. `setup-train.sh`, not in the image, took 1.7.
- **So decision 8 now reads: the image is for `g6.xlarge` and `g6e.xlarge`.**
- **No second image was made.** One made later, for instance with the training
  environment in it, is first shown to work on `g6.xlarge`, where labeling runs, and
  only then replaces this one (Frank, 2026-12-15). Keeping two would need decision 5
  changed and a way to tell `--own-image` which to use; it picks the newest today.
- **The instance's shutdown timer is set about two minutes after launch,** when the
  first-boot script runs, with either image.
