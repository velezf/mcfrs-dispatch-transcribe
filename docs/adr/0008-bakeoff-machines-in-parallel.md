# ADR 0008 — The bake-off machines run in parallel

Status: ACCEPTED 2026-12-04 (Frank). Supersedes ADR 0007 decision 7's "One instance at
a time" and its fixed order. Everything else in ADR 0007 stands.

## Context

- **Frank, 2026-12-04**, with `g6.xlarge` already set up and running: "we might
  need to grab and hold the other instances", then "or run the test on each
  machine in parallel".
- **One at a time takes about five hours.** `g6.xlarge` launched at 12:16:35Z
  on the first try and answered SSH 40 s later. Each GPU machine then needs
  about 30 to 40 minutes of setup. Most of that is building whisper.cpp with
  CUDA on 4 vCPUs and installing two PyTorch environments. The runs are short
  (39 clips, 445 s of audio per engine). In a row, the five machines would
  finish in the afternoon. By then capacity for a type, especially the newer
  fractional `g6f`, may be gone.
- **ADR 0007 put `g6.xlarge` first** because "the GPU setup is worked out here".
  That reason still holds. The three other GPU machines run the same script.
  A fault in it would fail four machines at once, and each would burn time
  against its cap.

## Decision

1. **One instance of each machine type at a time.** The five can run side
   by side. The launcher refuses a second instance of a type that is still
   alive (`launch` in `bakeoff/aws.py`).
2. **`g6.xlarge` goes first.** The other GPU machines (`g6f.2xlarge`,
   `g6f.xlarge`, `g4dn.xlarge`) launch once its setup has passed the step
   where each Python environment imports its runtime and sees the GPU
   (`infra/aws/setup-gpu.sh`). `c8g.4xlarge` has its own setup script and
   may launch at any time.
3. **Unchanged from ADR 0007:**
   - each machine's time cap counts from its own launch and does not move;
   - one fix per engine on each machine;
   - the end-of-session check covers every instance;
   - `infra/aws/stop-all.sh` already terminates every instance tagged
     `Project=mcfrs`.
4. **Quotas:** the four GPU machines together need 20 of the 64 on-demand
   G and VT vCPUs, and `c8g.4xlarge` needs 16 of the 32 Standard vCPUs (read
   2026-12-03).
5. **Cost:** no change. Each machine still pays for its own setup and run,
   and running them in parallel adds no work. The most the round can cost,
   with every machine reaching its cap, is still ADR 0007's figure.
6. **Records:** every engine name carries its machine's type
   (`bakeoff/machine_run.py`), so runs and logs from all five sit side by
   side in the Pi's corpus. Each machine is copied back, terminated and
   recorded on its own.

## Alternatives considered

- **Stay one at a time:** about five hours, and a type may lose capacity
  while it waits.
- **Launch everything at once now:** a setup fault would hit four GPU
  machines together, and each would burn its cap.
- **On-Demand Capacity Reservations** to hold capacity: billed at the
  on-demand rate whether used or not. The policy also grants no such right,
  so Frank would have to change it.
- **Build a machine image from `g6.xlarge` after setup** and launch the
  others from it: this saves setup time. But the policy grants no
  `ec2:CreateImage`, and the image and its snapshot would also need tagging
  and cleanup. Not worth it for one round.

## Outcome (2026-12-04)

- **Launches:**
  - `g6.xlarge` at 12:16Z, `c8g.4xlarge` at 12:26Z and `g4dn.xlarge` at
    12:32Z, each on the first try.
  - `g6f.2xlarge` and `g6f.xlarge` never launched (no capacity, 12:32 to
    13:47Z). Frank closed them out; ADR 0001, "AWS dispatch round", has the
    inference and the notes.
- **Decision 2 was changed on the day, by Frank (12:32Z).** The remaining
  GPU machines launched before `g6.xlarge`'s setup had passed its GPU check,
  because capacity is usually gone by 8 am ET. The cost accepted was about
  $0.60 of machine time if the check failed. In the event:
  - The check passed, but it only asked whether CUDA was available.
  - The fault showed up in `g6.xlarge`'s run instead: every PyTorch engine
    failed every clip, because the image's `LD_LIBRARY_PATH` broke cuDNN.
  - The fix (`6aa7434`, which also made the check run a convolution)
    reached `g4dn.xlarge` before its engines ran. So the fault was paid for
    once, as decision 2 intended.
- **Two faults left for after the round, test-first:**
  - Both setup scripts stop at their last step (reading the instance
    details from IMDS), because `read` exits 1 on a token with no trailing
    newline. Each machine's `instance.txt` was written by hand, with a note
    saying so.
  - `python3 -m bakeoff.aws terminate` exits 1 whenever another bake-off
    instance is alive. That rule was written for one machine at a time; it
    should judge only the instance it terminated and that instance's volume.
