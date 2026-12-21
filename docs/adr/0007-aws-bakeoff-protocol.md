# ADR 0007 — The bake-off on AWS: access, tags, machines and run protocol

Status: ACCEPTED 2026-12-03 (Frank). Carries out ADR 0006 decision 5 (the
engine is picked by a bake-off on a GPU). Nothing is launched until Frank's
steps below are done and the engine servers are committed.
Decision 7's "One instance at a time" and its fixed order are superseded by
ADR 0008 (2026-12-04): one instance of each type at a time.

## Context

- **Frank, 2026-12-03:** start with the dispatch clips, then the fireground.
  "This is likely just a fun hobby app (ie need to run cheap but be scalable)";
  speeding up the fireground is a later conversation, but the tests still run.
  He wants a new identity for this work that follows AWS best practice, tags
  for monitoring and billing, and this protocol published before any machine
  is started.
- **The dataset is small:** 39 dispatch clips, 7.4 min of audio (ADR 0001,
  "Bake-off results"). Seven engines make about 52 min of audio per machine.
  A GPU transcribes that in a minute or two, so the cost is set by setup time,
  not by audio.
- **The only AWS identity on the Mac today belongs to another project:** a
  long-lived access key that cannot read prices or quotas. Using it would mix
  two projects' access and bills.
- **Facts read 2026-12-03:** the Deep Learning Base OSS Nvidia Driver GPU AMI
  (Ubuntu 24.04), release 20261120, lists G4dn, G6, G6f and larger as supported,
  and loads the NVIDIA GRID driver itself on fractional G6f instances, which
  need it (sources 1, 2). An Identity Center *account* instance cannot give
  access to AWS accounts; that needs an *organization* instance (source 5).
  Billing can backfill activated cost allocation tags for up to 12 months
  (source 6).

## Decision

1. **Access: a dedicated IAM user, which Frank creates.** The user is
   `mcfrs-transcribe-cli` (Frank's choice, 2026-12-03), with
   `infra/aws/bakeoff-policy.json` as its only policy and one access key, kept
   in the Mac's CLI profile `mcfrs-transcribe` (set up 2026-12-03 at Frank's
   direction). The key is deactivated between rounds and deleted when the
   bake-off ends; a later round gets a new key. Claude never creates,
   changes or holds rights over identities or policies, and does not use the
   other project's key for this work.
   **The policy file is the authority for what may be launched.** It allows
   only us-east-1; only the instance types in decision 3; only Amazon and
   Canonical images; launches that carry the `Project` tag, require IMDSv2 and
   encrypt their volumes; tags only at creation; stopping, terminating and
   deleting only resources tagged `Project=mcfrs`. No IAM, S3 or Bedrock rights.
   Allowing a dearer machine (an H100, a training GPU) means editing that file,
   reviewing it like code, and Frank applying it.
2. **Tags on everything this work creates** (instances, volumes and network
   interfaces at launch, the security group, the key pair):

   | Key | Value | Purpose |
   |---|---|---|
   | `Project` | `mcfrs` | access and billing boundary; the policy refuses a launch without it |
   | `Workload` | `bakeoff` | keeps the bake-off apart from later hosting |
   | `Run` | corpus and month, e.g. `dispatch-2026-12` | cost per round |
   | `ManagedBy` | `claude-code` | shows what the agent created |
   | `Name` | `mcfrs-bakeoff-<instance type>` | readable in the console |

   Frank activates `Project`, `Workload` and `Run` as cost allocation tags once
   Billing lists them (after the first tagged resource exists), backfills to
   the month of first use, and creates a monthly AWS Budget filtered on
   `Project=mcfrs`: $25, alerts at 50, 80 and 100 % of actual and 100 % of
   forecast.
3. **The machines for the dispatch round, cheapest questions first.**
   On-demand Linux prices in us-east-1 from AWS's public price feed
   (published 2026-12-01, source 3):

   | Machine | Hardware | $/h | Image | Question it answers | Time cap |
   |---|---|---|---|---|---|
   | `g6.xlarge` | 1 × L4 (22,888 MiB), 4 vCPU, 16 GiB | 0.805 | DLAMI GPU | the main GPU run; the GPU setup is worked out here | 3 h |
   | `g6e.xlarge` | 1 × L40S (45,776 MiB), 4 vCPU, 32 GiB | 1.861 | DLAMI GPU | added 2026-12-14 for training, so that memory picks neither the batch nor the precision (ADR 0013); price read from the price feed that day | 3 h |
   | `g6f.2xlarge` | ¼ L4 (5,722 MiB), 8 vCPU, 32 GiB | 0.475 | DLAMI GPU | is a quarter GPU enough? | 2 h |
   | `g6f.xlarge` | ⅛ L4 (2,861 MiB), 4 vCPU, 16 GiB | 0.2375 | DLAMI GPU | is an eighth enough? (the cheapest GPU; added by Frank 2026-12-03 for a GPU started per incident) | 2 h |
   | `g4dn.xlarge` | 1 × T4 (16,384 MiB), 4 vCPU, 16 GiB | 0.526 | DLAMI GPU | the cheapest whole GPU (older generation) | 2 h |
   | `c8g.4xlarge` | 16 Graviton4 vCPU, 32 GiB, no GPU | 0.638 | Ubuntu 24.04 arm64 | is a CPU enough? | 2 h |

   - **DLAMI GPU** is the Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu
     24.04), resolved at launch from the AWS public SSM parameter
     `/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id`.
     It ships the NVIDIA driver and CUDA only, without PyTorch, so the setup
     installs what each runtime needs. Root volume 125 GiB gp3.
   - **Ubuntu 24.04 arm64** is Canonical's image, from
     `/aws/service/canonical/ubuntu/server/24.04/stable/current/arm64/hvm/ebs-gp3/ami-id`.
     Root volume 60 GiB gp3.
   - Each launch records the resolved image ID and name.
   - Every machine also pays $0.005/h for its public IPv4 address and
     $0.08 per GB-month for its disk (Pricing API, 2026-12-03). If every
     machine ran to its cap, the round would cost about $6.40 in all.
   - **Deferred:** `p5.4xlarge` (one H100, the upper bound and county sizing)
     until the speed-up conversation; GPUs for fine-tuning get their own ADR.
4. **The engines and how they are timed.** The seven candidates (ADR 0006
   decision 5):
   - Parakeet-TDT 0.6B v3
   - Whisper `base.en`, `small.en` with the vocabulary prompt used on the Pi,
     and `large-v3-turbo`
   - Qwen3-ASR-0.6B and 1.7B
   - the P25 fine-tune

   Runtimes by machine:
   - **GPU machines:** NeMo (Parakeet), the `qwen-asr` package (the three
     Qwen models) and whisper.cpp built with CUDA.
   - **CPU machine:** the Pi's runtimes (ADR 0001, "Engines on the Pi"),
     which are built for ARM CPUs.

   **Per-call time is measured with the model already loaded**, as a running
   service would see it. Each runtime holds its model in a local server bound
   to 127.0.0.1, and the harness's engine command is a thin client
   (`bakeoff/README.md`, "Engine config"). whisper.cpp ships `whisper-server`.
   NeMo and `qwen-asr` get a small server in `bakeoff/`, written test-first
   and committed before the first launch. Where a runtime has no server, a
   1-second clip measures the model load time, which the report shows
   separately. The harness's peak RSS then measures only the client, so GPU
   memory is read from `nvidia-smi` during the run.
5. **Network.**
   - The default VPC.
   - One security group, `mcfrs-bakeoff-ssh`, that admits TCP 22 from Frank's
     current public address (/32) and nothing else. The rule is replaced, not
     added to, when that address changes.
   - One ED25519 key pair, generated on the Mac. Only its public half is
     imported to AWS.
   - IMDSv2 required.
   - No instance role, so nothing on the instance can call AWS.
6. **Data.**
   - **What goes to AWS:** only the manifest and the clips (`corpus/manifest.json`,
     `corpus/clips/`). They are streamed from the Pi through SSH to the
     instance, without being written to the Mac's disk. References and drafts
     stay on the Pi.
   - **The disk:** an encrypted root volume, deleted when the instance
     terminates. No snapshots, images or S3 buckets are made, so no audio is
     left in AWS after a machine is done.
   - **Transcripts** come back to the Pi's `corpus/runs/` by the same path.
     Matching and scoring run there as before (ADR 0005, with the Anthropic
     API). The Bedrock route is ADR 0006 decision 3's own work.
   - **Model weights** are public and are downloaded on the instance from
     Hugging Face.
7. **Run protocol.** One instance at a time. Each machine follows the same
   steps:
   1. **Launch** with:
      - the tags;
      - IMDSv2;
      - the encrypted gp3 root volume, set to delete on termination;
      - `InstanceInitiatedShutdownBehavior=terminate`;
      - user data that runs `shutdown -h +<cap>`, so the instance
        terminates itself at its time cap even if the session dies.
   2. **Setup:** one script per image, which logs to a file on the instance
      and ends by printing:
      - driver and CUDA versions;
      - package versions;
      - each model's Hugging Face revision.
   3. **Smoke test:** each engine by hand on one clip, then marked `verified`
      in the engine config.
   4. **Run:** copy the clips, run `python3 -m bakeoff run` once per engine,
      and read GPU memory during the run.
   5. **Copy back** `corpus/runs/` to the Pi, and check that every engine
      returned 39 transcripts or recorded why not.
   6. **Terminate,** then confirm that the instance is `terminated` and that
      no volume tagged `Project=mcfrs` remains.
   7. **Record** in the Pi's corpus, which is gitignored:
      - instance type, zone and image;
      - launch and terminate times;
      - the versions from step 2;
      - the commit the scripts ran from.

   **Stop rules:**
   - **The time cap does not move.** A machine that reaches it is recorded as
     incomplete. Running it again is a new launch, after the fix is ready.
   - **One fix per engine on the instance.** An engine that still fails after
     one fix is recorded as failed on that machine, and the run moves on.
   - **Ending a session:** nothing tagged `Project=mcfrs` may still be
     running, and no volume may remain. Claude checks this and reports it.

   **Order:** `g6.xlarge`, then `g6f.2xlarge`, `g6f.xlarge`, `g4dn.xlarge`
   and `c8g.4xlarge`. The fireground round reuses all of this with a new `Run`
   value once that corpus is corrected.
8. **What the results report**, per engine and machine:
   - units (recall and precision), call type and WER, as on the Pi;
   - median per-call time with the model loaded, and the real-time factor;
   - peak GPU memory;
   - cost per audio hour, which is the $/h price × RTF;
   - cost per month running 24/7;
   - the busiest fireground window replayed at the measured speed.

   The results go into ADR 0001, "Bake-off results", next to the Pi's.

## Who does what

**Frank, once, before the first launch:**
1. **The user:** `mcfrs-transcribe-cli`, without console access, and one
   access key (created 2026-12-03).
2. **Permissions:** attach `infra/aws/bakeoff-policy.json` as the user's only
   policy (a customer-managed policy, so its versions are kept).
3. **Quotas** (Service Quotas, EC2, us-east-1): "Running On-Demand G and VT
   instances" needs at least 8 vCPUs (`g6f.2xlarge`; one machine at a time),
   and "Running On-Demand Standard (A, C, D, H, I, M, R, T, Z) instances" needs
   room for 16 more (`c8g.4xlarge`). Both were already enough when read on
   2026-12-03.
4. **CLI profile:** `mcfrs-transcribe` holds the key.
5. **Billing:** activate the tags, backfill, and create the budget
   (decision 2), once the security group exists.

**Claude, with that profile only:**
- the key pair and the security group;
- the setup scripts and the engine servers, test-first and committed with
  Frank's approval before the first launch;
- launches, runs, terminations and run records;
- the end-of-session check.

## Alternatives considered

- **IAM Identity Center** (an organization instance, which means enabling
  AWS Organizations): AWS's IAM best practices prefer its short-lived
  credentials to long-lived keys (source 4), and the same policy works as a
  permission set. Frank chose the IAM user for now. The key's narrow policy,
  deactivation between rounds and deletion at the end limit what a leaked
  key could do. Identity Center is the step up if this becomes a product.
- **The existing CLI user:** it belongs to another project, which breaks both
  the access boundary and the billing boundary.
- **A separate AWS account for MCFRS** (an Organizations member account): the
  cleanest boundary and bill, but a new account starts with low GPU quotas.
  Revisit when it becomes a product.
- **SageMaker:** the same GPUs cost more per hour, and it adds nothing a
  county server would mirror. Plain EC2 maps one-to-one onto an on-premises
  box.
- **Spot instances:** cheaper, but they need a separate quota and can be
  interrupted, which isn't worth it for a round of about $6. Revisit for long
  jobs such as fine-tuning.
- **Bigger GPUs now:** deferred (decision 3). AWS's own Inferentia and
  Trainium chips are out, because the engines would need porting and the
  product would be tied to AWS (ADR 0006).

## Consequences

- Between rounds, AWS holds only the key pair and the security group, both
  free.
- The first launch waits for Frank's five steps and for the engine servers
  to be committed.
- A new round, a new machine type or fine-tuning is a `Run` value, a policy
  edit or a new ADR, never a change made in the middle of a session.

## Trigger to revisit

The speed-up conversation (an H100 and county sizing), fine-tuning, or a
county conversation that sets the hosting account.

## Sources

1. https://docs.aws.amazon.com/dlami/latest/devguide/aws-deep-learning-x86-base-gpu-ami-ubuntu-24-04.html
   (SSM parameter; GRID driver on G6f) and the AMI's own description, read
   with `aws ec2 describe-images`, 2026-12-03 (supported instance types)
2. https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/install-nvidia-driver.html
   (G6f: GRID driver only)
3. https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20(N.%20Virginia)/Linux/index.json
4. https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html
5. https://docs.aws.amazon.com/singlesignon/latest/userguide/account-instances-identity-center.html
6. https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/cost-allocation-backfill.html
7. https://github.com/ggml-org/whisper.cpp/blob/master/examples/server/README.md
8. https://github.com/QwenLM/Qwen3-ASR

## Amended 2026-12-21: one launch may be capped at up to 420 minutes

The table's time caps are each machine's default. Since 2026-12-13 one launch may be given its
own (`launch --cap-min N`, ADR 0012); the most it may be given was 360 minutes and is 420 since
this day (`MAX_CAP_MIN` in `bakeoff/aws.py`), for the session of ADR 0017, which is planned at
about 350. Everything else of decision 7 stands: the instance ends itself at its cap, a cap is
never moved on a running machine, and every launch is Frank's to approve with its cap and its
estimate.
