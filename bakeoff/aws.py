"""Launch, terminate and sweep the bake-off machines on AWS, by ADR 0007's protocol.

Every launch carries the ADR's tags, requires IMDSv2, encrypts a root volume that is
deleted with the instance, and schedules its own shutdown at the machine's time cap
(shutdown means terminate), so an instance ends even if the session that started it
dies. Only one bake-off instance may be alive at a time. Every call goes through the
`aws` CLI with the profile below; the IAM policy (`infra/aws/bakeoff-policy.json`)
refuses anything else, and the tests keep `MACHINES` equal to that policy's allowlist
and to ADR 0007's machine table.

    python3 -m bakeoff.aws launch g6.xlarge --run dispatch-2026-12 [--dry-run]
    python3 -m bakeoff.aws launch g6.xlarge --run mcfrs-asr-label-1      # an ADR 0009 labeling batch
    python3 -m bakeoff.aws launch g6.xlarge --run mcfrs-asr-label-5 --second   # beside one live g6.xlarge
    python3 -m bakeoff.aws address i-...     # public IP, once running
    python3 -m bakeoff.aws terminate i-...
    python3 -m bakeoff.aws sweep              # exit 1 if anything tagged Project=mcfrs is left
    python3 -m bakeoff.aws ssh-ip             # point the SSH rule at this network's address

ADR 0012: a GPU machine that has finished its setup can be kept as an image, so later
launches skip the setup. Images cost storage until deleted; `images` lists them.

    python3 -m bakeoff.aws image-create i-... --name mcfrs-gpu-2026-12-13
    python3 -m bakeoff.aws images
    python3 -m bakeoff.aws launch g6.xlarge --run mcfrs-asr-label-3 --own-image
    python3 -m bakeoff.aws image-delete ami-...
"""
import argparse
import ipaddress
import json
import re
import subprocess
import sys
import urllib.request
from dataclasses import dataclass

PROFILE = "mcfrs-transcribe"
REGION = "us-east-1"
KEY_NAME = "mcfrs-bakeoff"
SECURITY_GROUP = "mcfrs-bakeoff-ssh"
ROOT_DEVICE = "/dev/sda1"                # both images' root device (describe-images, 2026-12-03)
PROJECT_FILTER = "Name=tag:Project,Values=mcfrs"
IMAGES = {
    "gpu": "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id",
    "arm": "/aws/service/canonical/ubuntu/server/24.04/stable/current/arm64/hvm/ebs-gp3/ami-id",
}
ALIVE = "pending,running,stopping,stopped,shutting-down"
_RUN = re.compile(r"(dispatch|fireground)-\d{4}-\d{2}")
_LABEL_RUN = re.compile(r"mcfrs-asr-label-\d+")     # ADR 0009 decision 6
_TRAIN_RUN = re.compile(r"mcfrs-asr-\d+")           # ADR 0009 decision 7
_IMAGE_NAME = re.compile(r"mcfrs-gpu-[a-z0-9.-]{1,60}")


@dataclass(frozen=True)
class Machine:
    image: str                           # a key of IMAGES
    root_gib: int
    cap_h: int                           # hours until the instance shuts itself down


MACHINES = {
    "g6.xlarge": Machine("gpu", 125, 3),
    "g6e.xlarge": Machine("gpu", 125, 3),    # training (ADR 0013, "Decided 2026-12-14")
    "g6f.2xlarge": Machine("gpu", 125, 2),
    "g6f.xlarge": Machine("gpu", 125, 2),
    "g4dn.xlarge": Machine("gpu", 125, 2),
    "c8g.4xlarge": Machine("arm", 60, 2),
}


class AwsError(Exception):
    """An aws call failed, or the protocol forbids the request."""


def aws_cli(args):
    """Run `aws <args>`; return (returncode, stdout, stderr)."""
    p = subprocess.run(["aws"] + list(args), capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def _common():
    return ["--profile", PROFILE, "--region", REGION]


def _call(runner, args, ok_codes=(0,)):
    rc, out, err = runner(list(args) + _common())     # global options last: `ec2 wait <waiter>` needs its order
    if rc not in ok_codes:
        raise AwsError("aws %s failed (exit %s): %s" % (" ".join(args[:2]), rc, err.strip()[:500]))
    return out


def _json(runner, args):
    out = _call(runner, args + ["--output", "json"])
    return json.loads(out) if out.strip() else {}


def workload(run):
    """The Workload tag a run value stands for: bakeoff (ADR 0007), labeling or training (ADR 0009);
    ValueError otherwise."""
    if isinstance(run, str) and _RUN.fullmatch(run):
        return "bakeoff"
    if isinstance(run, str) and _LABEL_RUN.fullmatch(run):
        return "labeling"
    if isinstance(run, str) and _TRAIN_RUN.fullmatch(run):
        return "training"
    raise ValueError("run must look like dispatch-2026-12, fireground-2026-12, mcfrs-asr-label-1 or mcfrs-asr-1, "
                     "got %r" % (run,))


def tags(machine_type, run):
    w = workload(run)
    return [{"Key": "Project", "Value": "mcfrs"}, {"Key": "Workload", "Value": w},
            {"Key": "Run", "Value": run}, {"Key": "ManagedBy", "Value": "claude-code"},
            {"Key": "Name", "Value": "mcfrs-%s-%s" % (w, machine_type)}]


MAX_CAP_MIN = 420                        # the longest cap one launch may be given (Frank, 2026-12-21; it was 360)


def user_data(cap_min):
    return ("#!/bin/bash\n"
            "# ADR 0007: end at the time cap even if the session that started this instance dies.\n"
            "# Shutdown terminates (InstanceInitiatedShutdownBehavior=terminate).\n"
            "shutdown -h +%d\n" % cap_min)


def cap_minutes(machine_type, cap_min=None):
    """Minutes until a launch shuts itself down: the machine table's cap, or the one given
    for this launch (Frank, 2026-12-13), a whole number from 10 to 360; ValueError otherwise."""
    if cap_min is None:
        return MACHINES[machine_type].cap_h * 60
    if isinstance(cap_min, bool) or not isinstance(cap_min, int) or not 10 <= cap_min <= MAX_CAP_MIN:
        raise ValueError("a time cap is a whole number of minutes from 10 to %d, got %%r" % MAX_CAP_MIN % (cap_min,))
    return cap_min


def run_instances_args(machine_type, run, sg_id, dry_run=False, image_id=None, cap_min=None):
    """The `aws ec2 run-instances` arguments for one machine of the table; ValueError otherwise.
    `image_id` is one of the project's own images (ADR 0012); without it, the public image."""
    if machine_type not in MACHINES:
        raise ValueError("%r is not a bake-off machine (allowed: %s)" % (machine_type, ", ".join(MACHINES)))
    m = MACHINES[machine_type]
    t = tags(machine_type, run)
    args = ["ec2", "run-instances"] + _common() + [
        "--instance-type", machine_type,
        "--image-id", image_id or "resolve:ssm:" + IMAGES[m.image],
        "--key-name", KEY_NAME,
        "--security-group-ids", sg_id,
        "--count", "1",
        "--metadata-options", "HttpTokens=required,HttpEndpoint=enabled",
        "--instance-initiated-shutdown-behavior", "terminate",
        "--block-device-mappings", json.dumps([{"DeviceName": ROOT_DEVICE, "Ebs": {
            "VolumeSize": m.root_gib, "VolumeType": "gp3", "Encrypted": True, "DeleteOnTermination": True}}]),
        "--tag-specifications", json.dumps([{"ResourceType": r, "Tags": t}
                                            for r in ("instance", "volume", "network-interface")]),
        "--user-data", user_data(cap_minutes(machine_type, cap_min)),
    ]
    return args + (["--dry-run"] if dry_run else [])


def _instances(reply):
    return [i for r in reply.get("Reservations", []) for i in r.get("Instances", [])]


def _tag(resource, key):
    return next((t["Value"] for t in resource.get("Tags", []) if t["Key"] == key), None)


def sweep(runner=aws_cli):
    """Everything tagged Project=mcfrs that is still alive: {"instances": [...], "volumes": [...]}."""
    reply = _json(runner, ["ec2", "describe-instances", "--filters", PROJECT_FILTER,
                           "Name=instance-state-name,Values=" + ALIVE])
    instances = [{"id": i["InstanceId"], "type": i.get("InstanceType"), "state": i["State"]["Name"],
                  "name": _tag(i, "Name")} for i in _instances(reply)]
    vols = _json(runner, ["ec2", "describe-volumes", "--filters", PROJECT_FILTER])
    volumes = [{"id": v["VolumeId"], "state": v.get("State")} for v in vols.get("Volumes", [])]
    return {"instances": instances, "volumes": volumes}


def _security_group(runner):
    reply = _json(runner, ["ec2", "describe-security-groups", "--filters",
                           "Name=group-name,Values=" + SECURITY_GROUP, PROJECT_FILTER])
    groups = reply.get("SecurityGroups", [])
    if len(groups) != 1:
        raise AwsError("expected one security group %s tagged Project=mcfrs, found %d"
                       % (SECURITY_GROUP, len(groups)))
    return groups[0]


def images(runner=aws_cli):
    """This account's images tagged Project=mcfrs, newest first (ADR 0012). They cost storage
    until deleted, on purpose, so they are listed apart from what `sweep` calls alive."""
    reply = _json(runner, ["ec2", "describe-images", "--owners", "self", "--filters", PROJECT_FILTER])
    found = [{"id": i["ImageId"], "name": i.get("Name"), "state": i.get("State"), "created": i.get("CreationDate"),
              "snapshots": [b["Ebs"]["SnapshotId"] for b in i.get("BlockDeviceMappings", [])
                            if b.get("Ebs", {}).get("SnapshotId")]} for i in reply.get("Images", [])]
    return sorted(found, key=lambda i: i["created"] or "", reverse=True)


def create_image(instance_id, name, runner=aws_cli):
    """Start an image of a set-up project instance and return {"image_id", "name"} (ADR 0012).

    Without a reboot: a reboot would drop the shutdown timer set at first boot. Stop the
    engine servers and `sync` on the instance first. The image is ready when `images`
    shows it as available."""
    if not (isinstance(name, str) and _IMAGE_NAME.fullmatch(name)):
        raise ValueError("an image name looks like mcfrs-gpu-2026-12-13, got %r" % (name,))
    if _tag(_describe(instance_id, runner), "Project") != "mcfrs":
        raise AwsError("%s is not tagged Project=mcfrs; only the project's instances are imaged" % instance_id)
    t = [{"Key": "Project", "Value": "mcfrs"}, {"Key": "Workload", "Value": "image"},
         {"Key": "ManagedBy", "Value": "claude-code"}, {"Key": "Name", "Value": name}]
    reply = _json(runner, ["ec2", "create-image", "--instance-id", instance_id, "--name", name, "--no-reboot",
                           "--tag-specifications",
                           json.dumps([{"ResourceType": r, "Tags": t} for r in ("image", "snapshot")])])
    return {"image_id": reply["ImageId"], "name": name}


def delete_image(image_id, runner=aws_cli):
    """Deregister one of the project's images, delete its snapshots, and return the images left."""
    mine = {i["id"]: i for i in images(runner)}
    if image_id not in mine:
        raise AwsError("%s is not an image of this account tagged Project=mcfrs" % image_id)
    _call(runner, ["ec2", "deregister-image", "--image-id", image_id])
    for snap in mine[image_id]["snapshots"]:
        _call(runner, ["ec2", "delete-snapshot", "--snapshot-id", snap])
    return images(runner)


def launch(machine_type, run, dry_run=False, own_image=False, cap_min=None, second=False, runner=aws_cli):
    """Launch one bake-off machine and return its record (ADR 0007, run protocol step 1).

    Refuses while an instance of the same type is alive: one of each type at a time (ADR 0008).
    `own_image` launches a GPU machine from the project's newest available image (ADR 0012).
    `second` allows one more instance of a type beside one that is alive, never a third
    (Frank, 2026-12-14: a labeling run beside the training rehearsal). It is asked for, never
    a default.
    """
    if machine_type in MACHINES:
        cap_minutes(machine_type, cap_min)                 # refuse a bad cap before any call
    image_id = None
    if own_image:
        if MACHINES.get(machine_type) is None or MACHINES[machine_type].image != "gpu":
            raise AwsError("the project's image is for the GPU machines, not %s" % machine_type)
        ready = [i for i in images(runner) if i["state"] == "available"]
        if not ready:
            raise AwsError("no image tagged Project=mcfrs is available; make one with image-create (ADR 0012)")
        image_id = ready[0]["id"]
    alive = [i for i in sweep(runner)["instances"] if i["type"] == machine_type]
    if len(alive) > (1 if second else 0):
        raise AwsError("%s: still alive: %s"
                       % ("two instances of a type at most, and only with --second" if second
                          else "one instance of each type at a time (ADR 0008)",
                          ", ".join("%s (%s, %s)" % (i["id"], i["type"], i["state"]) for i in alive)))
    sg = _security_group(runner)["GroupId"]
    args = run_instances_args(machine_type, run, sg, dry_run=dry_run, image_id=image_id, cap_min=cap_min)
    rc, out, err = runner(args)
    if dry_run:
        if "DryRunOperation" in err:
            return {"dry_run": "allowed"}
        raise AwsError("dry run refused: %s" % err.strip()[:500])
    if rc != 0:
        raise AwsError("run-instances failed (exit %s): %s" % (rc, err.strip()[:500]))
    [inst] = json.loads(out)["Instances"]
    return {"instance_id": inst["InstanceId"], "instance_type": machine_type, "run": run,
            "zone": inst["Placement"]["AvailabilityZone"], "image_id": inst["ImageId"],
            "cap_h": MACHINES[machine_type].cap_h, "cap_min": cap_minutes(machine_type, cap_min), "launch_time": str(inst["LaunchTime"])}


def _describe(instance_id, runner):
    found = _instances(_json(runner, ["ec2", "describe-instances", "--instance-ids", instance_id]))
    if len(found) != 1:
        raise AwsError("no single instance %s" % instance_id)
    return found[0]


def address(instance_id, runner=aws_cli):
    """The instance's public IPv4 address, or None while it has none."""
    return _describe(instance_id, runner).get("PublicIpAddress")


def terminate(instance_id, runner=aws_cli):
    """Terminate a bake-off instance, wait until it is gone, and return the sweep (run protocol step 6)."""
    if _tag(_describe(instance_id, runner), "Project") != "mcfrs":
        raise AwsError("%s is not tagged Project=mcfrs; the bake-off only ends its own instances" % instance_id)
    _call(runner, ["ec2", "terminate-instances", "--instance-ids", instance_id])
    _call(runner, ["ec2", "wait", "instance-terminated", "--instance-ids", instance_id])
    return sweep(runner)


def set_ssh_address(addr, runner=aws_cli):
    """Replace the security group's SSH rule with addr/32 (ADR 0007, decision 5)."""
    try:
        ip = ipaddress.IPv4Address(addr)
    except ValueError:
        raise ValueError("not a single IPv4 address: %r" % (addr,)) from None
    if ip.is_unspecified:
        raise ValueError("not a single address: %s" % ip)
    sg = _security_group(runner)
    for perm in sg.get("IpPermissions", []):
        if perm.get("FromPort") == 22 and perm.get("ToPort") == 22:
            for r in perm.get("IpRanges", []):
                _call(runner, ["ec2", "revoke-security-group-ingress", "--group-id", sg["GroupId"],
                               "--protocol", "tcp", "--port", "22", "--cidr", r["CidrIp"]])
    _call(runner, ["ec2", "authorize-security-group-ingress", "--group-id", sg["GroupId"], "--ip-permissions",
                   json.dumps([{"IpProtocol": "tcp", "FromPort": 22, "ToPort": 22,
                                "IpRanges": [{"CidrIp": "%s/32" % ip, "Description": "home (ADR 0007)"}]}])])


def current_address():
    with urllib.request.urlopen("https://checkip.amazonaws.com", timeout=10) as r:
        return r.read().decode().strip()


def main(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m bakeoff.aws", description=(__doc__ or "").split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    lp = sub.add_parser("launch")
    lp.add_argument("machine_type", choices=sorted(MACHINES))
    lp.add_argument("--run", required=True)
    lp.add_argument("--dry-run", action="store_true")
    lp.add_argument("--cap-min", type=int, help="minutes until this launch ends itself (default: the table's)")
    lp.add_argument("--own-image", action="store_true", help="the project's newest image (ADR 0012)")
    lp.add_argument("--second", action="store_true",
                    help="allow this launch beside one live instance of the same type (never a third)")
    ic = sub.add_parser("image-create")
    ic.add_argument("instance_id")
    ic.add_argument("--name", required=True)
    sub.add_parser("image-delete").add_argument("image_id")
    sub.add_parser("images")
    for name in ("address", "terminate"):
        sub.add_parser(name).add_argument("instance_id")
    sub.add_parser("sweep")
    sub.add_parser("ssh-ip")
    args = p.parse_args(argv)
    try:
        if args.cmd == "launch":
            result = launch(args.machine_type, args.run, dry_run=args.dry_run, own_image=args.own_image,
                            cap_min=args.cap_min, second=args.second)
        elif args.cmd == "image-create":
            result = create_image(args.instance_id, args.name)
        elif args.cmd in ("images", "image-delete"):
            result = {"images": delete_image(args.image_id) if args.cmd == "image-delete" else images()}
        elif args.cmd == "address":
            result = {"public_ip": address(args.instance_id)}
        elif args.cmd == "terminate":
            result = terminate(args.instance_id)
        elif args.cmd == "ssh-ip":
            ip = current_address()
            set_ssh_address(ip)
            result = {"ssh_from": ip + "/32"}
        else:
            result = sweep()
    except (AwsError, ValueError) as e:
        print("aws: %s" % e, file=sys.stderr)
        return 1
    print(json.dumps(result, indent=1))
    if args.cmd in ("sweep", "terminate") and (result["instances"] or result["volumes"]):
        print("aws: resources tagged Project=mcfrs are still alive", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
