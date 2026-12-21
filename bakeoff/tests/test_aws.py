"""The AWS launcher for the bake-off machines (ADR 0007).

No test calls AWS: a fake runner stands in for the `aws` CLI and records each call.
The machine table is checked against ADR 0007's table and the IAM policy's allowlist,
so the three cannot drift apart.
"""
import json
import pathlib
import re
import unittest

from bakeoff import aws

REPO = pathlib.Path(__file__).resolve().parents[2]
RUN = "dispatch-2026-12"
SG = "sg-0123456789abcdef0"


class FakeAws:
    """Answers `aws` calls by their first two words; records every call."""

    def __init__(self, answers):
        self.answers = answers           # {"ec2 run-instances": (rc, stdout, stderr) or callable}
        self.calls = []

    def __call__(self, args):
        self.calls.append(list(args))
        key = " ".join(args[:2])
        if key not in self.answers:
            raise AssertionError("unexpected aws call: %s" % " ".join(args))
        answer = self.answers[key]
        return answer(args) if callable(answer) else answer

    def called(self, key):
        return [c for c in self.calls if " ".join(c[:2]) == key]


def arg(args, flag):
    return args[args.index(flag) + 1]


def tags_of(spec):
    return {t["Key"]: t["Value"] for t in spec["Tags"]}


class TestRunInstancesArgs(unittest.TestCase):
    def setUp(self):
        self.args = aws.run_instances_args("g6.xlarge", RUN, SG)

    def test_names_the_profile_region_type_key_and_security_group(self):
        self.assertEqual(self.args[:2], ["ec2", "run-instances"])
        self.assertEqual(arg(self.args, "--profile"), "mcfrs-transcribe")
        self.assertEqual(arg(self.args, "--region"), "us-east-1")
        self.assertEqual(arg(self.args, "--instance-type"), "g6.xlarge")
        self.assertEqual(arg(self.args, "--key-name"), "mcfrs-bakeoff")
        self.assertEqual(arg(self.args, "--security-group-ids"), SG)
        self.assertEqual(arg(self.args, "--count"), "1")

    def test_gpu_machine_uses_the_dlami_parameter(self):
        self.assertEqual(arg(self.args, "--image-id"), "resolve:ssm:" + aws.IMAGES["gpu"])
        self.assertIn("deeplearning", aws.IMAGES["gpu"])

    def test_requires_imdsv2_and_terminates_on_shutdown(self):
        self.assertIn("HttpTokens=required", arg(self.args, "--metadata-options"))
        self.assertEqual(arg(self.args, "--instance-initiated-shutdown-behavior"), "terminate")

    def test_root_volume_is_encrypted_gp3_deleted_on_termination(self):
        [bdm] = json.loads(arg(self.args, "--block-device-mappings"))
        self.assertEqual(bdm["DeviceName"], "/dev/sda1")
        self.assertEqual(bdm["Ebs"], {"VolumeSize": 125, "VolumeType": "gp3", "Encrypted": True,
                                      "DeleteOnTermination": True})

    def test_instance_volume_and_interface_all_carry_the_tags(self):
        specs = json.loads(arg(self.args, "--tag-specifications"))
        self.assertEqual(sorted(s["ResourceType"] for s in specs), ["instance", "network-interface", "volume"])
        for s in specs:
            self.assertEqual(tags_of(s), {"Project": "mcfrs", "Workload": "bakeoff", "Run": RUN,
                                          "ManagedBy": "claude-code", "Name": "mcfrs-bakeoff-g6.xlarge"})

    def test_a_labeling_run_carries_adr_0009s_tags(self):
        args = aws.run_instances_args("g6.xlarge", "mcfrs-asr-label-1", SG)
        for s in json.loads(arg(args, "--tag-specifications")):
            self.assertEqual(tags_of(s), {"Project": "mcfrs", "Workload": "labeling", "Run": "mcfrs-asr-label-1",
                                          "ManagedBy": "claude-code", "Name": "mcfrs-labeling-g6.xlarge"})

    def test_a_malformed_labeling_run_is_refused(self):
        for bad in ("mcfrs-asr-label-", "mcfrs-asr-label-x", "mcfrs-asr-label-1 x", "label-1"):
            with self.subTest(run=bad), self.assertRaises(ValueError):
                aws.run_instances_args("g6.xlarge", bad, SG)

    def test_user_data_schedules_shutdown_at_the_time_cap(self):
        self.assertIn("shutdown -h +180", arg(self.args, "--user-data"))

    def test_not_a_dry_run_unless_asked(self):
        self.assertNotIn("--dry-run", self.args)
        self.assertIn("--dry-run", aws.run_instances_args("g6.xlarge", RUN, SG, dry_run=True))

    def test_cpu_machine_uses_ubuntu_arm64_and_its_own_disk_and_cap(self):
        args = aws.run_instances_args("c8g.4xlarge", RUN, SG)
        self.assertEqual(arg(args, "--image-id"), "resolve:ssm:" + aws.IMAGES["arm"])
        self.assertIn("arm64", aws.IMAGES["arm"])
        [bdm] = json.loads(arg(args, "--block-device-mappings"))
        self.assertEqual(bdm["Ebs"]["VolumeSize"], 60)
        self.assertIn("shutdown -h +120", arg(args, "--user-data"))

    def test_a_type_outside_the_table_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            aws.run_instances_args("p5.4xlarge", RUN, SG)
        self.assertIn("g6.xlarge", str(cm.exception))

    def test_a_malformed_run_value_is_refused(self):
        for bad in ("", "dispatch", "dispatch-2026-1", "test-2026-12", "dispatch-2026-12 x"):
            with self.subTest(run=bad), self.assertRaises(ValueError):
                aws.run_instances_args("g6.xlarge", bad, SG)


class TestMachineTableMatchesItsAuthorities(unittest.TestCase):
    def test_the_training_machine_is_the_48_gb_card(self):
        # Frank, 2026-12-14: memory must not pick the batch or the precision (ADR 0013).
        args = aws.run_instances_args("g6e.xlarge", "mcfrs-asr-2", SG)
        self.assertEqual(arg(args, "--instance-type"), "g6e.xlarge")
        self.assertEqual(arg(args, "--image-id"), "resolve:ssm:" + aws.IMAGES["gpu"])
        self.assertEqual(aws.MACHINES["g6e.xlarge"].cap_h, 3)

    def test_matches_adr_0007_table_types_and_caps(self):
        adr = (REPO / "docs/adr/0007-aws-bakeoff-protocol.md").read_text()
        rows = dict(re.findall(r"^\s*\| `([a-z0-9.]+)` \|.*\| (\d+) h \|\s*$", adr, re.M))
        self.assertEqual({t: int(h) for t, h in rows.items()},
                         {t: m.cap_h for t, m in aws.MACHINES.items()})

    def test_matches_the_iam_policy_allowlist(self):
        policy = json.loads((REPO / "infra/aws/bakeoff-policy.json").read_text())
        [allow] = [s for s in policy["Statement"] if s["Sid"] == "LaunchOnlyAllowlistedTypesTaggedWithImdsV2"]
        self.assertEqual(sorted(allow["Condition"]["StringEquals"]["ec2:InstanceType"]), sorted(aws.MACHINES))


def describe_instances(*instances):
    return (0, json.dumps({"Reservations": [{"Instances": list(instances)}] if instances else []}), "")


def instance(iid="i-0abc", state="running", project="mcfrs", **extra):
    tags = [{"Key": "Project", "Value": project}] if project else []
    return dict({"InstanceId": iid, "InstanceType": "g6.xlarge", "State": {"Name": state}, "Tags": tags}, **extra)


CLEAN = {
    "ec2 describe-instances": describe_instances(),
    "ec2 describe-volumes": (0, json.dumps({"Volumes": []}), ""),
    "ec2 describe-security-groups": (0, json.dumps({"SecurityGroups": [{"GroupId": SG}]}), ""),
}


class TestSweep(unittest.TestCase):
    def test_nothing_left_is_clean(self):
        fake = FakeAws(dict(CLEAN))
        self.assertEqual(aws.sweep(fake), {"instances": [], "volumes": []})
        for c in fake.calls:
            self.assertIn("Name=tag:Project,Values=mcfrs", c)

    def test_reports_leftover_instances_and_volumes(self):
        fake = FakeAws(dict(CLEAN, **{
            "ec2 describe-instances": describe_instances(instance("i-1", "running"), instance("i-2", "stopped")),
            "ec2 describe-volumes": (0, json.dumps({"Volumes": [{"VolumeId": "vol-9", "State": "available"}]}), ""),
        }))
        left = aws.sweep(fake)
        self.assertEqual([(i["id"], i["state"]) for i in left["instances"]], [("i-1", "running"), ("i-2", "stopped")])
        self.assertEqual([v["id"] for v in left["volumes"]], ["vol-9"])

    def test_an_aws_error_raises(self):
        fake = FakeAws(dict(CLEAN, **{"ec2 describe-instances": (254, "", "AccessDenied")}))
        with self.assertRaises(aws.AwsError):
            aws.sweep(fake)


class TestLaunch(unittest.TestCase):
    def launched(self, args):
        return (0, json.dumps({"Instances": [{"InstanceId": "i-0new", "ImageId": "ami-1",
                                              "Placement": {"AvailabilityZone": "us-east-1d"},
                                              "LaunchTime": "2026-12-04T10:00:00+00:00"}]}), "")

    def test_launches_into_the_tagged_security_group_and_returns_a_record(self):
        fake = FakeAws(dict(CLEAN, **{"ec2 run-instances": self.launched}))
        record = aws.launch("g6.xlarge", RUN, runner=fake)
        [call] = fake.called("ec2 run-instances")
        self.assertEqual(arg(call, "--security-group-ids"), SG)
        self.assertEqual(record, {"instance_id": "i-0new", "instance_type": "g6.xlarge", "run": RUN,
                                  "zone": "us-east-1d", "image_id": "ami-1", "cap_h": 3, "cap_min": 180,
                                  "launch_time": "2026-12-04T10:00:00+00:00"})
        [sg_call] = fake.called("ec2 describe-security-groups")
        self.assertIn("Name=group-name,Values=mcfrs-bakeoff-ssh", sg_call)
        self.assertIn("Name=tag:Project,Values=mcfrs", sg_call)

    def test_refuses_while_an_instance_of_the_same_type_is_alive(self):
        for state in ("pending", "running", "shutting-down"):
            fake = FakeAws(dict(CLEAN, **{"ec2 describe-instances": describe_instances(instance("i-old", state)),
                                          "ec2 run-instances": self.launched}))
            with self.subTest(state=state), self.assertRaises(aws.AwsError) as cm:
                aws.launch("g6.xlarge", RUN, runner=fake)
            self.assertIn("i-old", str(cm.exception))
            self.assertEqual(fake.called("ec2 run-instances"), [])

    def test_a_second_instance_of_a_type_launches_only_when_asked_for(self):
        # Frank, 2026-12-14: a labeling run beside the training rehearsal, both on g6.xlarge.
        fake = FakeAws(dict(CLEAN, **{"ec2 describe-instances": describe_instances(instance("i-old", "running")),
                                      "ec2 run-instances": self.launched}))
        record = aws.launch("g6.xlarge", RUN, second=True, runner=fake)
        self.assertEqual(record["instance_id"], "i-0new")
        self.assertEqual(len(fake.called("ec2 run-instances")), 1)

    def test_a_third_instance_of_a_type_is_refused_even_when_a_second_is_asked_for(self):
        fake = FakeAws(dict(CLEAN, **{"ec2 describe-instances": describe_instances(instance("i-a", "running"),
                                                                                  instance("i-b", "pending")),
                                      "ec2 run-instances": self.launched}))
        with self.assertRaises(aws.AwsError) as cm:
            aws.launch("g6.xlarge", RUN, second=True, runner=fake)
        self.assertIn("i-a", str(cm.exception)); self.assertIn("i-b", str(cm.exception))
        self.assertEqual(fake.called("ec2 run-instances"), [])

    def test_launches_beside_an_instance_of_another_type(self):
        # ADR 0008: one instance of each type at a time, so the machines can run in parallel.
        fake = FakeAws(dict(CLEAN, **{"ec2 describe-instances": describe_instances(instance("i-old", "running")),
                                      "ec2 run-instances": self.launched}))
        aws.launch("g6f.2xlarge", RUN, runner=fake)
        [call] = fake.called("ec2 run-instances")
        self.assertEqual(call[call.index("--instance-type") + 1], "g6f.2xlarge")

    def test_refuses_without_exactly_one_security_group(self):
        for groups in ([], [{"GroupId": "sg-1"}, {"GroupId": "sg-2"}]):
            fake = FakeAws(dict(CLEAN, **{"ec2 describe-security-groups":
                                          (0, json.dumps({"SecurityGroups": groups}), ""),
                                          "ec2 run-instances": self.launched}))
            with self.subTest(groups=len(groups)), self.assertRaises(aws.AwsError):
                aws.launch("g6.xlarge", RUN, runner=fake)
            self.assertEqual(fake.called("ec2 run-instances"), [])

    def test_dry_run_reports_success_from_dryrunoperation(self):
        fake = FakeAws(dict(CLEAN, **{"ec2 run-instances": (254, "", "An error occurred (DryRunOperation) ...")}))
        self.assertEqual(aws.launch("g6.xlarge", RUN, dry_run=True, runner=fake), {"dry_run": "allowed"})
        self.assertIn("--dry-run", fake.called("ec2 run-instances")[0])

    def test_dry_run_refusal_raises(self):
        fake = FakeAws(dict(CLEAN, **{"ec2 run-instances": (254, "", "An error occurred (UnauthorizedOperation) ...")}))
        with self.assertRaises(aws.AwsError) as cm:
            aws.launch("g6.xlarge", RUN, dry_run=True, runner=fake)
        self.assertIn("UnauthorizedOperation", str(cm.exception))


class TestCapForOneLaunch(unittest.TestCase):
    """Frank, 2026-12-13: one launch may be given its own time cap, in minutes."""

    def test_the_given_cap_sets_the_shutdown_timer_and_is_in_the_record(self):
        fake = FakeAws(dict(CLEAN, **{"ec2 run-instances": TestLaunch.launched(None, None)}))
        record = aws.launch("g6.xlarge", RUN, cap_min=210, runner=fake)
        [call] = fake.called("ec2 run-instances")
        self.assertIn("shutdown -h +210\n", arg(call, "--user-data"))
        self.assertEqual(record["cap_min"], 210)

    def test_without_one_the_table_cap_applies(self):
        fake = FakeAws(dict(CLEAN, **{"ec2 run-instances": TestLaunch.launched(None, None)}))
        record = aws.launch("g6.xlarge", RUN, runner=fake)
        self.assertIn("shutdown -h +180\n", arg(fake.called("ec2 run-instances")[0], "--user-data"))
        self.assertEqual(record["cap_min"], 180)

    def test_a_cap_of_seven_hours_is_the_longest_allowed(self):
        # Frank, 2026-12-21: the session of ADR 0015 section 4 is planned at about 320 minutes and capped at 420.
        fake = FakeAws(dict(CLEAN, **{"ec2 run-instances": TestLaunch.launched(None, None)}))
        record = aws.launch("g6.xlarge", RUN, cap_min=420, runner=fake)
        self.assertIn("shutdown -h +420\n", arg(fake.called("ec2 run-instances")[0], "--user-data"))
        self.assertEqual(record["cap_min"], 420)

    def test_a_cap_that_is_not_10_minutes_to_7_hours_is_refused_before_any_call(self):
        for bad in (0, 5, 421, -30, 2.5, "210", True):
            fake = FakeAws(dict(CLEAN))
            with self.subTest(cap=bad), self.assertRaises(ValueError):
                aws.launch("g6.xlarge", RUN, cap_min=bad, runner=fake)
            self.assertEqual(fake.calls, [])


class TestTerminate(unittest.TestCase):
    def test_terminates_waits_and_sweeps(self):
        fake = FakeAws(dict(CLEAN, **{
            "ec2 describe-instances": lambda a: describe_instances(instance("i-0abc"))
                                      if "--instance-ids" in a else describe_instances(),
            "ec2 terminate-instances": (0, "{}", ""),
            "ec2 wait": (0, "", ""),
        }))
        self.assertEqual(aws.terminate("i-0abc", runner=fake), {"instances": [], "volumes": []})
        self.assertIn("i-0abc", fake.called("ec2 terminate-instances")[0])
        [wait] = fake.called("ec2 wait")
        self.assertEqual(wait[2:3], ["instance-terminated"])

    def test_refuses_an_instance_without_the_project_tag(self):
        fake = FakeAws(dict(CLEAN, **{"ec2 describe-instances": describe_instances(instance("i-x", project=None))}))
        with self.assertRaises(aws.AwsError):
            aws.terminate("i-x", runner=fake)
        self.assertEqual(fake.called("ec2 terminate-instances"), [])


class TestSshAddress(unittest.TestCase):
    def test_replaces_the_rule_with_the_current_address(self):
        groups = {"SecurityGroups": [{"GroupId": SG, "IpPermissions": [
            {"IpProtocol": "tcp", "FromPort": 22, "ToPort": 22, "IpRanges": [{"CidrIp": "198.51.100.7/32"}]}]}]}
        fake = FakeAws(dict(CLEAN, **{
            "ec2 describe-security-groups": (0, json.dumps(groups), ""),
            "ec2 revoke-security-group-ingress": (0, "{}", ""),
            "ec2 authorize-security-group-ingress": (0, "{}", ""),
        }))
        aws.set_ssh_address("203.0.113.5", runner=fake)
        [revoke] = fake.called("ec2 revoke-security-group-ingress")
        self.assertIn("198.51.100.7/32", " ".join(revoke))
        [grant] = fake.called("ec2 authorize-security-group-ingress")
        self.assertIn("203.0.113.5/32", " ".join(grant))
        self.assertNotIn("0.0.0.0/0", " ".join(grant))

    def test_a_malformed_address_is_refused_before_any_call(self):
        for bad in ("", "0.0.0.0/0", "203.0.113", "example.com", "203.0.113.5; rm"):
            fake = FakeAws(dict(CLEAN))
            with self.subTest(addr=bad), self.assertRaises(ValueError):
                aws.set_ssh_address(bad, runner=fake)
            self.assertEqual(fake.calls, [])


def image(ami="ami-1", created="2026-12-13T15:00:00.000Z", state="available", snaps=("snap-1",)):
    return {"ImageId": ami, "Name": "mcfrs-gpu-" + ami, "State": state, "CreationDate": created,
            "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {"SnapshotId": s}} for s in snaps]
            + [{"DeviceName": "/dev/sdb", "VirtualName": "ephemeral0"}],
            "Tags": [{"Key": "Project", "Value": "mcfrs"}]}


def describe_images(*images):
    return (0, json.dumps({"Images": list(images)}), "")


class TestOwnImage(unittest.TestCase):
    """ADR 0012: a set-up GPU machine is kept as an image, so a launch skips the setup."""

    def test_lists_only_this_accounts_images_tagged_for_the_project_newest_first(self):
        fake = FakeAws({"ec2 describe-images": describe_images(image("ami-old", "2026-12-01T00:00:00.000Z"),
                                                               image("ami-new", "2026-12-13T00:00:00.000Z"))})
        found = aws.images(fake)
        self.assertEqual([i["id"] for i in found], ["ami-new", "ami-old"])
        self.assertEqual(found[0]["snapshots"], ["snap-1"])
        [call] = fake.called("ec2 describe-images")
        self.assertEqual(arg(call, "--owners"), "self")
        self.assertIn("Name=tag:Project,Values=mcfrs", call)

    def test_creates_an_image_of_a_project_instance_tagged_and_without_a_reboot(self):
        fake = FakeAws({"ec2 describe-instances": describe_instances(instance("i-1")),
                        "ec2 create-image": (0, json.dumps({"ImageId": "ami-9"}), "")})
        self.assertEqual(aws.create_image("i-1", "mcfrs-gpu-2026-12-13", runner=fake),
                         {"image_id": "ami-9", "name": "mcfrs-gpu-2026-12-13"})
        [call] = fake.called("ec2 create-image")
        self.assertEqual(arg(call, "--instance-id"), "i-1")
        # A reboot would drop the shutdown timer set at first boot (ADR 0007).
        self.assertIn("--no-reboot", call)
        specs = {s["ResourceType"]: tags_of(s) for s in json.loads(arg(call, "--tag-specifications"))}
        self.assertEqual(set(specs), {"image", "snapshot"})
        for t in specs.values():
            self.assertEqual((t["Project"], t["Workload"], t["ManagedBy"]), ("mcfrs", "image", "claude-code"))

    def test_refuses_to_image_an_instance_that_is_not_the_projects_or_a_bad_name(self):
        fake = FakeAws({"ec2 describe-instances": describe_instances(instance("i-x", project=None))})
        with self.assertRaises(aws.AwsError):
            aws.create_image("i-x", "mcfrs-gpu-2026-12-13", runner=fake)
        with self.assertRaises(ValueError):
            aws.create_image("i-1", "my image; rm", runner=FakeAws({}))
        self.assertEqual(fake.called("ec2 create-image"), [])

    def test_deletes_an_image_and_its_snapshots_and_lists_what_is_left(self):
        left = [image("ami-1", snaps=("snap-1", "snap-2")), image("ami-2")]

        def listing(args):
            return describe_images(*left)

        def deregister(args):
            left[:] = [i for i in left if i["ImageId"] != arg(args, "--image-id")]
            return (0, "{}", "")
        fake = FakeAws({"ec2 describe-images": listing, "ec2 deregister-image": deregister,
                        "ec2 delete-snapshot": (0, "{}", "")})
        self.assertEqual([i["id"] for i in aws.delete_image("ami-1", runner=fake)], ["ami-2"])
        self.assertEqual([arg(c, "--snapshot-id") for c in fake.called("ec2 delete-snapshot")], ["snap-1", "snap-2"])

    def test_refuses_to_delete_an_image_that_is_not_the_projects(self):
        fake = FakeAws({"ec2 describe-images": describe_images(image("ami-2"))})
        with self.assertRaises(aws.AwsError):
            aws.delete_image("ami-amazon", runner=fake)
        self.assertEqual(fake.called("ec2 deregister-image"), [])

    def test_a_launch_from_the_own_image_uses_the_newest_available_one(self):
        fake = FakeAws(dict(CLEAN, **{
            "ec2 describe-images": describe_images(image("ami-old", "2026-12-01T00:00:00.000Z"),
                                                   image("ami-pending", "2026-12-14T00:00:00.000Z", state="pending"),
                                                   image("ami-new", "2026-12-13T00:00:00.000Z")),
            "ec2 run-instances": TestLaunch.launched(None, None)}))
        aws.launch("g6.xlarge", RUN, own_image=True, runner=fake)
        [call] = fake.called("ec2 run-instances")
        self.assertEqual(arg(call, "--image-id"), "ami-new")
        self.assertIn("shutdown -h +180", arg(call, "--user-data"))         # still ends itself

    def test_a_launch_from_the_own_image_is_refused_when_there_is_none_or_the_machine_is_not_a_gpu(self):
        fake = FakeAws(dict(CLEAN, **{"ec2 describe-images": describe_images()}))
        with self.assertRaises(aws.AwsError):
            aws.launch("g6.xlarge", RUN, own_image=True, runner=fake)
        with self.assertRaises(aws.AwsError):
            aws.launch("c8g.4xlarge", RUN, own_image=True, runner=fake)
        self.assertEqual(fake.called("ec2 run-instances"), [])

    def test_a_plain_launch_still_uses_the_public_image(self):
        self.assertTrue(arg(aws.run_instances_args("g6.xlarge", RUN, SG), "--image-id").startswith("resolve:ssm:"))


class TestImagePolicy(unittest.TestCase):
    """infra/aws/image-policy.json grants only what the image commands call, on tagged resources."""

    def setUp(self):
        self.statements = json.loads((REPO / "infra/aws/image-policy.json").read_text())["Statement"]

    def actions(self):
        return sorted({a for s in self.statements for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])})

    def test_grants_exactly_the_actions_the_image_commands_need(self):
        self.assertEqual(self.actions(), ["ec2:CreateImage", "ec2:CreateTags", "ec2:DeleteSnapshot",
                                          "ec2:DeregisterImage", "ec2:RunInstances"])

    def test_every_statement_is_allow_in_us_east_1_and_names_the_project_tag_or_tags_only_at_creation(self):
        for s in self.statements:
            with self.subTest(sid=s["Sid"]):
                self.assertEqual(s["Effect"], "Allow")
                for r in ([s["Resource"]] if isinstance(s["Resource"], str) else s["Resource"]):
                    self.assertTrue(r.startswith("arn:aws:ec2:us-east-1:"), r)
                cond = json.dumps(s.get("Condition", {}))
                self.assertTrue('Tag/Project": "mcfrs"' in cond or '"ec2:CreateAction": "CreateImage"' in cond, cond)



class TestTrainingRunName(unittest.TestCase):
    def test_a_training_run_gets_the_training_workload(self):
        # ADR 0009 decision 7: tags Workload=training, Run=mcfrs-asr-<n>.
        self.assertEqual(aws.workload("mcfrs-asr-1"), "training")
        self.assertEqual(aws.workload("mcfrs-asr-12"), "training")
        self.assertEqual(aws.workload("mcfrs-asr-label-3"), "labeling")

    def test_other_names_are_still_refused(self):
        for run in ("mcfrs-asr-", "mcfrs-asr-train", "mcfrs-asr-1x", "train-1"):
            with self.assertRaises(ValueError):
                aws.workload(run)

if __name__ == "__main__":
    unittest.main()
