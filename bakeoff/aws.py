"""AWS launcher for the bake-off machines (ADR 0007). Not implemented yet."""
IMAGES = {"gpu": "", "arm": ""}
MACHINES = {}


class AwsError(Exception):
    pass


def run_instances_args(machine_type, run, sg_id, dry_run=False):
    raise NotImplementedError


def sweep(runner=None):
    raise NotImplementedError


def launch(machine_type, run, dry_run=False, runner=None):
    raise NotImplementedError


def terminate(instance_id, runner=None):
    raise NotImplementedError


def set_ssh_address(address, runner=None):
    raise NotImplementedError
