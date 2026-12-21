#!/usr/bin/env python3
"""What an arm's checkpoints are, written down before any of them leaves the instance.

    python3 infra/aws/checkpoint_record.py ARM_FOLDER --out FILE

For every `checkpoint-N` under ARM_FOLDER, in step order: its step, its files with their sizes
and SHA-256 hashes, its size in all, the time its weights were written (UTC, this machine's
clock) and what its `trainer_state.json` says of the run so far (step, epoch, the trainer's
own count of operations). The file goes home with the arm's results, so a checkpoint that is
later fetched from the bucket can be held to it (ADR 0017: checkpoints kept for learning
curves read afterwards). It prints counts only. Standard library only.

Exit 1, with nothing written, when the folder holds no checkpoint or FILE is there already.
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import re
import sys

WEIGHTS = "model.safetensors"
STATE_KEYS = ("global_step", "max_steps", "epoch", "total_flos")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record(folder):
    """One checkpoint's entry."""
    files = {}
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        files[path.relative_to(folder).as_posix()] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    weights = folder / WEIGHTS
    written = max((p.stat().st_mtime for p in folder.rglob("*") if p.is_file()), default=None) if not weights.is_file() \
        else weights.stat().st_mtime
    out = {"step": int(folder.name.rsplit("-", 1)[1]), "bytes": sum(f["bytes"] for f in files.values()), "files": files,
           "written": None if written is None else
           datetime.datetime.fromtimestamp(written, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    try:
        state = json.loads((folder / "trainer_state.json").read_text())
        out["trainer_state"] = {k: state.get(k) for k in STATE_KEYS}
    except (OSError, ValueError):
        out["trainer_state"] = None
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("folder")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = pathlib.Path(a.out)
    folders = sorted((d for d in pathlib.Path(a.folder).expanduser().glob("checkpoint-*")
                      if d.is_dir() and re.fullmatch(r"checkpoint-\d+", d.name)), key=lambda d: int(d.name.rsplit("-", 1)[1]))
    if not folders:
        print("checkpoint_record: no checkpoint under %s" % a.folder, file=sys.stderr)
        return 1
    if out.exists():
        print("checkpoint_record: %s is already there" % out, file=sys.stderr)
        return 1
    made = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries = [record(d) for d in folders]
    out.write_text(json.dumps({"format": 1, "made": made, "checkpoints": entries}, indent=1) + "\n")
    print("recorded %d checkpoints, %d files, %d bytes" % (len(entries), sum(len(e["files"]) for e in entries),
                                                           sum(e["bytes"] for e in entries)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
