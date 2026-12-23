"""Shadow transcription: the fine-tuned checkpoint transcribes calls inside a labeling
session, and what it writes is kept beside the engines' transcripts
(docs/production-roadmap-2026-12-22.md, sections 1 and 11).

The daily merge never reads its transcripts (Frank, 2026-12-23): a draft is merged from the
three engines ADR 0009 names, so that a label is not partly the output of the model later
trained and scored on it. The one use of them in a label is the second merge of a draft that
has not passed its checks (the roadmap's section 4, `corpus_merge --fine-tuned`), which records
that route with the label.

Two commands.

`manifest`, on the Pi, after `select` and before the session: writes the manifest of the
calls the checkpoint is to transcribe. One pass over the whole corpus would take hours, and
most of it would tell nothing, so the rule is:

- **a test day: never.** The test days stay closed until a frozen model is read on them.
- **a dev day:** the calls that have no label yet, which are the new ones.
- **a training day:** the calls that have no label yet, and the calls whose label in force is
  a machine draft that has not passed its checks, which a second merge may be made for.

    python3 -m bakeoff.shadow manifest --corpus corpus/label --splits config/splits.json \
        --out corpus/label/shadow.manifest.json

It prints counts and hours, never a transcript, and exits 1 without writing when no call is
left to transcribe. `infra/aws/run-job.sh --checkpoint` takes the file from there.

`record`, on the instance, before the checkpoint serves: writes `checkpoint.json` into the
run folder, with where the checkpoint came from and the size and SHA-256 of each of its
files. A run folder is resumed day after day, so a folder that already has the record of
other weights is refused: transcripts of two models never mix under one name.

    python3 -m bakeoff.shadow record --checkpoint ~/kept/NAME --source s3://... --run <run folder>
"""
import argparse
import collections
import hashlib
import json
import pathlib
import sys

from bakeoff import corpus, dataset, labels

RECORD = "checkpoint.json"
RECORD_FORMAT = 1
NEW, DRAFT = "new", "draft"                              # why a call is in the manifest
TEST_DAY, DEV_DRAFT, LABELED = "test day", "dev day, labeled", "labeled"      # why it is not


def reason(role, label):
    """Why a call is transcribed (NEW, DRAFT) or left out, from its shift day's role
    ("test", "dev" or "train") and its label in force (None when it has none)."""
    if role == "test":
        return TEST_DAY
    if label is None:
        return NEW
    if role == "dev":
        return DEV_DRAFT
    if label.get("tier") == "silver" and label.get("checks") is False:
        return DRAFT
    return LABELED


def choose(clips, splits, label_in_force):
    """(the clips to transcribe, in the manifest's order; calls by reason; seconds by reason)."""
    role_of = {day: role for role in ("test", "dev") for day in splits[role]}
    chosen, calls, seconds = [], collections.Counter(), collections.defaultdict(float)
    for clip in clips:
        why = reason(role_of.get(dataset.shift_day(clip["start"]), "train"), label_in_force(clip["id"]))
        calls[why] += 1
        seconds[why] += float(clip.get("duration_s") or 0)
        if why in (NEW, DRAFT):
            chosen.append(clip)
    return chosen, calls, seconds


def write_manifest(corpus_dir, splits_path, out):
    """Write the manifest; (calls by reason, seconds by reason). Nothing is written when no
    call is chosen."""
    corpus_dir = pathlib.Path(corpus_dir)
    clips = corpus.load_manifest(corpus_dir)
    splits = dataset.load_splits(splits_path)
    chosen, calls, seconds = choose(clips, splits, lambda cid: labels.current(corpus_dir, cid))
    if chosen:
        whole = json.loads((corpus_dir / corpus.MANIFEST).read_text())
        out = pathlib.Path(out)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps({**whole, "clips": chosen}, indent=1) + "\n")
        tmp.replace(out)
    return calls, seconds


def files_of(checkpoint):
    """{path under the folder: {"bytes", "sha256"}} for every file of a checkpoint."""
    checkpoint = pathlib.Path(checkpoint)
    out = {}
    for path in sorted(p for p in checkpoint.rglob("*") if p.is_file()):
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        out[path.relative_to(checkpoint).as_posix()] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    return out


def _manifest(a):
    try:
        calls, seconds = write_manifest(a.corpus, a.splits, a.out)
    except (corpus.SelectionError, dataset.DatasetError, labels.LabelError, OSError) as e:
        print("shadow manifest: %s" % e, file=sys.stderr)
        return 2
    n = calls[NEW] + calls[DRAFT]
    left = "left out: test days %d, dev days with a label %d, labeled %d" % (
        calls[TEST_DAY], calls[DEV_DRAFT], calls[LABELED])
    if not n:
        print("shadow manifest: no call to transcribe, nothing written (%s)" % left, file=sys.stderr)
        return 1
    print("shadow manifest: %d calls, %.2f hours (new %d, drafts that have not passed their checks %d); %s"
          % (n, (seconds[NEW] + seconds[DRAFT]) / 3600, calls[NEW], calls[DRAFT], left))
    return 0


def _record(a):
    try:
        files = files_of(a.checkpoint)
    except OSError as e:
        print("shadow record: %s" % e, file=sys.stderr)
        return 1
    if not files:
        print("shadow record: no file in %s" % a.checkpoint, file=sys.stderr)
        return 1
    path = pathlib.Path(a.run) / RECORD
    try:
        earlier = json.loads(path.read_text())
    except FileNotFoundError:
        earlier = None
    except ValueError:
        print("shadow record: %s is not valid JSON; repair or remove it by hand" % path, file=sys.stderr)
        return 1
    if earlier is not None:
        if earlier.get("files") == files:
            return 0
        print("shadow record: %s holds the transcripts of another checkpoint (%s); give this one "
              "another name" % (path.parent, earlier.get("source")), file=sys.stderr)
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": RECORD_FORMAT, "source": a.source, "files": files}, indent=1) + "\n")
    print("shadow record: %d files, %d bytes" % (len(files), sum(f["bytes"] for f in files.values())))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("manifest", help="the calls the checkpoint is to transcribe, as a manifest")
    m.add_argument("--corpus", required=True, type=pathlib.Path, help="the labeling corpus, e.g. corpus/label")
    m.add_argument("--splits", required=True, type=pathlib.Path, help="config/splits.json")
    m.add_argument("--out", required=True, type=pathlib.Path, help="the manifest to write")
    m.set_defaults(command_fn=_manifest)
    r = sub.add_parser("record", help="which checkpoint writes a run folder")
    r.add_argument("--checkpoint", required=True, type=pathlib.Path, help="the checkpoint's folder")
    r.add_argument("--source", required=True, help="where it came from, e.g. its S3 address")
    r.add_argument("--run", required=True, type=pathlib.Path, help="the run folder its transcripts go to")
    r.set_defaults(command_fn=_record)
    a = p.parse_args(argv)
    return a.command_fn(a)


if __name__ == "__main__":
    sys.exit(main())
