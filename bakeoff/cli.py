"""python3 -m bakeoff {select,run,refs,label,report,archive,dataset}: the ADR 0001 bake-off, and the
ADR 0009 archive and dataset build. Usage: bakeoff/README.md."""
import argparse
import os
import pathlib
import sys

from bakeoff import archive, corpus, dataset, engines, fields, label_page, labels, refs_page, report, status

DEFAULT_CORPUS = "corpus"     # gitignored in this repo
# Shift days `select` keeps out of every corpus (ADR 0015 action 19); dataset.load_sealed reads it.
SEALED_DAYS = pathlib.Path(__file__).resolve().parents[1] / "config" / "sealed-days.json"


def _talkgroups(s):
    try:
        return {int(x) for x in s.split(",") if x.strip()}
    except ValueError:
        raise argparse.ArgumentTypeError("talkgroup IDs are integers, not %r" % s) from None


def _seconds(s):
    v = float(s)
    if v < 0:
        raise argparse.ArgumentTypeError("must be 0 or more, not %s" % s)
    return v


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="python3 -m bakeoff", description=__doc__.split(":")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("select", help="pick clips from a copy of the recorder's spool into the corpus")
    s.add_argument("src", help="a copy of the spool, or one UTC day folder from it")
    s.add_argument("--tg", type=_talkgroups, action="append", required=True,
                   help="talkgroup ID(s) to keep, repeatable or comma-separated "
                        "(IDs: mcfrs-scanner/config/mcfrs.tsv)")
    s.add_argument("--min-s", type=_seconds, help="drop clips shorter than this")
    s.add_argument("--max-s", type=_seconds, help="drop clips longer than this")
    s.add_argument("--sealed", help="a file of shift days whose calls stay out of the corpus, held out and "
                                    "not to be used yet (default: the repo's %s, if it is there)" % SEALED_DAYS.name)
    s.add_argument("--corpus", default=DEFAULT_CORPUS, help="corpus directory (default: %(default)s)")

    r = sub.add_parser("run", help="run engines from a config over every clip in the manifest")
    r.add_argument("--config", required=True, help="engine config JSON (see bakeoff/engines.example.json)")
    r.add_argument("--engine", action="append", help="run only this engine (repeatable)")
    r.add_argument("--resume", action="store_true",
                   help="keep the clips an earlier run finished; transcribe only the rest")
    r.add_argument("--corpus", default=DEFAULT_CORPUS, help="corpus directory (default: %(default)s)")

    t = sub.add_parser("refs", help="serve a page on loopback to play each clip and type its reference")
    t.add_argument("--port", type=int, default=refs_page.DEFAULT_PORT,
                   help="port on 127.0.0.1 (default: %(default)s; ~/code/CLAUDE.md lists the box's ports)")
    t.add_argument("--corpus", default=DEFAULT_CORPUS, help="corpus directory (default: %(default)s)")

    lb = sub.add_parser("label", help="serve the correction page on loopback: edit the best guess, "
                                       "save gold label records (ADR 0009)")
    lb.add_argument("--port", type=int, default=label_page.DEFAULT_PORT,
                    help="port on 127.0.0.1 (default: %(default)s; ~/code/CLAUDE.md lists the box's ports)")
    lb.add_argument("--by", default="frank", help="the labeler named in every gold record (default: %(default)s)")
    lb.add_argument("--splits", help="a splits file (as for `dataset`); its test and dev shift days "
                                     "are served first")
    lb.add_argument("--first", help="a file of clip IDs, one per line, served before everything else in "
                                    "its order; a missing file means none")
    lb.add_argument("--review", help="a file of saved calls to check again, each with a note "
                                     "(bakeoff/label_page.py); a missing file means none")
    lb.add_argument("--hints", help="a check's notes on drafts, shown beside them (mcfrs_transcribe/street_check.py); "
                                    "a missing file means none")
    lb.add_argument("--corpus", default=DEFAULT_CORPUS, help="corpus directory (default: %(default)s)")

    v = sub.add_parser("archive", help="copy talkgroups out of the recorder's spool before its "
                                        "prune, keeping what is already archived (ADR 0009)")
    v.add_argument("spool", help="the recorder's spool (per-UTC-day folders)")
    v.add_argument("dest", help="the archive for these talkgroups, e.g. corpus/archive/7A2")
    v.add_argument("--tg", type=_talkgroups, action="append", required=True,
                   help="talkgroup ID(s) to keep, repeatable or comma-separated "
                        "(IDs: mcfrs-scanner/config/mcfrs.tsv)")
    v.add_argument("--until", metavar="YYYY-MM-DD",
                   help="when collecting ends: copy only shift days before this date")

    d = sub.add_parser("dataset", help="write the Qwen JSONL and NeMo manifests from the label "
                                        "records, split by shift day (ADR 0009)")
    d.add_argument("--splits", required=True, help='JSON: {"test": [shift days], "dev": [shift days]}')
    d.add_argument("--out", required=True, help="a new folder for this build, e.g. corpus/datasets/v1")
    d.add_argument("--audio-prefix", default="", help="put before every audio path (default: paths "
                                                      "relative to the corpus)")
    d.add_argument("--max-train-seconds", type=float, default=dataset.MAX_TRAIN_SECONDS,
                   help="longer calls are left out of training (default: %(default)s)")
    d.add_argument("--gold-repeat", type=int, default=1,
                   help="write each gold training line this many times (default: %(default)s)")
    d.add_argument("--no-silver", action="store_true", help="train on gold only")
    d.add_argument("--no-gold", action="store_true",
                   help="train on silver only: the gold stays out of training and nowhere else (ADR 0017)")
    d.add_argument("--sealed", help="the file of sealed shift days, which may have no clips (default: as for select)")
    d.add_argument("--failed-drafts", action="store_true",
                   help="also train on silver whose checks failed, on training days only, never one with the "
                        "guide's marker or marked unsure (ADR 0015 section 4, arm L2)")
    d.add_argument("--short-empties", action="store_true",
                   help="keep the training calls under %d s without speech, which a build leaves out "
                        "(ADR 0015 action 6)" % dataset.SHORT_SECONDS)
    d.add_argument("--train-share", type=float, default=1, help="keep this share of the training calls, above 0 "
                                                                "and at most 1 (default: all)")
    d.add_argument("--share-draw", type=int, default=1, help="which draw of them (default: %(default)s)")
    d.add_argument("--fold-day", help="one fold of leave-one-day-out: hold out this shift day as dev, in place of "
                                      "the splits file's dev days, which then train; its test days stay held out")
    d.add_argument("--corpus", default=DEFAULT_CORPUS, help="corpus directory (default: %(default)s)")

    st = sub.add_parser("status", help="where the label corpus stands, read from the files now: labels by "
                                       "shift day, the archive, builds, runs, the last backup")
    st.add_argument("--splits", required=True, help="the splits file, for each day's role")
    st.add_argument("--archive", help="the archive folder of one talkgroup, e.g. corpus/archive/7A2")
    st.add_argument("--corpus", default=DEFAULT_CORPUS, help="corpus directory (default: %(default)s)")

    p = sub.add_parser("report", help="score every run and write report.md into the corpus")
    p.add_argument("--corpus", default=DEFAULT_CORPUS, help="corpus directory (default: %(default)s)")
    return ap.parse_args(argv)


def _err(msg):
    sys.stderr.write("bakeoff: %s\n" % msg)
    return 2


def _sealed(a):
    """The sealed shift days: the file named, else the repo's own if it is there."""
    if a.sealed:
        return dataset.load_sealed(a.sealed)
    return dataset.load_sealed(SEALED_DAYS) if SEALED_DAYS.is_file() else []


def cmd_select(a):
    tgs = set().union(*a.tg)
    result = corpus.select(a.src, a.corpus, tgs, a.min_s, a.max_s, sealed=_sealed(a))
    skipped = ", ".join("%s %d" % kv for kv in sorted(result.skipped.items())) or "none"
    print("selected %d clips into %s; skipped: %s" % (len(result.selected), a.corpus, skipped))
    print("reference transcripts to type: %s/refs/<clip>.txt (empty ones only)" % a.corpus)
    return 0


def cmd_run(a):
    corpus.check_private(a.corpus)
    clips = corpus.load_manifest(a.corpus)
    chosen = engines.load_config(a.config)
    if a.engine:
        unknown = set(a.engine) - {e.name for e in chosen}
        if unknown:
            return _err("no engine named %s in %s" % (", ".join(sorted(unknown)), a.config))
        chosen = [e for e in chosen if e.name in a.engine]
    rc = 0
    for e in chosen:
        res = engines.run_engine(e, a.corpus, clips, progress=print, resume=a.resume)
        counts = {}
        for c in res["clips"]:
            counts[c["status"]] = counts.get(c["status"], 0) + 1
        others = ", ".join("%s %d" % kv for kv in sorted(counts.items()) if kv[0] != "ok")
        print("%s: ok %d of %d%s" % (e.name, counts.get("ok", 0), len(clips), "; " + others if others else ""))
        if clips and not counts.get("ok"):
            rc = 1                       # an engine that transcribed nothing is not a result
    return rc


def cmd_refs(a):
    corpus.check_private(a.corpus)
    try:
        server = refs_page.make_server(a.corpus, a.port)
    except OSError as e:
        return _err("cannot listen on 127.0.0.1:%d: %s" % (a.port, e))
    port = server.server_address[1]
    print("reference page: http://127.0.0.1:%d/ (loopback only; from another machine: "
          "ssh -N -L %d:127.0.0.1:%d <this host>). Ctrl-C stops." % (port, port, port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def cmd_label(a):
    corpus.check_private(a.corpus)
    try:
        server = label_page.make_server(a.corpus, a.port, a.by, a.splits, a.first, a.review, a.hints)
    except OSError as e:
        return _err("cannot listen on 127.0.0.1:%d: %s" % (a.port, e))
    port = server.server_address[1]
    print("correction page: http://127.0.0.1:%d/ (loopback only; from another machine: "
          "ssh -N -L %d:127.0.0.1:%d <this host>). Ctrl-C stops." % (port, port, port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def cmd_archive(a):
    result = archive.archive(a.spool, a.dest, set().union(*a.tg), until=a.until)
    c = result.counts
    left = ", ".join("%s %d" % (k, c[k]) for k in (archive.TALKGROUP, archive.AFTER_STOP, archive.NOT_READY,
                                                     archive.NO_WAV, archive.BAD_SIDECAR) if c[k])
    print("archived %d new transmissions into %s; already archived %d; left: %s"
          % (c[archive.COPIED], a.dest, c[archive.ALREADY], left or "none"))
    return 0


def cmd_dataset(a):
    splits = dataset.load_splits(a.splits)
    if a.fold_day:
        if a.fold_day in splits["test"]:
            raise dataset.DatasetError("%s is a test day: a fold never scores or trains on one" % a.fold_day)
        splits = dataset.load_splits_value({"test": splits["test"], "dev": [a.fold_day]})
    stats = dataset.build(a.corpus, splits, a.out, a.audio_prefix,
                          max_train_seconds=a.max_train_seconds, gold_repeat=a.gold_repeat, failed_drafts=a.failed_drafts,
                          silver=not a.no_silver, gold=not a.no_gold, train_share=a.train_share, share_draw=a.share_draw,
                          short_empties=a.short_empties, sealed=_sealed(a))
    for split in dataset.SPLITS:
        s = stats["splits"][split]
        print("%s %d clips, %d lines, %.2f h" % (split, s["clips"], s["lines"], s["seconds"] / 3600))
    print("to score: dev %d, test %d" % (stats["splits"]["dev"]["calls_to_score"],
                                         stats["splits"]["test"]["calls_to_score"]))
    left = ", ".join("%s %d" % kv for kv in sorted(stats["excluded"].items())) or "none"
    print("left out: %s" % left)
    print("training texts also in test: %d" % stats["train_texts_also_in_test"])
    print("training texts also in dev: %d" % stats["train_texts_also_in_dev"])
    print("wrote %s" % a.out)
    return 0


def cmd_status(a):
    print(status.render(status.report(a.corpus, dataset.load_splits(a.splits), a.archive)), end="")
    return 0


def cmd_report(a):
    corpus.check_private(a.corpus)
    print("wrote %s" % report.write(a.corpus))
    return 0


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv)
    # Everything a command creates holds or derives from real calls: folders 0750, files
    # 0640, like the recorder's spool (mcfrs-scanner ADR 0004 decision 5).
    old_umask = os.umask(0o027)
    try:
        return {"select": cmd_select, "run": cmd_run, "refs": cmd_refs, "report": cmd_report,
                "archive": cmd_archive, "dataset": cmd_dataset, "status": cmd_status, "label": cmd_label}[a.cmd](a)
    except (corpus.SelectionError, corpus.PrivacyError, engines.ConfigError, fields.FieldsError,
            archive.ArchiveError, dataset.DatasetError, labels.LabelError) as e:
        return _err(str(e))
    finally:
        os.umask(old_umask)
