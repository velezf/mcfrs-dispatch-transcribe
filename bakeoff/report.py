"""The bake-off report, written into the corpus directory (never into the repo).

Per engine: field accuracy after matching (units, call type, address), corpus WER,
wall time per clip (median, p90), real-time factor and peak RSS. What decides is field
accuracy that keeps up with dispatch volume; raw WER does not decide (ADR 0001,
Decision 3 and 4).
"""
import json
import pathlib
import statistics

from bakeoff import corpus, fields, wer

STATUSES = ("ok", "failed", "timeout", "error")     # as run_engine records them
NOT_RUN = "not_run"                                  # in the manifest, absent from results.json


def _p90(values):
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=10, method="inclusive")[-1]


def _read_text(path):
    try:
        return path.read_text()
    except FileNotFoundError:
        return None


def build(corpus_dir):
    """Everything the report shows, as a dict (see render())."""
    corpus_dir = pathlib.Path(corpus_dir)
    clips = corpus.load_manifest(corpus_dir)
    refs, ref_fields, drafted_by = {}, {}, {}
    for c in clips:
        record = corpus.draft_record(corpus_dir, c["id"])
        if record and record["engine"]:
            drafted_by[c["id"]] = record["engine"]
        text = (_read_text(corpus_dir / "refs" / (c["id"] + ".txt")) or "").strip()
        if text:
            refs[c["id"]] = text
        f = fields.load_fields(corpus_dir / "refs" / (c["id"] + ".fields.json"))
        if f is not None:
            ref_fields[c["id"]] = f
    unmatched = {"units": sum(1 for f in ref_fields.values() for u in f["units"] if not u["matched"])}
    for key in fields.SCALARS:
        unmatched[key] = sum(1 for f in ref_fields.values() if f[key] is not None and not f[key]["matched"])
    rep = {
        "clips": len(clips),
        "audio_s": sum(c["duration_s"] for c in clips),
        "references_filled": len(refs),
        "reference_fields": len(ref_fields),
        "reference_unmatched": unmatched,
        "drafts": {e: sum(1 for d in drafted_by.values() if d == e) for e in sorted(set(drafted_by.values()))},
        "engines": [],
    }
    runs = corpus_dir / "runs"
    names = sorted(p.parent.name for p in runs.glob("*/results.json")) if runs.is_dir() else []
    for name in names:
        rep["engines"].append(_engine(corpus_dir, name, clips, refs, ref_fields, drafted_by))
    return rep


def _engine(corpus_dir, name, clips, refs, ref_fields, drafted_by):
    run_dir = corpus_dir / "runs" / name
    results = json.loads((run_dir / "results.json").read_text())
    by_id = {r["id"]: r for r in results.get("clips", [])}
    counts = dict.fromkeys(STATUSES + (NOT_RUN,), 0)
    edits, scores, per_clip, ok_walls = [], [], [], []
    ok_audio, peak, field_files = 0.0, None, 0
    for c in clips:
        cid, dur = c["id"], c["duration_s"]
        r = by_id.get(cid)
        status = r["status"] if r else NOT_RUN
        counts[status] = counts.get(status, 0) + 1
        own = drafted_by.get(cid) == name       # its draft shaped the reference: not scored here
        row = {"id": cid, "duration_s": dur, "status": status, "wall_s": None, "rtf": None,
               "wer": None, "units": None, "call_type": None, "address": None, "own_draft": own}
        if status == "ok":
            row["wall_s"] = r["wall_s"]
            row["rtf"] = r["wall_s"] / dur if dur else None
            ok_walls.append(r["wall_s"])
            ok_audio += dur
            if r.get("peak_rss_bytes") is not None:
                peak = max(peak or 0, r["peak_rss_bytes"])
        # A clip that failed, timed out or never ran has no transcript: it scores as empty.
        hyp = (_read_text(run_dir / (cid + ".txt")) or "") if status == "ok" else ""
        if cid in refs and not own:
            e = wer.score_text(refs[cid], hyp)
            edits.append(e)
            row["wer"] = e.wer
        hyp_fields = fields.load_fields(run_dir / (cid + ".fields.json")) if status == "ok" else None
        if hyp_fields is not None:
            field_files += 1
        if cid in ref_fields and not own:
            s = fields.score_clip(ref_fields[cid], hyp_fields)
            scores.append(s)
            row["units"] = "%d/%d/%d" % (s.units_tp, s.units_fn, s.units_fp)
            row["call_type"], row["address"] = s.call_type, s.address
        per_clip.append(row)
    return {
        "name": name,
        "platform": results.get("platform", {}),
        **counts,
        "wer": wer.corpus_wer(edits),
        "wer_clips": len(edits),
        "own_drafts": sum(1 for d in drafted_by.values() if d == name),
        "field_files": field_files,
        "fields": fields.aggregate(scores) if field_files and scores else None,
        "wall_median_s": statistics.median(ok_walls) if ok_walls else None,
        "wall_p90_s": _p90(ok_walls) if ok_walls else None,
        "rtf": sum(ok_walls) / ok_audio if ok_audio else None,
        "peak_rss_bytes": peak,
        "per_clip": per_clip,
    }


# ------------------------------------------------------------------ render ----

DASH = "–"
SUMMARY_HEADER = ["Engine", "ok / failed / timeout / error / not run", "Units recall", "Units precision",
                  "Units exact set", "Call type", "Address", "WER", "Wall median s", "Wall p90 s", "RTF",
                  "Peak RSS MiB"]
CLIP_HEADER = ["Clip", "Duration s", "Status", "Wall s", "RTF", "WER", "Units tp/fn/fp", "Call type",
               "Address"]


def _row(cells):
    return "| " + " | ".join(cells) + " |"


def _pct(x):
    return DASH if x is None else "%.1f %%" % (100 * x)


def _num(x, fmt="%.2f"):
    return DASH if x is None else fmt % x


def _frac(num, den):
    return DASH if not den else "%.1f %% (%d/%d)" % (100 * num / den, num, den)


def _scalar_cell(agg):
    judged = agg["correct"] + agg["wrong"] + agg["missing"]
    return _frac(agg["correct"], judged)


def render(rep):
    lines = [
        "# Speech-to-text bake-off report",
        "",
        ("Corpus: %d clips, %.1f min of audio. Reference transcripts filled: %d of %d. "
         "Reference matched-fields files: %d of %d."
         % (rep["clips"], rep["audio_s"] / 60, rep["references_filled"], rep["clips"],
            rep["reference_fields"], rep["clips"])),
        "",
        ("Fields are scored after matching, against the fields matched from the reference "
         "transcript. Raw WER (normalised, bakeoff/README.md) is reported but does not decide "
         "(docs/adr/0001-speech-to-text-engine.md, Decision 3). Wall time and peak RSS mean "
         "something only from apogee-gs with OP25 running. Failed, timed-out and not-run clips "
         "count as empty transcripts."),
        "",
    ]
    if rep["drafts"]:
        per = ", ".join("%s %d" % kv for kv in rep["drafts"].items())
        lines += [("References corrected from an engine's draft: %d (%s). Each engine is not scored "
                   "on the clips whose reference it drafted, since a correction leans toward the "
                   "draft's wording." % (sum(rep["drafts"].values()), per)), ""]
    if not rep["engines"]:
        lines += ["No engine runs found under runs/.", ""]
        return "\n".join(lines)
    lines += [
        "## Summary",
        "",
        _row(SUMMARY_HEADER),
        _row(["---"] * len(SUMMARY_HEADER)),
    ]
    for e in rep["engines"]:
        status = "%d / %d / %d / %d / %d" % (e["ok"], e["failed"], e["timeout"], e["error"], e["not_run"])
        f = e["fields"]
        if f is None:
            field_cells = ["not scored"] * 5
        else:
            u = f["units"]
            field_cells = [_frac(u["tp"], u["tp"] + u["fn"]), _frac(u["tp"], u["tp"] + u["fp"]),
                           _frac(u["exact"], u["exact_of"]), _scalar_cell(f["call_type"]),
                           _scalar_cell(f["address"])]
        rss = None if e["peak_rss_bytes"] is None else e["peak_rss_bytes"] / 2 ** 20
        lines.append(_row([e["name"], status, *field_cells, _pct(e["wer"]), _num(e["wall_median_s"]),
                           _num(e["wall_p90_s"]), _num(e["rtf"]), _num(rss, "%.0f")]))
    u = rep["reference_unmatched"]
    lines += [
        "",
        ("Units recall = matched reference units the engine also matched; precision = engine units "
         "that are in the reference; exact set = clips where the unit sets are equal (clips with no "
         "unit on either side left out). Call type and address: correct / (correct + wrong + "
         "missing); clips where the reference has no such field and the engine claims none, or "
         "where matching failed on the reference, are left out. RTF = total wall time / total audio "
         "of the ok clips."),
        "",
        ("Matching failures on the reference transcripts (excluded from scoring, a matching problem "
         "rather than a speech-to-text one): units %d, call type %d, address %d."
         % (u["units"], u["call_type"], u["address"])),
        "",
    ]
    for e in rep["engines"]:
        p = e["platform"]
        lines += [
            "## %s" % e["name"],
            "",
            "Measured on %s %s. Matched-fields files: %d. WER over %d clips with a reference%s."
            % (p.get("system", "?"), p.get("machine", "?"), e["field_files"], e["wer_clips"],
               " (its %d own drafts left out)" % e["own_drafts"] if e["own_drafts"] else ""),
            "",
            _row(CLIP_HEADER),
            _row(["---"] * len(CLIP_HEADER)),
        ]
        for r in e["per_clip"]:
            lines.append(_row([r["id"], "%.2f" % r["duration_s"], r["status"], _num(r["wall_s"]),
                               _num(r["rtf"]), "own draft" if r["own_draft"] else _pct(r["wer"]),
                               r["units"] or DASH,
                               r["call_type"] or DASH, r["address"] or DASH]))
        lines.append("")
    return "\n".join(lines)


def write(corpus_dir):
    """Build and render the report into <corpus>/report.md; return its path."""
    path = pathlib.Path(corpus_dir) / "report.md"
    path.write_text(render(build(corpus_dir)))
    return path
