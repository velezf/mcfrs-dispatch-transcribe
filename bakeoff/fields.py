"""Field scoring after matching (ADR 0001 Decision 3; ADR 0005 Consequences).

Matching runs on the reference transcript and on each engine's transcript and writes
one JSON per transcript, `<clip>.fields.json` beside `<clip>.txt`. The reference's
fields are the truth for the bake-off. Shape (bakeoff/README.md, "Matched fields"):

    {"units":     [{"matched": bool, "value": str | null}, ...],
     "call_type": null | {"matched": bool, "value": str | null},
     "address":   null | {"matched": bool, "value": str | null}}

null means the transcript does not contain that field; {"matched": false} means it does
but matching could not snap it to the closed list. Extra keys are ignored.
"""
import json
from dataclasses import dataclass

CORRECT, WRONG, MISSING, NA, UNSCORED = "correct", "wrong", "missing", "n/a", "unscored"
SCALARS = ("call_type", "address")
OUTCOMES = (CORRECT, WRONG, MISSING, NA, UNSCORED)


class FieldsError(Exception):
    """A matched-fields file does not have the agreed shape."""


@dataclass
class ClipFields:
    units_tp: int = 0                # matched reference units the engine also matched
    units_fn: int = 0                # matched reference units the engine missed
    units_fp: int = 0                # engine units the reference does not have
    units_ref_unmatched: int = 0     # reference units matching could not snap (excluded)
    units_exact: object = None       # same unit set; None when neither side has a unit
    call_type: str = NA
    address: str = NA


def _check_field(obj, where):
    if not isinstance(obj, dict) or not isinstance(obj.get("matched"), bool):
        raise FieldsError('%s: expected {"matched": bool, "value": ...}, got %r' % (where, obj))
    if obj["matched"] and not (isinstance(obj.get("value"), str) and obj["value"].strip()):
        raise FieldsError("%s: matched without a value" % where)


def load_fields(path):
    """The matched-fields document at `path`, or None if there is no such file."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    try:
        d = json.loads(text)
    except ValueError as e:
        raise FieldsError("%s: not valid JSON: %s" % (path, e)) from None
    if not isinstance(d, dict):
        raise FieldsError("%s: expected an object" % path)
    for key in ("units",) + SCALARS:
        if key not in d:
            raise FieldsError("%s: key %r missing" % (path, key))
    if not isinstance(d["units"], list):
        raise FieldsError("%s: units must be a list" % path)
    for n, u in enumerate(d["units"]):
        _check_field(u, "%s: units[%d]" % (path, n))
    for key in SCALARS:
        if d[key] is not None:
            _check_field(d[key], "%s: %s" % (path, key))
    return d


def _key(value):
    return value.strip().casefold()


def _matched(field):
    return _key(field["value"]) if field and field["matched"] else None


def _scalar(ref_field, hyp_field):
    hyp = _matched(hyp_field)
    if ref_field is None:
        return NA if hyp is None else WRONG          # a claimed field the reference lacks
    if not ref_field["matched"]:
        return UNSCORED                              # matching failed on the reference itself
    if hyp is None:
        return MISSING
    return CORRECT if hyp == _matched(ref_field) else WRONG


def score_clip(ref, hyp):
    """Score one clip. ref: the reference's fields; hyp: the engine's, or None if absent."""
    hyp = hyp or {"units": [], "call_type": None, "address": None}
    r = {_key(u["value"]) for u in ref["units"] if u["matched"]}
    h = {_key(u["value"]) for u in hyp["units"] if u["matched"]}
    return ClipFields(
        units_tp=len(r & h), units_fn=len(r - h), units_fp=len(h - r),
        units_ref_unmatched=sum(1 for u in ref["units"] if not u["matched"]),
        units_exact=(r == h) if (r or h) else None,
        call_type=_scalar(ref["call_type"], hyp["call_type"]),
        address=_scalar(ref["address"], hyp["address"]),
    )


def _ratio(num, den):
    return num / den if den else None


def aggregate(scores):
    """Corpus totals: units micro precision/recall and exact sets; accuracy per scalar field.

    Accuracy = correct / (correct + wrong + missing); n/a and unscored clips are left out.
    """
    out = {"clips": len(scores)}
    tp = sum(s.units_tp for s in scores)
    fn = sum(s.units_fn for s in scores)
    fp = sum(s.units_fp for s in scores)
    judged = [s.units_exact for s in scores if s.units_exact is not None]
    out["units"] = {"tp": tp, "fn": fn, "fp": fp,
                    "ref_unmatched": sum(s.units_ref_unmatched for s in scores),
                    "recall": _ratio(tp, tp + fn), "precision": _ratio(tp, tp + fp),
                    "exact": sum(judged), "exact_of": len(judged)}
    for key in SCALARS:
        counts = {o: sum(1 for s in scores if getattr(s, key) == o) for o in OUTCOMES}
        counts["accuracy"] = _ratio(counts[CORRECT], counts[CORRECT] + counts[WRONG] + counts[MISSING])
        out[key] = counts
    return out
