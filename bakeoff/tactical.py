"""Which dispatches send units to a tactical talkgroup, so their calls can be joined with
the tactical recordings kept in `corpus/archive/` (ADR 0009, "As built").

`flag(label)` is the one answer to ask for. A person's answer, the `tactical` field the
correction page saves, wins; a label without one is read by rule:

- units told to operate on 7 Alpha 3 or above (7 Alpha 1 is where everyday calls go, and
  7 Alpha 2 is dispatch itself), or to "respond and operate" with the talkgroup lost; or
- a building on fire with such a talkgroup named. The talkgroup alone is not enough:
  ambulance calls are heard with it too; or
- a run of three or more companies ("Engine companies 91, 92, 93"), which only a large
  response gets, for when the talkgroup was cut off or sits in another transmission.

Nothing is written by the rule, so a better rule needs no change to any label record. It
was written against the calls of 2026-12-01 to 2026-12-14, few of them corrected by ear.
"""
import re

from bakeoff import labels

FIELD = labels.TACTICAL
_OPERATE = re.compile(r"\boperat\w*\b[^.]{0,12}?\b7 ?(?:Alpha|A) ?([3-9])\b(?! ?\d)", re.IGNORECASE)
_RESPOND_OPERATE = re.compile(r"\brespond and operate\b(?!\W+(?:on )?\d ?(?:Alpha|A) ?\d)", re.IGNORECASE)
_TALKGROUP = re.compile(r"\b7 ?(?:Alpha|A) ?[3-9]\b(?! ?\d)", re.IGNORECASE)
_BUILDING_FIRE = re.compile(r"\b(?:house|building|structure|apartment|townhouse|high.?rise) fire\b", re.IGNORECASE)
_ITEM = r"(?:\d+|\[\?\])"
_COMPANIES = re.compile(r"\bcompan(?:y|ies),? (%s(?:(?:, and |, | and | )%s)+)" % (_ITEM, _ITEM), re.IGNORECASE)
MIN_COMPANIES = 3


def named_in(text):
    """Whether the text reads as a dispatch that sends units to a tactical talkgroup."""
    if _OPERATE.search(text) or _RESPOND_OPERATE.search(text):
        return True
    if _BUILDING_FIRE.search(text) and _TALKGROUP.search(text):
        return True
    return any(len(re.findall(r"\d+", run)) >= MIN_COMPANIES for run in _COMPANIES.findall(text))


def flag(label):
    """Whether a label record (or None) is of a tactical dispatch."""
    if label is None:
        return False
    said = (label.get("fields") or {}).get(FIELD)
    return named_in(label["text"]) if said is None else said
