"""Word error rate after a normalisation suited to dispatch speech.

Raw WER is reported but does not decide the bake-off (ADR 0001, Decision 3); it is
here to separate speech-to-text errors from matching errors. The normalisation is
documented in bakeoff/README.md ("Normalisation"); both the reference and the
hypothesis go through it, so every rule is symmetric.
"""
import re
import unicodedata
from dataclasses import dataclass

ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
        "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
ZERO_LETTERS = {"oh", "o"}           # zero only inside a run of numbers ("seven oh eight")
TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
         "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
        "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
SCALES = {"hundred": 100, "thousand": 1000}
ORD_ONES = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
            "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9}
ORD_OTHER = {"tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
             "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
             "nineteenth": 19, "twentieth": 20, "thirtieth": 30, "fortieth": 40,
             "fiftieth": 50, "sixtieth": 60, "seventieth": 70, "eightieth": 80,
             "ninetieth": 90}
ORDINALS = {**ORD_ONES, **ORD_OTHER}
SUFFIXES = {"st", "nd", "rd", "th"}
FILLERS = {"uh", "uhh", "um", "umm", "uhm", "hmm", "mm"}
STREET_TYPES = {"st": "street", "rd": "road", "ave": "avenue", "av": "avenue",
                "dr": "drive", "ct": "court", "ln": "lane", "blvd": "boulevard",
                "pl": "place", "pkwy": "parkway", "hwy": "highway", "ter": "terrace",
                "cir": "circle"}

# Where a number ends: the marks a pause is written with. A number never runs across one
# (ADR 0015 F7). `mcfrs_transcribe/score.py` cuts its phrases at the same marks.
PAUSE = re.compile(r"[,.;:!?]+")

_APOSTROPHES = re.compile(r"['’ʼ]")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_NON_WORD = re.compile(r"[^a-z0-9]+")
_LETTER_DIGIT = re.compile(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")


def ordinal_suffix(n):
    if n % 100 in (11, 12, 13):
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _is_core(tok):
    """A token that is a number on its own (zero letters are not: they need a neighbour)."""
    return tok.isdigit() or tok in ONES or tok in TEENS or tok in TENS or tok in SCALES or tok in ORDINALS


def _small(toks, i):
    """One below-hundred word number at toks[i]: (value, next index, is_ordinal) or None.

    tens [one..nine | first..ninth] | teens | one..nine | zero | an ordinal word.
    """
    if i >= len(toks):
        return None
    t = toks[i]
    if t in TENS:
        if i + 1 < len(toks):
            nxt = toks[i + 1]
            if nxt in ONES and ONES[nxt] > 0:
                return TENS[t] + ONES[nxt], i + 2, False
            if nxt in ORD_ONES:
                return TENS[t] + ORD_ONES[nxt], i + 2, True
        return TENS[t], i + 1, False
    if t in TEENS:
        return TEENS[t], i + 1, False
    if t in ONES:
        return ONES[t], i + 1, False
    if t in ORDINALS:
        return ORDINALS[t], i + 1, True
    return None


def _multiplier(toks, i):
    """A value that can stand before 'hundred'/'thousand': a word number or a numeral."""
    if i < len(toks) and toks[i].isdigit():
        return int(toks[i]), i + 1, False
    return _small(toks, i)


def _cardinal(toks, i):
    """Parse one number greedily from toks[i]. Returns (digit string, next index, is_ordinal).

    [X thousand] [Y hundred] [below-hundred] composes ("seven hundred eight" -> 708);
    anything else is one group, and the caller concatenates groups ("seven oh eight"
    -> 7, 0, 8 -> 708; "twelve thirty four" -> 12, 34 -> 1234).
    """
    t = toks[i]
    if t in ZERO_LETTERS:
        return "0", i + 1, False
    total, composed = 0, False
    for scale_word in ("thousand", "hundred"):
        m = _multiplier(toks, i)
        if m and not m[2] and m[1] < len(toks) and toks[m[1]] == scale_word:
            total += m[0] * SCALES[scale_word]
            i, composed = m[1] + 1, True
        elif i < len(toks) and toks[i] == scale_word:
            total += SCALES[scale_word]
            i, composed = i + 1, True
    if composed:
        rest = _small(toks, i)           # word numbers only: never a numeral or a zero
        if rest and rest[0] > 0:
            total += rest[0]
            return str(total), rest[1], rest[2]
        return str(total), i, False
    if t.isdigit():
        if i + 1 < len(toks) and toks[i + 1] in SUFFIXES and toks[i + 1] == ordinal_suffix(int(t)):
            return t, i + 2, True
        return t, i + 1, False
    value, nxt, ordinal = _small(toks, i)
    return str(value), nxt, ordinal


def _span_end(toks, i):
    """End (exclusive) of the run of number tokens starting at toks[i]; an ordinal ends a run."""
    j = i
    while j < len(toks) and (_is_core(toks[j]) or toks[j] in ZERO_LETTERS):
        if toks[j] in ORDINALS:
            return j + 1
        if toks[j].isdigit() and j + 1 < len(toks) and toks[j + 1] in SUFFIXES \
                and toks[j + 1] == ordinal_suffix(int(toks[j])):
            return j + 2
        j += 1
    return j


def _numbers(toks):
    out, i = [], 0
    while i < len(toks):
        if not (_is_core(toks[i]) or toks[i] in ZERO_LETTERS):
            out.append(toks[i])
            i += 1
            continue
        end = _span_end(toks, i)
        span = toks[i:end]
        if not any(_is_core(t) for t in span):
            out.extend(span)             # "oh" with no number beside it is a word
            i = end
            continue
        digits, ordinal, k = [], False, 0
        while k < len(span):
            d, k, ordinal = _cardinal(span, k)
            digits.append(d)
        number = "".join(digits)
        out.append(number + ordinal_suffix(int(number)) if ordinal else number)
        i = end
    return out


def normalize(text):
    """Text -> list of comparable tokens. Rules: bakeoff/README.md, "Normalisation".

    The text is cut at its pause marks before numbers are joined, so "708, 7 Alpha 1" is
    708 and 7, not 7087, and a box area and the time after it are two words (ADR 0015 F7).
    """
    s = unicodedata.normalize("NFKC", text).casefold()
    s = _APOSTROPHES.sub("", s)
    s = _THOUSANDS.sub("", s)
    out = []
    for piece in PAUSE.split(s):
        piece = _LETTER_DIGIT.sub(" ", _NON_WORD.sub(" ", piece))
        toks = _numbers([t for t in piece.split() if t not in FILLERS])
        out += [STREET_TYPES.get(t, t) for t in toks]
    return out


@dataclass(frozen=True)
class Edits:
    """Word-level edit counts of one hypothesis against one reference."""
    sub: int
    dele: int
    ins: int
    ref_words: int

    @property
    def errors(self):
        return self.sub + self.dele + self.ins

    @property
    def wer(self):
        """None when the reference has no words (WER is undefined)."""
        return self.errors / self.ref_words if self.ref_words else None


def align(ref, hyp):
    """Levenshtein alignment of token lists; ties prefer substitution, then deletion."""
    n, m = len(ref), len(hyp)
    # row[j] = (cost, sub, dele, ins) for ref[:i] against hyp[:j]
    row = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        new = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            c, s, d, a = row[j - 1]
            if ref[i - 1] == hyp[j - 1]:
                best = (c, s, d, a)
            else:
                best = (c + 1, s + 1, d, a)
            c, s, d, a = row[j]
            if c + 1 < best[0]:
                best = (c + 1, s, d + 1, a)
            c, s, d, a = new[j - 1]
            if c + 1 < best[0]:
                best = (c + 1, s, d, a + 1)
            new.append(best)
        row = new
    _, s, d, a = row[m]
    return Edits(s, d, a, n)


def score_text(ref_text, hyp_text):
    return align(normalize(ref_text), normalize(hyp_text))


def corpus_wer(edits):
    """Total edits over total reference words, skipping clips with no reference words."""
    scored = [e for e in edits if e.ref_words]
    words = sum(e.ref_words for e in scored)
    return sum(e.errors for e in scored) / words if words else None
