"""The dispatcher's two 1000 Hz tones, found in a recording.

- **Box alarm tone** (`alarm_tone`): three beeps before a fire or rescue dispatch.
- **Attention tone** (`attention_tone`): one steady tone before a dispatch; by Frank, for a unit
  that is out of quarters.

Measured 2026-12-17 on 9,116 recordings of the dispatch talkgroup; Frank said what both are.
Beeps last about 0.85 s, 1.1 s from start to start: 28 recordings hold three, each of 3 to 4
seconds, most followed at once by a fire dispatch or one that sends units to a box alarm
talkgroup. Two recordings end after the second beep: the same tone, clipped (Frank). The
steady tone lasts about 2 s, alone in its recording, with a dispatch within seconds after
nearly every one. Longer ones, which came amid other traffic, are neither.

    marks(samples, rate)      the label fields that hold, {} for none, from 16-bit mono samples
    in_file(path)             the same for a WAV file

Standard library only, like the rest of this folder.
"""
import array
import math
import sys
import wave

from bakeoff import labels

HZ = 1000
BEEPS = 3                   # always (Frank, 2026-12-17); one fewer is a clipped recording
BEEP_S = (0.4, 1.0)         # a beep's length; the recording can open or close inside one
APART_S = (0.8, 1.5)        # from one beep's start to the next
STEADY_S = (1.5, 2.6)       # the attention tone's length
DROPOUT_S = 0.15            # the radio drops a moment of a steady tone now and then
WINDOW_S, HOP_S = 0.05, 0.025
SHARE = 0.8                 # of a window's energy at HZ
QUIET = 0.005 * 32768       # below this level a window is not a tone


def _windows(samples, rate):
    """Whether each window holds the tone and little else."""
    n, hop = int(WINDOW_S * rate), int(HOP_S * rate)
    hann = [0.5 - 0.5 * math.cos(2 * math.pi * i / n) for i in range(n)]
    cos = [w * math.cos(2 * math.pi * HZ * i / rate) for i, w in enumerate(hann)]
    sin = [w * math.sin(2 * math.pi * HZ * i / rate) for i, w in enumerate(hann)]
    scale = 2 * sum(w * w for w in hann) / sum(hann) ** 2      # a pure tone comes to a share of 1
    for at in range(0, len(samples) - n + 1, hop):
        part = samples[at:at + n]
        energy = sum((x * w) ** 2 for x, w in zip(part, hann))
        if energy < n * QUIET ** 2:
            yield False
            continue
        re = sum(x * c for x, c in zip(part, cos))
        im = sum(x * s for x, s in zip(part, sin))
        yield scale * (re * re + im * im) / energy > SHARE


def _tones(samples, rate):
    """(start, length) in seconds of each 1000 Hz tone; a gap up to DROPOUT_S does not end one."""
    found, begun = [], None
    for k, on in enumerate([*_windows(samples, rate), False]):
        if on and begun is None:
            begun = k
        elif not on and begun is not None:
            start, end = begun * HOP_S, k * HOP_S
            if found and start - sum(found[-1]) <= DROPOUT_S:
                start = found.pop()[0]
            found.append((start, end - start))
            begun = None
    return found


def marks(samples, rate):
    found = _tones(samples, rate)
    beeps = [start for start, length in found if BEEP_S[0] <= length <= BEEP_S[1]]
    if len(beeps) in (BEEPS - 1, BEEPS) and all(APART_S[0] <= b - a <= APART_S[1] for a, b in zip(beeps, beeps[1:])):
        return {labels.ALARM_TONE: True, **({"clipped": True} if len(beeps) < BEEPS else {})}
    if len(found) == 1 and STEADY_S[0] <= found[0][1] <= STEADY_S[1]:
        return {labels.ATTENTION_TONE: True}
    return {}


def in_file(path):
    with wave.open(str(path)) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("%s is not 16-bit mono" % path)
        samples = array.array("h", w.readframes(w.getnframes()))
        if sys.byteorder == "big":
            samples.byteswap()
        return marks(samples, w.getframerate())
