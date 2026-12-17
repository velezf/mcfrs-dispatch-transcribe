import array
import math
import pathlib
import random
import tempfile
import unittest
import wave

from bakeoff import tones

RATE = 8000


def sound(*parts, noise=0.0):
    """Samples from (seconds, Hz or 0 for quiet) parts."""
    rng, out = random.Random(1), array.array("h")
    for seconds, hz in parts:
        for i in range(int(seconds * RATE)):
            v = (0.1 * math.sin(2 * math.pi * hz * i / RATE) if hz else 0.0) + noise * rng.uniform(-1, 1)
            out.append(int(v * 32767))
    return out


THREE = ((0.5, 0), (0.85, 1000), (0.25, 0), (0.85, 1000), (0.25, 0), (0.85, 1000))


class Kinds(unittest.TestCase):
    def test_three_beeps_at_1000_hz_are_the_box_alarm_tone(self):
        self.assertEqual(tones.marks(sound(*THREE), RATE), {"alarm_tone": True})
        self.assertEqual(tones.marks(sound(*THREE, noise=0.02), RATE), {"alarm_tone": True})

    def test_a_first_beep_cut_short_still_counts(self):
        self.assertEqual(tones.marks(sound((0.6, 1000), *THREE[2:]), RATE), {"alarm_tone": True})

    def test_two_beeps_are_the_same_tone_clipped(self):
        self.assertEqual(tones.marks(sound(*THREE[:4]), RATE), {"alarm_tone": True, "clipped": True})
        self.assertEqual(tones.marks(sound(*THREE, *THREE[2:4]), RATE), {})          # four are something else

    def test_one_steady_tone_of_two_seconds_is_the_attention_tone(self):
        self.assertEqual(tones.marks(sound((0.05, 0), (2.05, 1000), (0.1, 0)), RATE), {"attention_tone": True})
        self.assertEqual(tones.marks(sound((1.2, 1000), (0.08, 0), (0.9, 1000)), RATE), {"attention_tone": True})   # a dropout

    def test_other_sounds_are_neither(self):
        for name, parts in (("one beep", THREE[:2]), ("a longer tone", ((4.0, 1000),)),
                            ("another pitch", tuple((s, hz and 1200) for s, hz in THREE)), ("quiet", ((3.0, 0),)),
                            ("far apart", ((0.85, 1000), (3.0, 0), (0.85, 1000)))):
            self.assertEqual(tones.marks(sound(*parts), RATE), {}, name)
        self.assertEqual(tones.marks(sound((3.0, 0), noise=0.2), RATE), {})
        self.assertEqual(tones.marks(array.array("h"), RATE), {})

    def test_a_recording_is_read_from_its_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "a.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
                w.writeframes(sound(*THREE).tobytes())
            self.assertEqual(tones.in_file(path), {"alarm_tone": True})


if __name__ == "__main__":
    unittest.main()
