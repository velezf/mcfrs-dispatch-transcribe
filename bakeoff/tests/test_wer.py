"""Normalisation and WER. Transcripts here are invented, never real calls."""
import unittest

from bakeoff.wer import Edits, align, corpus_wer, normalize, score_text


class NormalizeCaseAndPunctuation(unittest.TestCase):
    def test_lowercases_and_drops_punctuation(self):
        self.assertEqual(normalize("Engine Seven, respond!"), ["engine", "7", "respond"])

    def test_apostrophes_join_rather_than_split(self):
        self.assertEqual(normalize("Don't"), ["dont"])

    def test_hyphens_and_periods_separate_words(self):
        self.assertEqual(normalize("cross-street Elm."), ["cross", "street", "elm"])

    def test_letters_and_digits_split(self):
        self.assertEqual(normalize("E708"), ["e", "708"])

    def test_fillers_dropped(self):
        self.assertEqual(normalize("uh, um, Medic"), ["medic"])

    def test_street_type_abbreviations_expanded(self):
        self.assertEqual(normalize("Example Rd. at Sample Ave"),
                         ["example", "road", "at", "sample", "avenue"])

    def test_empty_and_punctuation_only(self):
        self.assertEqual(normalize(""), [])
        self.assertEqual(normalize(" ... -- "), [])


class NormalizeNumbers(unittest.TestCase):
    def test_digit_by_digit_with_oh(self):
        self.assertEqual(normalize("engine seven oh eight"), ["engine", "708"])

    def test_hyphenated_digit_words(self):
        self.assertEqual(normalize("Engine seven-oh-eight"), ["engine", "708"])

    def test_numeral_unchanged(self):
        self.assertEqual(normalize("Engine 708."), ["engine", "708"])

    def test_spaced_numerals_join(self):
        self.assertEqual(normalize("Medic 7 0 8"), ["medic", "708"])

    def test_address_pairs_concatenate(self):
        self.assertEqual(normalize("twelve thirty four Example Road"),
                         ["1234", "example", "road"])
        self.assertEqual(normalize("1234 Example Rd"), ["1234", "example", "road"])

    def test_tens_take_a_following_unit(self):
        self.assertEqual(normalize("seventy five"), ["75"])
        self.assertEqual(normalize("one twenty one"), ["121"])

    def test_tens_then_oh_concatenates(self):
        self.assertEqual(normalize("twenty oh four"), ["2004"])

    def test_hundred_and_thousand_compose(self):
        self.assertEqual(normalize("seven hundred eight"), ["708"])
        self.assertEqual(normalize("seven hundred twenty four"), ["724"])
        self.assertEqual(normalize("twelve hundred"), ["1200"])
        self.assertEqual(normalize("two thousand four hundred"), ["2400"])
        self.assertEqual(normalize("two thousand four"), ["2004"])

    def test_thousands_separator(self):
        self.assertEqual(normalize("1,234 Example"), ["1234", "example"])

    def test_leading_oh_kept_as_zero(self):
        self.assertEqual(normalize("oh eight hundred"), ["0800"])

    def test_oh_alone_is_a_word(self):
        self.assertEqual(normalize("Oh, okay"), ["oh", "okay"])

    def test_zero_word(self):
        self.assertEqual(normalize("seven zero eight"), ["708"])

    def test_ordinals_from_words_and_numerals_agree(self):
        self.assertEqual(normalize("Twenty First Street"), ["21st", "street"])
        self.assertEqual(normalize("21st St"), ["21st", "street"])
        self.assertEqual(normalize("First Street"), ["1st", "street"])
        self.assertEqual(normalize("third alarm"), ["3rd", "alarm"])

    def test_street_abbreviation_after_wrong_suffix_is_not_an_ordinal(self):
        # "4 St" cannot be "4st", so St stays a street.
        self.assertEqual(normalize("Box 4 St"), ["box", "4", "street"])

    def test_adjacent_numbers_merge_on_both_sides_alike(self):
        self.assertEqual(normalize("708, 712"), normalize("seven oh eight seven twelve"))


class Align(unittest.TestCase):
    def test_identical(self):
        e = align(["a", "b", "c"], ["a", "b", "c"])
        self.assertEqual((e.sub, e.dele, e.ins, e.ref_words), (0, 0, 0, 3))
        self.assertEqual(e.errors, 0)
        self.assertEqual(e.wer, 0.0)

    def test_one_substitution(self):
        e = align(["engine", "708", "respond", "now"], ["engine", "780", "respond", "now"])
        self.assertEqual((e.sub, e.dele, e.ins), (1, 0, 0))
        self.assertAlmostEqual(e.wer, 0.25)

    def test_deletion(self):
        e = align(["a", "b", "c"], ["a", "c"])
        self.assertEqual((e.sub, e.dele, e.ins), (0, 1, 0))

    def test_insertion(self):
        e = align(["a", "c"], ["a", "b", "c"])
        self.assertEqual((e.sub, e.dele, e.ins), (0, 0, 1))

    def test_equal_cost_alignments_prefer_substitution(self):
        # a b c / a c d: two substitutions or one deletion plus one insertion, both cost 2.
        e = align(["a", "b", "c"], ["a", "c", "d"])
        self.assertEqual((e.sub, e.dele, e.ins), (2, 0, 0))

    def test_empty_hypothesis_is_all_deletions(self):
        e = align(["a", "b"], [])
        self.assertEqual((e.sub, e.dele, e.ins, e.ref_words), (0, 2, 0, 2))
        self.assertEqual(e.wer, 1.0)

    def test_empty_reference_has_no_wer(self):
        e = align([], ["a"])
        self.assertEqual((e.ins, e.ref_words), (1, 0))
        self.assertIsNone(e.wer)


class ScoreText(unittest.TestCase):
    def test_normalised_before_alignment(self):
        e = score_text("Engine 708, 1234 Example Rd.", "engine seven oh eight twelve thirty four example road")
        # 708 and 1234 are adjacent numbers once the comma goes, so they merge alike on both sides.
        self.assertEqual(e.errors, 0)


class CorpusWer(unittest.TestCase):
    def test_total_edits_over_total_reference_words(self):
        clips = [Edits(1, 0, 0, 4), Edits(0, 1, 1, 6)]
        self.assertAlmostEqual(corpus_wer(clips), 3 / 10)

    def test_clips_without_reference_words_are_skipped(self):
        self.assertAlmostEqual(corpus_wer([Edits(1, 0, 0, 2), Edits(0, 0, 5, 0)]), 0.5)

    def test_no_reference_words_at_all(self):
        self.assertIsNone(corpus_wer([]))
        self.assertIsNone(corpus_wer([Edits(0, 0, 2, 0)]))


if __name__ == "__main__":
    unittest.main()
