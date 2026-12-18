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

    def test_numbers_with_nothing_between_them_still_join(self):
        self.assertEqual(normalize("seven oh eight seven twelve"), ["708712"])
        self.assertEqual(normalize("708 712"), ["708712"])


class NumbersAreCutAtPunctuation(unittest.TestCase):
    """ADR 0015 F7: a comma between two numbers keeps them two words."""

    def test_a_unit_number_does_not_run_into_the_next_number(self):
        self.assertEqual(normalize("Medic 708, 7 Alpha 1"), ["medic", "708", "7", "alpha", "1"])

    def test_a_box_area_and_its_time_are_two_words(self):
        self.assertEqual(normalize("box area 0812, 1000."), ["box", "area", "0812", "1000"])

    def test_every_pause_mark_cuts(self):
        for mark in ",.;:!?":
            self.assertEqual(normalize("708%s 712" % mark), ["708", "712"], mark)
        self.assertEqual(normalize("708， 712"), ["708", "712"])         # a full-width comma, after NFKC

    def test_number_words_are_cut_the_same_way(self):
        self.assertEqual(normalize("seven oh eight, seven twelve"), ["708", "712"])
        self.assertEqual(normalize("eight hundred, twelve"), ["800", "12"])

    def test_a_hyphen_or_a_space_is_not_a_cut(self):
        self.assertEqual(normalize("seven-oh-eight"), ["708"])
        self.assertEqual(normalize("7 0 8"), ["708"])

    def test_a_thousands_separator_is_not_a_cut(self):
        self.assertEqual(normalize("1,234 Example, 708"), ["1234", "example", "708"])

    def test_oh_takes_no_number_from_past_a_comma(self):
        self.assertEqual(normalize("oh, 708"), ["oh", "708"])

    def test_an_ordinal_suffix_is_not_taken_from_past_a_comma(self):
        self.assertEqual(normalize("box 21, St Example"), ["box", "21", "street", "example"])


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
        e = score_text("Engine 708, 1234 Example Rd.", "engine seven oh eight, twelve thirty four example road")
        self.assertEqual((e.errors, e.ref_words), (0, 5))

    def test_two_wrong_numbers_either_side_of_a_comma_are_two_errors(self):
        # ADR 0015 F7. Before the cut this was one error in three words: 08121000 for 08131001.
        e = score_text("box area 0812, 1000", "box area 0813, 1001")
        self.assertEqual((e.errors, e.ref_words), (2, 4))

    def test_one_wrong_number_leaves_the_next_one_right(self):
        e = score_text("Medic 708, 7 Alpha 1", "Medic 709, 7 Alpha 1")
        self.assertEqual((e.sub, e.ref_words), (1, 5))

    def test_a_transcript_without_the_comma_loses_both_numbers(self):
        # The run "708 7" is one word, 7087: one substitution and one deletion against the gold's two.
        e = score_text("Medic 708, 7 Alpha 1", "medic 708 7 alpha 1")
        self.assertEqual((e.sub, e.dele, e.ins), (1, 1, 0))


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
