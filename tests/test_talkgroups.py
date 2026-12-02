"""The talkgroup table is read from the scanner's TSV (`tgid<TAB>tag`), never restated here."""

import pytest
from conftest import FIXTURES

from mcfrs_transcribe.talkgroups import load_talkgroups, read_talkgroups


def test_reads_ids_and_tags_skipping_comments_blank_lines_and_extra_columns():
    assert read_talkgroups(FIXTURES / "talkgroups.tsv") == {
        61001: "TEST 7A1 Ops 1",
        61005: "TEST 7A2 Disp",
        61055: "TEST 7A12 Secure [ENC]",
        61100: "TEST Station 1",          # OP25's optional third column (priority) is ignored
    }


def test_windows_line_endings_and_surrounding_spaces_do_not_reach_the_tag():
    assert load_talkgroups(["61005\t TEST 7A2 Disp \r\n"]) == {61005: "TEST 7A2 Disp"}


def test_a_first_column_that_is_not_a_talkgroup_id_is_an_error_naming_the_line():
    with pytest.raises(ValueError, match="line 2"):
        load_talkgroups(["61005\tTEST 7A2 Disp\n", "7A2\tTEST 7A2 Disp\n"])


def test_a_line_without_a_tag_is_an_error_naming_the_line():
    with pytest.raises(ValueError, match="line 1"):
        load_talkgroups(["61005\n"])
