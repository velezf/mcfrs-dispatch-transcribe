"""The talkgroup table: `tgid<TAB>tag` lines, the format of `mcfrs-scanner/config/mcfrs.tsv`.

That file is the authority for talkgroups (installed on the Pi; its path is the
`MATCH_TALKGROUPS` setting). Lines starting with `#` and blank lines are skipped. Columns
after the tag (OP25 allows a priority) are ignored.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


def load_talkgroups(lines: Iterable[str]) -> dict[int, str]:
    """{tgid: tag}. A line that is not `<number><TAB><tag>` raises ValueError naming it."""
    table: dict[int, str] = {}
    for number, line in enumerate(lines, start=1):
        if not line.strip() or line.startswith("#"):
            continue
        columns = line.rstrip("\r\n").split("\t")
        tag = columns[1].strip() if len(columns) > 1 else ""
        try:
            tgid = int(columns[0])
        except ValueError:
            raise ValueError(f"talkgroup table line {number}: {columns[0]!r} is not a talkgroup ID") from None
        if not tag:
            raise ValueError(f"talkgroup table line {number}: talkgroup {tgid} has no tag")
        table[tgid] = tag
    return table


def read_talkgroups(path: str | Path) -> dict[int, str]:
    with open(path, encoding="utf-8") as f:
        return load_talkgroups(f)
