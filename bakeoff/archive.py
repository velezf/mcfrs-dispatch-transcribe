"""Archive stub (RED checkpoint): the behavior is not written yet."""
import collections
from dataclasses import dataclass, field

COPIED = "copied"
ALREADY = "already archived"
TALKGROUP = "other talkgroups"
NOT_READY = "not ready (no JSON)"
NO_WAV = "JSON without WAV"
BAD_SIDECAR = "bad sidecar"


class ArchiveError(Exception):
    pass


@dataclass
class ArchiveResult:
    counts: collections.Counter = field(default_factory=collections.Counter)


def archive(spool, dest, talkgroups):
    return ArchiveResult()
