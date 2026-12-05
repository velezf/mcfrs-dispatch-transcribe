"""The dataset build for Qwen3-ASR-0.6B-mcfrs (ADR 0009 decisions 4 and 7)."""

SHIFT_START_HOUR = 7


class DatasetError(Exception):
    """The dataset cannot be built as asked."""


def shift_day(start):
    raise NotImplementedError


def band(start):
    raise NotImplementedError


def load_splits(path):
    raise NotImplementedError


def build(corpus_dir, splits, out_dir, audio_prefix=""):
    raise NotImplementedError
