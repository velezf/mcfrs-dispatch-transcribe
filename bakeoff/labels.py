"""Label records for training Qwen3-ASR-0.6B-mcfrs (ADR 0009 decision 4)."""

STYLE_VERSION = 1


class LabelError(Exception):
    """A label record cannot be written or read as asked."""


def add_transcript(corpus_dir, clip_id, engine, text, now=None):
    raise NotImplementedError


def add_label(corpus_dir, clip_id, text, tier, fields=None, by=None, model=None, checks=None, now=None):
    raise NotImplementedError


def history(corpus_dir, clip_id):
    raise NotImplementedError


def transcripts(corpus_dir, clip_id):
    raise NotImplementedError


def current(corpus_dir, clip_id):
    raise NotImplementedError
