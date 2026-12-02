"""Bake-off harness for docs/adr/0001-speech-to-text-engine.md.

Selects a corpus from the recorder's spool, runs speech-to-text engines over it with
wall time and peak RSS measured per clip, scores transcripts (WER) and matched fields,
and writes a report into the corpus directory. Stdlib only, Python 3.11+.
Usage: bakeoff/README.md.
"""
