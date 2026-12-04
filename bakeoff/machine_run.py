"""Run one machine's engine list over the corpus (ADR 0007, run protocol step 4).

Stub: the tests in bakeoff/tests/test_machine_run.py describe it.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SpecEngine:
    name: str
    server: Optional[tuple] = None
    port: Optional[int] = None
    ready_path: str = "/health"
    ready_timeout_s: float = 600.0
    command: Optional[tuple] = None
    timeout_s: float = 0.0


def load_spec(path, asr):
    raise NotImplementedError


def harness_config(spec, prefix):
    raise NotImplementedError


def run_machine(spec_path, asr, corpus_dir, prefix, only=None):
    raise NotImplementedError


def main(argv=None):
    raise NotImplementedError
