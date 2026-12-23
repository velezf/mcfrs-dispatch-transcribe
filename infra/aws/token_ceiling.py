"""How many transcripts reached the limit on new tokens, and so may have been cut short.

    ~/asr/venv-qwen/bin/python infra/aws/token_ceiling.py CHECKPOINT_FOLDER TRANSCRIPTS_FOLDER --limit 512

Counts the tokens the model wrote for each `<clip>.txt`, from the lists the server keeps
beside it in `out/<clip>.scores.json` (`bakeoff/serve.py`, `--token-scores`): they hold
what the model wrote before the library tidied it. The text on file does not: the library
collapses a loop, so a transcript that ran to the limit can be a few words long. In
`mcfrs-asr-3` nine did, and a count from the text found none of them
(`docs/review-mcfrs-asr-3-2026-12-22.md`, finding 9).

Only a folder with no token lists at all is counted from the text, with the checkpoint's
own tokenizer, and the line printed says what that count misses. Lists for some transcripts
and not for others are a failure: two kinds of count are not added up.

A transcript within `MARGIN` tokens of the limit is counted as at the ceiling. The text
lacks a few tokens the model also writes (the language tag, the end); the lists have them,
and the margin is kept so that the line means the same from either source. A recording the
library cut into pieces has one list for all its pieces, and is counted whole.

Prints counts only, and the longest transcript's length; exit 0 whatever the count, 1 when
it could not count. Only the count from the text needs the tokenizer's library.
"""
import argparse
import glob
import json
import os
import sys

MARGIN = 8
FROM_TOKENS = "counted from the tokens the model wrote"
FROM_TEXT = "counted from the text on file, which does not show a loop the library collapsed"


def count(lengths, limit):
    """(transcripts, at the ceiling, longest) from token counts."""
    return len(lengths), sum(1 for n in lengths if n >= limit - MARGIN), max(lengths) if lengths else 0


def generated(folder):
    """{clip: how many tokens the model wrote} for every `out/<clip>.scores.json` of a run's folder.
    A file without its token lists raises ValueError, naming the file."""
    lengths = {}
    for path in sorted(glob.glob(os.path.join(folder, "out", "*.scores.json"))):
        with open(path) as h:
            saved = json.load(h)
        ids = saved.get("tokens", {}).get("id") if isinstance(saved, dict) and isinstance(saved.get("tokens"), dict) else None
        if not isinstance(ids, list):
            raise ValueError("%s has no list of token IDs" % path)
        lengths[os.path.basename(path)[:-len(".scores.json")]] = len(ids)
    return lengths


def text_lengths(checkpoint, files):
    """Token counts of the transcripts on file, by the checkpoint's own tokenizer."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.expanduser(checkpoint))
    lengths = []
    for f in files:
        with open(f) as h:
            lengths.append(len(tok(h.read())["input_ids"]))
    return lengths


def main(argv=None):
    p = argparse.ArgumentParser(prog="token_ceiling.py")
    p.add_argument("checkpoint")
    p.add_argument("folder")
    p.add_argument("--limit", type=int, required=True)
    a = p.parse_args(argv)
    folder = os.path.expanduser(a.folder)
    files = sorted(glob.glob(os.path.join(folder, "*.txt")))
    if not files:
        print("no transcripts in %s" % a.folder, file=sys.stderr)
        return 1
    try:
        written = generated(folder)
    except (OSError, ValueError) as e:
        print("token lists that cannot be counted: %s" % e, file=sys.stderr)
        return 1
    clips = [os.path.basename(f)[:-len(".txt")] for f in files]
    if written:
        have = [c for c in clips if c in written]
        if len(have) != len(clips):
            print("%d of %d transcripts have their token lists (out/<clip>.scores.json) in %s: not counted"
                  % (len(have), len(clips), a.folder), file=sys.stderr)
            return 1
        lengths, source = [written[c] for c in clips], FROM_TOKENS
    else:
        lengths, source = text_lengths(a.checkpoint, files), FROM_TEXT
    n, at, longest = count(lengths, a.limit)
    print("token ceiling: %d of %d transcripts within %d tokens of the %d-token limit; longest %d tokens; %s"
          % (at, n, MARGIN, a.limit, longest, source))
    return 0


if __name__ == "__main__":
    sys.exit(main())
