"""How many transcripts reached the limit on new tokens, and so may have been cut short.

    ~/asr/venv-qwen/bin/python infra/aws/token_ceiling.py CHECKPOINT_FOLDER TRANSCRIPTS_FOLDER --limit 512

Counts the tokens of each `<clip>.txt` with the checkpoint's own tokenizer. A transcript
within `MARGIN` tokens of the limit is counted as at the ceiling: the model also writes a
few tokens that are not in the text (the language tag, the end). Prints counts only, and
the longest transcript's length; exit 0 whatever the count, 1 when it could not count.
"""
import argparse
import glob
import os
import sys

MARGIN = 8


def count(lengths, limit):
    """(transcripts, at the ceiling, longest) from token counts."""
    return len(lengths), sum(1 for n in lengths if n >= limit - MARGIN), max(lengths) if lengths else 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="token_ceiling.py")
    p.add_argument("checkpoint")
    p.add_argument("folder")
    p.add_argument("--limit", type=int, required=True)
    a = p.parse_args(argv)
    files = sorted(glob.glob(os.path.join(os.path.expanduser(a.folder), "*.txt")))
    if not files:
        print("no transcripts in %s" % a.folder, file=sys.stderr)
        return 1
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.expanduser(a.checkpoint))
    lengths = []
    for f in files:
        with open(f) as h:
            lengths.append(len(tok(h.read())["input_ids"]))
    n, at, longest = count(lengths, a.limit)
    print("token ceiling: %d of %d transcripts within %d tokens of the %d-token limit; longest %d tokens"
          % (at, n, MARGIN, a.limit, longest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
