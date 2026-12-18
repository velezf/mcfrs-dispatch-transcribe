"""Thin engine client: post one clip to a resident-model server and print its transcript.

The harness runs this as an engine command (bakeoff/README.md, "Engine config"):

    ["python3", "-m", "bakeoff.client", "http://127.0.0.1:18005/inference", "{wav}"]

It speaks whisper.cpp's request (POST, multipart, the audio in the field `file`,
`response_format=json`), so the same client serves `bakeoff.serve` and `whisper-server`.
Exit 0 with the text on stdout, or nonzero with the reason on stderr.

**Context words for a call** (ADR 0015 action 14, stage 0's S3): `--context-file FILE
--clip ID` sends the words FILE gives for that clip in the form field `context`. FILE is
JSON, clip ID to its words:

    {"20261204T120000000Z_4005": ["Medic 799", "Paramedic Engine 799"], "*": []}

- a list of words or names is joined with `CONTEXT_JOIN`; a string is sent as it is, on one line;
- an empty list or string means this call gets no context, said on purpose;
- `"*"` serves every clip without an entry of its own (one list for every call, such as a
  whole roster). Without it, a clip the file does not name fails: a file made for another
  corpus must not pass for an arm that ran with context.

The server has to answer that it used the context (`context_chars` in its reply, as
`bakeoff.serve` does), or the clip fails: a server that ignores the field would otherwise
give an arm that ran without context under a name that says it had some. Which words go
in the file is decided where the file is made, never here.

**Token scores** (ADR 0015 action 14, H5): `--scores PATH` writes what the server returned
beside the text (`tokens`, `language`, `infer_s`; `bakeoff/serve.py`, `--token-scores`) to
PATH as JSON. As an engine command PATH is `{out}.scores.json`, the engine's own file for
the clip under `runs/<engine>/out/`, so the transcript files stay what they were. The file
holds the call's words token by token: it is as private as the transcript. A reply without
token scores fails the clip, and the file of an earlier run is removed before the request.
"""
import argparse
import http.client
import json
import os
import pathlib
import sys
import urllib.parse
import uuid

CONTEXT_JOIN = ", "      # between the words of one call's list
EVERY_CLIP = "*"         # the context file's entry for clips without their own


def _multipart(fields):
    """fields: [(name, filename or None, bytes)] -> (content type, body)."""
    boundary = uuid.uuid4().hex
    out = []
    for name, filename, data in fields:
        disp = 'form-data; name="%s"' % name + ('; filename="%s"' % filename if filename else "")
        out.append(b"--%s\r\nContent-Disposition: %s\r\n\r\n%s\r\n" % (boundary.encode(), disp.encode(), data))
    out.append(b"--%s--\r\n" % boundary.encode())
    return "multipart/form-data; boundary=%s" % boundary, b"".join(out)


def context_for(path, clip):
    """The context text the file gives for `clip` ("" for none, said on purpose); raises
    RuntimeError when the file cannot be used or does not cover the clip."""
    try:
        table = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise RuntimeError("cannot read context file %s: %s" % (path, e.strerror or e)) from None
    except ValueError as e:
        raise RuntimeError("context file %s is not JSON: %s" % (path, e)) from None
    if not isinstance(table, dict):
        raise RuntimeError("context file %s is not a mapping of clip ID to words" % path)
    if clip in table:
        words = table[clip]
    elif EVERY_CLIP in table:
        words = table[EVERY_CLIP]
    else:
        raise RuntimeError('context file %s has no words for clip %s and no "%s" entry' % (path, clip, EVERY_CLIP))
    if isinstance(words, list) and all(isinstance(w, str) for w in words):
        words = CONTEXT_JOIN.join(w.strip() for w in words if w.strip())
    if not isinstance(words, str):
        raise RuntimeError("context file %s: the entry for %s is neither a list of words nor a string"
                           % (path, clip if clip in table else EVERY_CLIP))
    return " ".join(words.split())           # one line, as the server reads it


def request(url, wav, timeout_s, context=None):
    """The server's reply for one clip, as parsed JSON with a string `text`; raises
    RuntimeError with a readable reason. With `context`, the reply must say it was used."""
    try:
        audio = pathlib.Path(wav).read_bytes()
    except OSError as e:
        raise RuntimeError("cannot read %s: %s" % (wav, e.strerror or e)) from None
    fields = [("file", pathlib.Path(wav).name, audio), ("response_format", None, b"json")]
    if context:
        fields.append(("context", None, context.encode("utf-8")))
    ctype, body = _multipart(fields)
    u = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout_s)
    try:
        conn.request("POST", u.path or "/", body=body, headers={"Content-Type": ctype})
        resp = conn.getresponse()
        data = resp.read()
    except OSError as e:
        raise RuntimeError("cannot reach %s: %s" % (url, e)) from None
    finally:
        conn.close()
    if resp.status != 200:
        raise RuntimeError("HTTP %d from %s: %s" % (resp.status, url, data[:500].decode("utf-8", "replace")))
    try:
        reply = json.loads(data)
    except ValueError:
        raise RuntimeError("reply from %s is not JSON: %r" % (url, data[:200])) from None
    text = reply.get("text") if isinstance(reply, dict) else None
    if not isinstance(text, str):
        raise RuntimeError("reply from %s has no string 'text': %r" % (url, data[:200]))
    if context and reply.get("context_chars") != len(context):
        raise RuntimeError("%s does not say it used the %d characters of context it was sent "
                           "(context_chars: %r): this server takes no context" % (url, len(context), reply.get("context_chars")))
    return reply


def transcribe(url, wav, timeout_s, context=None):
    """The server's text for one clip; raises RuntimeError with a readable reason."""
    return request(url, wav, timeout_s, context)["text"].strip()


def write_scores(path, reply):
    """Everything in the reply but the text, as JSON at `path`; RuntimeError if it has no token scores."""
    if not isinstance(reply.get("tokens"), dict):
        raise RuntimeError("the reply has no token scores: start the server with --token-scores "
                           "(a server that is not bakeoff.serve has none)")
    path = pathlib.Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    try:
        tmp.write_text(json.dumps({k: v for k, v in reply.items() if k != "text"}, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:
        raise RuntimeError("cannot write the token scores to %s: %s" % (path, e.strerror or e)) from None


def main(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m bakeoff.client", description=(__doc__ or "").split("\n")[0])
    p.add_argument("url", help="the server's inference URL, e.g. http://127.0.0.1:18005/inference")
    p.add_argument("wav", help="the clip to transcribe")
    p.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for the reply")
    p.add_argument("--context-file", help="JSON, clip ID to the context words of that call; needs --clip")
    p.add_argument("--clip", help="this clip's ID in the context file")
    p.add_argument("--scores", metavar="PATH", help="write the reply's token scores here, as JSON")
    args = p.parse_args(argv)
    if (args.context_file is None) != (args.clip is None):
        p.error("--context-file and --clip go together")
    try:
        if args.scores:
            pathlib.Path(args.scores).unlink(missing_ok=True)     # an earlier run's must not pass for this one's
        context = context_for(args.context_file, args.clip) if args.context_file else None
        reply = request(args.url, args.wav, args.timeout, context)
        if args.scores:
            write_scores(args.scores, reply)
        text = reply["text"].strip()
    except RuntimeError as e:
        print("client: %s" % e, file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
