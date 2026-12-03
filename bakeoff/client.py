"""Thin engine client: post one clip to a resident-model server and print its transcript.

The harness runs this as an engine command (bakeoff/README.md, "Engine config"):

    ["python3", "-m", "bakeoff.client", "http://127.0.0.1:18005/inference", "{wav}"]

It speaks whisper.cpp's request (POST, multipart, the audio in the field `file`,
`response_format=json`), so the same client serves `bakeoff.serve` and `whisper-server`.
Exit 0 with the text on stdout, or nonzero with the reason on stderr.
"""
import argparse
import http.client
import json
import pathlib
import sys
import urllib.parse
import uuid


def _multipart(fields):
    """fields: [(name, filename or None, bytes)] -> (content type, body)."""
    boundary = uuid.uuid4().hex
    out = []
    for name, filename, data in fields:
        disp = 'form-data; name="%s"' % name + ('; filename="%s"' % filename if filename else "")
        out.append(b"--%s\r\nContent-Disposition: %s\r\n\r\n%s\r\n" % (boundary.encode(), disp.encode(), data))
    out.append(b"--%s--\r\n" % boundary.encode())
    return "multipart/form-data; boundary=%s" % boundary, b"".join(out)


def transcribe(url, wav, timeout_s):
    """The server's text for one clip; raises RuntimeError with a readable reason."""
    try:
        audio = pathlib.Path(wav).read_bytes()
    except OSError as e:
        raise RuntimeError("cannot read %s: %s" % (wav, e.strerror or e)) from None
    ctype, body = _multipart([("file", pathlib.Path(wav).name, audio), ("response_format", None, b"json")])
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
    return text.strip()


def main(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m bakeoff.client", description=(__doc__ or "").split("\n")[0])
    p.add_argument("url", help="the server's inference URL, e.g. http://127.0.0.1:18005/inference")
    p.add_argument("wav", help="the clip to transcribe")
    p.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for the reply")
    args = p.parse_args(argv)
    try:
        text = transcribe(args.url, args.wav, args.timeout)
    except RuntimeError as e:
        print("client: %s" % e, file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
