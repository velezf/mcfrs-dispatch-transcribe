"""Resident-model engine server: keep a speech model loaded and transcribe one clip per request.

On a GPU, loading a model takes longer than transcribing a clip, so the bake-off times
calls against a loaded model, as a running service would see them (ADR 0007, decision
4). The harness's engine command is `bakeoff.client`, which posts the clip here.

The request is whisper.cpp's: POST /inference, multipart form, the audio in the field
`file`; the reply is JSON {"text": ..., "infer_s": ...}. GET /health reports the backend,
the model and how many clips it has transcribed. One request at a time (a GPU model is
not shared between threads), on 127.0.0.1 unless told otherwise.

Backends import their speech libraries only when constructed, so this module and its
tests need nothing beyond the standard library:

    python3 -m bakeoff.serve --backend qwen --model Qwen/Qwen3-ASR-0.6B --language English --port 18005
"""
import argparse
import email.parser
import email.policy
import http.server
import json
import os
import sys
import tempfile
import time
from typing import Any

MAX_BODY_BYTES = 64 * 1024 * 1024        # a 30-minute 16 kHz WAV is ~58 MB
SAMPLE_RATE = 16000                      # both backends' models take 16 kHz mono


def _load_16k_mono(path):
    import librosa                       # installed with NeMo; the setup script adds it for qwen-asr
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return audio


MAX_NEW_TOKENS = 256      # what every engine transcript so far was made with


class NemoBackend:
    """NVIDIA NeMo ASR models (Parakeet-TDT 0.6B v3)."""
    name = "nemo"

    def __init__(self, model, language=None):
        import nemo.collections.asr as nemo_asr
        import torch
        self.model = model
        if model.endswith(".nemo"):          # a pinned local file (infra/aws/versions.env)
            self._asr = nemo_asr.models.ASRModel.restore_from(restore_path=model)
        else:                                # a Hugging Face ID: its latest revision
            self._asr = nemo_asr.models.ASRModel.from_pretrained(model_name=model)
        if torch.cuda.is_available():
            self._asr = self._asr.cuda()
        self._asr.eval()

    def transcribe(self, path):
        [out] = self._asr.transcribe([_load_16k_mono(path)], verbose=False)
        return getattr(out, "text", out)


class QwenBackend:
    """Qwen3-ASR through the official qwen-asr package (stock 0.6B and 1.7B, the P25 fine-tune)."""
    name = "qwen"

    def __init__(self, model, language=None, max_new_tokens=None):
        import torch
        from qwen_asr import Qwen3ASRModel
        self.model, self._language = model, language
        cuda = torch.cuda.is_available()
        self._asr = Qwen3ASRModel.from_pretrained(
            model, dtype=torch.bfloat16 if cuda else torch.float32,
            device_map="cuda:0" if cuda else "cpu", max_new_tokens=max_new_tokens or MAX_NEW_TOKENS)

    def transcribe(self, path):
        [result] = self._asr.transcribe(audio=(_load_16k_mono(path), SAMPLE_RATE), language=self._language)
        return result.text


BACKENDS = {"nemo": NemoBackend, "qwen": QwenBackend}


class BadRequest(Exception):
    pass


def _audio_from_multipart(ctype, body):
    """The bytes of the form field `file`; BadRequest if the body is not that."""
    if not ctype.startswith("multipart/form-data"):
        raise BadRequest("expected multipart/form-data with the audio in the field 'file', got %r" % ctype)
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + ctype.encode("latin-1") + b"\r\n\r\n" + body)
    if not msg.is_multipart():
        raise BadRequest("multipart body could not be parsed")
    for part in msg.iter_parts():
        if part.get_param("name", header="content-disposition") == "file":
            payload = part.get_payload(decode=True)
            if not isinstance(payload, bytes):
                raise BadRequest("form field 'file' holds no audio bytes")
            return payload
    raise BadRequest("no form field 'file' in the request")


class Handler(http.server.BaseHTTPRequestHandler):
    backend: Any = None                  # set by make_server
    log: Any = None                      # a text stream for request lines, or None for quiet
    requests = 0

    def _json(self, status, obj):
        data = (json.dumps(obj) + "\n").encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/health":
            return self._json(404, {"error": "not found: %s" % self.path})
        self._json(200, {"ok": True, "backend": self.backend.name, "model": self.backend.model,
                         "requests": type(self).requests})

    def do_POST(self):
        if self.path != "/inference":
            return self._json(404, {"error": "not found: %s" % self.path})
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            return self._json(413, {"error": "body of %d bytes exceeds %d" % (length, MAX_BODY_BYTES)})
        body = self.rfile.read(length)
        try:
            audio = _audio_from_multipart(self.headers.get("Content-Type", ""), body)
        except BadRequest as e:
            return self._json(400, {"error": str(e)})
        fd, path = tempfile.mkstemp(suffix=".wav", prefix="bakeoff-serve-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(audio)
            t0 = time.monotonic()
            try:
                text = self.backend.transcribe(path)
            except Exception as e:       # the model's failure is this request's, not the server's
                return self._json(500, {"error": "%s: %s" % (type(e).__name__, e)})
            infer_s = time.monotonic() - t0
        finally:
            os.unlink(path)
        type(self).requests += 1
        self._json(200, {"text": text, "infer_s": infer_s})

    def log_message(self, format, *args):
        if self.log is not None:
            self.log.write("serve: %s\n" % (format % args))
            self.log.flush()


def make_server(backend, host="127.0.0.1", port=0, log=None):
    """A single-threaded HTTP server around a loaded backend (anything with name, model, transcribe).

    log: a text stream that gets one line per request (the command line passes stderr).
    """
    handler = type("BoundHandler", (Handler,), {"backend": backend, "log": log, "requests": 0})
    return http.server.HTTPServer((host, port), handler)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m bakeoff.serve", description=(__doc__ or "").split("\n")[0])
    p.add_argument("--backend", required=True, help="one of: %s" % ", ".join(sorted(BACKENDS)))
    p.add_argument("--model", required=True, help="Hugging Face model ID or local path")
    p.add_argument("--language", default=None, help="force a language where the backend supports it")
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="the longest transcript the qwen backend may write (default: %d)" % MAX_NEW_TOKENS)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    args = p.parse_args(argv)
    if args.backend not in BACKENDS:
        p.error("unknown backend %r (known: %s)" % (args.backend, ", ".join(sorted(BACKENDS))))
    t0 = time.monotonic()
    options = {"max_new_tokens": args.max_new_tokens} if args.max_new_tokens else {}
    if options and args.backend != "qwen":
        p.error("--max-new-tokens is for the qwen backend")
    backend = BACKENDS[args.backend](args.model, language=args.language, **options)
    print("serve: %s %s loaded in %.1f s" % (args.backend, args.model, time.monotonic() - t0), file=sys.stderr)
    server = make_server(backend, args.host, args.port, log=sys.stderr)
    print("serve: listening on http://%s:%d" % server.server_address[:2], file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
