"""Resident-model engine server: keep a speech model loaded and transcribe one clip per request.

On a GPU, loading a model takes longer than transcribing a clip, so the bake-off times
calls against a loaded model, as a running service would see them (ADR 0007, decision
4). The harness's engine command is `bakeoff.client`, which posts the clip here.

The request is whisper.cpp's: POST /inference, multipart form, the audio in the field
`file`; the reply is JSON {"text": ..., "infer_s": ...}. GET /health reports the backend,
the model and how many clips it has transcribed. One request at a time (a GPU model is
not shared between threads), on 127.0.0.1 unless told otherwise.

**Context words** (ADR 0015 action 14, stage 0's S3) come with the request, because they
differ from call to call: a form field `context` holds them as one line of text. The qwen
backend hands them to the library as its context, which is the system text of the prompt
and nothing else: words, never an instruction. The reply then also has `context_chars`,
the length of what was used, so that a client can tell a server that took its context from
one that ignored the field. A backend that takes no context refuses the request (400)
and transcribes nothing. Which words a call gets is the caller's business, not this
module's (`bakeoff/client.py`, `--context-file`).

**The language** is forced only when `--language` is given; without it the qwen model
writes its own language tag before the text (stage 0's S4).

**Token scores** (ADR 0015 action 14, H5): with `--token-scores` the qwen backend also
returns, for every token the model wrote, its ID, its text, the log-probability the model
gave it and the entropy of the model's choice there (natural logarithms), as four lists of
one length under `tokens`, and the language the library read under `language`. The entropy
is kept because it cannot be had later and found wrong words better than the top
probability did (ADR 0015 E45); the IDs and texts let a span of the transcript (a unit, a
number) be found again among the tokens. The end token is the last entry, when the model
wrote one. The lists hold what the model wrote, before the library tidies it: a language
tag when none was forced, and a loop the library would collapse (ADR 0015 R9). The
transcript itself is the same with and without the option.

**The cap on new tokens** (`docs/production-roadmap-2026-12-22.md`, section 6): with
`--token-cap BASE PER_SECOND` the qwen backend lets a call write BASE tokens and PER_SECOND
more for each second of its audio, and never more than `--max-new-tokens`. A model that
loops writes until it is stopped: at the fixed limit that was 512 tokens and about 15
seconds, on a call whose transcript takes about 1.4. The reply then also has `token_cap`,
the cap this call had, and `at_token_cap`: true when a row wrote that many tokens without
ending. Such a text is not a transcript (the library collapses the loop to a few words);
what to do with it is the caller's business. The cap is for the whole recording's length,
also when the library transcribes it in pieces. Which numbers are safe is measured where
the option is used, not here. Tested with stand-ins; not yet run on a GPU.

**The encoder's windows** (ADR 0015 F18, stage 0's S5): with `--encoder-windows` the qwen
backend gives every layer of the audio encoder the block mask the library itself builds
and never passes on, so that audio attends only within its window, as under
FlashAttention-2 (`apply_encoder_windows`). The window's length is the model's own
`n_window_infer`. It is for the stock models; qwen3-asr-p25-0.6B was very likely trained
without windows (F18). The server prints what it applied when it has loaded, refuses to
start if the encoder has no such mask to build, and fails a call whose encoder ran without
one. Read in the library's code and tested with stand-ins; not yet run on a GPU.

Backends import their speech libraries only when constructed, so this module and its
tests need nothing beyond the standard library:

    python3 -m bakeoff.serve --backend qwen --model Qwen/Qwen3-ASR-0.6B --language English --port 18005
"""
import argparse
import email.parser
import email.policy
import http.server
import json
import math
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
TOKEN_FIELDS = ("id", "piece", "logprob", "entropy")     # the lists under `tokens`, one entry per token


def _token_scores(torch, out, prompt_len, eos_ids, decode):
    """The four lists of TOKEN_FIELDS for what one `generate` wrote. `out` is its result with
    logits: `sequences` (rows of prompt and new tokens) and `logits` (one tensor per step,
    a row per sequence). A row stops at its end token; what follows is padding. Rows follow
    one another: a long recording is one row per piece, and its text is their texts joined."""
    if getattr(out, "logits", None) is None:
        raise RuntimeError("generate returned no logits, so there are no token scores: this transformers "
                           "does not know output_logits, or the library no longer hands it on")
    tokens = {name: [] for name in TOKEN_FIELDS}
    for b, row in enumerate(out.sequences.tolist()):
        for t, token in enumerate(row[prompt_len:len(out.logits) + prompt_len]):
            logp = torch.log_softmax(out.logits[t][b].float(), dim=-1)
            tokens["id"].append(token)
            tokens["piece"].append(decode([token]))
            tokens["logprob"].append(round(float(logp[token]), 4))
            tokens["entropy"].append(round(-float((logp.exp() * logp).sum()), 4))
            if token in eos_ids:
                break
    return tokens


def apply_encoder_windows(tower):
    """Hand the audio encoder's own block mask to each of its layers; returns a counter
    of the layer calls that got one.

    In qwen-asr 0.0.6 (`core/transformers_backend/modeling_qwen3_asr.py`) the encoder works
    out where its windows end (`cu_seqlens`, lines 719 to 726) and calls each layer with
    the hidden states and those ends alone (lines 728 to 732). The layer takes an
    `attention_mask` and passes it to the attention (lines 536 to 561, 501 to 506), and
    `_prepare_attention_mask` builds the mask that lets each window attend only to itself
    (lines 649 to 666), but nothing calls it. So only FlashAttention-2, which reads the
    ends itself, applies the windows. A hook before each layer fills the gap and changes
    nothing in the library."""
    layers = list(getattr(tower, "layers", None) or [])
    build = getattr(tower, "_prepare_attention_mask", None)
    if not layers or build is None:
        raise RuntimeError("this audio encoder has no layers or no _prepare_attention_mask to build the "
                           "windows' mask with: the library is not the one this option was written for")
    state = {"layers": len(layers), "masked": 0}

    def give_mask(layer, args, kwargs):
        if len(args) != 2 or kwargs.get("attention_mask") is not None:
            return None                              # not the call this was written for: leave it alone
        mask = build(args[0], args[1])
        if mask is None:
            return None
        state["masked"] += 1
        return args, {**kwargs, "attention_mask": mask}

    for layer in layers:
        layer.register_forward_pre_hook(give_mask, with_kwargs=True)
    return state


class _GenerateTap:
    """Stands where the model's own `generate` stood, asks it for its logits as well, and
    keeps the token scores of every call since `start`. The library's `transcribe` gives no
    way to ask (qwen-asr 0.0.6, `inference/qwen3_asr.py` line 510), but its model hands
    every argument it does not know on to transformers (`modeling_qwen3_asr.py`, lines 1338
    to 1353), with the prompt and the end tokens as keywords."""

    def __init__(self, torch, thinker, tokenizer):
        self._torch, self._inner, self._decode = torch, thinker.generate, tokenizer.decode
        self.start()
        thinker.generate = self

    def start(self):
        self.tokens = {name: [] for name in TOKEN_FIELDS}

    def __call__(self, *args, **kwargs):
        out = self._inner(*args, **{**kwargs, "output_logits": True})
        eos = kwargs.get("eos_token_id")
        eos = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        new = _token_scores(self._torch, out, kwargs["input_ids"].shape[1], eos, self._decode)
        for name in TOKEN_FIELDS:
            self.tokens[name] += new[name]
        return out


def token_cap(cap, seconds, most):
    """The most new tokens a call with `seconds` of audio may write under `cap`, which is
    (base, for each second): a part of a token is a whole one, and never more than `most`."""
    base, per_second = cap
    return min(most, math.ceil(base + per_second * seconds))


class _GenerateCap:
    """Stands where the model's own `generate` stood and lowers the `max_new_tokens` it is
    given to the call's cap, never raising it; `start` sets the cap before each call. Keeps
    the cap that was applied (`limit`) and whether a row wrote that many tokens without an
    end token (`reached`). The library hands `max_new_tokens`, the prompt and the end
    tokens to `generate` as keywords (qwen-asr 0.0.6, `modeling_qwen3_asr.py` line 1353)."""

    def __init__(self, thinker):
        self._inner = thinker.generate
        self.start(None)
        thinker.generate = self

    def start(self, limit):
        self.limit, self.reached = limit, False

    def __call__(self, *args, **kwargs):
        given = kwargs.get("max_new_tokens")
        if not isinstance(given, int) or self.limit is None:
            raise RuntimeError("generate was not given max_new_tokens as a keyword, or no cap was set for this "
                               "call: the library is not the one the token cap was written for")
        limit = self.limit = min(given, self.limit)
        out = self._inner(*args, **{**kwargs, "max_new_tokens": limit})
        eos = kwargs.get("eos_token_id")
        eos = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        prompt_len = kwargs["input_ids"].shape[1]
        for row in getattr(out, "sequences", out).tolist():
            new = row[prompt_len:]
            if len(new) >= limit and not eos.intersection(new[:limit]):
                self.reached = True
        return out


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
    takes_context = True                 # words for this call, as the library's `context`

    def __init__(self, model, language=None, max_new_tokens=None, token_scores=False, encoder_windows=False,
                 token_cap=None):
        import torch
        from qwen_asr import Qwen3ASRModel
        self.model, self._language = model, language
        self._most = max_new_tokens or MAX_NEW_TOKENS
        if token_cap is not None:
            ok = len(token_cap) == 2 and all(isinstance(n, (int, float)) for n in token_cap)
            if not ok or token_cap[0] <= 0 or token_cap[1] < 0:
                raise ValueError("the token cap is two numbers, a base above 0 and so many for each second "
                                 "of audio, not %r" % (token_cap,))
        cuda = torch.cuda.is_available()
        self._asr = Qwen3ASRModel.from_pretrained(
            model, dtype=torch.bfloat16 if cuda else torch.float32,
            device_map="cuda:0" if cuda else "cpu", max_new_tokens=self._most)
        self._token_cap = token_cap                  # the cap goes in first: the tap then sees what was written under it
        self._cap = _GenerateCap(self._asr.model.thinker) if token_cap else None
        self._tap = _GenerateTap(torch, self._asr.model.thinker, self._asr.processor.tokenizer) if token_scores else None
        self.notes, self._windows = [], None         # notes: what the command line prints once loaded
        if token_cap:
            self.notes.append("new tokens capped at %g plus %g for each second of audio, and never above %d"
                              % (token_cap[0], token_cap[1], self._most))
        if encoder_windows:
            tower = self._asr.model.thinker.audio_tower
            attention = getattr(getattr(tower, "config", None), "_attn_implementation", None)
            if attention == "flash_attention_2":     # it reads the windows' ends itself
                self.notes.append("the encoder's windows are applied by flash_attention_2; nothing added")
            else:
                self._windows = apply_encoder_windows(tower)
                self.notes.append("the encoder's windows applied by block mask on %d encoder layers "
                                  "(n_window_infer %s; the encoder reports %s attention)"
                                  % (self._windows["layers"], getattr(tower, "n_window_infer", "unknown"), attention))

    def transcribe(self, path, context=None):
        """The text; with token scores, {"text", "language", "tokens"}; with a token cap, also
        "token_cap" and "at_token_cap" (the module's docstring)."""
        given = {"context": context} if context else {}
        audio = _load_16k_mono(path)
        if self._tap:
            self._tap.start()
        if self._cap:
            self._cap.start(token_cap(self._token_cap, len(audio) / SAMPLE_RATE, self._most))
        masked = self._windows and self._windows["masked"]
        [result] = self._asr.transcribe(audio=(audio, SAMPLE_RATE), language=self._language, **given)
        if self._windows and self._windows["masked"] == masked:
            raise RuntimeError("the encoder ran without its windows: no layer took the block mask on this call")
        capped = {"token_cap": self._cap.limit, "at_token_cap": self._cap.reached} if self._cap else {}
        if self._tap is None:
            return {"text": result.text, **capped} if capped else result.text
        return {"text": result.text, "language": result.language, "tokens": self._tap.tokens, **capped}


BACKENDS = {"nemo": NemoBackend, "qwen": QwenBackend}


class BadRequest(Exception):
    pass


def _form(ctype, body):
    """(the bytes of the form field `file`, the text of the field `context` or None);
    BadRequest if the body is not that. A context of nothing but spaces is none."""
    if not ctype.startswith("multipart/form-data"):
        raise BadRequest("expected multipart/form-data with the audio in the field 'file', got %r" % ctype)
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + ctype.encode("latin-1") + b"\r\n\r\n" + body)
    if not msg.is_multipart():
        raise BadRequest("multipart body could not be parsed")
    audio = context = None
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name == "file" and audio is None:
            audio = part.get_payload(decode=True)
            if not isinstance(audio, bytes):
                raise BadRequest("form field 'file' holds no audio bytes")
        elif name == "context" and context is None:
            try:
                context = (part.get_payload(decode=True) or b"").decode("utf-8").strip()
            except UnicodeDecodeError:
                raise BadRequest("form field 'context' is not UTF-8 text") from None
    if audio is None:
        raise BadRequest("no form field 'file' in the request")
    return audio, context or None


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
            audio, context = _form(self.headers.get("Content-Type", ""), body)
            if context and not getattr(self.backend, "takes_context", False):
                raise BadRequest("the %s backend takes no context words; the request had some" % self.backend.name)
        except BadRequest as e:
            return self._json(400, {"error": str(e)})
        given = {"context": context} if context else {}
        fd, path = tempfile.mkstemp(suffix=".wav", prefix="bakeoff-serve-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(audio)
            t0 = time.monotonic()
            try:
                out = self.backend.transcribe(path, **given)
            except Exception as e:       # the model's failure is this request's, not the server's
                return self._json(500, {"error": "%s: %s" % (type(e).__name__, e)})
            infer_s = time.monotonic() - t0
        finally:
            os.unlink(path)
        type(self).requests += 1
        reply = dict(out) if isinstance(out, dict) else {"text": out}     # a backend may return more than text
        reply["infer_s"] = infer_s
        if context:
            reply["context_chars"] = len(context)
        self._json(200, reply)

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
    p.add_argument("--token-scores", action="store_true",
                   help="qwen backend: also return each token's log-probability and entropy (ADR 0015 H5)")
    p.add_argument("--token-cap", type=float, nargs=2, default=None, metavar=("BASE", "PER_SECOND"),
                   help="qwen backend: a call may write BASE new tokens and PER_SECOND more for each second "
                        "of its audio, never more than --max-new-tokens; the reply says when it wrote that many")
    p.add_argument("--encoder-windows", action="store_true",
                   help="qwen backend: apply the audio encoder's windows by block mask (ADR 0015 F18, S5)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    args = p.parse_args(argv)
    if args.backend not in BACKENDS:
        p.error("unknown backend %r (known: %s)" % (args.backend, ", ".join(sorted(BACKENDS))))
    t0 = time.monotonic()
    options = {"max_new_tokens": args.max_new_tokens} if args.max_new_tokens else {}
    if options and args.backend != "qwen":
        p.error("--max-new-tokens is for the qwen backend")
    if args.token_scores:
        if args.backend != "qwen":
            p.error("--token-scores is for the qwen backend")
        options["token_scores"] = True
    if args.encoder_windows:
        if args.backend != "qwen":
            p.error("--encoder-windows is for the qwen backend")
        options["encoder_windows"] = True
    if args.token_cap:
        if args.backend != "qwen":
            p.error("--token-cap is for the qwen backend")
        options["token_cap"] = tuple(args.token_cap)
    backend = BACKENDS[args.backend](args.model, language=args.language, **options)
    print("serve: %s %s loaded in %.1f s" % (args.backend, args.model, time.monotonic() - t0), file=sys.stderr)
    for note in getattr(backend, "notes", []):
        print("serve: %s" % note, file=sys.stderr)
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
