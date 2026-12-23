"""The resident-model engine server and its thin client (ADR 0007, decision 4).

A real server on a free loopback port with a fake backend: no GPU, no model, no
speech libraries. The client is also run the way the harness runs an engine.
"""
import contextlib
import email.parser
import email.policy
import http.client
import http.server
import io
import json
import math
import pathlib
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from bakeoff import client, engines, serve
from bakeoff.tests.helpers import write_wav


class FakeBackend:
    name = "fake"
    model = "fake-model"

    def __init__(self, text=" engine seven fourteen \n", fail=None, delay=0.0):
        self.text, self.fail, self.delay = text, fail, delay
        self.seen = []                   # (path, bytes) per call
        self.active = self.max_active = 0
        self._lock = threading.Lock()

    def transcribe(self, path):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.seen.append((path, pathlib.Path(path).read_bytes()))
            time.sleep(self.delay)
            if self.fail:
                raise RuntimeError(self.fail)
            return self.text
        finally:
            with self._lock:
                self.active -= 1


def multipart(fields, boundary="testboundary"):
    """fields: [(name, filename or None, bytes)] -> (content type, body)."""
    out = []
    for name, filename, data in fields:
        disp = 'form-data; name="%s"' % name + ('; filename="%s"' % filename if filename else "")
        out.append(b"--%s\r\nContent-Disposition: %s\r\n\r\n%s\r\n" % (boundary.encode(), disp.encode(), data))
    out.append(b"--%s--\r\n" % boundary.encode())
    return "multipart/form-data; boundary=%s" % boundary, b"".join(out)


class ServerCase(unittest.TestCase):
    backend_class = FakeBackend
    backend_kwargs = {}

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.wav = self.root / "clip.wav"
        write_wav(self.wav, 1.0)
        self.backend = self.backend_class(**self.backend_kwargs)
        self.server = serve.make_server(self.backend, port=0)
        self.port = self.server.server_address[1]
        self.url = "http://127.0.0.1:%d/inference" % self.port
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def request(self, method, path, body=None, ctype=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Content-Type": ctype} if ctype else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp.status, data

    def post_wav(self, fields=None):
        ctype, body = multipart(fields if fields is not None
                                else [("file", "clip.wav", self.wav.read_bytes())])
        status, data = self.request("POST", "/inference", body, ctype)
        return status, json.loads(data)


class TestServer(ServerCase):
    def test_inference_returns_the_backends_text_and_time(self):
        status, reply = self.post_wav()
        self.assertEqual(status, 200)
        self.assertEqual(reply["text"], " engine seven fourteen \n")
        self.assertIsInstance(reply["infer_s"], float)
        self.assertGreaterEqual(reply["infer_s"], 0.0)

    def test_backend_gets_the_posted_audio_unchanged(self):
        self.post_wav()
        [(_, data)] = self.backend.seen
        self.assertEqual(data, self.wav.read_bytes())

    def test_the_audio_file_is_deleted_after_the_request(self):
        self.post_wav()
        [(path, _)] = self.backend.seen
        self.assertFalse(pathlib.Path(path).exists())

    def test_binds_to_loopback_by_default(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_health_names_backend_model_and_counts_requests(self):
        self.post_wav()
        status, data = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data), {"ok": True, "backend": "fake", "model": "fake-model",
                                            "requests": 1})

    def test_missing_file_field_is_400(self):
        status, reply = self.post_wav([("response_format", None, b"json")])
        self.assertEqual(status, 400)
        self.assertIn("file", reply["error"])
        self.assertEqual(self.backend.seen, [])

    def test_body_that_is_not_multipart_is_400(self):
        status, data = self.request("POST", "/inference", self.wav.read_bytes(), "audio/wav")
        self.assertEqual(status, 400)
        self.assertIn("multipart", json.loads(data)["error"])

    def test_unknown_path_is_404(self):
        status, _ = self.request("GET", "/nope")
        self.assertEqual(status, 404)

    def test_requests_are_served_one_at_a_time(self):
        self.backend.delay = 0.2
        threads = [threading.Thread(target=self.post_wav) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(self.backend.seen), 3)
        self.assertEqual(self.backend.max_active, 1)


class TestServerBackendFailure(ServerCase):
    backend_kwargs = {"fail": "CUDA out of memory"}

    def test_backend_error_is_500_and_the_server_keeps_serving(self):
        status, reply = self.post_wav()
        self.assertEqual(status, 500)
        self.assertIn("CUDA out of memory", reply["error"])
        self.backend.fail = None
        status, reply = self.post_wav()
        self.assertEqual(status, 200)


class TestServeCommandLine(unittest.TestCase):
    def test_unknown_backend_exits_nonzero_and_lists_the_known_ones(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            serve.main(["--backend", "nope", "--model", "x", "--port", "0"])
        self.assertNotEqual(cm.exception.code, 0)
        for name in serve.BACKENDS:
            self.assertIn(name, err.getvalue())

    def test_port_is_required(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            serve.main(["--backend", sorted(serve.BACKENDS)[0], "--model", "x"])
        self.assertNotEqual(cm.exception.code, 0)


def run_client(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = client.main(argv)
    return code, out.getvalue(), err.getvalue()


class TestClient(ServerCase):
    def test_prints_the_text_stripped_and_exits_0(self):
        code, out, err = run_client([self.url, str(self.wav)])
        self.assertEqual((code, out, err), (0, "engine seven fourteen\n", ""))

    def test_server_error_exits_nonzero_with_the_status(self):
        self.backend.fail = "boom"
        code, out, err = run_client([self.url, str(self.wav)])
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("500", err)
        self.assertIn("boom", err)

    def test_missing_wav_exits_nonzero(self):
        code, out, err = run_client([self.url, str(self.root / "absent.wav")])
        self.assertNotEqual(code, 0)
        self.assertIn("absent.wav", err)
        self.assertEqual(self.backend.seen, [])

    def test_runs_as_a_harness_engine_command(self):
        engine = engines.Engine("fake", (sys.executable, "-m", "bakeoff.client", self.url, "{wav}"))
        argv = [engines.expand(a, {"wav": self.wav, "out": "", "out_dir": "", "clip": "c"})
                for a in engine.command]
        m = engines.run_command(argv, self.root / "o.txt", self.root / "e.txt", 30)
        self.assertEqual(m.status, "ok", (self.root / "e.txt").read_text())
        self.assertEqual((self.root / "o.txt").read_text(), "engine seven fourteen\n")


class OtherServerCase(unittest.TestCase):
    """whisper.cpp's whisper-server answers the same request; a stand-in checks the contract."""

    def serve(self, status, body):
        seen = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
                    b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + raw)
                seen["fields"] = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
                                  for p in msg.iter_parts()}
                seen["path"] = self.path
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return "http://127.0.0.1:%d/inference" % server.server_address[1], seen

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.wav = pathlib.Path(self._tmp.name) / "clip.wav"
        write_wav(self.wav, 0.5)


class TestClientAgainstOtherServers(OtherServerCase):
    def test_sends_file_and_asks_for_json(self):
        url, seen = self.serve(200, b'{"text": " Medic 714 \\n"}')
        code, out, _ = run_client([url, str(self.wav)])
        self.assertEqual((code, out), (0, "Medic 714\n"))
        self.assertEqual(seen["path"], "/inference")
        self.assertEqual(seen["fields"]["file"], self.wav.read_bytes())
        self.assertEqual(seen["fields"]["response_format"], b"json")

    def test_reply_without_text_exits_nonzero(self):
        url, _ = self.serve(200, b'{"result": "x"}')
        code, out, err = run_client([url, str(self.wav)])
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("text", err)

    def test_reply_that_is_not_json_exits_nonzero(self):
        url, _ = self.serve(200, b"<html>")
        code, _, err = run_client([url, str(self.wav)])
        self.assertNotEqual(code, 0)
        self.assertIn("JSON", err)

    def test_connection_refused_exits_nonzero(self):
        url, _ = self.serve(200, b"{}")
        dead = url.rsplit(":", 1)[0] + ":1/inference"
        code, _, err = run_client([dead, str(self.wav)])
        self.assertNotEqual(code, 0)
        self.assertIn("cannot reach", err)


# ------------------------------------------------------------ the backends ----
# The real speech libraries are not installed here; fakes stand in for them in
# sys.modules, so the backends' calls into NeMo, qwen-asr, torch and librosa are
# checked before a GPU ever runs them.


EOS = 9
PIECES = {5: "engine", 6: " seven", 7: " oh", EOS: "<end>", 0: "<pad>"}


class FakeTensor:
    """As much of a tensor as the token scores use: a nested list with a shape."""

    def __init__(self, data):
        self.data = data

    @property
    def shape(self):
        return (len(self.data), len(self.data[0])) if self.data and isinstance(self.data[0], list) else (len(self.data),)

    def __getitem__(self, i):
        v = self.data[i]
        return FakeTensor(v) if isinstance(v, list) else v

    def tolist(self):
        return self.data

    def float(self):
        return self

    def exp(self):
        return FakeTensor([math.exp(v) for v in self.data])

    def __mul__(self, other):
        return FakeTensor([a * b for a, b in zip(self.data, other.data)])

    def __neg__(self):
        return FakeTensor([-v for v in self.data])

    def sum(self):
        return sum(self.data)


def log_softmax(t, dim):
    assert dim == -1
    top = math.log(sum(math.exp(v) for v in t.data))
    return FakeTensor([v - top for v in t.data])


def step(chosen, p):
    """Logits over ten tokens that give `chosen` the probability p and share the rest."""
    return [math.log(p) if i == chosen else math.log((1 - p) / 9) for i in range(10)]


def entropy(p):
    return -(p * math.log(p) + 9 * ((1 - p) / 9) * math.log((1 - p) / 9))


class FakeLibs:
    def __init__(self, cuda=False):
        self.calls = []
        calls = self.calls
        # what the model writes, one row per piece of audio: (token IDs, each step's logits)
        self.rows = [([5, 6, EOS], [step(5, 0.9), step(6, 0.5), step(EOS, 0.99)])]
        self.gives_logits = True
        self.samples = 16000                 # the clip's length: one second
        self.generate_kw = []                # what each generate was given, the prompt left out

        def load(path, sr=None, mono=None):
            calls.append(("librosa.load", path, sr, mono))
            return [0.0] * self.samples, sr

        class Hyp:
            def __init__(self, text):
                self.text = text

        class NemoModel:
            def cuda(self):
                calls.append(("nemo.cuda",))
                return self

            def eval(self):
                calls.append(("nemo.eval",))
                return self

            def transcribe(self, audio, verbose=True):
                calls.append(("nemo.transcribe", len(audio), verbose))
                return [Hyp(" medic seven fourteen ")]

        class ASRModel:
            @staticmethod
            def from_pretrained(model_name):
                calls.append(("nemo.from_pretrained", model_name))
                return NemoModel()

            @staticmethod
            def restore_from(restore_path):
                calls.append(("nemo.restore_from", restore_path))
                return NemoModel()

        def generate(**kw):
            # transformers' generate, as the library's model calls it (qwen-asr 0.0.6,
            # modeling_qwen3_asr.py line 1353): logits only when asked for
            calls.append(("thinker.generate", sorted(k for k in kw if k != "input_ids")))
            self.generate_kw.append({k: v for k, v in kw.items() if k != "input_ids"})
            most = kw["max_new_tokens"]          # a row stops there, as transformers stops it
            rows = [(row[:most], steps[:most]) for row, steps in self.rows]
            return types.SimpleNamespace(
                sequences=FakeTensor([[101, 102, 103] + row for row, _ in rows]),
                logits=tuple([FakeTensor(steps[t]) for _, steps in rows]
                             for t in range(max(len(steps) for _, steps in rows)))
                if kw.get("output_logits") and self.gives_logits else None)

        class Layer:
            """An encoder layer as torch calls one: its pre-hooks may change what it is given."""

            def __init__(self):
                self.hooks, self.given = [], []

            def register_forward_pre_hook(self, hook, with_kwargs=False):
                assert with_kwargs
                self.hooks.append(hook)

            def __call__(self, *args, **kwargs):
                for hook in self.hooks:
                    changed = hook(self, args, kwargs)
                    if changed is not None:
                        args, kwargs = changed
                self.given.append((args, kwargs))

        class Tower:
            n_window_infer = 800

            def __init__(self):
                self.layers = [Layer(), Layer()]
                self.config = types.SimpleNamespace(_attn_implementation=self_attention())
                if self_builds_mask():
                    self._prepare_attention_mask = lambda hidden, ends: ("mask for", hidden, ends)

        self.attention, self.builds_mask, self.layer_mask = "sdpa", True, None
        self_attention, self_builds_mask = (lambda: self.attention), (lambda: self.builds_mask)

        class QwenModel:
            def __init__(self):
                self.model = types.SimpleNamespace(thinker=types.SimpleNamespace(generate=generate, audio_tower=Tower()))
                self.processor = types.SimpleNamespace(tokenizer=types.SimpleNamespace(
                    decode=lambda ids: "".join(PIECES[i] for i in ids)))

            def transcribe(self, audio, language=None, **given):
                calls.append(("qwen.transcribe", audio[1], language, *sorted(given.items())))
                if self.encodes:                 # as the library's encoder calls its layers (lines 728 to 732)
                    for layer in self.model.thinker.audio_tower.layers:
                        layer("hidden", "block ends", **({"attention_mask": outer.layer_mask} if outer.layer_mask else {}))
                if self.generates:
                    self.model.thinker.generate(input_ids=FakeTensor([[101, 102, 103]] * len(self_rows())),
                                                return_dict_in_generate=True, max_new_tokens=256,
                                                eos_token_id=[EOS, 8])
                return [types.SimpleNamespace(text="engine seven oh ate", language=language or "")]

        self_rows = lambda: self.rows
        QwenModel.generates = QwenModel.encodes = True
        self.QwenModel = QwenModel
        outer = self

        class Qwen3ASRModel:
            @staticmethod
            def from_pretrained(model, **kw):
                calls.append(("qwen.from_pretrained", model, kw))
                return QwenModel()

        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: cuda)
        torch.bfloat16, torch.float32 = "bfloat16", "float32"
        torch.log_softmax = log_softmax
        librosa = types.ModuleType("librosa")
        librosa.load = load
        asr = types.ModuleType("nemo.collections.asr")
        asr.models = types.SimpleNamespace(ASRModel=ASRModel)
        nemo = types.ModuleType("nemo")
        collections = types.ModuleType("nemo.collections")
        nemo.collections, collections.asr = collections, asr
        qwen_asr = types.ModuleType("qwen_asr")
        qwen_asr.Qwen3ASRModel = Qwen3ASRModel
        self.modules = {"torch": torch, "librosa": librosa, "nemo": nemo, "nemo.collections": collections,
                        "nemo.collections.asr": asr, "qwen_asr": qwen_asr}

    def installed(self):
        return mock.patch.dict(sys.modules, self.modules)

    def names(self):
        return [c[0] for c in self.calls]


class TestNemoBackend(unittest.TestCase):
    def test_a_local_nemo_file_is_restored_not_fetched(self):
        libs = FakeLibs()
        with libs.installed():
            serve.NemoBackend("/home/ubuntu/asr/models/parakeet-tdt-0.6b-v3.nemo")
        self.assertIn(("nemo.restore_from", "/home/ubuntu/asr/models/parakeet-tdt-0.6b-v3.nemo"), libs.calls)
        self.assertNotIn("nemo.from_pretrained", libs.names())

    def test_a_hub_id_is_fetched(self):
        libs = FakeLibs()
        with libs.installed():
            serve.NemoBackend("nvidia/parakeet-tdt-0.6b-v3")
        self.assertIn(("nemo.from_pretrained", "nvidia/parakeet-tdt-0.6b-v3"), libs.calls)

    def test_moves_to_the_gpu_when_there_is_one_and_evaluates(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            serve.NemoBackend("nvidia/parakeet-tdt-0.6b-v3")
        self.assertIn("nemo.cuda", libs.names())
        self.assertIn("nemo.eval", libs.names())

    def test_transcribes_16k_mono_audio_and_returns_the_text(self):
        libs = FakeLibs()
        with libs.installed():
            b = serve.NemoBackend("nvidia/parakeet-tdt-0.6b-v3")
            text = b.transcribe("/tmp/clip.wav")
        self.assertEqual(text, " medic seven fourteen ")
        self.assertIn(("librosa.load", "/tmp/clip.wav", 16000, True), libs.calls)
        self.assertIn(("nemo.transcribe", 1, False), libs.calls)


class TestQwenBackend(unittest.TestCase):
    def test_on_a_gpu_loads_bfloat16_on_cuda(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            serve.QwenBackend("/home/ubuntu/asr/models/qwen3-asr-1.7b", language="English")
        [(_, model, kw)] = [c for c in libs.calls if c[0] == "qwen.from_pretrained"]
        self.assertEqual(model, "/home/ubuntu/asr/models/qwen3-asr-1.7b")
        self.assertEqual((kw["dtype"], kw["device_map"]), ("bfloat16", "cuda:0"))

    def test_the_longest_transcript_is_256_tokens_unless_stated(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            serve.QwenBackend("m", language="English")
            serve.QwenBackend("m", language="English", max_new_tokens=512)
        self.assertEqual([kw["max_new_tokens"] for c, _, kw in libs.calls if c == "qwen.from_pretrained"], [256, 512])

    def test_without_a_gpu_loads_float32_on_the_cpu(self):
        libs = FakeLibs(cuda=False)
        with libs.installed():
            serve.QwenBackend("Qwen/Qwen3-ASR-0.6B")
        [(_, _, kw)] = [c for c in libs.calls if c[0] == "qwen.from_pretrained"]
        self.assertEqual((kw["dtype"], kw["device_map"]), ("float32", "cpu"))

    def test_passes_16k_audio_and_the_language_and_returns_the_text(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            b = serve.QwenBackend("Qwen/Qwen3-ASR-0.6B", language="English")
            text = b.transcribe("/tmp/clip.wav")
        self.assertEqual(text, "engine seven oh ate")
        self.assertIn(("librosa.load", "/tmp/clip.wav", 16000, True), libs.calls)
        self.assertIn(("qwen.transcribe", 16000, "English"), libs.calls)


# ------------------------------------------- context words and the language ----
# ADR 0015 action 14, stage 0's S3 and S4: context words come with the request, one clip's
# at a time, from a file the harness is given; a server started without --language does
# not force one.


class ContextBackend(FakeBackend):
    takes_context = True

    def __init__(self, **kw):
        super().__init__(**kw)
        self.contexts = []

    def transcribe(self, path, context=None):
        self.contexts.append(context)
        return super().transcribe(path)


class ContextCase(ServerCase):
    backend_class = ContextBackend

    def wav_and(self, *fields):
        return [("file", "clip.wav", self.wav.read_bytes()), *fields]

    def context_file(self, mapping):
        path = self.root / "context.json"
        path.write_text(json.dumps(mapping))
        return str(path)


class TestServerContext(ContextCase):
    def test_a_context_field_reaches_the_backend_and_the_reply_says_how_long_it_was(self):
        words = "Medic 799, Paramedic Engine 799"
        status, reply = self.post_wav(self.wav_and(("context", None, words.encode())))
        self.assertEqual(status, 200)
        self.assertEqual(self.backend.contexts, [words])
        self.assertEqual(reply["context_chars"], len(words))
        self.assertEqual(reply["text"], " engine seven fourteen \n")

    def test_without_a_context_field_the_backend_gets_none_and_the_reply_is_as_before(self):
        status, reply = self.post_wav()
        self.assertEqual(status, 200)
        self.assertEqual(self.backend.contexts, [None])
        self.assertEqual(sorted(reply), ["infer_s", "text"])

    def test_an_empty_context_field_is_no_context(self):
        status, reply = self.post_wav(self.wav_and(("context", None, b"  ")))
        self.assertEqual(status, 200)
        self.assertEqual(self.backend.contexts, [None])
        self.assertNotIn("context_chars", reply)

    def test_context_that_is_not_utf8_is_400_and_nothing_is_transcribed(self):
        status, reply = self.post_wav(self.wav_and(("context", None, b"\xff\xfe")))
        self.assertEqual(status, 400)
        self.assertIn("context", reply["error"])
        self.assertEqual(self.backend.seen, [])


class TestServerContextRefused(ServerCase):
    def test_a_backend_that_takes_no_context_refuses_it_and_transcribes_nothing(self):
        status, reply = self.post_wav([("file", "clip.wav", self.wav.read_bytes()),
                                       ("context", None, b"Medic 799")])
        self.assertEqual(status, 400)
        self.assertIn("context", reply["error"])
        self.assertIn("fake", reply["error"])
        self.assertEqual(self.backend.seen, [])

    def test_the_reply_without_context_has_the_text_and_the_time_and_nothing_else(self):
        _, reply = self.post_wav()
        self.assertEqual(sorted(reply), ["infer_s", "text"])


class TestQwenBackendContextAndLanguage(unittest.TestCase):
    def test_context_words_go_to_the_library_as_its_context(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            b = serve.QwenBackend("m", language="English")
            text = b.transcribe("/tmp/clip.wav", context="Medic 799, Paramedic Engine 799")
        self.assertEqual(text, "engine seven oh ate")
        self.assertIn(("qwen.transcribe", 16000, "English", ("context", "Medic 799, Paramedic Engine 799")),
                      libs.calls)

    def test_without_context_the_library_is_called_as_before(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            serve.QwenBackend("m", language="English").transcribe("/tmp/clip.wav")
            serve.QwenBackend("m", language="English").transcribe("/tmp/clip.wav", context=None)
        self.assertEqual([c for c in libs.calls if c[0] == "qwen.transcribe"],
                         [("qwen.transcribe", 16000, "English")] * 2)

    def test_the_qwen_backend_takes_context_and_the_nemo_backend_does_not(self):
        self.assertTrue(serve.QwenBackend.takes_context)
        self.assertFalse(getattr(serve.NemoBackend, "takes_context", False))

    def test_started_without_a_language_none_is_forced(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            serve.QwenBackend("m").transcribe("/tmp/clip.wav")
        self.assertIn(("qwen.transcribe", 16000, None), libs.calls)


class TestClientContext(ContextCase):
    def test_sends_the_clips_words_from_the_file_joined_as_words(self):
        f = self.context_file({"c1": ["Medic 799", "Paramedic Engine 799"], "c2": ["Truck 799"]})
        code, out, err = run_client([self.url, str(self.wav), "--context-file", f, "--clip", "c1"])
        self.assertEqual((code, out, err), (0, "engine seven fourteen\n", ""))
        self.assertEqual(self.backend.contexts, ["Medic 799, Paramedic Engine 799"])

    def test_a_string_in_the_file_is_sent_as_it_is(self):
        f = self.context_file({"c1": "Medic 799 Paramedic Engine 799"})
        code, _, _ = run_client([self.url, str(self.wav), "--context-file", f, "--clip", "c1"])
        self.assertEqual(code, 0)
        self.assertEqual(self.backend.contexts, ["Medic 799 Paramedic Engine 799"])

    def test_the_star_entry_serves_every_clip_without_its_own(self):
        f = self.context_file({"*": ["Medic 799", "Truck 799"], "c2": ["Engine 799"]})
        for clip in ("c1", "c2"):
            self.assertEqual(run_client([self.url, str(self.wav), "--context-file", f, "--clip", clip])[0], 0)
        self.assertEqual(self.backend.contexts, ["Medic 799, Truck 799", "Engine 799"])

    def test_a_clip_with_an_empty_list_is_sent_without_context(self):
        f = self.context_file({"c1": []})
        code, out, _ = run_client([self.url, str(self.wav), "--context-file", f, "--clip", "c1"])
        self.assertEqual((code, out), (0, "engine seven fourteen\n"))
        self.assertEqual(self.backend.contexts, [None])

    def test_a_clip_the_file_does_not_name_exits_nonzero_and_nothing_is_sent(self):
        f = self.context_file({"c2": ["Engine 799"]})
        code, out, err = run_client([self.url, str(self.wav), "--context-file", f, "--clip", "c1"])
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("c1", err)
        self.assertEqual(self.backend.seen, [])

    def test_a_file_that_is_not_a_mapping_of_words_exits_nonzero(self):
        for bad in ("[1, 2]", "{not json", json.dumps({"c1": [1, 2]}), json.dumps({"c1": {"a": 1}})):
            path = self.root / "bad.json"
            path.write_text(bad)
            code, out, err = run_client([self.url, str(self.wav), "--context-file", str(path), "--clip", "c1"])
            with self.subTest(bad=bad):
                self.assertNotEqual(code, 0)
                self.assertIn("bad.json", err)
        self.assertEqual(self.backend.seen, [])

    def test_a_missing_file_exits_nonzero(self):
        code, _, err = run_client([self.url, str(self.wav), "--context-file", str(self.root / "none.json"),
                                   "--clip", "c1"])
        self.assertNotEqual(code, 0)
        self.assertIn("none.json", err)

    def test_a_context_file_needs_the_clip_id(self):
        f = self.context_file({"c1": ["Medic 799"]})
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            client.main([self.url, str(self.wav), "--context-file", f])
        self.assertEqual(cm.exception.code, 2)


class TestClientContextAgainstOtherServers(OtherServerCase):
    def test_without_the_option_the_request_is_the_two_fields_it_always_was(self):
        url, seen = self.serve(200, b'{"text": "x"}')
        run_client([url, str(self.wav)])
        self.assertEqual(sorted(seen["fields"]), ["file", "response_format"])

    def test_a_server_that_does_not_say_it_took_the_context_fails_the_clip(self):
        # whisper-server would ignore the field: an arm run that way would have no context at all
        f = pathlib.Path(self._tmp.name) / "context.json"
        f.write_text(json.dumps({"c1": ["Medic 799"]}))
        url, seen = self.serve(200, b'{"text": "medic seven"}')
        code, out, err = run_client([url, str(self.wav), "--context-file", str(f), "--clip", "c1"])
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("context", err)
        self.assertEqual(seen["fields"]["context"], b"Medic 799")


# ------------------------------------------------------------ token scores ----
# ADR 0015 action 14 and H5: the model's own probability of each token it wrote, and the
# entropy of each choice, in the server's reply and in a file beside the transcript.


class DetailBackend(FakeBackend):
    TOKENS = {"id": [5, 6], "piece": ["engine", " seven"], "logprob": [-0.1, -0.7], "entropy": [0.3, 1.2]}

    def transcribe(self, path):
        super().transcribe(path)
        return {"text": " engine seven ", "language": "English", "tokens": self.TOKENS, "infer_s": "not the backend's"}


class DetailCase(ServerCase):
    backend_class = DetailBackend


class TestServerDetail(DetailCase):
    def test_what_a_backend_returns_beside_its_text_is_in_the_reply(self):
        status, reply = self.post_wav()
        self.assertEqual(status, 200)
        self.assertEqual(reply["text"], " engine seven ")
        self.assertEqual(reply["language"], "English")
        self.assertEqual(reply["tokens"], DetailBackend.TOKENS)
        self.assertIsInstance(reply["infer_s"], float)         # the server's own clock, whatever the backend says


class TestQwenBackendTokenScores(unittest.TestCase):
    def test_each_token_gets_its_log_probability_and_the_entropy_of_its_choice(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            out = serve.QwenBackend("m", language="English", token_scores=True).transcribe("/tmp/clip.wav")
        self.assertEqual(out["text"], "engine seven oh ate")
        self.assertEqual(out["language"], "English")
        tokens = out["tokens"]
        self.assertEqual(tokens["id"], [5, 6, EOS])
        self.assertEqual(tokens["piece"], ["engine", " seven", "<end>"])
        for got, p in zip(tokens["logprob"], (0.9, 0.5, 0.99)):
            self.assertAlmostEqual(got, math.log(p), places=4)
        for got, p in zip(tokens["entropy"], (0.9, 0.5, 0.99)):
            self.assertAlmostEqual(got, entropy(p), places=4)

    def test_the_models_generate_is_asked_for_its_logits_and_for_nothing_else_new(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            serve.QwenBackend("m", language="English", token_scores=True).transcribe("/tmp/clip.wav")
        self.assertIn(("thinker.generate", ["eos_token_id", "max_new_tokens", "output_logits",
                                            "return_dict_in_generate"]), libs.calls)

    def test_without_the_option_generate_is_left_alone_and_the_text_comes_back_as_before(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            text = serve.QwenBackend("m", language="English").transcribe("/tmp/clip.wav")
        self.assertEqual(text, "engine seven oh ate")
        self.assertIn(("thinker.generate", ["eos_token_id", "max_new_tokens", "return_dict_in_generate"]), libs.calls)

    def test_a_row_ends_at_its_end_token_and_rows_follow_one_another(self):
        # a long recording is transcribed in pieces, one row each; a row that ended early is padded
        libs = FakeLibs(cuda=True)
        libs.rows = [([5, EOS, 0], [step(5, 0.9), step(EOS, 0.8), step(0, 0.7)]),
                     ([6, 7, EOS], [step(6, 0.6), step(7, 0.5), step(EOS, 0.4)])]
        with libs.installed():
            tokens = serve.QwenBackend("m", token_scores=True).transcribe("/tmp/clip.wav")["tokens"]
        self.assertEqual(tokens["id"], [5, EOS, 6, 7, EOS])
        self.assertEqual(len(tokens["logprob"]), 5)
        self.assertAlmostEqual(tokens["logprob"][2], math.log(0.6), places=4)

    def test_each_call_gets_its_own_tokens(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            b = serve.QwenBackend("m", token_scores=True)
            first = b.transcribe("/tmp/a.wav")["tokens"]
            libs.rows = [([7, EOS], [step(7, 0.5), step(EOS, 0.5)])]
            second = b.transcribe("/tmp/b.wav")["tokens"]
        self.assertEqual((first["id"], second["id"]), ([5, 6, EOS], [7, EOS]))

    def test_a_call_that_never_reached_the_model_has_no_tokens(self):
        libs = FakeLibs(cuda=True)
        libs.QwenModel.generates = False
        with libs.installed():
            out = serve.QwenBackend("m", token_scores=True).transcribe("/tmp/clip.wav")
        self.assertEqual(out["tokens"], {"id": [], "piece": [], "logprob": [], "entropy": []})

    def test_a_generate_that_returns_no_logits_fails_the_call(self):
        libs = FakeLibs(cuda=True)
        libs.gives_logits = False
        with libs.installed():
            b = serve.QwenBackend("m", token_scores=True)
            with self.assertRaisesRegex(RuntimeError, "logits"):
                b.transcribe("/tmp/clip.wav")


# ------------------------------------------------- the cap on new tokens ----
# A loop writes to the limit on new tokens: 512 of them took about 15 seconds where a
# transcript takes about 1.4 (mcfrs-asr-3). A cap that grows with the audio ends a loop
# early and says so. Tested with stand-ins; not yet run on a GPU.

class TestQwenBackendTokenCap(unittest.TestCase):
    def test_generate_gets_the_base_and_so_many_tokens_for_each_second_of_audio(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            b = serve.QwenBackend("m", language="English", token_cap=(30, 12))
            b.transcribe("/tmp/one-second.wav")
            libs.samples = 40000                 # two and a half seconds
            b.transcribe("/tmp/longer.wav")
        self.assertEqual([kw["max_new_tokens"] for kw in libs.generate_kw], [42, 60])

    def test_a_part_of_a_token_is_a_whole_one(self):
        self.assertEqual(serve.token_cap((30, 12), 1.01, 256), 43)
        self.assertEqual(serve.token_cap((30, 12), 0.0, 256), 30)

    def test_the_cap_is_never_above_what_the_library_would_have_allowed(self):
        libs = FakeLibs(cuda=True)
        libs.samples = 16000 * 60
        with libs.installed():
            out = serve.QwenBackend("m", token_cap=(30, 12)).transcribe("/tmp/a-minute.wav")
        self.assertEqual([kw["max_new_tokens"] for kw in libs.generate_kw], [256])
        self.assertEqual(out["token_cap"], 256)

    def test_nothing_else_generate_is_given_changes(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            serve.QwenBackend("m", token_cap=(30, 12)).transcribe("/tmp/clip.wav")
        self.assertEqual(libs.generate_kw, [{"return_dict_in_generate": True, "max_new_tokens": 42, "eos_token_id": [EOS, 8]}])

    def test_without_the_option_generate_is_given_what_the_library_gave_it(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            text = serve.QwenBackend("m").transcribe("/tmp/clip.wav")
        self.assertEqual(libs.generate_kw, [{"return_dict_in_generate": True, "max_new_tokens": 256, "eos_token_id": [EOS, 8]}])
        self.assertEqual(text, "engine seven oh ate")

    def test_the_reply_says_the_cap_and_that_a_transcript_that_ended_did_not_reach_it(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            out = serve.QwenBackend("m", token_cap=(30, 12)).transcribe("/tmp/clip.wav")
        self.assertEqual(out, {"text": "engine seven oh ate", "token_cap": 42, "at_token_cap": False})

    def test_a_row_that_wrote_to_the_cap_without_ending_is_at_the_cap(self):
        libs = FakeLibs(cuda=True)
        libs.rows = [([5, 6, 7, 5, 6, 7], [step(5, 0.9)] * 6)]          # a loop: no end
        with libs.installed():
            out = serve.QwenBackend("m", token_cap=(4, 0)).transcribe("/tmp/clip.wav")
        self.assertEqual((out["token_cap"], out["at_token_cap"]), (4, True))

    def test_a_row_that_ended_on_the_caps_last_token_is_not_at_the_cap(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            out = serve.QwenBackend("m", token_cap=(3, 0)).transcribe("/tmp/clip.wav")      # the row is 5, 6, end
        self.assertEqual((out["token_cap"], out["at_token_cap"]), (3, False))

    def test_one_piece_of_a_long_recording_at_the_cap_is_enough(self):
        libs = FakeLibs(cuda=True)
        libs.rows = [([5, EOS, 0], [step(5, 0.9), step(EOS, 0.8), step(0, 0.7)]),
                     ([6, 7, 6], [step(6, 0.6), step(7, 0.5), step(6, 0.4)])]
        with libs.installed():
            out = serve.QwenBackend("m", token_cap=(3, 0)).transcribe("/tmp/clip.wav")
        self.assertTrue(out["at_token_cap"])

    def test_each_call_is_judged_by_itself(self):
        libs = FakeLibs(cuda=True)
        libs.rows = [([5, 6, 7, 5], [step(5, 0.9)] * 4)]
        with libs.installed():
            b = serve.QwenBackend("m", token_cap=(4, 0))
            first = b.transcribe("/tmp/a.wav")["at_token_cap"]
            libs.rows = [([5, EOS], [step(5, 0.9), step(EOS, 0.9)])]
            second = b.transcribe("/tmp/b.wav")["at_token_cap"]
        self.assertEqual((first, second), (True, False))

    def test_with_token_scores_the_reply_has_both_and_the_lists_stop_at_the_cap(self):
        libs = FakeLibs(cuda=True)
        libs.rows = [([5, 6, 7, 5, 6, 7], [step(5, 0.9)] * 6)]
        with libs.installed():
            out = serve.QwenBackend("m", language="English", token_scores=True, token_cap=(4, 0)).transcribe("/tmp/clip.wav")
        self.assertEqual(sorted(out), ["at_token_cap", "language", "text", "token_cap", "tokens"])
        self.assertEqual((out["tokens"]["id"], out["token_cap"], out["at_token_cap"]), ([5, 6, 7, 5], 4, True))
        self.assertEqual(sorted(libs.generate_kw[0]), ["eos_token_id", "max_new_tokens", "output_logits", "return_dict_in_generate"])

    def test_the_backend_says_what_it_caps_at(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            b = serve.QwenBackend("m", max_new_tokens=512, token_cap=(30, 12))
        self.assertEqual(b.notes, ["new tokens capped at 30 plus 12 for each second of audio, and never above 512"])

    def test_a_cap_that_is_not_two_numbers_above_nothing_stops_the_server_before_it_serves(self):
        libs = FakeLibs(cuda=True)
        for bad in ((0, 12), (30, -1), (30,)):
            with libs.installed(), self.assertRaisesRegex(ValueError, "token cap"):
                serve.QwenBackend("m", token_cap=bad)


class ServeMainCase(unittest.TestCase):
    """The command line hands each option to the backend, and none when none is given."""

    def run_main(self, *argv, backend="qwen"):
        made = []

        class Recording:
            name = backend

            def __init__(self, model, language=None, **options):
                self.model = model
                made.append((model, language, options))

        stub = types.SimpleNamespace(server_address=("127.0.0.1", 1), serve_forever=lambda: None,
                                     server_close=lambda: None)
        err = io.StringIO()
        with mock.patch.dict(serve.BACKENDS, {backend: Recording}), \
                mock.patch.object(serve, "make_server", lambda *a, **k: stub), contextlib.redirect_stderr(err):
            code = serve.main(["--backend", backend, "--model", "m", "--port", "1", *argv])
        return code, made, err.getvalue()


class TestServeOptions(ServeMainCase):
    def test_no_option_gives_the_backend_none(self):
        code, made, _ = self.run_main("--language", "English")
        self.assertEqual((code, made), (0, [("m", "English", {})]))

    def test_token_scores_reach_the_backend(self):
        _, made, _ = self.run_main("--token-scores", "--max-new-tokens", "512")
        self.assertEqual(made, [("m", None, {"token_scores": True, "max_new_tokens": 512})])

    def test_token_scores_are_for_the_qwen_backend(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_main("--token-scores", backend="nemo")
        self.assertNotEqual(cm.exception.code, 0)

    def test_the_token_cap_reaches_the_backend_as_its_two_numbers(self):
        _, made, _ = self.run_main("--token-cap", "30", "12")
        self.assertEqual(made, [("m", None, {"token_cap": (30.0, 12.0)})])

    def test_the_token_cap_is_for_the_qwen_backend(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_main("--token-cap", "30", "12", backend="nemo")
        self.assertNotEqual(cm.exception.code, 0)


class TestClientScores(DetailCase):
    def test_the_scores_go_to_the_file_and_the_text_to_stdout_as_before(self):
        path = self.root / "out" / "c1.scores.json"
        path.parent.mkdir()
        code, out, err = run_client([self.url, str(self.wav), "--scores", str(path)])
        self.assertEqual((code, out, err), (0, "engine seven\n", ""))
        saved = json.loads(path.read_text())
        self.assertEqual(saved["tokens"], DetailBackend.TOKENS)
        self.assertEqual(saved["language"], "English")
        self.assertIsInstance(saved["infer_s"], float)
        self.assertNotIn("text", saved)

    def test_a_failed_request_leaves_no_scores_from_an_earlier_run(self):
        path = self.root / "c1.scores.json"
        path.write_text("{}")
        self.backend.fail = "boom"
        code, _, _ = run_client([self.url, str(self.wav), "--scores", str(path)])
        self.assertNotEqual(code, 0)
        self.assertFalse(path.exists())


    def test_a_path_that_cannot_be_written_exits_nonzero_with_the_reason(self):
        code, out, err = run_client([self.url, str(self.wav), "--scores", str(self.root / "no-folder" / "c1.json")])
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("no-folder", err)


class TestClientScoresFromAServerWithoutThem(ServerCase):
    def test_a_reply_without_token_scores_fails_the_clip_and_writes_no_file(self):
        path = self.root / "c1.scores.json"
        code, out, err = run_client([self.url, str(self.wav), "--scores", str(path)])
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("token scores", err)
        self.assertFalse(path.exists())


# ------------------------------------------------- the encoder's windows ----
# ADR 0015 F18 and stage 0's S5: the library builds the windows' block mask and never
# hands it to the encoder's layers; --encoder-windows hands it over.


class TestQwenBackendEncoderWindows(unittest.TestCase):
    def layers(self, backend):
        return backend._asr.model.thinker.audio_tower.layers

    def test_every_layer_gets_the_mask_the_encoder_builds_from_what_the_layer_was_given(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            b = serve.QwenBackend("m", language="English", encoder_windows=True)
            text = b.transcribe("/tmp/clip.wav")
        self.assertEqual(text, "engine seven oh ate")
        for layer in self.layers(b):
            self.assertEqual(layer.given, [(("hidden", "block ends"),
                                            {"attention_mask": ("mask for", "hidden", "block ends")})])

    def test_without_the_option_the_layers_are_called_as_the_library_calls_them(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            b = serve.QwenBackend("m", language="English")
            b.transcribe("/tmp/clip.wav")
        for layer in self.layers(b):
            self.assertEqual((layer.hooks, layer.given), ([], [(("hidden", "block ends"), {})]))
        self.assertEqual(b.notes, [])

    def test_a_mask_the_library_itself_gives_is_left_alone(self):
        libs = FakeLibs(cuda=True)
        libs.layer_mask = "the library's own"
        with libs.installed():
            b = serve.QwenBackend("m", encoder_windows=True)
            with self.assertRaisesRegex(RuntimeError, "windows"):     # and the call says nothing was applied
                b.transcribe("/tmp/clip.wav")
        self.assertEqual(self.layers(b)[0].given, [(("hidden", "block ends"), {"attention_mask": "the library's own"})])

    def test_the_backend_says_what_it_applied(self):
        libs = FakeLibs(cuda=True)
        with libs.installed():
            b = serve.QwenBackend("m", encoder_windows=True)
        [note] = b.notes
        self.assertIn("block mask", note)
        self.assertIn("2 encoder layers", note)
        self.assertIn("n_window_infer 800", note)
        self.assertIn("sdpa", note)

    def test_an_encoder_without_the_mask_builder_stops_the_server_before_it_serves(self):
        libs = FakeLibs(cuda=True)
        libs.builds_mask = False
        with libs.installed(), self.assertRaisesRegex(RuntimeError, "_prepare_attention_mask"):
            serve.QwenBackend("m", encoder_windows=True)

    def test_a_call_whose_encoder_never_took_the_mask_fails(self):
        libs = FakeLibs(cuda=True)
        libs.QwenModel.encodes = False           # the hooks are there and nothing called them
        with libs.installed():
            b = serve.QwenBackend("m", encoder_windows=True)
            with self.assertRaisesRegex(RuntimeError, "windows"):
                b.transcribe("/tmp/clip.wav")

    def test_under_flash_attention_2_nothing_is_added_and_the_note_says_so(self):
        libs = FakeLibs(cuda=True)
        libs.attention = "flash_attention_2"
        with libs.installed():
            b = serve.QwenBackend("m", encoder_windows=True)
            b.transcribe("/tmp/clip.wav")
        self.assertEqual(self.layers(b)[0].hooks, [])
        self.assertIn("flash_attention_2", b.notes[0])


class TestServeWindowsOption(ServeMainCase):
    def test_encoder_windows_reach_the_backend(self):
        _, made, _ = self.run_main("--encoder-windows", "--language", "English")
        self.assertEqual(made, [("m", "English", {"encoder_windows": True})])

    def test_encoder_windows_are_for_the_qwen_backend(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_main("--encoder-windows", backend="nemo")
        self.assertNotEqual(cm.exception.code, 0)

    def test_a_backends_notes_are_printed_when_it_has_loaded(self):
        class Noted:
            name, notes = "qwen", ["the encoder's windows applied by block mask"]

            def __init__(self, model, language=None, **options):
                self.model = model

        stub = types.SimpleNamespace(server_address=("127.0.0.1", 1), serve_forever=lambda: None,
                                     server_close=lambda: None)
        err = io.StringIO()
        with mock.patch.dict(serve.BACKENDS, {"qwen": Noted}), \
                mock.patch.object(serve, "make_server", lambda *a, **k: stub), contextlib.redirect_stderr(err):
            serve.main(["--backend", "qwen", "--model", "m", "--port", "1"])
        self.assertIn("serve: the encoder's windows applied by block mask\n", err.getvalue())


if __name__ == "__main__":
    unittest.main()
