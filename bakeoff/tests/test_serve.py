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
    backend_kwargs = {}

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.wav = self.root / "clip.wav"
        write_wav(self.wav, 1.0)
        self.backend = FakeBackend(**self.backend_kwargs)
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


class TestClientAgainstOtherServers(unittest.TestCase):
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


class FakeLibs:
    def __init__(self, cuda=False):
        self.calls = []
        calls = self.calls

        def load(path, sr=None, mono=None):
            calls.append(("librosa.load", path, sr, mono))
            return [0.0] * 16000, sr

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

        class QwenModel:
            def transcribe(self, audio, language=None):
                calls.append(("qwen.transcribe", audio[1], language))
                return [types.SimpleNamespace(text="engine seven oh ate", language="English")]

        class Qwen3ASRModel:
            @staticmethod
            def from_pretrained(model, **kw):
                calls.append(("qwen.from_pretrained", model, kw))
                return QwenModel()

        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: cuda)
        torch.bfloat16, torch.float32 = "bfloat16", "float32"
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


if __name__ == "__main__":
    unittest.main()
