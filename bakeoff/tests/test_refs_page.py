"""The reference-typing page: play each clip, type what was said, save it to refs/<clip>.txt.

A real server on a free loopback port, over a corpus selected from a synthetic spool.
"""
import contextlib
import http.client
import io
import json
import os
import pathlib
import stat
import subprocess
import tempfile
import threading
import unittest

from bakeoff import cli, corpus, refs_page
from bakeoff.tests.helpers import add_transmission, utc

DISPATCH = 4005
SAID = "engine seven fourteen house fire"


class PageCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self._tmp.name)
        spool, self.corpus = root / "spool", root / "corpus"
        add_transmission(spool, utc(2026, 12, 2, 0, 45, 12), DISPATCH, 2.0, tag="Test Disp")
        add_transmission(spool, utc(2026, 12, 2, 0, 50, 0), DISPATCH, 3.0, tag="Test Disp")
        self.ids = [c["id"] for c in corpus.select(spool, self.corpus, {DISPATCH}).selected]
        self.server = refs_page.make_server(self.corpus, port=0)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._tmp.cleanup()

    def request(self, method, path, body=None, headers=None, host=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.putrequest(method, path, skip_host=host is not None)
            if host is not None:
                conn.putheader("Host", host)
            data = body.encode() if isinstance(body, str) else body
            for k, v in (headers or {}).items():
                conn.putheader(k, v)
            if data is not None:
                conn.putheader("Content-Length", str(len(data)))
            conn.endheaders(data)
            r = conn.getresponse()
            return r.status, r.getheader("Content-Type") or "", r.read()
        finally:
            conn.close()

    def clips(self):
        status, _, body = self.request("GET", "/api/clips")
        self.assertEqual(status, 200)
        return json.loads(body)

    def ref(self, i):
        return self.corpus / "refs" / (self.ids[i] + ".txt")


class TestServing(PageCase):
    def test_listens_on_loopback_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_the_page_is_html(self):
        status, ctype, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertTrue(ctype.startswith("text/html"))
        self.assertIn(b"<textarea", body)

    def test_clips_are_listed_in_manifest_order_with_their_reference_text(self):
        self.ref(1).write_text(SAID + "\n")
        clips = self.clips()
        self.assertEqual([c["id"] for c in clips], self.ids)
        self.assertEqual([c["text"] for c in clips], ["", SAID])
        self.assertEqual([c["typed"] for c in clips], [False, True])
        self.assertEqual(clips[0]["tag"], "Test Disp")
        self.assertEqual(clips[0]["duration_s"], 2.0)

    def test_a_clip_is_served_as_its_wav_bytes(self):
        status, ctype, body = self.request("GET", "/clips/%s.wav" % self.ids[0])
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "audio/wav")
        self.assertEqual(body, (self.corpus / "clips" / (self.ids[0] + ".wav")).read_bytes())

    def test_only_manifest_clips_are_served(self):
        (self.corpus / "clips" / "stray.wav").write_bytes(b"RIFF")
        for path in ("/clips/stray.wav", "/clips/..%2Fmanifest.json", "/clips/../manifest.json",
                     "/manifest.json", "/refs/%s.txt" % self.ids[0]):
            self.assertEqual(self.request("GET", path)[0], 404, path)


class TestSaving(PageCase):
    def put(self, i, text, **kw):
        return self.request("PUT", "/refs/%s" % (self.ids[i] if isinstance(i, int) else i), text,
                            {"Content-Type": "text/plain; charset=utf-8"}, **kw)

    def test_saving_writes_the_reference_and_the_list_shows_it_typed(self):
        status, _, body = self.put(0, "  %s \n" % SAID)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"text": SAID, "typed": True, "skipped": False})
        self.assertEqual(self.ref(0).read_text(), SAID + "\n")
        self.assertEqual([c["typed"] for c in self.clips()], [True, False])

    def test_saving_an_empty_box_leaves_the_clip_untyped(self):
        self.ref(0).write_text(SAID + "\n")
        status, _, body = self.put(0, "  \n")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"text": "", "typed": False, "skipped": True})
        self.assertEqual(self.ref(0).read_text(), "")

    def test_a_changed_reference_drops_its_stale_matched_fields(self):
        fields = self.corpus / "refs" / (self.ids[0] + ".fields.json")
        self.ref(0).write_text(SAID + "\n")
        fields.write_text('{"units": [], "call_type": null, "address": null}\n')
        self.put(0, SAID)                          # unchanged: the fields still fit it
        self.assertTrue(fields.exists())
        self.put(0, SAID + " twelve oh four example road")
        self.assertFalse(fields.exists())

    def test_references_are_private_whatever_the_servers_umask(self):
        old = os.umask(0o002)
        try:
            self.put(0, SAID)
        finally:
            os.umask(old)
        self.assertEqual(stat.S_IMODE(self.ref(0).stat().st_mode), 0o640)

    def test_an_unknown_clip_is_not_written(self):
        for clip_id in ("nope", "..%2Fmanifest", "%s.txt" % self.ids[0]):
            self.assertEqual(self.put(clip_id, SAID)[0], 404, clip_id)
        self.assertEqual(sorted(p.name for p in (self.corpus / "refs").iterdir()),
                         sorted(i + ".txt" for i in self.ids))

    def test_an_oversized_or_undecodable_body_is_refused(self):
        self.assertEqual(self.put(0, "x" * (refs_page.MAX_REF_BYTES + 1))[0], 413)
        self.assertEqual(self.put(0, b"\xff\xfe engine")[0], 400)
        self.assertEqual(self.ref(0).read_text(), "")


class TestDrafts(PageCase):
    """Untyped clips open with one engine's transcript to correct; engines take turns, unnamed."""

    def run_engine(self, name, texts):
        run = self.corpus / "runs" / name
        run.mkdir(parents=True)
        (run / "results.json").write_text('{"clips": []}')
        for i, text in texts.items():
            (run / (self.ids[i] + ".txt")).write_text(text + "\n")

    def put(self, i, text):
        return self.request("PUT", "/refs/%s" % self.ids[i], text)

    def test_without_engine_runs_there_is_no_draft(self):
        self.assertEqual([c["draft"] for c in self.clips()], [None, None])

    def test_drafts_rotate_through_the_engines_in_manifest_order(self):
        self.run_engine("alpha", {0: "alpha heard zero", 1: "alpha heard one"})
        self.run_engine("bravo", {0: "bravo heard zero", 1: "bravo heard one"})
        self.assertEqual([c["draft"] for c in self.clips()], ["alpha heard zero", "bravo heard one"])

    def test_the_page_is_not_told_which_engine_drafted(self):
        self.run_engine("alpha", {0: "heard zero", 1: "heard one"})
        self.assertNotIn(b"alpha", self.request("GET", "/api/clips")[2])

    def test_an_engine_with_no_transcript_passes_its_turn_to_the_next(self):
        self.run_engine("alpha", {0: "alpha heard zero", 1: "alpha heard one"})
        self.run_engine("bravo", {0: "bravo heard zero", 1: ""})
        self.assertEqual(self.clips()[1]["draft"], "alpha heard one")

    def test_a_typed_clip_offers_no_draft(self):
        self.run_engine("alpha", {0: "alpha heard zero", 1: "alpha heard one"})
        self.ref(0).write_text(SAID + "\n")
        self.assertIsNone(self.clips()[0]["draft"])

    def test_saving_records_which_engine_drafted_the_reference(self):
        self.run_engine("alpha", {0: "alpha heard zero", 1: "alpha heard one"})
        self.run_engine("bravo", {0: "bravo heard zero", 1: "bravo heard one"})
        self.put(1, SAID)
        self.assertEqual(corpus.draft_record(self.corpus, self.ids[1]), {"engine": "bravo"})
        self.assertIsNone(corpus.draft_record(self.corpus, self.ids[0]))

    def test_the_first_record_stands_when_the_reference_is_saved_again(self):
        self.run_engine("alpha", {0: "alpha heard zero", 1: "alpha heard one"})
        self.put(0, SAID)
        (self.corpus / "runs" / "alpha" / (self.ids[0] + ".txt")).unlink()
        self.put(0, SAID + " again")
        self.assertEqual(corpus.draft_record(self.corpus, self.ids[0]), {"engine": "alpha"})

    def test_a_reference_typed_before_drafts_existed_records_no_engine(self):
        self.ref(0).write_text(SAID + "\n")
        self.run_engine("alpha", {0: "alpha heard zero", 1: "alpha heard one"})
        self.put(0, SAID + " corrected")
        self.assertEqual(corpus.draft_record(self.corpus, self.ids[0]), {"engine": None})

    def test_a_drafted_clip_saved_empty_is_skipped_not_offered_again(self):
        self.run_engine("alpha", {0: "alpha heard zero", 1: "alpha heard one"})
        _, _, body = self.put(0, "")
        self.assertEqual(json.loads(body), {"text": "", "typed": False, "skipped": True})
        first = self.clips()[0]
        self.assertEqual((first["typed"], first["skipped"], first["draft"]), (False, True, None))
        self.assertEqual(corpus.draft_record(self.corpus, self.ids[0]), {"engine": "alpha"})


class TestOrigin(PageCase):
    """Loopback is not enough on its own: a web page could reach it through the browser."""

    def test_a_request_naming_another_host_is_refused(self):     # DNS rebinding
        self.assertEqual(self.request("GET", "/api/clips", host="evil.example:%d" % self.port)[0], 403)
        self.assertEqual(self.request("GET", "/api/clips", host="localhost:%d" % self.port)[0], 200)

    def test_a_save_from_another_origin_is_refused(self):
        status = self.request("PUT", "/refs/%s" % self.ids[0], SAID, {"Origin": "https://evil.example"})[0]
        self.assertEqual(status, 403)
        self.assertEqual(self.ref(0).read_text(), "")
        ok = self.request("PUT", "/refs/%s" % self.ids[0], SAID, {"Origin": "http://127.0.0.1:%d" % self.port})
        self.assertEqual(ok[0], 200)


class TestCommand(unittest.TestCase):
    def test_refuses_a_corpus_that_git_could_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "init", "-q", tmp], check=True)
            c = pathlib.Path(tmp) / "not-ignored"
            c.mkdir()
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = cli.main(["refs", "--corpus", str(c), "--port", "0"])
            self.assertEqual(rc, 2)
            self.assertIn("not gitignored", err.getvalue())

    def test_a_corpus_without_a_manifest_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = cli.main(["refs", "--corpus", tmp, "--port", "0"])
            self.assertEqual(rc, 2)
            self.assertIn("no manifest", err.getvalue())


if __name__ == "__main__":
    unittest.main()
