"""The merge through the Message Batches interface: submit every waiting clip as one batch,
collect the drafts later. Transcripts here are invented; no test reaches the network."""

from __future__ import annotations

import json
import re

import anthropic
import httpx2

from bakeoff import labels
from mcfrs_transcribe import corpus_merge, merge
from mcfrs_transcribe.match import Outcome, make_client
from tests.conftest import FAKE_KEY, api_error, message
from tests.test_corpus_merge import A, B, ENGINES, make_corpus

BATCH = "msgbatch_test1"
RESULTS_URL = f"https://api.anthropic.com/v1/messages/batches/{BATCH}/results"


class BatchAPI:
    """Stands in for the batch endpoints behind a real SDK client. `status` and `results`
    (custom_id -> result dict) are set by the test; `create_reply` replaces the answer to a
    submit, e.g. with an error."""

    def __init__(self):
        self.created: list[dict] = []
        self.calls: list[str] = []
        self.status, self.results, self.create_reply = "in_progress", {}, None
        self.client = make_client(api_key=FAKE_KEY, max_retries=0,
                                  http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(self._handle)))

    def _batch(self):
        ended = self.status == "ended"
        return {"id": BATCH, "type": "message_batch", "processing_status": self.status,
                "request_counts": {"processing": 0, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0},
                "created_at": "2026-12-11T15:00:00Z", "expires_at": "2026-12-12T15:00:00Z",
                "ended_at": "2026-12-11T15:30:00Z" if ended else None, "archived_at": None,
                "cancel_initiated_at": None, "results_url": RESULTS_URL if ended else None}

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        self.calls.append(f"{request.method} {path}")
        if request.method == "POST" and path == "/v1/messages/batches":
            if self.create_reply is not None:
                return self.create_reply
            self.created.append(json.loads(request.content))
            return httpx2.Response(200, json=self._batch())
        if request.method == "GET" and path == f"/v1/messages/batches/{BATCH}":
            return httpx2.Response(200, json=self._batch())
        if request.method == "GET" and path == f"/v1/messages/batches/{BATCH}/results":
            lines = [json.dumps({"custom_id": cid, "result": result}) for cid, result in self.results.items()]
            return httpx2.Response(200, text="\n".join(lines) + "\n", headers={"content-type": "application/x-jsonl"})
        raise AssertionError(f"unexpected request {request.method} {path}")

    def requests(self, n=-1):
        return self.created[n]["requests"]


def succeeded(text):
    return {"type": "succeeded", "message": json.loads(message({"text": text}).content)}


ERRORED = {"type": "errored", "error": {"type": "error", "error": {"type": "api_error", "message": "test"}}}
EXPIRED = {"type": "expired"}
RUNS = {"whisper": {A: "engine seven fourteen"}, "p25": {A: "engine 714", B: "truck 708"}}


def state_files(d):
    return sorted((d / corpus_merge.BATCHES).glob("*.json"))


def ids_by_clip(d):
    state = json.loads(state_files(d)[-1].read_text())
    return {entry["clip"]: cid for cid, entry in state["requests"].items()}


def submit(d, api, **kw):
    return corpus_merge.submit_batch(d, ENGINES, api.client, model="claude-test-model", **kw)


# --- submit ---------------------------------------------------------------------------

def test_submit_sends_one_request_per_waiting_clip_the_same_request_the_live_merge_sends(tmp_path):
    d, api = make_corpus(tmp_path, RUNS), BatchAPI()
    s = submit(d, api)
    assert (s.submitted, s.batch_id, s.stopped) == (2, BATCH, None)
    assert len(api.created) == 1 and len(api.requests()) == 2
    by_id = {r["custom_id"]: r["params"] for r in api.requests()}
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cid) for cid in by_id)      # the API's rule for an ID
    want = merge.batch_params({"whisper": "engine seven fourteen", "p25": "engine 714"}, talkgroup_name="7A2",
                              ended_at=corpus_merge.ended_at({"start": "2026-12-02T15:00:00.000Z", "duration_s": 9.0}),
                              model="claude-test-model")
    assert by_id[ids_by_clip(d)[A]] == want
    assert labels.current(d, A) is None                                         # nothing is labeled yet


def test_submit_records_the_batch_privately_with_each_requests_clip_and_transcripts(tmp_path):
    d, api = make_corpus(tmp_path, RUNS), BatchAPI()
    submit(d, api)
    (path,) = state_files(d)
    state = json.loads(path.read_text())
    assert (state["batch"], state["model"], state["collected"]) == (BATCH, "claude-test-model", None)
    assert {e["clip"]: e["transcripts"] for e in state["requests"].values()} == {
        A: {"whisper": "engine seven fourteen", "p25": "engine 714"}, B: {"p25": "truck 708"}}
    assert path.stat().st_mode & 0o007 == 0                                     # real calls: not world-readable


def test_submit_skips_labeled_clips_clips_no_engine_has_and_clips_already_in_a_batch(tmp_path):
    d, api = make_corpus(tmp_path, {"p25": {A: "engine 714"}}), BatchAPI()
    s = submit(d, api)
    assert (s.submitted, s.waiting) == (1, 1)                                   # B has no transcript yet
    again = submit(d, api)
    assert (again.submitted, again.in_batch, again.batch_id) == (0, 1, None)
    assert len(api.created) == 1                                                # no second, empty batch
    labels.add_label(d, A, "Engine 714.", tier="gold", by="frank")
    assert submit(d, api, force=False).skipped == 1


def test_submit_labels_a_clip_where_every_engine_wrote_nothing_as_no_speech_without_sending_it(tmp_path):
    d, api = make_corpus(tmp_path, {"p25": {A: "", B: "truck 708"}}), BatchAPI()
    s = submit(d, api)
    assert (s.submitted, s.written) == (1, 1)
    label = labels.current(d, A)
    assert label["text"] == "" and label["fields"] == {"no_speech": True} and label["checks"] is False
    assert [e["clip"] for e in json.loads(state_files(d)[0].read_text())["requests"].values()] == [B]


def test_submit_stops_on_a_key_error_and_records_no_batch(tmp_path):
    d, api = make_corpus(tmp_path, RUNS), BatchAPI()
    api.create_reply = api_error(401, "authentication_error")
    s = submit(d, api)
    assert (s.submitted, s.stopped) == (0, Outcome.AUTH_FAILED)
    assert state_files(d) == []
    api.create_reply = None
    assert submit(d, api).submitted == 2                                        # nothing was held back


def test_submit_honours_a_limit(tmp_path):
    d, api = make_corpus(tmp_path, RUNS), BatchAPI()
    assert submit(d, api, limit=1).submitted == 1 and len(api.requests()) == 1


# --- collect --------------------------------------------------------------------------

def test_collect_writes_nothing_while_the_batch_is_still_running(tmp_path):
    d, api = make_corpus(tmp_path, RUNS), BatchAPI()
    submit(d, api)
    s = corpus_merge.collect_batches(d, api.client)
    assert (s.pending_batches, s.written) == (1, 0)
    assert labels.current(d, A) is None
    assert json.loads(state_files(d)[0].read_text())["collected"] is None


def test_collect_turns_each_good_reply_into_a_silver_draft_with_its_transcripts(tmp_path):
    d, api = make_corpus(tmp_path, RUNS), BatchAPI()
    submit(d, api)
    ids = ids_by_clip(d)
    api.status, api.results = "ended", {ids[B]: succeeded("Truck 708."), ids[A]: succeeded("Engine 714.")}   # any order
    s = corpus_merge.collect_batches(d, api.client)
    assert (s.written, s.pending_batches, s.outcomes[Outcome.OK]) == (2, 0, 2)
    label = labels.current(d, A)
    assert (label["tier"], label["text"], label["model"], label["checks"]) == ("silver", "Engine 714.", "claude-test-model", False)
    assert labels.transcripts(d, A) == {"whisper": "engine seven fourteen", "p25": "engine 714"}
    assert labels.current(d, B)["text"] == "Truck 708."
    assert s.tokens["cache_read_input_tokens"] == 2800
    assert json.loads(state_files(d)[0].read_text())["collected"] is not None


def test_a_collected_batch_is_not_asked_for_again(tmp_path):
    d, api = make_corpus(tmp_path, RUNS), BatchAPI()
    submit(d, api)
    ids = ids_by_clip(d)
    api.status, api.results = "ended", {ids[A]: succeeded("Engine 714."), ids[B]: succeeded("Truck 708.")}
    corpus_merge.collect_batches(d, api.client)
    before = len(api.calls)
    s = corpus_merge.collect_batches(d, api.client)
    assert len(api.calls) == before and s.written == 0


def test_requests_that_failed_or_expired_get_no_label_and_go_out_with_the_next_submit(tmp_path):
    d, api = make_corpus(tmp_path, RUNS), BatchAPI()
    submit(d, api)
    ids = ids_by_clip(d)
    api.status, api.results = "ended", {ids[A]: ERRORED, ids[B]: EXPIRED}
    s = corpus_merge.collect_batches(d, api.client)
    assert (s.written, s.failed) == (0, 2)
    assert labels.current(d, A) is None and labels.current(d, B) is None
    assert submit(d, api).submitted == 2


def test_a_reply_the_live_merge_would_reject_writes_no_label(tmp_path):
    d, api = make_corpus(tmp_path, {"p25": {A: "engine 714"}}), BatchAPI()
    submit(d, api)
    api.status, api.results = "ended", {ids_by_clip(d)[A]: succeeded("Engine [inaudible].")}
    s = corpus_merge.collect_batches(d, api.client)
    assert s.outcomes[Outcome.BAD_REPLY] == 1 and labels.current(d, A) is None


def test_a_clip_labeled_while_the_batch_ran_keeps_its_label(tmp_path):
    d, api = make_corpus(tmp_path, {"p25": {A: "engine 714"}}), BatchAPI()
    submit(d, api)
    labels.add_label(d, A, "Engine 714, Truck 708.", tier="gold", by="frank")
    api.status, api.results = "ended", {ids_by_clip(d)[A]: succeeded("Engine 714.")}
    s = corpus_merge.collect_batches(d, api.client)
    assert (s.written, s.skipped) == (0, 1)
    assert [r["tier"] for r in labels.history(d, A) if r["kind"] == "label"] == ["gold"]


def test_a_result_for_a_request_the_batch_record_does_not_know_is_counted_not_written(tmp_path):
    d, api = make_corpus(tmp_path, {"p25": {A: "engine 714"}}), BatchAPI()
    submit(d, api)
    api.status, api.results = "ended", {ids_by_clip(d)[A]: succeeded("Engine 714."), "stranger": succeeded("Truck 1.")}
    s = corpus_merge.collect_batches(d, api.client)
    assert (s.written, s.unknown) == (1, 1)


def test_collect_reports_api_trouble_and_leaves_the_batch_for_next_time(tmp_path):
    d, api = make_corpus(tmp_path, RUNS), BatchAPI()
    submit(d, api)
    trouble = make_client(api_key=FAKE_KEY, max_retries=0, http_client=anthropic.DefaultHttpxClient(
        transport=httpx2.MockTransport(lambda request: api_error(529, "overloaded_error"))))
    s = corpus_merge.collect_batches(d, trouble)
    assert s.outcomes[Outcome.RETRY_LATER] == 1 and s.written == 0
    assert json.loads(state_files(d)[0].read_text())["collected"] is None


# --- --force: merge again where a clip already has a label ------------------------------

def label_tiers(d, clip):
    return [r["tier"] for r in labels.history(d, clip) if r["kind"] == "label"]


def test_a_forced_batch_writes_a_new_draft_over_the_one_the_clip_had(tmp_path):
    d, api = make_corpus(tmp_path, {"p25": {A: "engine 714"}}), BatchAPI()
    labels.add_label(d, A, "Engine 740.", tier="silver", model="claude-old", checks=False)
    assert submit(d, api, force=True).submitted == 1
    api.status, api.results = "ended", {ids_by_clip(d)[A]: succeeded("Engine 714.")}
    s = corpus_merge.collect_batches(d, api.client)
    assert (s.written, s.skipped) == (1, 0)
    assert label_tiers(d, A) == ["silver", "silver"]
    assert labels.current(d, A)["text"] == "Engine 714."


def test_a_forced_batch_still_leaves_a_clip_that_was_labeled_while_it_ran(tmp_path):
    d, api = make_corpus(tmp_path, {"p25": {A: "engine 714"}}), BatchAPI()
    labels.add_label(d, A, "Engine 740.", tier="silver", model="claude-old", checks=False)
    submit(d, api, force=True)
    labels.add_label(d, A, "Engine 714, Truck 708.", tier="gold", by="frank")
    api.status, api.results = "ended", {ids_by_clip(d)[A]: succeeded("Engine 714.")}
    s = corpus_merge.collect_batches(d, api.client)
    assert (s.written, s.skipped) == (0, 1)
    assert label_tiers(d, A) == ["silver", "gold"]


def test_a_batch_recorded_before_label_counts_were_kept_is_collected_as_unforced(tmp_path):
    d, api = make_corpus(tmp_path, RUNS), BatchAPI()
    submit(d, api)
    (path,) = state_files(d)
    state = json.loads(path.read_text())
    for entry in state["requests"].values():
        entry.pop("labels", None)                       # the record format of the first batches
    path.write_text(json.dumps(state))
    labels.add_label(d, B, "Truck 708.", tier="gold", by="frank")
    ids = ids_by_clip(d)
    api.status, api.results = "ended", {ids[A]: succeeded("Engine 714."), ids[B]: succeeded("Truck 780.")}
    s = corpus_merge.collect_batches(d, api.client)
    assert (s.written, s.skipped) == (1, 1)
    assert labels.current(d, B)["tier"] == "gold"


# --- --only: the calls a list names -------------------------------------------------------

def test_a_batch_given_a_list_sends_only_the_calls_it_names(tmp_path):
    d, api = make_corpus(tmp_path, {"p25": {A: "engine 714", B: "truck 708"}}), BatchAPI()
    for clip in (A, B):
        labels.add_label(d, clip, "Engine 740.", tier="silver", model="claude-old", checks=True)
    b = submit(d, api, force=True, only={B, "20260101T000000000Z_4005"})
    assert (b.submitted, b.not_in_corpus) == (1, 1)
    assert list(ids_by_clip(d)) == [B]
    api.status, api.results = "ended", {ids_by_clip(d)[B]: succeeded("Truck 708.")}
    assert corpus_merge.collect_batches(d, api.client).written == 1
    assert labels.current(d, B)["text"] == "Truck 708." and labels.current(d, A)["text"] == "Engine 740."


# --- the second merge through a batch -------------------------------------------------------

def test_a_second_merge_batch_names_the_models_transcript_and_its_drafts_carry_the_route(tmp_path):
    from tests.test_corpus_merge import MINE, NO_HELD_OUT, ROUTE, drafted
    d = drafted(tmp_path, {A: "Engine 714"})
    api = BatchAPI()
    out = corpus_merge.submit_batch(d, ENGINES, api.client, model="claude-test-model", fine_tuned=MINE, splits=NO_HELD_OUT)
    assert (out.submitted, out.waiting) == (1, 1)             # B has no transcript from the model
    user = api.requests()[0]["params"]["messages"][0]["content"]
    assert 'engine "mine"' in user and "fine-tuned" in user
    api.status, api.results = "ended", {ids_by_clip(d)[A]: succeeded("Engine 714.")}
    s = corpus_merge.collect_batches(d, api.client)
    assert s.written == 1
    label = labels.current(d, A)
    assert (label["text"], label["checks"], label["route"]) == ("Engine 714.", False, ROUTE)
    assert labels.transcripts(d, A)[MINE] == "Engine 714"


def test_a_second_merge_batch_passes_over_held_out_days(tmp_path):
    from tests.test_corpus_merge import MINE, THAT_DAY, drafted
    d = drafted(tmp_path, {A: "Engine 714", B: "Truck 708"})
    api = BatchAPI()
    out = corpus_merge.submit_batch(d, ENGINES, api.client, model="claude-test-model", fine_tuned=MINE,
                                    splits={"test": [THAT_DAY], "dev": []})
    assert (out.submitted, out.held_out, api.created) == (0, 2, [])
