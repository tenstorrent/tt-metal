# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only: request validation, worker-failure handling and metrics of the server, and the warmup shapes of the
worker (no device, no tokenizer; the worker process is not started)."""

import asyncio
from types import SimpleNamespace

import pytest

from models.demos.strands_agent.serve.worker import traced_shapes
from models.demos.strands_agent.tt.model import TRACE_BATCHES, TRACED_S, StrandsDecider


@pytest.fixture
def server():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")  # fastapi.testclient
    from models.demos.strands_agent.serve import server

    return server


@pytest.mark.parametrize(
    "questions",
    [
        {"q": {"type": [], "instructions": "x"}},
        {"q": {"type": "score", "instructions": "x", "criteria": [1, 2]}},
        {"q": {"type": "noul", "instructions": "x", "criteria": 5}},
    ],
)
def test_malformed_question_fields_return_422(server, questions):
    from fastapi.testclient import TestClient

    app = server.create_app(start_worker=False)
    rt = app.state.runtime
    rt.state = rt.tok_state = "ok"  # validation runs before tokenization, so nothing needs to load
    client = TestClient(app, raise_server_exceptions=False)  # no `with`: the lifespan (tokenizer load) does not run
    r = client.post("/v1/systemone", json={"state": "x", "questions": questions})
    assert r.status_code == 422, r.text
    assert rt.counts == {"ok": 0, "422": 1, "5xx": 0}


def test_prompt_over_the_window_returns_422(server):
    from fastapi.testclient import TestClient

    from models.demos.strands_agent.tests.common import CharTokenizer

    app = server.create_app(start_worker=False)
    rt = app.state.runtime
    rt.state = rt.tok_state = "ok"
    rt.encoder.auto_tokenizer = SimpleNamespace(from_pretrained=lambda _: CharTokenizer())
    rt.encoder.max_length = 500
    submitted = []

    async def submit(qs):
        submitted.append(qs)
        return {
            "ok": True,
            "result": {},
            "t_submit": 0.0,
            "timing": {
                "t_batch_start": 0.0,
                "device_ms": 1.0,
                "batch_id": 1,
                "batch_requests": 1,
                "batch_questions": 1,
            },
        }

    rt.submit = submit
    client = TestClient(app, raise_server_exceptions=False)
    questions = {"q": {"type": "noul", "instructions": "Is it raining?"}}

    def post(state):
        return client.post("/v1/systemone", json={"state": state, "questions": questions})

    r = post("x" * 1000)
    assert r.status_code == 422, r.text
    assert "exceeds the context window of 500 tokens" in r.json()["detail"]
    assert submitted == []  # refused before batching, so it cannot fail other requests' batch
    assert post("x").status_code == 200
    assert rt.counts == {"ok": 1, "422": 1, "5xx": 0}


def test_submit_after_worker_failure_returns_503(server, expect_error):
    # The worker can fail while a request tokenizes; _fail() has then already resolved the pending futures.
    rt = server.Runtime(dict(server.DEFAULT_CONFIG))
    sent = []
    rt.task_q = SimpleNamespace(put=sent.append)

    async def request_after_failure():
        rt.loop = asyncio.get_running_loop()
        rt._fail("model failed: worker exited")
        with expect_error(server.HTTPException, "worker exited"):
            await asyncio.wait_for(rt.submit([]), timeout=5)  # a hang fails the test instead of blocking it

    asyncio.run(request_after_failure())
    assert rt.pending == {} and sent == []


def test_batch_sizes_counted_once_per_batch(server):
    rt = server.Runtime(dict(server.DEFAULT_CONFIG))

    def result(batch_id, size):
        timing = {"t_batch_start": 0.0, "device_ms": 1.0, "batch_id": batch_id}
        return {"t_submit": 0.0, "timing": {**timing, "batch_requests": size, "batch_questions": size}}

    for batch_id, size in [(1, 3), (2, 2), (3, 1)]:
        for _ in range(size):
            rt.record_ok(result(batch_id, size), 1.0, 1.0)
    assert rt.counts["ok"] == 6
    assert list(rt.batch_requests) == [3, 2, 1]
    assert rt.last_batch_id == 3  # the only dedup state, however many batches run


def test_open_loop_latency_counts_time_queued_behind_the_concurrency_cap():
    httpx = pytest.importorskip("httpx")
    from models.demos.strands_agent.serve.client import load_worker

    async def slow_server(request):
        await asyncio.sleep(0.02)
        return httpx.Response(200, json={})

    def mean_latency(rate):
        # 10 requests, one in flight: at 1000 arrivals/s nearly all of them queue behind the cap.
        args = ({}, 10, 1, rate, 0, "http://test", 5.0, httpx.MockTransport(slow_server))
        result = asyncio.run(load_worker(*args))
        assert len(result["latencies"]) == 10 and not result["errors"]
        return sum(result["latencies"]) / 10

    closed, open_loop = mean_latency(0), mean_latency(1000)
    assert closed < 60  # each request alone: ~20 ms
    assert open_loop > 3 * closed  # ~110 ms: request k waits for the k-1 before it


def _decider(traced_buckets_only):
    d = SimpleNamespace(trace=True, traced_buckets_only=traced_buckets_only, max_batch=32, max_batch_tokens=8192)
    d._bucket = lambda n: StrandsDecider._bucket(d, n)
    return d


@pytest.mark.parametrize(
    "max_seq_len, traced_buckets_only, expected",
    [
        (4096, True, {128, 256, 512, 1024, 2048, 4096}),
        (3000, True, {128, 256, 512, 1024, 2048, 4096}),  # 2049..3000 tokens round up to the traced 4096 bucket
        (3000, False, {128, 256, 512, 1024, 2048}),  # 2049..3000 tokens run in eager buckets
        (1500, True, {128, 256, 512, 1024, 2048}),  # 1025..1500 tokens pad to 2048
        (100, True, {128}),
    ],
)
def test_warmup_covers_every_reachable_traced_bucket(max_seq_len, traced_buckets_only, expected):
    decider = _decider(traced_buckets_only)
    shapes = traced_shapes(decider, max_seq_len, TRACED_S, TRACE_BATCHES)
    assert {S for _, S, _ in shapes} == expected
    for B, S, length in shapes:
        assert length <= max_seq_len and decider._bucket(length) == S
        assert B * S <= decider.max_batch_tokens
