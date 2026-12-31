# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Unit and Blackhole device tests for ``AsyncHttpRolloutClient`` and ``http_remote_async``."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import ttml
import ttnn
from ttml.trainers.grpo_trainer import (
    GRPOConfig,
    HttpRolloutConfig,
    RemoteRolloutConfig,
    RolloutBatch,
    build_rollout_batch_source,
    get_grpo_config,
)
from ttml.trainers.grpo_trainer.grpo_trainer import ROLLOUT_BACKENDS
from ttml.trainers.grpo_trainer.remote_rollout.async_http_rollout_client import AsyncHttpRolloutClient
from ttml.trainers.grpo_trainer.remote_rollout.async_remote_rollout_batch_source import AsyncRemoteRolloutBatchSource
from ttml.trainers.grpo_trainer.remote_rollout.disaggregated_weight_bridge import DisaggregatedWeightSender
from ttml.trainers.grpo_trainer.remote_rollout.http_rollout_client import HttpRolloutClient


class _DummyTokenizer:
    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return " ".join(str(i) for i in ids)


def _zero_reward(completions: List[str], **_kwargs: Any) -> List[float]:
    return [0.0 for _ in completions]


def _start_server(handler_cls):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    return srv, thr, f"http://127.0.0.1:{srv.server_address[1]}"


def _make_bf16_tile_tensor(device: Any, shape: List[int], value: float) -> Any:
    arr = torch.full(shape, value, dtype=torch.bfloat16)
    return ttnn.from_torch(
        arr,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _base_grpo_kwargs() -> Dict[str, Any]:
    return dict(
        epsilon=0.2,
        num_generations=2,
        max_completion_length=4,
        per_device_train_batch_size=2,
        num_iterations=1,
        gradient_accumulation_steps=1,
        logging_steps=1,
        checkpointing=False,
        checkpoint_interval=10,
        prompts_to_train=4,
        temperature=1.0,
        warmup_steps=0,
        output_dir="/tmp/grpo_async_test",
    )


def test_http_remote_async_config_validation_and_wiring(expect_error, caplog):
    assert ROLLOUT_BACKENDS["http_remote_async"].async_rollout is True
    assert ROLLOUT_BACKENDS["http_remote_async"].transport == "http"
    assert ROLLOUT_BACKENDS["http_remote_sync"].async_rollout is False

    hc = {
        "worker_url": "http://127.0.0.1:30000",
        "weight_sync": {
            "type": "disaggregated",
            "transfer_url": "http://127.0.0.1:8080",
            "weight_table_path": "/tmp/train.pb",
        },
    }
    raw = {
        "training_config": {
            "grpo_config": {
                **_base_grpo_kwargs(),
                "rollout_backend": "http_remote_async",
                "num_iterations": 2,
                "weight_sync_every": 2,
                "max_staleness": 5,
                "rollout_queue_capacity": 3,
            }
        },
        "http_rollout_config": hc,
    }
    cfg = get_grpo_config(raw)
    assert cfg.rollout_backend == "http_remote_async"
    assert cfg.weight_sync_every == 2
    assert cfg.max_staleness == 5
    assert cfg.rollout_queue_capacity == 3

    # Async invariants apply to http_remote_async.
    with expect_error(ValueError, "multiple of 'num_iterations'"):
        GRPOConfig(
            **{**_base_grpo_kwargs(), "num_iterations": 3},
            rollout_backend="http_remote_async",
            http_rollout=HttpRolloutConfig(**hc),
            weight_sync_every=2,
        )
    with expect_error(ValueError, "locks rollout_backend"):
        GRPOConfig(
            **_base_grpo_kwargs(),
            rollout_backend="http_remote_async",
            http_rollout=HttpRolloutConfig(**hc),
            weight_sync_every=4,
            max_staleness=2,
        )
    with expect_error(ValueError, "rollout_queue_capacity"):
        GRPOConfig(
            **_base_grpo_kwargs(),
            rollout_backend="http_remote_async",
            http_rollout=HttpRolloutConfig(**hc),
            rollout_queue_capacity=0,
        )
    with expect_error(ValueError, "rollout_queue_capacity"):
        GRPOConfig(
            **_base_grpo_kwargs(),
            rollout_backend="http_remote_async",
            http_rollout=HttpRolloutConfig(**hc),
            rollout_queue_capacity=True,  # type: ignore[arg-type]
        )

    # Deprecated RemoteRolloutConfig.rollout_queue_capacity forwards with warning and rejects conflict.
    with caplog.at_level("WARNING"):
        cfg_mpi = GRPOConfig(
            **_base_grpo_kwargs(),
            rollout_backend="ttt_remote_async",
            remote_rollout=RemoteRolloutConfig(
                mesh_shape=[1, 1], max_batch_size=4, max_seq_len=128, rollout_queue_capacity=4
            ),
        )
    assert cfg_mpi.rollout_queue_capacity == 4
    assert any("rollout_queue_capacity" in r.message for r in caplog.records)

    with expect_error(ValueError, "rollout_queue_capacity"):
        GRPOConfig(
            **_base_grpo_kwargs(),
            rollout_backend="ttt_remote_async",
            rollout_queue_capacity=2,
            remote_rollout=RemoteRolloutConfig(
                mesh_shape=[1, 1], max_batch_size=4, max_seq_len=128, rollout_queue_capacity=4
            ),
        )

    # build_rollout_batch_source returns AsyncRemoteRolloutBatchSource wrapping AsyncHttpRolloutClient.
    http_client = HttpRolloutClient(
        worker_url="http://127.0.0.1:30000",
        num_generations=2,
        max_completion_length=4,
    )
    src = build_rollout_batch_source(
        config=cfg,
        sampler=None,
        client=http_client,
        prompts=[[1, 2], [3, 4], [5, 6], [7, 8]],
        extra_columns={},
        batch_prompts=2,
        tokenizer=_DummyTokenizer(),
        reward_funcs=[_zero_reward],
    )
    assert isinstance(src, AsyncRemoteRolloutBatchSource)
    assert isinstance(src._client, AsyncHttpRolloutClient)
    assert src._max_staleness == 5
    assert src._weight_sync_every == 2
    assert src._client._queue.maxsize == 3
    src.close()


def test_async_http_rollout_client_credit_gating_and_no_overgeneration(monkeypatch):
    http_client = HttpRolloutClient(
        worker_url="http://127.0.0.1:30000",
        num_generations=2,
        max_completion_length=4,
    )
    async_client = AsyncHttpRolloutClient(
        http_client=http_client,
        prompts=[[1, 2], [3, 4], [5, 6], [7, 8]],
        extra_columns={},
        batch_prompts=2,
        tokenizer=_DummyTokenizer(),
        reward_funcs=[_zero_reward],
        num_generations=2,
        max_completion_length=4,
        rollout_queue_capacity=2,
    )

    gen_count = 0
    gen_lock = threading.Lock()
    two_generated = threading.Event()
    three_generated = threading.Event()

    def _fake_generate(prompts):
        nonlocal gen_count
        with gen_lock:
            gen_count += 1
            c = gen_count
        if c == 2:
            two_generated.set()
        if c == 3:
            three_generated.set()
        repeated = [p for p in prompts for _ in range(2)]
        return RolloutBatch(
            prompts=repeated,
            completions=[[10, 11] for _ in repeated],
            logprobs=np.full((len(repeated), 4), -0.5, dtype=np.float32),
            weight_version=0,
        )

    monkeypatch.setattr(async_client._sampler, "generate", _fake_generate)
    try:
        async_client._start_producer_if_needed()
        assert two_generated.wait(timeout=5.0)
        # Producer must block on semaphore rather than generating a 3rd batch while queue is full.
        assert not three_generated.wait(timeout=0.35)
        with gen_lock:
            assert gen_count == 2

        batch = async_client.pop()
        assert batch is not None
        assert three_generated.wait(timeout=5.0)
        with gen_lock:
            assert gen_count == 3
    finally:
        async_client.shutdown()


def test_async_http_rollout_client_staleness_filter_exact_boundary(monkeypatch):
    """Versions [0, 1, 2, 3] at step=3 with max_staleness=1: drops v=0 and v=1 (age max_staleness+1), yields v=2 then v=3."""
    http_client = HttpRolloutClient(
        worker_url="http://127.0.0.1:30000",
        num_generations=2,
        max_completion_length=4,
    )
    async_client = AsyncHttpRolloutClient(
        http_client=http_client,
        prompts=[[1], [2], [3], [4]],
        extra_columns={},
        batch_prompts=2,
        tokenizer=_DummyTokenizer(),
        reward_funcs=[_zero_reward],
        num_generations=2,
        max_completion_length=4,
        rollout_queue_capacity=4,
    )

    versions = iter([0, 1, 2, 3])
    ver_lock = threading.Lock()

    def _fake_generate(prompts):
        with ver_lock:
            v = next(versions, 3)
        repeated = [p for p in prompts for _ in range(2)]
        return RolloutBatch(
            prompts=repeated,
            completions=[[10, 11] for _ in repeated],
            logprobs=np.full((len(repeated), 4), -0.5, dtype=np.float32),
            weight_version=v,
        )

    monkeypatch.setattr(async_client._sampler, "generate", _fake_generate)
    src = AsyncRemoteRolloutBatchSource(
        client=async_client,
        num_batches=2,
        batch_prompts=2,
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=1,
    )
    src._step = 3
    try:
        batches = list(src)
        assert len(batches) == 2
        assert batches[0].rollout.weight_version == 2
        assert batches[0].rollouts_dropped == 2  # v=0 (age 3) and v=1 (age 2 == max_staleness + 1) dropped
        assert batches[1].rollout.weight_version == 3
        assert batches[1].rollouts_dropped == 0
    finally:
        src.close()


def test_async_http_rollout_client_missing_weight_version_raises(expect_error):
    class _NoVerHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            body = json.dumps(
                {
                    "output_ids": [10, 11],
                    "meta_info": {"output_token_logprobs": [[-0.2, 10], [-0.3, 11]]},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv, thr, url = _start_server(_NoVerHandler)
    http_client = HttpRolloutClient(worker_url=url, num_generations=1, max_completion_length=4, request_timeout_s=5.0)
    async_client = AsyncHttpRolloutClient(
        http_client=http_client,
        prompts=[[1, 2]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=_DummyTokenizer(),
        reward_funcs=[_zero_reward],
        num_generations=1,
        max_completion_length=4,
        rollout_queue_capacity=1,
    )
    try:
        with expect_error(RuntimeError, "weight_version"):
            async_client.pop()
    finally:
        async_client.shutdown()
        srv.shutdown()
        srv.server_close()
        thr.join(timeout=5.0)


@pytest.mark.requires_device
def test_async_http_rollout_overlapped_migration_ordering_join_and_commit_failure_on_device(tmp_path, expect_error):
    device = ttml.autograd.AutoContext.get_instance().get_device()
    state_lock = threading.Lock()
    state: Dict[str, Any] = {
        "paused": False,
        "wire_version": 5,  # Warm worker starting at version 5 -> offset = 6
        "events": [],
        "migrates": [],
        "fail_commit_versions": set(),
        "gen_during_migrate": 0,
    }
    migrate_entered = threading.Event()
    migrate_release = threading.Event()
    block_migrate_idx = {"target": 2}  # Block the 2nd migrate (v=1 overlapped push)

    class _WorkerHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _reply(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode() or "{}")

            if self.path == "/pause_generation":
                with state_lock:
                    state["paused"] = True
                    state["events"].append(("pause", state["wire_version"]))
                    cur_ver = state["wire_version"]
                self._reply(200, {"status": "paused", "weight_version": cur_ver})
                return

            if self.path == "/commit_weights":
                with state_lock:
                    if not state["paused"]:
                        self._reply(409, {"error": "not paused"})
                        return
                    ver = int(req["weight_version"])
                    state["events"].append(("commit", ver, int(req["slot"])))
                    if ver in state["fail_commit_versions"]:
                        self._reply(500, {"error": "injected commit failure"})
                        return
                    state["wire_version"] = ver
                self._reply(200, {"status": "ok", "weight_version": ver})
                return

            if self.path == "/flush_cache":
                with state_lock:
                    if not state["paused"]:
                        self._reply(409, {"error": "not paused"})
                        return
                    state["events"].append(("flush", state["wire_version"]))
                self._reply(200, {"status": "flushed"})
                return

            if self.path == "/resume_generation":
                with state_lock:
                    state["paused"] = False
                    state["events"].append(("resume", state["wire_version"]))
                self._reply(200, {"status": "resumed"})
                return

            if self.path == "/generate":
                with state_lock:
                    cur_ver = state["wire_version"]
                    if migrate_entered.is_set() and not migrate_release.is_set():
                        state["gen_during_migrate"] += 1
                self._reply(
                    200,
                    {
                        "output_ids": [10, 11],
                        "meta_info": {
                            "output_token_logprobs": [[-0.2, 10], [-0.3, 11]],
                            "weight_version": cur_ver,
                        },
                    },
                )
                return

            self._reply(404, {"error": "not found"})

    class _TransferHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode() or "{}")
            with state_lock:
                state["migrates"].append(req)
                idx = len(state["migrates"])
            if idx == block_migrate_idx["target"]:
                migrate_entered.set()
                migrate_release.wait(timeout=10.0)
            body = json.dumps({"migrationId": req["migration_id"], "status": "SUCCESSFUL", "settled": True}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    w_srv, w_thr, w_url = _start_server(_WorkerHandler)
    t_srv, t_thr, t_url = _start_server(_TransferHandler)

    w0 = {"w": _make_bf16_tile_tensor(device, [32, 32], 1.0)}
    w1 = {"w": _make_bf16_tile_tensor(device, [32, 32], 2.0)}
    w2 = {"w": _make_bf16_tile_tensor(device, [32, 32], 3.0)}
    w3 = {"w": _make_bf16_tile_tensor(device, [32, 32], 4.0)}

    sender = DisaggregatedWeightSender(
        mesh_device=device,
        template_weights=w0,
        pb_path=str(tmp_path / "train.pb"),
        transfer_url=t_url,
        receiver_id="rollout-0",
    )
    http_client = HttpRolloutClient(
        worker_url=w_url,
        weight_sender=sender,
        num_generations=1,
        max_completion_length=4,
        request_timeout_s=5.0,
    )
    async_client = AsyncHttpRolloutClient(
        http_client=http_client,
        prompts=[[1, 2], [3, 4], [5, 6], [7, 8]],
        extra_columns={},
        batch_prompts=2,
        tokenizer=_DummyTokenizer(),
        reward_funcs=[_zero_reward],
        num_generations=1,
        max_completion_length=4,
        rollout_queue_capacity=2,
    )
    src = AsyncRemoteRolloutBatchSource(
        client=async_client,
        num_batches=4,
        batch_prompts=2,
        num_generations=1,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=2,
    )
    try:
        # 1. Initial v=0 push runs synchronously (wire_version = 6 due to warm worker version 5).
        async_client.send_weights(w0, version=0)
        assert len(async_client.sync_history) == 1
        assert async_client.sync_history[0].overlapped is False
        assert async_client.sync_history[0].wire_version == 6
        b0 = async_client.pop()
        assert b0 is not None
        assert b0.rollout.weight_version == 0  # logical version (6 - offset 6)

        # 2. Overlapped v=1 push: migrate blocks while live rollouts continue concurrently!
        async_client.send_weights(w1, version=1)
        assert migrate_entered.wait(timeout=5.0)
        b1 = async_client.pop()
        assert b1 is not None
        assert b1.rollout.weight_version == 0

        # 3. Overlapped v=2 push must join v=1's blocked migrate before repacking.
        v2_done = threading.Event()
        v2_err: List[BaseException] = []

        def _push_v2():
            try:
                async_client.send_weights(w2, version=2)
            except BaseException as exc:  # noqa: BLE001
                v2_err.append(exc)
            finally:
                v2_done.set()

        t_v2 = threading.Thread(target=_push_v2, daemon=True)
        t_v2.start()
        assert not v2_done.wait(timeout=0.25), "send_weights(v=2) must join v=1 before returning"
        migrate_release.set()
        assert v2_done.wait(timeout=5.0)
        assert v2_err == []

        # 4. Inject a failing commit on v=3 (wire_version=9): worker must remain paused (no resume after attempted commit), and error must surface!
        with state_lock:
            state["fail_commit_versions"].add(9)
        async_client.send_weights(w3, version=3)

        # Next send_weights synchronously joins v=3 and surfaces the background commit failure.
        with expect_error(RuntimeError, "background weight sync failed"):
            async_client.send_weights(w3, version=4)

        src.close()
        assert sender.send_pads == {}

        # Verify strict pause -> commit -> flush -> resume ordering on v=0, v=1, v=2 and fail-closed pause -> commit(fail) (no flush, no resume) on v=3!
        with state_lock:
            events = list(state["events"])
            paused_at_end = state["paused"]
            gen_during = state["gen_during_migrate"]
        assert paused_at_end is True
        assert gen_during >= 1
        assert events == [
            ("pause", 5),
            ("commit", 6, 0),
            ("flush", 6),
            ("resume", 6),
            ("pause", 6),
            ("commit", 7, 0),
            ("flush", 7),
            ("resume", 7),
            ("pause", 7),
            ("commit", 8, 0),
            ("flush", 8),
            ("resume", 8),
            ("pause", 8),
            ("commit", 9, 0),  # commit failed -> stay paused without flush or resume!
        ]
    finally:
        migrate_release.set()
        src.close()
        for d in (w0, w1, w2, w3):
            for t in d.values():
                ttnn.deallocate(t, force=True)
        for srv, thr in ((w_srv, w_thr), (t_srv, t_thr)):
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=5.0)


def test_http_rollout_client_mixed_versions_check_version_match_false():
    lock = threading.Lock()
    wire_versions = iter([9, 8, 7, 9])

    class _MixedVersionHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            _ = self.rfile.read(n)
            with lock:
                wv = next(wire_versions)
            body = json.dumps(
                {
                    "output_ids": [10, 11],
                    "meta_info": {"output_token_logprobs": [[-0.1, 10], [-0.2, 11]], "weight_version": wv},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv, thr, base_url = _start_server(_MixedVersionHandler)
    try:
        client = HttpRolloutClient(
            worker_url=base_url,
            num_generations=2,
            max_completion_length=4,
            request_timeout_s=5.0,
        )
        client._version_offset = 5
        comps, lps, batch_ver, mask = client.remote_generate(
            [[1, 2], [3, 4]], check_version_match=False, daemon_threads=True
        )
        assert len(comps) == 4
        assert len(lps) == 4
        assert batch_ver == 2  # min(9-5, 8-5, 7-5, 9-5) = 2
        assert mask is None
    finally:
        srv.shutdown()
        srv.server_close()
        thr.join(timeout=5.0)


@pytest.mark.requires_device
def test_async_http_inflight_generate_across_commit_reports_start_version(tmp_path):
    """Hold a /generate open across a commit: worker must drain/snap request-start version so older v returns."""
    device = ttml.autograd.AutoContext.get_instance().get_device()
    state_lock = threading.Lock()
    state: Dict[str, Any] = {
        "wire_version": 0,
        "paused": False,
        "in_flight": 0,
        "pause_waited_for_drain": False,
        "gen_calls": 0,
    }
    in_flight_zero = threading.Condition(state_lock)
    gen_entered = threading.Event()
    gen_release = threading.Event()
    pause_entered = threading.Event()

    class _QuiescingWorkerHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def _reply(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            if self.path == "/pause_generation":
                with in_flight_zero:
                    state["paused"] = True
                    if state["in_flight"] > 0:
                        state["pause_waited_for_drain"] = True
                    pause_entered.set()
                    while state["in_flight"] > 0:
                        in_flight_zero.wait(timeout=5.0)
                    ver = state["wire_version"]
                self._reply(200, {"status": "paused", "landing_slot": 0, "weight_version": ver})
                return
            if self.path == "/commit_weights":
                with state_lock:
                    assert state["paused"] and state["in_flight"] == 0
                    state["wire_version"] = int(req["weight_version"])
                self._reply(200, {"status": "ok", "weight_version": state["wire_version"]})
                return
            if self.path == "/flush_cache":
                self._reply(200, {"status": "ok"})
                return
            if self.path == "/resume_generation":
                with in_flight_zero:
                    state["paused"] = False
                    in_flight_zero.notify_all()
                self._reply(200, {"status": "ok"})
                return
            if self.path == "/generate":
                with in_flight_zero:
                    while state["paused"]:
                        in_flight_zero.wait(timeout=5.0)
                    state["gen_calls"] += 1
                    call_no = state["gen_calls"]
                    state["in_flight"] += 1
                    start_ver = state["wire_version"]
                try:
                    if call_no == 1:
                        gen_entered.set()
                        gen_release.wait(timeout=5.0)
                    self._reply(
                        200,
                        {
                            "output_ids": [10, 11],
                            "meta_info": {
                                "output_token_logprobs": [[-0.2, 10], [-0.3, 11]],
                                "weight_version": start_ver,
                            },
                        },
                    )
                finally:
                    with in_flight_zero:
                        state["in_flight"] -= 1
                        if state["in_flight"] == 0:
                            in_flight_zero.notify_all()
                return
            self._reply(404, {"error": "not found"})

    class _FastTransferHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            body = json.dumps({"migrationId": req["migration_id"], "status": "SUCCESSFUL", "settled": True}).encode(
                "utf-8"
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    w_srv, w_thr, w_url = _start_server(_QuiescingWorkerHandler)
    t_srv, t_thr, t_url = _start_server(_FastTransferHandler)
    w0 = {"w": _make_bf16_tile_tensor(device, [32, 32], 1.0)}
    w1 = {"w": _make_bf16_tile_tensor(device, [32, 32], 2.0)}
    sender = DisaggregatedWeightSender(
        mesh_device=device,
        template_weights=w0,
        pb_path=str(tmp_path / "quiesce.pb"),
        transfer_url=t_url,
        receiver_id="rollout-0",
    )
    http_client = HttpRolloutClient(
        worker_url=w_url,
        weight_sender=sender,
        num_generations=1,
        max_completion_length=4,
        request_timeout_s=5.0,
    )
    async_client = AsyncHttpRolloutClient(
        http_client=http_client,
        prompts=[[1, 2], [3, 4]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=_DummyTokenizer(),
        reward_funcs=[_zero_reward],
        num_generations=1,
        max_completion_length=4,
        rollout_queue_capacity=2,
    )
    try:
        # Initial sync commits logical v=0 (wire=1) and starts the producer thread.
        async_client.send_weights(w0, version=0)
        pause_entered.clear()
        assert gen_entered.wait(timeout=5.0)

        # Trigger v=1 commit while /generate #1 (started at v=0) is still in flight.
        async_client.send_weights(w1, version=1)
        assert pause_entered.wait(timeout=5.0)
        # Release the in-flight /generate #1 so /pause_generation drains to quiescence and commits v=1.
        gen_release.set()

        first_batch = async_client.pop()
        assert first_batch is not None
        assert first_batch.rollout.weight_version == 0  # Older (request-start) version, NOT v=1!

        # Wait for v=1 background commit to finish, then confirm newer batches report v=1.
        async_client._join_inflight_sync()
        with state_lock:
            assert state["pause_waited_for_drain"] is True
            assert state["wire_version"] == 2
        second_batch = async_client.pop()
        assert second_batch is not None
        assert second_batch.rollout.weight_version == 1
    finally:
        gen_release.set()
        async_client.shutdown()
        for d in (w0, w1):
            for t in d.values():
                ttnn.deallocate(t, force=True)
        for srv, thr in ((w_srv, w_thr), (t_srv, t_thr)):
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=5.0)


def test_http_rollout_client_daemon_threads_partial_failure_fails_fast_and_stops_waves():
    """With daemon_threads=True, a fast failure raises promptly without waiting for wedged peers or queued waves."""
    lock = threading.Lock()
    state = {"calls": 0}
    release_hung = threading.Event()
    hung_entered = threading.Event()

    class _PartialFailHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            _ = self.rfile.read(n)
            with lock:
                state["calls"] += 1
                call_no = state["calls"]
            if call_no == 1:
                hung_entered.set()
                release_hung.wait(timeout=10.0)
                body = json.dumps(
                    {
                        "output_ids": [10],
                        "meta_info": {"output_token_logprobs": [[-0.1, 10]], "weight_version": 0},
                    }
                ).encode("utf-8")
                try:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            body = b"internal error"
            self.send_response(500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv, thr, base_url = _start_server(_PartialFailHandler)
    try:
        client = HttpRolloutClient(
            worker_url=base_url,
            num_generations=2,
            max_completion_length=4,
            request_timeout_s=30.0,
            max_workers=2,
        )
        err_box: List[BaseException] = []
        done = threading.Event()

        def _call() -> None:
            try:
                client.remote_generate([[1, 2], [3, 4]], check_version_match=False, daemon_threads=True)
            except BaseException as exc:  # noqa: BLE001
                err_box.append(exc)
            finally:
                done.set()

        caller = threading.Thread(target=_call, daemon=True)
        caller.start()
        assert done.wait(timeout=3.0), "remote_generate(daemon_threads=True) stalled instead of failing fast"
        assert len(err_box) == 1
        assert isinstance(err_box[0], RuntimeError)
        assert "500" in str(err_box[0])
        # Only the first wave (max_workers=2) should have been sent; queued items 2 and 3 must not fire.
        with lock:
            assert state["calls"] == 2
        assert hung_entered.is_set()
    finally:
        release_hung.set()
        srv.shutdown()
        srv.server_close()
        thr.join(timeout=5.0)


def test_async_http_rollout_client_empty_prompts_pop_twice_returns_none():
    """Calling pop() repeatedly when len(prompts) < batch_prompts returns None without spinning."""
    http_client = HttpRolloutClient(
        worker_url="http://127.0.0.1:30000",
        num_generations=1,
        max_completion_length=4,
    )
    async_client = AsyncHttpRolloutClient(
        http_client=http_client,
        prompts=[[1, 2]],
        extra_columns={},
        batch_prompts=2,
        tokenizer=_DummyTokenizer(),
        reward_funcs=[_zero_reward],
        num_generations=1,
        max_completion_length=4,
        rollout_queue_capacity=1,
    )
    try:
        assert async_client.pop() is None
        done = threading.Event()
        res_box: List[Any] = []

        def _pop_second() -> None:
            res_box.append(async_client.pop())
            done.set()

        t = threading.Thread(target=_pop_second, daemon=True)
        t.start()
        assert done.wait(timeout=2.0), "second pop() spun on queue.Empty after early producer exit"
        assert res_box == [None]
    finally:
        async_client.shutdown()
