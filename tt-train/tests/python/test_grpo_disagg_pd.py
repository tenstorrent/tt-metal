# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for disaggregated P/D GRPO weight coordination, Dynamo alias, and Llama-3.1-8B P/D bridge."""

from __future__ import annotations

import json
import threading
import time as _time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Tuple

import pytest
import torch
import ttnn

import ttml
from ttml.models.llama import Llama, LlamaConfig
from ttml.trainers.grpo_trainer.grpo_ttml_model import weights_ref_hf_dict
from ttml.trainers.grpo_trainer.remote_rollout import (
    async_http_rollout_client,
    disaggregated_weight_bridge as bridge,
    http_client,
    http_rollout_client,
    http_rollout_codec,
    llama_pd_disagg,
    pd_weight_coordinator,
)
from ttml.trainers.grpo_trainer.remote_rollout.async_remote_rollout_batch_source import AsyncRemoteRolloutBatchSource


def _device() -> Any:
    return ttml.autograd.AutoContext.get_instance().get_device()


def _make_bf16_tensor(
    device: Any,
    shape: Tuple[int, ...],
    *,
    seed: int = 0,
    layout: Any = ttnn.TILE_LAYOUT,
) -> Tuple["ttnn.Tensor", torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    host = torch.randn(shape, generator=gen, dtype=torch.bfloat16)
    t = ttnn.from_torch(
        host,
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn.synchronize_device(device)
    return t, host


def _make_tiny_llama() -> Llama:
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
    )
    return Llama(cfg)


def _serve_http(handler_cls: type[BaseHTTPRequestHandler]) -> Tuple[ThreadingHTTPServer, threading.Thread, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th, f"http://127.0.0.1:{srv.server_address[1]}"


def test_http_rollout_codec_dynamo_alias_and_503_body(expect_error):
    assert http_rollout_codec.resolve_protocol("http://127.0.0.1:8000", "dynamo") == "openai"
    assert http_rollout_codec.resolve_protocol("http://127.0.0.1:8000/v1/completions", "auto") == "openai"

    sampling = {"max_new_tokens": 16, "temperature": 0.9, "top_k": 32, "top_p": 0.95, "n": 1}
    url_dy, pay_dy, proto_dy = http_rollout_codec.build_generate_request(
        "http://127.0.0.1:8000",
        [10, 20],
        sampling,
        protocol="dynamo",
        model_name="meta-llama/Llama-3.1-8B-Instruct",
    )
    assert proto_dy == "openai"
    assert url_dy == "http://127.0.0.1:8000/v1/completions"
    assert pay_dy["model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert pay_dy["prompt"] == [10, 20]
    assert pay_dy["nvext"]["return_weight_version"] is True

    class _ErrHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            raw = b'{"error":"worker paused for weight sync"}'
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, th, url = _serve_http(_ErrHandler)
    try:
        with expect_error(RuntimeError, "HTTP 503"):
            http_rollout_codec.generate_tokens(url, [1, 2], {"max_new_tokens": 4, "n": 1}, protocol="sglang")
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5.0)


def test_pd_weight_coordinator_atomic_version_barrier_and_dual_table_env():
    env = pd_weight_coordinator.build_dual_table_kvm_env(
        kvm_id="prefill-0",
        kv_table_path="/tmp/prefill_kv.pb",
        weight_table_path="/tmp/prefill_weights.pb",
        peers=["trainer-0", "decode-0"],
        etcd_endpoint="http://127.0.0.1:2379",
        device_map_path="/tmp/prefill_devmap.txt",
        health_port=8081,
        control_port=9081,
    )
    assert env["KV_MANAGER_KV_CHUNK_TABLE_PATHS"] == "/tmp/prefill_kv.pb,/tmp/prefill_weights.pb"
    assert env["PEERS"] == "trainer-0,decode-0"

    timeline: List[str] = []
    timeline_lock = threading.Lock()

    def _make_worker_srv(name: str):
        state = {"active_slot": 0, "weight_version": -1}

        class _H(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _reply(self, obj: Dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._reply({"status": "ok", "active_slot": state["active_slot"]})
                elif self.path == "/landing_slot":
                    self._reply(
                        {
                            "landing_slot": 1 - state["active_slot"],
                            "active_slot": state["active_slot"],
                            "active_version": state["weight_version"],
                        }
                    )

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                with timeline_lock:
                    timeline.append(f"{name}:{self.path}")
                if self.path == "/pause_generation":
                    self._reply({"status": "ok", "landing_slot": 1 - state["active_slot"]})
                elif self.path == "/commit_weights":
                    state["active_slot"] = int(body["slot"])
                    state["weight_version"] = int(body["weight_version"])
                    self._reply({"status": "ok", "weight_version": state["weight_version"]})
                else:
                    self._reply({"status": "ok"})

        return _serve_http(_H)

    p_srv, p_th, p_url = _make_worker_srv("prefill-0")
    d_srv, d_th, d_url = _make_worker_srv("decode-0")
    coord_srv, coord = pd_weight_coordinator.start_pd_coordinator_server(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", p_url, "prefill-0"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", d_url, "decode-0"),
        ],
        host="127.0.0.1",
        port=0,
    )
    coord_th = threading.Thread(target=coord_srv.serve_forever, daemon=True)
    coord_th.start()
    c_url = f"http://127.0.0.1:{coord_srv.server_address[1]}"
    try:
        ls = http_client.http_json(f"{c_url}/landing_slot", None, method="GET")
        assert ls["landing_slot"] == 1
        assert [t["receiver_id"] for t in ls["targets"]] == ["prefill-0", "decode-0"]

        pr = http_client.http_json(f"{c_url}/pause_generation", {}, method="POST")
        assert pr["landing_slot"] == 1
        assert timeline == ["prefill-0:/pause_generation", "decode-0:/pause_generation"]

        cr = http_client.http_json(f"{c_url}/commit_weights", {"slot": 1, "weight_version": 7}, method="POST")
        assert cr["weight_version"] == 7

        http_client.http_json(f"{c_url}/flush_cache", {}, method="POST")
        timeline.clear()
        http_client.http_json(f"{c_url}/resume_generation", {}, method="POST")
        assert timeline == ["decode-0:/resume_generation", "prefill-0:/resume_generation"]
    finally:
        coord.close()
        for srv, th in ((coord_srv, coord_th), (p_srv, p_th), (d_srv, d_th)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)


def test_pd_weight_coordinator_rejects_missing_version_and_refuses_resume_after_partial_commit(expect_error):
    decode_mode = {"mode": "missing_version"}

    def _make_worker(is_decode: bool):
        class _H(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _reply(self, code: int, obj: Dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == "/pause_generation":
                    self._reply(200, {"status": "ok", "landing_slot": 1})
                elif self.path == "/commit_weights":
                    if is_decode and decode_mode["mode"] == "missing_version":
                        self._reply(200, {"status": "ok"})
                    elif is_decode and decode_mode["mode"] == "fail":
                        self._reply(500, {"error": "decode commit error"})
                    else:
                        self._reply(200, {"status": "ok", "weight_version": int(body["weight_version"])})
                else:
                    self._reply(200, {"status": "ok"})

        return _serve_http(_H)

    p_srv, p_th, p_url = _make_worker(is_decode=False)
    d_srv, d_th, d_url = _make_worker(is_decode=True)
    coord = pd_weight_coordinator.PDWeightCoordinator(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", p_url, "prefill-0"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", d_url, "decode-0"),
        ]
    )
    try:
        coord.pause_generation()
        with expect_error(RuntimeError, "d0=<missing>"):
            coord.commit_weights(1)
        with expect_error(RuntimeError, "refusing resume_generation"):
            coord.resume_generation()

        decode_mode["mode"] = "fail"
        with expect_error(RuntimeError, "commit_weights failed"):
            coord.commit_weights(2)
        with expect_error(RuntimeError, "refusing resume_generation"):
            coord.resume_generation()
    finally:
        coord.close()
        for srv, th in ((p_srv, p_th), (d_srv, d_th)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)


def test_pd_weight_coordinator_handles_plaintext_ok_health():
    class _PlainHealthHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                raw = b"OK"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

    p_srv, p_th, p_url = _serve_http(_PlainHealthHandler)
    d_srv, d_th, d_url = _serve_http(_PlainHealthHandler)
    coord = pd_weight_coordinator.PDWeightCoordinator(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", p_url, "prefill-0"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", d_url, "decode-0"),
        ]
    )
    try:
        health = coord.health()
        assert health["status"] == "ok"
        assert health["prefill_backends"] == ["tt_metal_prefill"]
        assert health["decode_backends"] == ["tt_blaze_decode"]
        assert health["members"]["p0"]["raw"] == "OK"
        assert health["members"]["p0"]["backend"] == "tt_metal_prefill"
        assert health["members"]["d0"]["raw"] == "OK"
        assert health["members"]["d0"]["backend"] == "tt_blaze_decode"
    finally:
        coord.close()
        for srv, th in ((p_srv, p_th), (d_srv, d_th)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)


def test_multi_pool_sender_deduplicates_shared_targets():
    calls: List[Tuple[str, List[Tuple[str, int]]]] = []

    class _FakePoolSender:
        def __init__(self, name: str) -> None:
            self.name = name
            self.summary = types.SimpleNamespace(
                num_tensors=4,
                num_slots=1,
                num_chunks=8,
                total_bytes=16384,
                max_chunk_bytes=2048,
                num_dram_banks=12,
                keys=("w",),
            )
            self.closed = False

        def pack_weights(self, weights: Any) -> float:
            return 0.001

        def migrate_packed_multi(self, targets: List[Tuple[str, int]], **kw: Any) -> bridge.WeightTransferStats:
            calls.append((self.name, list(targets)))
            return bridge.WeightTransferStats(
                migration_id=1,
                dst_slot=targets[0][1],
                total_bytes=self.summary.total_bytes * len(targets),
                num_chunks=self.summary.num_chunks * len(targets),
                pad_copy_s=0.0,
                migrate_rpc_s=0.001,
                total_s=0.001,
                rpc_gbps=1.0,
                effective_gbps=1.0,
                response={"status": "SUCCESSFUL"},
            )

        def close(self) -> None:
            self.closed = True

    prefill = _FakePoolSender("prefill")
    decode = _FakePoolSender("decode")
    multi = bridge.MultiPoolDisaggregatedWeightSender(
        {"prefill-0": prefill, "decode-0": decode},
        requires_pause_before_migrate=True,
    )
    assert multi.requires_pause_before_migrate is True
    # Duplicate (decode-0, 0) from multiple decode workers sharing one transfer receiver must deduplicate!
    st = multi.send_weights_multi(
        {"w": "fake"},
        [("prefill-0", 0), ("decode-0", 0), ("decode-0", 0)],
    )
    assert st.num_chunks == 16
    assert sorted(calls) == [("decode", [("decode-0", 0)]), ("prefill", [("prefill-0", 0)])]
    multi.close()
    assert prefill.closed and decode.closed


@pytest.mark.requires_device
def test_async_http_pd_mode_fails_fast_when_landing_slot_errors(tmp_path, expect_error):
    device = _device()
    model = _make_tiny_llama()
    fail_landing = {"on": False}

    class _WorkerHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            raw = json.dumps(
                {"output_ids": [10], "meta_info": {"output_token_logprobs": [[-0.2, 10]], "weight_version": 0}}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class _ControlHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _reply(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/landing_slot" and fail_landing["on"]:
                self._reply(500, {"error": "decode-0 unreachable"})
                return
            self._reply(
                200,
                {
                    "status": "ok",
                    "landing_slot": 1,
                    "targets": [
                        {"worker_id": "p0", "role": "prefill", "receiver_id": "prefill-0", "landing_slot": 1},
                        {"worker_id": "d0", "role": "decode", "receiver_id": "decode-0", "landing_slot": 1},
                    ],
                },
            )

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            if self.path == "/migrate":
                self._reply(200, {"status": "SUCCESSFUL"})
            elif self.path == "/pause_generation":
                self._reply(
                    200,
                    {
                        "status": "ok",
                        "landing_slot": 1,
                        "targets": [
                            {"worker_id": "p0", "role": "prefill", "receiver_id": "prefill-0", "landing_slot": 1},
                            {"worker_id": "d0", "role": "decode", "receiver_id": "decode-0", "landing_slot": 1},
                        ],
                    },
                )
            else:
                self._reply(200, {"status": "ok", "weight_version": 0})

    w_srv, w_th, w_url = _serve_http(_WorkerHandler)
    c_srv, c_th, c_url = _serve_http(_ControlHandler)
    sender = bridge.DisaggregatedWeightSender(
        mesh_device=device,
        template_weights=weights_ref_hf_dict(model),
        transfer_url=c_url,
        pb_path=str(tmp_path / "pd_fail.pb"),
    )
    http_cli = http_rollout_client.HttpRolloutClient(
        worker_url=w_url,
        control_url=c_url,
        weight_sender=sender,
        num_generations=1,
        max_completion_length=4,
    )
    tok = types.SimpleNamespace(decode=lambda ids, **kw: "ok")
    async_cli = async_http_rollout_client.AsyncHttpRolloutClient(
        http_client=http_cli,
        prompts=[[1, 2]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=1,
        max_completion_length=4,
    )
    src = AsyncRemoteRolloutBatchSource(
        client=async_cli,
        num_batches=2,
        batch_prompts=1,
        num_generations=1,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=1,
    )
    try:
        src.update_weights(model, step=0)
        assert http_cli.is_pd_mode is True
        fail_landing["on"] = True
        src.update_weights(model, step=1)
        async_cli.shutdown()
        with expect_error(RuntimeError, "HTTP 500"):
            async_cli._raise_if_background_error()
    finally:
        async_cli.shutdown()
        for srv, th in ((w_srv, w_th), (c_srv, c_th)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)


@pytest.mark.requires_device
def test_async_http_with_disaggregated_pd_coordinator_and_dynamo_frontend_on_device(tmp_path):
    device = _device()
    model = _make_tiny_llama()
    migrated_targets: List[Tuple[str, int]] = []
    mig_lock = threading.Lock()

    class _TransferHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with mig_lock:
                migrated_targets.append((str(body.get("receiver")), int(body["dst_slot"])))
            raw = json.dumps({"status": "SUCCESSFUL", "duration_ms": 1.0}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    tr_srv, tr_th, tr_url = _serve_http(_TransferHandler)
    pd_version = {"v": 0}

    def _make_pd_worker():
        st = {"active_slot": 0, "weight_version": 0}

        class _H(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def _reply(self, obj: Dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/landing_slot":
                    self._reply({"landing_slot": 1 - st["active_slot"], "active_version": st["weight_version"]})
                else:
                    self._reply({"status": "ok", "active_slot": st["active_slot"]})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == "/pause_generation":
                    self._reply({"status": "ok", "landing_slot": 1 - st["active_slot"]})
                elif self.path == "/commit_weights":
                    st["active_slot"] = int(body["slot"])
                    st["weight_version"] = int(body["weight_version"])
                    pd_version["v"] = st["weight_version"]
                    self._reply({"status": "ok", "weight_version": st["weight_version"]})
                else:
                    self._reply({"status": "ok"})

        return _serve_http(_H)

    p_srv, p_th, p_url = _make_pd_worker()
    d_srv, d_th, d_url = _make_pd_worker()
    coord_srv, coord = pd_weight_coordinator.start_pd_coordinator_server(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", p_url, "prefill-0", backend="tt_metal_prefill"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", d_url, "decode-0", backend="tt_blaze_decode"),
        ],
        prefill_kv_contract=llama_pd_disagg.llama31_prefill_kv_contract(),
        decode_kv_contract=llama_pd_disagg.llama31_decode_kv_contract(),
        host="127.0.0.1",
        port=0,
    )
    coord_th = threading.Thread(target=coord_srv.serve_forever, daemon=True)
    coord_th.start()
    coord_url = f"http://127.0.0.1:{coord_srv.server_address[1]}"

    class _DynamoFrontend(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            assert self.path == "/v1/completions"
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert isinstance(body["prompt"], list)
            resp = {
                "choices": [
                    {
                        "text": "",
                        "token_ids": [42, 43, 44],
                        "logprobs": {"token_logprobs": [-0.1, -0.2, -0.3]},
                        "nvext": {"weight_version": pd_version["v"]},
                    }
                ]
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    dyn_srv, dyn_th, dyn_url = _serve_http(_DynamoFrontend)
    sender = bridge.DisaggregatedWeightSender(
        mesh_device=device,
        template_weights=weights_ref_hf_dict(model),
        transfer_url=tr_url,
        pb_path=str(tmp_path / "pd_train.pb"),
    )
    http_cli = http_rollout_client.HttpRolloutClient(
        worker_url=dyn_url,
        control_url=coord_url,
        protocol="dynamo",
        model_name="meta-llama/Llama-3.1-8B-Instruct",
        weight_sender=sender,
        num_generations=2,
        max_completion_length=6,
    )
    tok = types.SimpleNamespace(decode=lambda ids, **kw: "42")
    async_cli = async_http_rollout_client.AsyncHttpRolloutClient(
        http_client=http_cli,
        prompts=[[1, 2], [3, 4]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=2,
        max_completion_length=6,
    )
    src = AsyncRemoteRolloutBatchSource(
        client=async_cli,
        num_batches=2,
        batch_prompts=1,
        num_generations=2,
        max_completion_length=6,
        weight_sync_every=1,
        max_staleness=2,
    )
    try:
        src.update_weights(model, step=0)
        assert sorted(migrated_targets) == [("decode-0", 1), ("prefill-0", 1)]

        it = iter(src)
        b0 = next(it)
        assert b0.rollout.completions == [[42, 43, 44], [42, 43, 44]]

        migrated_targets.clear()
        src.update_weights(model, step=1)
        async_cli.shutdown()
        assert sorted(migrated_targets) == [("decode-0", 0), ("prefill-0", 0)]
        assert pd_version["v"] == 1
        assert len(async_cli.sync_history) == 2
        assert async_cli.sync_history[1].overlapped is True
    finally:
        async_cli.shutdown()
        coord.close()
        for srv, th in (
            (dyn_srv, dyn_th),
            (coord_srv, coord_th),
            (p_srv, p_th),
            (d_srv, d_th),
            (tr_srv, tr_th),
        ):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)


def test_llama31_pd_cluster_spec_matches_tt_metal_prefill_kv_contract(expect_error):
    from models.demos.llama_3p1_8b_d_p.reference.llama_3p1_8b_config import Llama31_8BConfig
    from models.demos.llama_3p1_8b_d_p.tt.runners.kv_layout import CONFIG_NAMES, PrefillKVLayout

    spec = llama_pd_disagg.Llama31PDClusterSpec()
    assert spec.num_layers == Llama31_8BConfig.NUM_LAYERS
    assert spec.hidden_size == Llama31_8BConfig.EMB_SIZE
    assert spec.num_attention_heads == Llama31_8BConfig.NUM_ATTENTION_HEADS
    assert spec.num_kv_heads == Llama31_8BConfig.NUM_KEY_VALUE_HEADS
    assert spec.head_dim == Llama31_8BConfig.HEAD_DIM
    assert spec.vocab_size == Llama31_8BConfig.VOCAB_SIZE
    assert spec.kv_config_names == CONFIG_NAMES
    assert spec.kv_chunk_size_bytes == PrefillKVLayout(num_banks=12).chunk_size_bytes == 4352

    prefill_contract = llama_pd_disagg.llama31_prefill_kv_contract(spec)
    decode_contract = llama_pd_disagg.llama31_decode_kv_contract(spec)
    pd_weight_coordinator.validate_kv_migration_contract(prefill_contract, decode_contract)

    bad_order = pd_weight_coordinator.KVMigrationContract(
        config_names=tuple(reversed(spec.kv_config_names)),
        num_layers=spec.num_layers,
        kv_block_size=spec.kv_block_size,
        chunk_size_bytes=spec.kv_chunk_size_bytes,
    )
    with expect_error(ValueError, "config_names mismatch"):
        pd_weight_coordinator.validate_kv_migration_contract(prefill_contract, bad_order)

    short_decode = pd_weight_coordinator.KVMigrationContract(
        config_names=spec.kv_config_names,
        num_layers=spec.num_layers,
        kv_block_size=spec.kv_block_size,
        chunk_size_bytes=spec.kv_chunk_size_bytes,
        max_seq_len=spec.max_seq_len // 2,
    )
    with expect_error(ValueError, "max_seq_len"):
        pd_weight_coordinator.validate_kv_migration_contract(prefill_contract, short_decode)

    prefill_env = llama_pd_disagg.build_llama31_prefill_runner_env(
        spec,
        checkpoint_path="/mnt/models/Llama-3.1-8B-Instruct",
        kv_table_path="/tmp/prefill_kv.pb",
        device_map_path="/tmp/prefill_devmap.txt",
        model_descriptor_path="/tmp/prefill_desc.json",
    )
    assert prefill_env["PREFILL_MODEL"] == "llama_3p1_8b"
    assert prefill_env["PREFILL_H2D_SERVICE_ID"] == "llama31_prefill"
    assert prefill_env["PREFILL_LAYER_ACK_D2H"] == "0"
    assert prefill_env["PREFILL_HF_MODEL"] == "/mnt/models/Llama-3.1-8B-Instruct"
    assert prefill_env["PREFILL_ENABLE_MIGRATION"] == "1"
    assert prefill_env["PREFILL_MIGRATION_EXPORT_TO_FILE"] == "1"
    assert prefill_env["PREFILL_MIGRATION_TABLE_PATH"] == "/tmp/prefill_kv.pb"
    assert "maybe_start_prefill_weight_control_from_env" in prefill_env["PREFILL_WEIGHT_CONTROL_HOOK"]

    decode_cmd = llama_pd_disagg.build_llama31_blaze_decode_cmd(
        spec,
        ttrun_path="tt-metal/ttnn/ttnn/distributed/ttrun.py",
        mesh_graph_descriptor_path="tests/testfiles/mesh_graph_descriptors/" + spec.decode_mesh_graph_descriptor,
        hosts="galaxy-0",
        model_path="/mnt/models/Llama-3.1-8B-Instruct",
        kv_table_path="/tmp/decode_kv.pb",
        device_map_path="/tmp/decode_devmap.txt",
    )
    assert "blaze_models.llama.llama_3p1_8b.serve" in decode_cmd
    assert "--io-socket-descriptor-prefix" in decode_cmd
    assert spec.decode_socket_prefix in decode_cmd
    assert "--migration-table-path" in decode_cmd

    p_cfg = llama_pd_disagg.build_llama31_dynamo_prefill_config(
        spec,
        model_path="/mnt/models/Llama-3.1-8B-Instruct",
        kv_table_path="/tmp/prefill_kv.pb",
        weight_table_path="/tmp/prefill_weights.pb",
        kvm_control_url="http://127.0.0.1:9081",
        control_url="http://127.0.0.1:30011",
    )
    d_cfg = llama_pd_disagg.build_llama31_dynamo_decode_config(
        spec,
        model_path="/mnt/models/Llama-3.1-8B-Instruct",
        kv_table_path="/tmp/decode_kv.pb",
        weight_table_path="/tmp/decode_weights.pb",
        kvm_control_url="http://127.0.0.1:9082",
        control_url="http://127.0.0.1:30021",
    )
    assert p_cfg["backend"] == "tt_metal_prefill"
    assert p_cfg["service_id"] == "llama31_prefill"
    assert d_cfg["backend"] == "tt_blaze_decode"
    assert d_cfg["h2d_socket_id"] == "llama31_8b"
    assert d_cfg["d2h_socket_id"] == "llama31_8b"
    assert p_cfg["kv_config_names"] == d_cfg["kv_config_names"] == list(CONFIG_NAMES)

    m5 = pd_weight_coordinator._parse_member_spec("decode:tt_blaze_decode:d0:decode-0:http://127.0.0.1:30021")
    assert (m5.role, m5.backend, m5.worker_id, m5.kvm_id, m5.control_url) == (
        "decode",
        "tt_blaze_decode",
        "d0",
        "decode-0",
        "http://127.0.0.1:30021",
    )


def test_pack_hf_weights_for_llama_prefill_matches_tt_metal_qkv_packer():
    from models.demos.llama_3p1_8b_d_p.reference.llama_3p1_8b_config import Llama31_8BConfig
    from models.demos.llama_3p1_8b_d_p.tt.qkv import QKVProjection

    gen = torch.Generator().manual_seed(42)
    h = Llama31_8BConfig.EMB_SIZE
    inter = 14336
    q_w = torch.randn((h, h), generator=gen, dtype=torch.bfloat16)
    k_w = torch.randn(
        (Llama31_8BConfig.NUM_KEY_VALUE_HEADS * Llama31_8BConfig.HEAD_DIM, h), generator=gen, dtype=torch.bfloat16
    )
    v_w = torch.randn(
        (Llama31_8BConfig.NUM_KEY_VALUE_HEADS * Llama31_8BConfig.HEAD_DIM, h), generator=gen, dtype=torch.bfloat16
    )
    o_w = torch.randn((h, h), generator=gen, dtype=torch.bfloat16)
    gate_w = torch.randn((inter, h), generator=gen, dtype=torch.bfloat16)
    up_w = torch.randn((inter, h), generator=gen, dtype=torch.bfloat16)
    down_w = torch.randn((h, inter), generator=gen, dtype=torch.bfloat16)
    in_norm = torch.randn((h,), generator=gen, dtype=torch.bfloat16)
    post_norm = torch.randn((h,), generator=gen, dtype=torch.bfloat16)

    hf_sd = {
        "model.layers.0.input_layernorm.weight": in_norm,
        "model.layers.0.post_attention_layernorm.weight": post_norm,
        "model.layers.0.self_attn.q_proj.weight": q_w,
        "model.layers.0.self_attn.k_proj.weight": k_w,
        "model.layers.0.self_attn.v_proj.weight": v_w,
        "model.layers.0.self_attn.o_proj.weight": o_w,
        "model.layers.0.mlp.gate_proj.weight": gate_w,
        "model.layers.0.mlp.up_proj.weight": up_w,
        "model.layers.0.mlp.down_proj.weight": down_w,
    }
    packed = llama_pd_disagg.pack_hf_weights_for_llama_prefill(hf_sd, num_layers=1, tp=8)

    expected_qkv = QKVProjection._pack_raw_hf_weights(
        {"q_proj.weight": q_w, "k_proj.weight": k_w, "v_proj.weight": v_w}
    ).to(torch.bfloat16)
    assert torch.equal(packed["layers.0.qkv.qkv_weight"], expected_qkv)
    assert tuple(packed["layers.0.input_norm.weight"].shape) == (1, 1, h // 32, 32)
    assert tuple(packed["layers.0.post_attention_norm.weight"].shape) == (1, 1, h // 32, 32)
    assert torch.equal(packed["layers.0.output_projection.o_weight"], o_w.transpose(-2, -1))
    assert torch.equal(packed["layers.0.mlp.gate_weight"], gate_w.transpose(-2, -1))
    assert torch.equal(packed["layers.0.mlp.up_weight"], up_w.transpose(-2, -1))
    assert torch.equal(packed["layers.0.mlp.down_weight"], down_w.transpose(-2, -1))


@pytest.mark.requires_device
def test_llama_prefill_weight_control_runtime_and_pd_coordinator_on_device(tmp_path):
    device = _device()

    live_emb, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=1, layout=ttnn.ROW_MAJOR_LAYOUT)
    live_in_norm, _ = _make_bf16_tensor(device, (1, 1, 2, 32), seed=2, layout=ttnn.ROW_MAJOR_LAYOUT)
    live_post_norm, _ = _make_bf16_tensor(device, (1, 1, 2, 32), seed=3, layout=ttnn.ROW_MAJOR_LAYOUT)
    live_qkv, _ = _make_bf16_tensor(device, (1, 1, 64, 96), seed=4, layout=ttnn.TILE_LAYOUT)
    live_o, _ = _make_bf16_tensor(device, (64, 64), seed=5, layout=ttnn.TILE_LAYOUT)
    live_gate, _ = _make_bf16_tensor(device, (64, 128), seed=6, layout=ttnn.TILE_LAYOUT)
    live_up, _ = _make_bf16_tensor(device, (64, 128), seed=7, layout=ttnn.TILE_LAYOUT)
    live_down, _ = _make_bf16_tensor(device, (128, 64), seed=8, layout=ttnn.TILE_LAYOUT)

    prefill_model_stub = types.SimpleNamespace(
        embedding=types.SimpleNamespace(weight=live_emb),
        layers=[
            types.SimpleNamespace(
                input_norm=types.SimpleNamespace(weight=live_in_norm),
                post_attention_norm=types.SimpleNamespace(weight=live_post_norm),
                qkv=types.SimpleNamespace(qkv_weight=live_qkv),
                output_projection=types.SimpleNamespace(o_weight=live_o),
                mlp=types.SimpleNamespace(gate_weight=live_gate, up_weight=live_up, down_weight=live_down),
            )
        ],
        head=None,
    )
    live_weights = llama_pd_disagg.extract_llama_prefill_weight_dict(prefill_model_stub)
    initial_addrs = {k: int(t.buffer_address()) for k, t in live_weights.items()}

    new_weights = {}
    new_hosts = {}
    for idx, (k, live_t) in enumerate(live_weights.items()):
        t_new, h_new = _make_bf16_tensor(device, tuple(live_t.shape), seed=100 + idx, layout=ttnn.TILE_LAYOUT)
        new_weights[k] = t_new
        new_hosts[k] = h_new

    manifest = llama_pd_disagg.build_llama_prefill_staging_manifest(live_weights)
    prefill_receiver = bridge.DisaggregatedWeightReceiver(
        submeshes=[device],
        manifest=manifest,
        host_name="prefill-0",
        mesh_id_override=1,
        pb_path=str(tmp_path / "prefill_weights.pb"),
        num_slots=1,
    )
    decode_receiver = bridge.DisaggregatedWeightReceiver(
        submeshes=[device],
        manifest=manifest,
        host_name="decode-0",
        mesh_id_override=2,
        pb_path=str(tmp_path / "decode_weights.pb"),
        num_slots=1,
    )

    truncated_calls: List[Tuple[int, int]] = []

    class _FakeLlamaKVCache:
        num_users = 2

        def truncate_prefix(self, slot_idx: int, prefix_len: int) -> None:
            truncated_calls.append((int(slot_idx), int(prefix_len)))

    prefill_rt = llama_pd_disagg.LlamaPrefillWeightControlRuntime(
        receiver=prefill_receiver,
        live_weights=live_weights,
        kv_caches=[_FakeLlamaKVCache()],
        kv_contract=llama_pd_disagg.llama31_prefill_kv_contract(),
        initial_version=0,
    )
    prefill_srv = llama_pd_disagg.start_prefill_weight_control_server(prefill_rt, host="127.0.0.1", port=0)
    prefill_th = threading.Thread(target=prefill_srv.serve_forever, daemon=True)
    prefill_th.start()
    prefill_url = f"http://127.0.0.1:{prefill_srv.server_address[1]}"

    decode_state = {"version": 0, "flushes": 0}

    class _BlazeDecodeHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _reply(self, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/landing_slot":
                self._reply({"landing_slot": 0, "active_version": decode_state["version"]})
            else:
                self._reply({"status": "ok", "backend": "tt_blaze_decode", "active_version": decode_state["version"]})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/pause_generation":
                self._reply({"status": "ok", "landing_slot": 0, "weight_version": decode_state["version"]})
            elif self.path == "/commit_weights":
                decode_state["version"] = int(body["weight_version"])
                self._reply({"status": "ok", "weight_version": decode_state["version"]})
            elif self.path == "/flush_cache":
                decode_state["flushes"] += 1
                self._reply({"status": "ok"})
            else:
                self._reply({"status": "ok"})

    decode_srv, decode_th, decode_url = _serve_http(_BlazeDecodeHandler)

    receivers_by_id = {"prefill-0": prefill_receiver, "decode-0": decode_receiver}
    sender_box: Dict[str, Any] = {}
    transfer_device_lock = threading.Lock()

    class _LocalTransferServer(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            dst_id = str(body["receiver"])
            dst_slot = int(body["dst_slot"])
            rcv = receivers_by_id[dst_id]
            snd = sender_box["sender"]
            dst_pads = rcv.slot_weight_dicts(dst_slot)[0]
            # Serialize simulated device-side ttnn.copy calls across concurrent HTTP threads
            # sharing one local MeshDevice (real transfers run on separate remote transfer daemons).
            with transfer_device_lock:
                for key in snd.summary.keys:
                    ttnn.copy(snd.send_pads[key], dst_pads[key])
                ttnn.synchronize_device(device)
            raw = json.dumps({"status": "SUCCESSFUL", "duration_ms": 0.5}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    tr_srv, tr_th, tr_url = _serve_http(_LocalTransferServer)
    sender = bridge.DisaggregatedWeightSender(
        mesh_device=device,
        template_weights=new_weights,
        transfer_url=tr_url,
        pb_path=str(tmp_path / "trainer_weights.pb"),
    )
    sender_box["sender"] = sender

    coord = pd_weight_coordinator.PDWeightCoordinator(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", prefill_url, "prefill-0", backend="tt_metal_prefill"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", decode_url, "decode-0", backend="tt_blaze_decode"),
        ],
        prefill_kv_contract=llama_pd_disagg.llama31_prefill_kv_contract(),
        decode_kv_contract=llama_pd_disagg.llama31_decode_kv_contract(),
    )

    try:
        health = coord.health()
        assert health["prefill_backends"] == ["tt_metal_prefill"]
        assert health["decode_backends"] == ["tt_blaze_decode"]
        assert health["prefill_kv_contract"]["chunk_size_bytes"] == 4352

        in_chunk = threading.Event()
        release_chunk = threading.Event()

        def _active_chunk() -> None:
            with prefill_rt.chunk_execution_guard():
                in_chunk.set()
                release_chunk.wait(timeout=5.0)

        chunk_th = threading.Thread(target=_active_chunk, daemon=True)
        chunk_th.start()
        assert in_chunk.wait(timeout=5.0)

        pause_done = threading.Event()
        pause_result: Dict[str, Any] = {}

        def _do_pause() -> None:
            pause_result["res"] = coord.pause_generation()
            pause_done.set()

        pause_th = threading.Thread(target=_do_pause, daemon=True)
        pause_th.start()
        _time.sleep(0.05)
        assert not pause_done.is_set()
        release_chunk.set()
        chunk_th.join(timeout=5.0)
        pause_th.join(timeout=5.0)
        assert pause_done.is_set()

        targets = [(t["receiver_id"], int(t["landing_slot"])) for t in pause_result["res"]["targets"]]
        sender.send_weights_multi(new_weights, targets)

        commit_res = coord.commit_weights(1)
        assert commit_res["weight_version"] == 1
        coord.flush_cache()
        coord.resume_generation()

        for key, live_t in live_weights.items():
            assert int(live_t.buffer_address()) == initial_addrs[key]
            got = ttnn.to_torch(live_t)
            assert torch.equal(got, new_hosts[key]), f"mismatch on live prefill weight {key}"
        assert truncated_calls == [(0, 0), (1, 0)]
        assert decode_state == {"version": 1, "flushes": 1}
        assert prefill_rt.active_version == 1
    finally:
        coord.close()
        sender.close()
        prefill_receiver.close()
        decode_receiver.close()
        for t in list(live_weights.values()) + list(new_weights.values()):
            ttnn.deallocate(t)
        for srv, th in ((prefill_srv, prefill_th), (decode_srv, decode_th), (tr_srv, tr_th)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)


def test_direct_dram_migrate_failure_leaves_worker_paused_and_pd_coord_safety(expect_error):
    # 1. requires_pause_before_migrate=True failing during migrate must NOT resume serving torn weights.
    events: List[str] = []

    class _CtrlHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n:
                self.rfile.read(n)
            events.append(self.path)
            raw = json.dumps({"status": "ok", "landing_slot": 0, "weight_version": 0}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    ctrl_srv, ctrl_th, ctrl_url = _serve_http(_CtrlHandler)

    class _FailingDirectSender:
        requires_pause_before_migrate = True

        def send_weights(self, *args, **kwargs):
            raise RuntimeError("partial live DRAM write failed")

        def close(self):
            pass

    client = http_rollout_client.HttpRolloutClient(
        worker_url=ctrl_url,
        weight_sender=_FailingDirectSender(),
        num_generations=1,
        max_completion_length=4,
    )
    try:
        with expect_error(RuntimeError, "partial live DRAM write failed"):
            client.send_weights({}, version=1)
        assert events == ["/pause_generation"]
    finally:
        ctrl_srv.shutdown()
        ctrl_srv.server_close()
        ctrl_th.join(timeout=5.0)

    # 2. PDWeightCoordinator rejects duplicate worker_ids.
    with expect_error(ValueError, "Duplicate PD member"):
        pd_weight_coordinator.PDWeightCoordinator(
            [
                pd_weight_coordinator.PDPoolMember("dup", "prefill", "http://127.0.0.1:1", "k1"),
                pd_weight_coordinator.PDPoolMember("dup", "decode", "http://127.0.0.1:2", "k2"),
            ]
        )

    # 3. PDWeightCoordinator rolls back prefill pause if decode pause fails, and returns 503 on /health when dirty.
    prefill_events: List[str] = []

    class _PrefillOk(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            raw = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n:
                self.rfile.read(n)
            prefill_events.append(self.path)
            raw = json.dumps({"status": "ok", "landing_slot": 0, "weight_version": 0}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class _DecodeFailPause(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            raw = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n:
                self.rfile.read(n)
            raw = b"decode pause failed"
            self.send_response(500)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    p_srv, p_th, p_url = _serve_http(_PrefillOk)
    d_srv, d_th, d_url = _serve_http(_DecodeFailPause)
    coord_srv, coord = pd_weight_coordinator.start_pd_coordinator_server(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", p_url, "k-p0"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", d_url, "k-d0"),
        ],
        host="127.0.0.1",
        port=0,
    )
    c_th = threading.Thread(target=coord_srv.serve_forever, daemon=True)
    c_th.start()
    c_url = f"http://127.0.0.1:{coord_srv.server_address[1]}"
    try:
        with expect_error(RuntimeError, "fanout failed on /pause_generation"):
            coord.pause_generation()
        assert prefill_events == ["/pause_generation", "/resume_generation"]

        with expect_error(RuntimeError, "commit_weights failed"):
            coord.commit_weights(1)
        with expect_error(RuntimeError, "HTTP 503"):
            http_client.http_json(f"{c_url}/health", method="GET")
    finally:
        coord.close()
        for srv, th in ((coord_srv, c_th), (p_srv, p_th), (d_srv, d_th)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)
