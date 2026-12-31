# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Device tests for HTTP rollout client, codec adapter, and shared HTTP helpers."""

from __future__ import annotations

import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import ttnn

import ttml
from ttml.models.llama import Llama, LlamaConfig
from ttml.models.nanogpt import WeightTyingType
from ttml.trainers.grpo_trainer.grpo_ttml_model import weights_ref_hf_dict
from ttml.trainers.grpo_trainer.remote_rollout import (
    disaggregated_weight_bridge as bridge,
    http_client,
    http_rollout_client,
    http_rollout_codec,
)
from ttml.trainers.grpo_trainer.remote_rollout.sync_remote_rollout_batch_source import (
    SyncRemoteRolloutBatchSource,
)


def _device() -> ttnn.MeshDevice:
    return ttml.autograd.AutoContext.get_instance().get_device()


def _serve_http(handler_cls: type[BaseHTTPRequestHandler]):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, thread, f"http://127.0.0.1:{srv.server_port}"


def _make_tiny_llama() -> Llama:
    return Llama(
        LlamaConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=64,
            max_position_embeddings=64,
            weight_tying=WeightTyingType.Enabled,
        )
    )


def test_http_client_json_and_error_handling(monkeypatch, expect_error):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    recorded: List[Tuple[str, str, bytes]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:  # noqa: N802
            recorded.append(("GET", self.path, b""))
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
            elif self.path == "/get_json":
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
            elif self.path == "/empty":
                body = b""
                self.send_response(200)
            elif self.path == "/plain":
                body = b"cache flushed"
                self.send_response(200)
            elif self.path == "/non_dict":
                body = b"[1, 2, 3]"
                self.send_response(200)
            elif self.path == "/accepted":
                body = b'{"queued": true}'
                self.send_response(202)
            else:
                body = b"not found"
                self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(n) if n else b""
            recorded.append(("POST", self.path, raw))
            if self.path == "/echo":
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            body = b"server error"
            self.send_response(500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv, thread, base_url = _serve_http(_Handler)
    try:
        # Both http_json and wait_for_http_health bypass HTTP_PROXY for loopback URLs.
        assert http_client.http_json(f"{base_url}/get_json", method="get") == {"ok": True}
        assert http_client.http_json(f"{base_url}/echo", payload=None, method="post") == {}
        assert http_client.http_json(f"{base_url}/echo", {"a": 1}, method="POST") == {"a": 1}
        assert http_client.http_json(f"{base_url}/empty", method="GET") == {}
        assert http_client.http_json(f"{base_url}/plain", method="GET") == {"raw": "cache flushed"}
        assert http_client.wait_for_http_health(base_url, timeout_s=2.0, poll_interval_s=0.01) == {"status": "ok"}

        with expect_error(RuntimeError, "invalid JSON"):
            http_client.http_json(f"{base_url}/plain", method="GET", strict_json=True)
        with expect_error(RuntimeError, "non-object JSON"):
            http_client.http_json(f"{base_url}/non_dict", method="GET")
        try:
            http_client.http_json(f"{base_url}/accepted", method="GET")
            raise AssertionError("Expected HttpStatusError for HTTP 202")
        except http_client.HttpStatusError as exc:
            assert exc.status == 202
            assert exc.body == '{"queued": true}'
        assert http_client.http_json(f"{base_url}/accepted", method="GET", expected_status=202) == {"queued": True}
        try:
            http_client.http_json(f"{base_url}/fail", {"x": 1}, method="POST")
            raise AssertionError("Expected HttpStatusError for HTTP 500")
        except http_client.HttpStatusError as exc:
            assert exc.status == 500
            assert exc.body == "server error"
        with expect_error(ValueError, "timeout_s"):
            http_client.http_json(f"{base_url}/get_json", method="GET", timeout_s=0)
        with expect_error((ValueError, http.client.InvalidURL), "port"):
            http_client.wait_for_http_health("http://127.0.0.1:badport", timeout_s=30.0)

        assert recorded[0] == ("GET", "/get_json", b"")
        assert recorded[1] == ("POST", "/echo", b"{}")
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_http_transfer_service_client_migrate_fencing():
    """HttpTransferServiceClient.migrate() stays fail-closed on HTTP 202 and whitespace JSON."""
    response_cfg: Dict[str, Any] = {"status": 202, "body": b'{"settled": false}'}

    class _MigrateHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            _ = self.rfile.read(n) if n else b""
            body = response_cfg["body"]
            self.send_response(response_cfg["status"])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv, thread, base_url = _serve_http(_MigrateHandler)
    try:
        client = bridge.HttpTransferServiceClient(base_url, http_timeout_s=5.0)
        cases = [
            (202, b'{"settled": false}', False),
            (202, b'{"status": "ACCEPTED"}', False),
            (202, b'{"settled": true}', True),
            (500, b'{"settled":\nfalse}', False),
            (500, b'{"settled":\tfalse}', False),
            (500, b'{"status": "FAILED"}', True),
            (500, b"boom", False),
            (400, b'{"detail": {"settled": false}}', True),
            (400, b"bad request", True),
        ]
        for idx, (status_code, body, expected_settled) in enumerate(cases, start=1):
            response_cfg["status"] = status_code
            response_cfg["body"] = body
            try:
                client.migrate(session_id=1, migration_id=idx, src_slot=0, dst_slot=0)
                raise AssertionError(f"Expected TransferMigrationError for status={status_code} body={body!r}")
            except bridge.TransferMigrationError as exc:
                assert exc.settled is expected_settled, (
                    f"status={status_code} body={body!r}: expected settled={expected_settled}, got {exc.settled}"
                )
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_http_rollout_codec_sglang_and_openai_validation(expect_error):
    assert http_rollout_codec.resolve_protocol("http://127.0.0.1:8000", "auto") == "sglang"
    assert http_rollout_codec.resolve_protocol("http://127.0.0.1:8000/v1", "auto") == "openai"
    assert http_rollout_codec.resolve_protocol("http://127.0.0.1:8000/v1/completions", "auto") == "openai"
    with expect_error(ValueError, "Unsupported protocol"):
        http_rollout_codec.resolve_protocol("http://127.0.0.1:8000", "unknown")

    # SGLang valid + strict negative tests.
    out_ids, lps, ver = http_rollout_codec.parse_generate_response(
        {
            "output_ids": [10, 11],
            "meta_info": {"output_token_logprobs": [[-0.2, 10], [-0.4, 11]], "weight_version": 3},
        },
        protocol="sglang",
    )
    assert (out_ids, lps, ver) == ([10, 11], [-0.2, -0.4], 3)

    with expect_error(RuntimeError, "missing list field 'output_ids'"):
        http_rollout_codec.parse_generate_response({"meta_info": {"output_token_logprobs": []}}, protocol="sglang")
    with expect_error(RuntimeError, "token_id mismatch"):
        http_rollout_codec.parse_generate_response(
            {
                "output_ids": [10, 11],
                "meta_info": {"output_token_logprobs": [[-0.2, 10], [-0.4, 999]], "weight_version": 3},
            },
            protocol="sglang",
        )
    with expect_error(RuntimeError, "null logprob"):
        http_rollout_codec.parse_generate_response(
            {"output_ids": [10], "meta_info": {"output_token_logprobs": [[None, 10]], "weight_version": 3}},
            protocol="sglang",
        )
    with expect_error(RuntimeError, "null logprob"):
        http_rollout_codec.parse_generate_response(
            {"output_ids": [10], "meta_info": {"output_token_logprobs": [None], "weight_version": 3}},
            protocol="sglang",
        )
    with expect_error(RuntimeError, "null logprob"):
        http_rollout_codec.parse_generate_response(
            {"choices": [{"token_ids": [21], "logprobs": {"token_logprobs": [None]}}], "weight_version": 1},
            protocol="openai",
        )

    # Mask-aware parsing maps null logprobs (forced/rewritten tokens) to loss_mask=0.0.
    ids_m, lps_m, ver_m, mask_m = http_rollout_codec.parse_generate_response_with_mask(
        {
            "output_ids": [10, 11],
            "meta_info": {"output_token_logprobs": [[None, 10], [-0.4, 11]], "weight_version": 3},
        },
        protocol="sglang",
    )
    assert (ids_m, lps_m, ver_m, mask_m) == ([10, 11], [0.0, -0.4], 3, [0.0, 1.0])

    ids_o, lps_o, ver_o, mask_o = http_rollout_codec.parse_generate_response_with_mask(
        {"choices": [{"token_ids": [21, 22], "logprobs": {"token_logprobs": [-0.3, None]}}], "weight_version": 4},
        protocol="openai",
    )
    assert (ids_o, lps_o, ver_o, mask_o) == ([21, 22], [-0.3, 0.0], 4, [1.0, 0.0])
    with expect_error(RuntimeError, "meta_info.weight_version"):
        http_rollout_codec.parse_generate_response(
            {"output_ids": [10], "meta_info": {"output_token_logprobs": [[-0.2, 10]], "weight_version": None}},
            protocol="sglang",
        )

    # OpenAI /v1/completions valid + negative tests.
    url, payload, kind = http_rollout_codec.build_generate_request(
        "http://127.0.0.1:8000",
        [1, 2, 3],
        {"max_new_tokens": 8, "temperature": 0.7, "top_k": 16, "top_p": 0.9, "n": 1, "stop": "<|im_end|>"},
        protocol="openai",
        model_name="llama-test",
    )
    assert (url, kind) == ("http://127.0.0.1:8000/v1/completions", "openai")
    assert payload["prompt"] == [1, 2, 3]
    assert payload["max_tokens"] == 8
    assert payload["model"] == "llama-test"
    # Single-string stop sequence must stay intact (not split into individual characters).
    assert payload["stop"] == ["<|im_end|>"]

    _, payload_stop_list, _ = http_rollout_codec.build_generate_request(
        "http://127.0.0.1:8000/v1",
        [1, 2],
        {"max_new_tokens": 4, "stop": ["<|end|>", "\n"]},
        protocol="auto",
    )
    assert payload_stop_list["stop"] == ["<|end|>", "\n"]

    # Conflicting endpoint + protocol combinations are rejected explicitly.
    with expect_error(ValueError, "Conflicting"):
        http_rollout_codec.build_generate_request(
            "http://127.0.0.1:8000/generate", [1, 2], {"max_new_tokens": 4}, protocol="openai"
        )
    with expect_error(ValueError, "Conflicting"):
        http_rollout_codec.build_generate_request(
            "http://127.0.0.1:8000/v1", [1, 2], {"max_new_tokens": 4}, protocol="sglang"
        )
    with expect_error(ValueError, "Conflicting"):
        http_rollout_codec.build_generate_request(
            "http://127.0.0.1:8000/v1/completions", [1, 2], {"max_new_tokens": 4}, protocol="sglang"
        )

    # Response protocol is validated (case-insensitive, rejecting 'auto' / unknown).
    assert http_rollout_codec.parse_generate_response(
        {"output_ids": [10], "meta_info": {"output_token_logprobs": [[-0.2, 10]], "weight_version": 1}},
        protocol="SGLANG",
    ) == ([10], [-0.2], 1)
    for bad_proto in ("auto", "unknown"):
        with expect_error(ValueError, "Unsupported response protocol"):
            http_rollout_codec.parse_generate_response({"output_ids": []}, protocol=bad_proto)
        with expect_error(ValueError, "Unsupported response protocol"):
            http_rollout_codec.parse_generate_response_with_mask({"output_ids": []}, protocol=bad_proto)

    out_ids, lps, ver = http_rollout_codec.parse_generate_response(
        {
            "choices": [
                {
                    "logprobs": {
                        "tokens": ["token_id:21", "token_id:22"],
                        "token_logprobs": [-0.3, -0.6],
                    }
                }
            ],
            "nvext": {"engine_data": {"rl": {"weight_version": 7}}},
        },
        protocol="openai",
    )
    assert (out_ids, lps, ver) == ([21, 22], [-0.3, -0.6], 7)

    with expect_error(RuntimeError, "weight_version"):
        http_rollout_codec.parse_generate_response(
            {"choices": [{"token_ids": [21], "logprobs": {"token_logprobs": [-0.3]}}]},
            protocol="openai",
        )


def test_http_rollout_client_generation_via_sync_remote_rollout_batch_source(expect_error):
    with expect_error(ValueError, "num_generations"):
        http_rollout_client.HttpRolloutClient(
            worker_url="http://127.0.0.1:1", num_generations=0, max_completion_length=4
        )
    with expect_error(ValueError, "max_completion_length"):
        http_rollout_client.HttpRolloutClient(
            worker_url="http://127.0.0.1:1", num_generations=1, max_completion_length=0
        )
    with expect_error(ValueError, "request_timeout_s"):
        http_rollout_client.HttpRolloutClient(
            worker_url="http://127.0.0.1:1", num_generations=1, max_completion_length=4, request_timeout_s=0
        )
    with expect_error(ValueError, "max_workers"):
        http_rollout_client.HttpRolloutClient(
            worker_url="http://127.0.0.1:1", num_generations=1, max_completion_length=4, max_workers=0
        )
    with expect_error(ValueError, "max_workers"):
        http_rollout_client.HttpRolloutClient(
            worker_url="http://127.0.0.1:1", num_generations=1, max_completion_length=4, max_workers=True
        )

    lock = threading.Lock()
    seen_calls: List[Tuple[str, str]] = []
    seen_requests: List[Dict[str, Any]] = []
    mode: Dict[str, Any] = {"protocol": "sglang", "version_mode": "uniform", "null_lp_mode": "none", "hold_s": 0.0}
    concurrency = {"in_flight": 0, "max_in_flight": 0}

    class _WorkerHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:  # noqa: N802
            with lock:
                seen_calls.append(("GET", self.path))
            raw = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            with lock:
                concurrency["in_flight"] += 1
                if concurrency["in_flight"] > concurrency["max_in_flight"]:
                    concurrency["max_in_flight"] = concurrency["in_flight"]
                seen_calls.append(("POST", self.path))
                seen_requests.append(body)
                req_idx = len(seen_requests)
            try:
                if mode["hold_s"] > 0:
                    time.sleep(mode["hold_s"])
                wver = 0 if mode["version_mode"] == "uniform" else (0 if req_idx % 2 == 1 else 1)

                if self.path == "/generate":
                    p0 = int(body["input_ids"][0])
                    out_ids = [p0 + 10, p0 + 11, p0 + 12, p0 + 13]
                    lps_entries: List[List[Any]] = [[-0.25 * (i + 1), tok] for i, tok in enumerate(out_ids)]
                    if mode["null_lp_mode"] == "mixed" and p0 == 1:
                        lps_entries[0][0] = None
                    resp = {
                        "output_ids": out_ids,
                        "meta_info": {
                            "output_token_logprobs": lps_entries,
                            "weight_version": wver,
                        },
                    }
                else:
                    p0 = int(body["prompt"][0])
                    out_ids = [p0 + 20, p0 + 21]
                    resp = {
                        "choices": [{"token_ids": out_ids, "logprobs": {"token_logprobs": [-0.1, -0.2]}}],
                        "nvext": {"weight_version": wver},
                    }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            finally:
                with lock:
                    concurrency["in_flight"] -= 1

    srv, thread, base_url = _serve_http(_WorkerHandler)
    try:
        http_rollout_client.wait_for_worker_ready(base_url, timeout_s=5.0, poll_interval_s=0.01)

        client = http_rollout_client.HttpRolloutClient(
            worker_url=base_url,
            weight_sender=None,
            num_generations=2,
            max_completion_length=6,
            temperature=0.8,
            top_k=16,
            top_p=0.95,
            protocol="sglang",
        )
        # Empty prompt list is handled gracefully without crashing ThreadPoolExecutor.
        assert client.remote_generate([]) == ([], [], 0, None)

        src = SyncRemoteRolloutBatchSource(
            client=client,
            prompts=[[1, 2], [3, 4]],
            extra_columns={"target": ["a", "b"]},
            batch_prompts=2,
            tokenizer=type("_Tok", (), {"decode": lambda self, ids, **_kw: " ".join(map(str, ids))})(),
            reward_funcs=[lambda completions, target: [float(len(c)) for c in completions]],
            num_generations=2,
            max_completion_length=6,
            weight_sync_every=1,
        )
        src._pushed_version = 0
        batches = list(src)
        assert len(batches) == 1
        assert seen_calls[0] == ("GET", "/health")
        assert all(c == ("POST", "/generate") for c in seen_calls[1:])
        assert len(seen_requests) == 4
        for req in seen_requests:
            assert req["return_logprob"] is True
            assert req["stream"] is False
            assert req["sampling_params"] == {
                "max_new_tokens": 6,
                "temperature": 0.8,
                "top_k": 16,
                "top_p": 0.95,
                "n": 1,
            }

        scored = batches[0]
        assert scored.rollout.weight_version == 0
        assert len(scored.rollout.completions) == 4
        assert scored.rollout.completions[0] == [11, 12, 13, 14]
        assert scored.rollout.completions[2] == [13, 14, 15, 16]
        assert scored.rollout.logprobs.shape == (4, 6)
        assert scored.rollout.logprobs.dtype == np.float32
        assert np.allclose(scored.rollout.logprobs[0, :4], [-0.25, -0.5, -0.75, -1.0])
        assert np.all(scored.rollout.logprobs[:, 4:] == 0.0)
        assert scored.rewards.shape == (4,)

        # End-to-end mixed-batch null logprobs -> loss_mask through HttpRolloutClient and SyncRemoteRolloutBatchSource.
        mode["null_lp_mode"] = "mixed"
        masked_batches = list(src)
        assert len(masked_batches) == 1
        masked_rollout = masked_batches[0].rollout
        assert masked_rollout.loss_mask is not None
        assert masked_rollout.loss_mask.shape == (4, 6)
        # Rows 0-1 (prompt [1, 2]) had null logprob at token 0; rows 2-3 (prompt [3, 4]) had no nulls.
        assert np.allclose(masked_rollout.loss_mask[0], [0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        assert np.allclose(masked_rollout.loss_mask[1], [0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        assert np.allclose(masked_rollout.loss_mask[2], [1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        assert np.allclose(masked_rollout.loss_mask[3], [1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        assert masked_rollout.logprobs[0, 0] == 0.0
        mode["null_lp_mode"] = "none"

        # Mixed versions within a single sync batch must raise.
        mode["version_mode"] = "mixed"
        with expect_error(RuntimeError, "mixed weight versions"):
            client.remote_generate([[1, 2], [3, 4]])

        # OpenAI /v1/completions protocol also works seamlessly through SyncRemoteRolloutBatchSource.
        mode["version_mode"] = "uniform"
        openai_client = http_rollout_client.HttpRolloutClient(
            worker_url=f"{base_url}/v1",
            weight_sender=None,
            num_generations=2,
            max_completion_length=4,
            protocol="auto",
        )
        assert openai_client.protocol == "openai"
        comps, lps, ver, mask = openai_client.remote_generate([[5, 6]])
        assert comps == [[25, 26], [25, 26]]
        assert lps == [[-0.1, -0.2], [-0.1, -0.2]]
        assert ver == 0
        assert mask is None
        assert seen_calls[-1] == ("POST", "/v1/completions")

        # max_workers caps in-flight concurrent generation requests (verified via handler concurrency counter).
        concurrency["in_flight"] = 0
        concurrency["max_in_flight"] = 0
        mode["hold_s"] = 0.05
        capped_client = http_rollout_client.HttpRolloutClient(
            worker_url=base_url,
            weight_sender=None,
            num_generations=3,
            max_completion_length=4,
            protocol="sglang",
            max_workers=2,
        )
        comps, lps, ver, mask = capped_client.remote_generate([[1, 2], [3, 4]])
        assert len(comps) == 6
        assert len(lps) == 6
        assert ver == 0
        assert mask is None
        assert 1 <= concurrency["max_in_flight"] <= 2
        mode["hold_s"] = 0.0
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


@pytest.mark.requires_device
def test_http_rollout_client_sync_with_real_llama_warm_worker_and_cadence(tmp_path):
    device = _device()
    model = None
    sender = None
    src = None
    events: List[Tuple[str, Any]] = []
    worker_state = {"slot": 0, "wire_version": 4}

    def _make_recording_server(tag: str):
        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return None

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                events.append((f"{tag}:{self.path}", body))
                if self.path == "/pause_generation":
                    resp = {
                        "status": "ok",
                        "landing_slot": 1 - worker_state["slot"],
                        "weight_version": worker_state["wire_version"],
                    }
                elif self.path == "/commit_weights":
                    worker_state["slot"] = int(body["slot"])
                    worker_state["wire_version"] = int(body["weight_version"])
                    resp = {"status": "ok", "weight_version": worker_state["wire_version"]}
                elif self.path == "/migrate":
                    resp = {"status": "SUCCESSFUL", "settled": True, "migrationId": body["migration_id"]}
                elif self.path == "/generate":
                    resp = {
                        "output_ids": [7, 8],
                        "meta_info": {
                            "output_token_logprobs": [[-0.2, 7], [-0.3, 8]],
                            "weight_version": worker_state["wire_version"],
                        },
                    }
                else:
                    resp = {"status": "ok"}
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        return _serve_http(_Handler)

    worker_srv, worker_thread, worker_url = _make_recording_server("worker")
    control_srv, control_thread, control_url = _make_recording_server("control")
    transfer_srv, transfer_thread, transfer_url = _make_recording_server("transfer")
    try:
        model = _make_tiny_llama()
        sender = bridge.DisaggregatedWeightSender(
            mesh_device=device,
            template_weights=weights_ref_hf_dict(model),
            transfer_url=transfer_url,
            pb_path=str(tmp_path / "sync_train.pb"),
        )
        client = http_rollout_client.HttpRolloutClient(
            worker_url=worker_url,
            control_url=control_url,
            weight_sender=sender,
            num_generations=1,
            max_completion_length=4,
            protocol="sglang",
        )
        # Reuses SyncRemoteRolloutBatchSource unchanged!
        src = SyncRemoteRolloutBatchSource(
            client=client,
            prompts=[[1, 2]],
            extra_columns={},
            batch_prompts=1,
            tokenizer=type("_Tok", (), {"decode": lambda self, ids, **_kw: " ".join(map(str, ids))})(),
            reward_funcs=[lambda completions: [1.0 for _ in completions]],
            num_generations=1,
            max_completion_length=4,
            weight_sync_every=3,
        )

        # Warm worker at wire_version=4 -> logical step=0 pushes wire_version=5 (offset=5).
        dt0 = src.update_weights(model=model, step=0)
        assert dt0 > 0.0
        assert [e[0] for e in events] == [
            "control:/pause_generation",
            "transfer:/migrate",
            "control:/commit_weights",
            "worker:/flush_cache",
            "control:/resume_generation",
        ]
        assert events[2][1] == {"slot": 1, "weight_version": 5}
        assert client._version_offset == 5
        assert client.sync_history[-1].version == 0
        assert client.sync_history[-1].wire_version == 5

        # Generating against wire_version=5 reports logical weight_version=0 -> zero staleness!
        batch0 = next(iter(src))
        assert batch0.rollout.weight_version == 0

        # step=2 skips (< weight_sync_every=3); step=4 syncs (4 - 0 >= 3) even though 4 % 3 != 0!
        events.clear()
        assert src.update_weights(model=model, step=2) == 0.0
        assert events == []

        dt4 = src.update_weights(model=model, step=4)
        assert dt4 > 0.0
        assert events[2][1] == {"slot": 0, "weight_version": 9}  # 4 + offset 5
        assert client.sync_history[-1].version == 4
        assert client.sync_history[-1].wire_version == 9

        src.close()
        assert sender.send_pads == {}
    finally:
        if src is not None:
            src.close()
        elif sender is not None:
            sender.close()
        del model
        for srv, thr in ((worker_srv, worker_thread), (control_srv, control_thread), (transfer_srv, transfer_thread)):
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=5.0)


@pytest.mark.requires_device
def test_http_rollout_client_error_recovery_and_post_commit_flush_safety(tmp_path, expect_error):
    device = _device()
    model = None
    sender = None
    events: List[str] = []
    mode = {"val": "bad_pause"}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            events.append(self.path)

            if self.path == "/pause_generation":
                if mode["val"] == "bad_pause":
                    raw = json.dumps({"status": "ok"}).encode("utf-8")  # missing landing_slot
                else:
                    raw = json.dumps({"status": "ok", "landing_slot": 0, "weight_version": 0}).encode("utf-8")
                self.send_response(200)
            elif self.path == "/migrate":
                if mode["val"] in ("migrate_fail", "migrate_and_resume_fail"):
                    raw = json.dumps({"status": "FAILED", "settled": True, "reason": "migrate failed"}).encode("utf-8")
                    self.send_response(200)
                else:
                    raw = json.dumps(
                        {"status": "SUCCESSFUL", "settled": True, "migrationId": body["migration_id"]}
                    ).encode("utf-8")
                    self.send_response(200)
            elif self.path == "/commit_weights":
                if mode["val"] == "commit_fail":
                    raw = b"commit failed"
                    self.send_response(500)
                elif mode["val"] == "commit_error_json":
                    raw = json.dumps({"status": "error", "detail": "slot mismatch"}).encode("utf-8")
                    self.send_response(200)
                elif mode["val"] == "commit_ok_false":
                    raw = json.dumps({"ok": False, "detail": "stale version"}).encode("utf-8")
                    self.send_response(200)
                else:
                    raw = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
            elif self.path == "/flush_cache":
                if mode["val"] == "flush_fail":
                    raw = b"flush failed"
                    self.send_response(500)
                elif mode["val"] == "flush_error_json":
                    raw = json.dumps({"status": "error", "detail": "kv cache busy"}).encode("utf-8")
                    self.send_response(200)
                else:
                    raw = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
            elif self.path == "/resume_generation":
                if mode["val"] == "migrate_and_resume_fail":
                    raw = b"resume also failed"
                    self.send_response(500)
                else:
                    raw = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
            else:
                raw = b"unknown"
                self.send_response(404)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, thread, base_url = _serve_http(_Handler)
    try:
        # No weight_sync configured -> fails BEFORE calling /pause_generation.
        no_sender_client = http_rollout_client.HttpRolloutClient(
            worker_url=base_url, weight_sender=None, num_generations=1, max_completion_length=4
        )
        with expect_error(RuntimeError, "no weight_sync"):
            no_sender_client.send_weights({}, version=0)
        assert events == []

        model = _make_tiny_llama()
        hf_dict = weights_ref_hf_dict(model)
        sender = bridge.DisaggregatedWeightSender(
            mesh_device=device,
            template_weights=hf_dict,
            transfer_url=base_url,
            pb_path=str(tmp_path / "recovery.pb"),
        )
        client = http_rollout_client.HttpRolloutClient(
            worker_url=base_url,
            weight_sender=sender,
            num_generations=1,
            max_completion_length=4,
        )

        # 1. Malformed /pause_generation response triggers best-effort /resume_generation.
        mode["val"] = "bad_pause"
        with expect_error(RuntimeError, "landing_slot"):
            client.send_weights(hf_dict, version=0)
        assert events == ["/pause_generation", "/resume_generation"]

        # 2. Pre-commit failure (/migrate failure) triggers best-effort /resume_generation
        #    and does not mutate _version_offset.
        events.clear()
        mode["val"] = "migrate_fail"
        with expect_error(RuntimeError, "migrate failed"):
            client.send_weights(hf_dict, version=0)
        assert events == ["/pause_generation", "/migrate", "/resume_generation"]
        assert client._version_offset == 0

        # 3. Failing best-effort /resume_generation still re-raises the original /migrate error.
        events.clear()
        mode["val"] = "migrate_and_resume_fail"
        with expect_error(RuntimeError, "migrate failed"):
            client.send_weights(hf_dict, version=0)
        assert events == ["/pause_generation", "/migrate", "/resume_generation"]

        # 4. Once /commit_weights is attempted, HTTP 500 or HTTP 200 error payloads must NOT
        #    call /flush_cache or /resume_generation and must not record version as committed.
        for commit_mode, expected_msg in (
            ("commit_fail", "commit failed"),
            ("commit_error_json", "commit_weights reported failure"),
            ("commit_ok_false", "commit_weights reported failure"),
        ):
            events.clear()
            mode["val"] = commit_mode
            with expect_error(RuntimeError, expected_msg):
                client.send_weights(hf_dict, version=0)
            assert events == ["/pause_generation", "/migrate", "/commit_weights"]
            assert client._pushed_once is False
            assert client.sync_history == []

        # 5. Post-commit /flush_cache 500 or error JSON must NOT call /resume_generation (avoid stale KV cache!).
        events.clear()
        mode["val"] = "flush_fail"
        with expect_error(RuntimeError, "flush failed"):
            client.send_weights(hf_dict, version=0)
        assert events == ["/pause_generation", "/migrate", "/commit_weights", "/flush_cache"]
        assert client._pushed_once is True
        assert client._last_logical_version == 0
        assert client._last_wire_version == 1

        events.clear()
        mode["val"] = "flush_error_json"
        with expect_error(RuntimeError, "flush_cache reported failure"):
            client.send_weights(hf_dict, version=0)
        assert events == ["/pause_generation", "/migrate", "/commit_weights", "/flush_cache"]
        assert client._last_wire_version == 2
    finally:
        if sender is not None:
            sender.close()
        del model
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_http_rollout_codec_service_root_and_strict_parsing(expect_error):
    assert http_rollout_codec.service_root_url("http://127.0.0.1:8000/v1/completions/") == "http://127.0.0.1:8000"
    assert http_rollout_codec.service_root_url("http://127.0.0.1:8000/v1/chat/completions") == "http://127.0.0.1:8000"
    assert http_rollout_codec.service_root_url("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000"
    assert http_rollout_codec.service_root_url("http://127.0.0.1:8000/generate") == "http://127.0.0.1:8000"
    assert http_rollout_codec.service_root_url("http://127.0.0.1:8000/prefix/") == "http://127.0.0.1:8000/prefix"

    # OpenAI worker_url defaults control_url to the stripped service root.
    c = http_rollout_client.HttpRolloutClient(
        worker_url="http://127.0.0.1:8000/v1/completions",
        num_generations=1,
        max_completion_length=4,
    )
    assert c.control_url == "http://127.0.0.1:8000"

    # Fractional float weight_version / token_ids are rejected instead of truncated.
    with expect_error(RuntimeError, "Expected integer"):
        http_rollout_codec.parse_generate_response(
            {"output_ids": [1], "meta_info": {"output_token_logprobs": [[-0.1, 1]], "weight_version": 1.5}},
            protocol="sglang",
        )

    # Non-token-id text strings raise RuntimeError mentioning return_tokens_as_token_ids=True.
    with expect_error(RuntimeError, "return_tokens_as_token_ids=True"):
        http_rollout_codec.parse_generate_response(
            {
                "choices": [{"logprobs": {"tokens": ["hello"], "token_logprobs": [-0.1]}}],
                "weight_version": 1,
            },
            protocol="openai",
        )

    # Contradictory token IDs across choice.token_ids, logprobs.token_ids, and logprobs.tokens fail closed.
    with expect_error(RuntimeError, "contradictory token IDs"):
        http_rollout_codec.parse_generate_response(
            {
                "choices": [
                    {
                        "token_ids": [37],
                        "logprobs": {
                            "token_ids": [88],
                            "tokens": ["token_id:88"],
                            "token_logprobs": [-1.0],
                        },
                    }
                ],
                "weight_version": 1,
            },
            protocol="openai",
        )

    # /v1/chat/completions URLs are rejected explicitly instead of constructing 404 paths.
    for proto in ("auto", "openai", "sglang"):
        with expect_error(ValueError, "/v1/chat/completions"):
            http_rollout_codec.resolve_protocol("http://127.0.0.1:8000/v1/chat/completions", protocol=proto)
        with expect_error(ValueError, "/v1/chat/completions"):
            http_rollout_codec.build_generate_request(
                "http://127.0.0.1:8000/v1/chat/completions", [1, 2], {"max_new_tokens": 4}, protocol=proto
            )

    # Stock OpenAI /v1/completions responses without weight_version explain the vendor-extension requirement.
    with expect_error(RuntimeError, "RL vendor extensions"):
        http_rollout_codec.parse_generate_response(
            {
                "choices": [
                    {
                        "token_ids": [10, 11],
                        "logprobs": {"token_logprobs": [-0.1, -0.2]},
                    }
                ],
            },
            protocol="openai",
        )


def test_http_rollout_client_pluggable_weight_sync(expect_error):
    """HttpRolloutClient delegates send_weights/shutdown to an injected WeightSyncClient."""

    class _CustomWeightSync:
        def __init__(self) -> None:
            self.calls: List[Tuple[int, List[str]]] = []
            self.closed = False
            self._committed: Optional[Tuple[int, int]] = None
            self.fail_after_commit = False

        @property
        def committed_version(self) -> Optional[Tuple[int, int]]:
            return self._committed

        def send_weights(self, hf_dict: Any, *, version: int) -> int:
            self.calls.append((version, sorted(hf_dict.keys())))
            wire_v = version + 10
            self._committed = (version, wire_v)
            if self.fail_after_commit:
                raise RuntimeError("post-commit cache flush failed")
            return wire_v

        def close(self) -> None:
            self.closed = True

    sync_impl = _CustomWeightSync()
    assert isinstance(sync_impl, http_rollout_client.WeightSyncClient)

    active_wire_version = {"v": 10}

    class _OpenAiHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            _ = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            resp = {
                "choices": [
                    {
                        "token_ids": [5, 6],
                        "logprobs": {"token_logprobs": [-0.2, -0.3]},
                    }
                ],
                "nvext": {"engine_data": {"rl": {"weight_version": active_wire_version["v"]}}},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, thread, base_url = _serve_http(_OpenAiHandler)
    try:
        client = http_rollout_client.HttpRolloutClient(
            worker_url=f"{base_url}/v1/completions",
            weight_sync=sync_impl,
            num_generations=1,
            max_completion_length=4,
            model_name="test-model",
        )
        assert client.weight_sender is None
        assert client.send_weights({"w": 1}, version=0) == 10
        assert sync_impl.calls == [(0, ["w"])]
        assert client._version_offset == 10
        assert client._last_wire_version == 10

        completions, lps, ver, mask = client.remote_generate([[1, 2, 3]])
        assert completions == [[5, 6]]
        assert lps == [[-0.2, -0.3]]
        assert ver == 0
        assert mask is None

        active_wire_version["v"] = 11
        assert client.send_weights({"w": 2}, version=1) == 11
        _, _, ver2, _ = client.remote_generate([[1, 2, 3]])
        assert ver2 == 1

        # Post-push version mismatch in remote_generate() fails closed.
        active_wire_version["v"] = 10
        with expect_error(RuntimeError, "expected 1"):
            client.remote_generate([[1, 2, 3]])

        # Post-commit failure reconciles committed_version via the public WeightSyncClient property.
        sync_impl.fail_after_commit = True
        with expect_error(RuntimeError, "post-commit cache flush failed"):
            client.send_weights({"w": 3}, version=2)
        assert client._last_logical_version == 2
        assert client._last_wire_version == 12
        assert client._version_offset == 10

        client.shutdown()
        assert sync_impl.closed is True

        # Passing both weight_sync and weight_sender is rejected.
        with expect_error(ValueError, "not both"):
            http_rollout_client.HttpRolloutClient(
                worker_url=f"{base_url}/v1/completions",
                weight_sync=sync_impl,
                weight_sender=object(),  # type: ignore[arg-type]
                num_generations=1,
                max_completion_length=4,
            )

        # Passing control_url alongside weight_sync is rejected to avoid silent config drift.
        with expect_error(ValueError, "control_url"):
            http_rollout_client.HttpRolloutClient(
                worker_url=f"{base_url}/v1/completions",
                weight_sync=sync_impl,
                control_url=base_url,
                num_generations=1,
                max_completion_length=4,
            )
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_disaggregated_http_weight_sync_v1_url_and_state_machine_edge_cases(expect_error):
    """Pure-host tests for /v1 root stripping, pause/resume error payloads, float checks, and lost commit replies."""
    events: List[Tuple[str, str, Any]] = []
    state: Dict[str, Any] = {"mode": "ok", "wire_version": 0, "slot": 0}

    class _StubSender:
        def __init__(self) -> None:
            self.closed = False
            self.calls: List[int] = []

        def send_weights(self, hf_dict: Any, *, dst_slot: int) -> bridge.WeightTransferStats:
            self.calls.append(dst_slot)
            return bridge.WeightTransferStats(
                migration_id=len(self.calls),
                dst_slot=dst_slot,
                total_bytes=1024,
                num_chunks=1,
                pad_copy_s=0.001,
                migrate_rpc_s=0.001,
                total_s=0.002,
                rpc_gbps=1.0,
                effective_gbps=0.5,
                response={"status": "SUCCESSFUL"},
            )

        def close(self) -> None:
            self.closed = True

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:  # noqa: N802
            events.append(("GET", self.path, None))
            body = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            events.append(("POST", self.path, body))
            mode = state["mode"]

            if self.path == "/pause_generation":
                if mode == "pause_error_no_slot":
                    resp: Dict[str, Any] = {"status": "error", "detail": "already paused after failed flush"}
                elif mode == "pause_ok_false_with_slot":
                    resp = {"ok": False, "landing_slot": 0, "detail": "paused by operator"}
                elif mode == "pause_float_slot":
                    resp = {"status": "ok", "landing_slot": 1.9, "weight_version": state["wire_version"]}
                elif mode == "pause_float_version":
                    resp = {"status": "ok", "landing_slot": 0, "weight_version": 2.5}
                else:
                    resp = {
                        "status": "ok",
                        "landing_slot": 1 - state["slot"],
                        "weight_version": state["wire_version"],
                    }
            elif self.path == "/commit_weights":
                state["slot"] = int(body["slot"])
                state["wire_version"] = int(body["weight_version"])
                if mode == "drop_commit_reply":
                    # Simulate server applying the commit and dropping the TCP connection before replying.
                    self.close_connection = True
                    return
                resp = {"status": "ok", "weight_version": state["wire_version"]}
            elif self.path == "/flush_cache":
                resp = {"status": "ok"}
            elif self.path == "/resume_generation":
                if mode == "resume_error":
                    resp = {"status": "error", "detail": "worker stuck paused"}
                elif mode == "resume_ok_false":
                    resp = {"ok": False, "detail": "cannot resume"}
                else:
                    resp = {"status": "ok"}
            else:
                raw = b"not found"
                self.send_response(404)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, thread, base_url = _serve_http(_Handler)
    try:
        v1_url = f"{base_url}/v1"

        # 1. /v1 worker URL strips suffix for /health and all disaggregated sync control/flush endpoints.
        assert http_rollout_client.wait_for_worker_ready(v1_url, timeout_s=5.0, poll_interval_s=0.01) == {
            "status": "ok"
        }
        assert events == [("GET", "/health", None)]
        events.clear()

        stub_sender = _StubSender()
        sync = http_rollout_client.DisaggregatedHttpWeightSync(
            weight_sender=stub_sender,  # type: ignore[arg-type]
            worker_url=v1_url,
        )
        stats0 = sync.send_weights({"w": 1}, version=0)
        assert stats0.wire_version == 1
        assert sync.committed_version == (0, 1)
        assert [(m, p) for m, p, _ in events] == [
            ("POST", "/pause_generation"),
            ("POST", "/commit_weights"),
            ("POST", "/flush_cache"),
            ("POST", "/resume_generation"),
        ]

        # 2. /pause_generation HTTP 200 error payloads raise before try: (no migrate, no spurious resume).
        for pause_mode in ("pause_error_no_slot", "pause_ok_false_with_slot"):
            events.clear()
            prev_calls = len(stub_sender.calls)
            state["mode"] = pause_mode
            with expect_error(RuntimeError, "/pause_generation reported failure"):
                sync.send_weights({"w": 2}, version=1)
            assert [(m, p) for m, p, _ in events] == [("POST", "/pause_generation")]
            assert len(stub_sender.calls) == prev_calls

        # 3. Float landing_slot and weight_version are rejected rather than truncated by int().
        for float_mode in ("pause_float_slot", "pause_float_version"):
            events.clear()
            state["mode"] = float_mode
            with expect_error(RuntimeError, "Expected integer"):
                sync.send_weights({"w": 2}, version=1)
            assert [(m, p) for m, p, _ in events] == [
                ("POST", "/pause_generation"),
                ("POST", "/resume_generation"),
            ]

        # 4. /resume_generation HTTP 200 error payloads raise instead of returning silently while paused.
        for resume_mode in ("resume_error", "resume_ok_false"):
            events.clear()
            state["mode"] = resume_mode
            with expect_error(RuntimeError, "/resume_generation reported failure"):
                sync.send_weights({"w": 2}, version=1)
            assert [(m, p) for m, p, _ in events] == [
                ("POST", "/pause_generation"),
                ("POST", "/commit_weights"),
                ("POST", "/flush_cache"),
                ("POST", "/resume_generation"),
            ]

        # 5. Dropped connection mid-/commit_weights after _pushed_once=True leaves worker paused and
        #    retry incorporates remote weight_version from /pause_generation to avoid version collision.
        committed_before_drop = sync.committed_version
        assert committed_before_drop is not None
        expected_dropped_wire = max(
            2 + (committed_before_drop[1] - committed_before_drop[0]), state["wire_version"] + 1
        )

        events.clear()
        state["mode"] = "drop_commit_reply"
        with expect_error(RuntimeError, "transport error"):
            sync.send_weights({"w": 3}, version=2)
        assert [(m, p) for m, p, _ in events] == [
            ("POST", "/pause_generation"),
            ("POST", "/commit_weights"),
        ]
        # Server applied expected_dropped_wire, while client did not advance committed_version.
        assert state["wire_version"] == expected_dropped_wire
        assert sync.committed_version == committed_before_drop

        events.clear()
        state["mode"] = "ok"
        stats_retry = sync.send_weights({"w": 3}, version=2)
        assert stats_retry.wire_version == expected_dropped_wire + 1
        assert sync.committed_version == (2, expected_dropped_wire + 1)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)
