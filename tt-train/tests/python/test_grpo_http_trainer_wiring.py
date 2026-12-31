# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for zero-MPI `http_remote_sync` trainer wiring, config validation, and startup checks."""

from __future__ import annotations

import json
import os
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Tuple

import pytest
import ttnn

import ttml
from ttml.models.llama import Llama, LlamaConfig
from ttml.models.nanogpt import WeightTyingType
from ttml.trainers.grpo_trainer import (
    ROLLOUT_BACKENDS,
    DisaggregatedWeightSyncConfig,
    GRPOTrainer,
    HttpRolloutConfig,
    RolloutBackend,
    build_rollout_batch_source,
    get_grpo_config,
)
from ttml.trainers.grpo_trainer.distributed import init_distributed_training, is_rollout_rank
from ttml.trainers.grpo_trainer.grpo_trainer import (
    CHECKPOINT_FILE,
    _validate_remote_inputs,
)
from ttml.trainers.grpo_trainer.remote_rollout import disaggregated_weight_bridge as bridge
from ttml.trainers.grpo_trainer.remote_rollout.http_rollout_client import HttpRolloutClient
from ttml.trainers.grpo_trainer.remote_rollout.http_rollout_factory import (
    validate_http_worker_info,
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


def _base_yaml(rollout_backend: str = "http_remote_sync", **grpo_overrides: Any) -> Dict[str, Any]:
    grpo = {
        "rollout_backend": rollout_backend,
        "epsilon": 0.2,
        "per_device_train_batch_size": 2,
        "num_iterations": 1,
        "gradient_accumulation_steps": 1,
        "num_generations": 2,
        "max_completion_length": 16,
        "temperature": 1.0,
        "prompts_to_train": 4,
        "logging_steps": 1,
        "checkpointing": False,
        "checkpoint_interval": 0,
        "warmup_steps": 0,
        **grpo_overrides,
    }
    return {"training_config": {"grpo_config": grpo}}


def test_rollout_backend_properties_and_http_config_validation(expect_error):
    assert ROLLOUT_BACKENDS["ttml_in_process_sync"].in_process is True
    assert ROLLOUT_BACKENDS["ttt_remote_sync"].in_process is False
    assert ROLLOUT_BACKENDS["http_remote_sync"].in_process is False
    assert ROLLOUT_BACKENDS["http_remote_sync"].transport == "http"
    assert ROLLOUT_BACKENDS["http_remote_sync"].sampler == "http"
    assert ROLLOUT_BACKENDS["http_remote_sync"].weight_push_before_training is True

    with expect_error(TypeError, "transport"):
        RolloutBackend(sampler="http", weight_push_before_training=True)  # type: ignore[call-arg]

    valid_ws = {
        "type": "disaggregated",
        "transfer_url": "http://x",
        "weight_table_path": "/tmp/a.pb",
    }
    # HttpRolloutConfig + nested DisaggregatedWeightSyncConfig upfront validation.
    with expect_error(ValueError, "worker_url"):
        HttpRolloutConfig(worker_url="  ", weight_sync=valid_ws)
    with expect_error(ValueError, "http:// or https://"):
        HttpRolloutConfig(worker_url="ftp://x", weight_sync=valid_ws)
    with expect_error(ValueError, "http:// or https://"):
        HttpRolloutConfig(worker_url="127.0.0.1:30000", weight_sync=valid_ws)
    with expect_error(ValueError, "http:// or https://"):
        HttpRolloutConfig(worker_url="http://x", control_url="ws://ctrl", weight_sync=valid_ws)
    with expect_error(ValueError, "/v1/chat/completions"):
        HttpRolloutConfig(worker_url="http://x/v1/chat/completions", weight_sync=valid_ws)
    with expect_error(ValueError, "transfer_url"):
        DisaggregatedWeightSyncConfig(transfer_url="", weight_table_path="/tmp/a.pb")
    with expect_error(ValueError, "http:// or https://"):
        DisaggregatedWeightSyncConfig(transfer_url="tcp://y:18080", weight_table_path="/tmp/a.pb")
    with expect_error(ValueError, "mesh_id"):
        DisaggregatedWeightSyncConfig(transfer_url="http://y", weight_table_path="/tmp/a.pb", mesh_id=-1)
    assert DisaggregatedWeightSyncConfig(transfer_url="http://y", weight_table_path="/tmp/a.pb", mesh_id=0).mesh_id == 0
    with expect_error(ValueError, "max_chunk_bytes"):
        DisaggregatedWeightSyncConfig(transfer_url="http://y", weight_table_path="/tmp/a.pb", max_chunk_bytes=1024)
    with expect_error(ValueError, "unsupported 'type'"):
        HttpRolloutConfig(worker_url="http://x", weight_sync={"type": "bogus"})
    with expect_error(ValueError, "ready_timeout_s"):
        HttpRolloutConfig(
            worker_url="http://x",
            weight_sync=valid_ws,
            ready_timeout_s=float("nan"),
        )
    with expect_error(ValueError, "protocol"):
        HttpRolloutConfig(worker_url="http://x", weight_sync=valid_ws, protocol="bogus")


def test_grpo_config_http_section_cross_backend_and_top_k_top_p(expect_error):
    # Missing http_rollout_config on http_remote_sync fails.
    with expect_error(ValueError, "http_rollout_config"):
        get_grpo_config(_base_yaml("http_remote_sync"))

    valid_http = {
        "worker_url": "http://127.0.0.1:30000",
        "weight_sync": {
            "type": "disaggregated",
            "transfer_url": "http://127.0.0.1:18080",
            "weight_table_path": "/tmp/train.pb",
        },
    }
    valid_mpi = {"mesh_shape": [1, 1], "max_batch_size": 4, "max_seq_len": 128}

    # Valid http_remote_sync config parses cleanly with top_k / top_p and nested weight_sync.
    cfg = get_grpo_config({**_base_yaml("http_remote_sync", top_k=-1, top_p=0.9), "http_rollout_config": valid_http})
    assert isinstance(cfg.http_rollout, HttpRolloutConfig)
    assert isinstance(cfg.http_rollout.weight_sync, DisaggregatedWeightSyncConfig)
    assert cfg.http_rollout.weight_sync.sender_id == "trainer-0"
    assert cfg.http_rollout.weight_sync.mesh_id is None
    assert cfg.top_k == -1
    assert cfg.top_p == pytest.approx(0.9)

    # Cross-backend config sections are rejected.
    with expect_error(ValueError, "remote_rollout_config"):
        get_grpo_config(
            {
                **_base_yaml("http_remote_sync"),
                "http_rollout_config": valid_http,
                "remote_rollout_config": valid_mpi,
            }
        )
    with expect_error(ValueError, "http_rollout_config"):
        get_grpo_config(
            {
                **_base_yaml("ttt_remote_sync"),
                "remote_rollout_config": valid_mpi,
                "http_rollout_config": valid_http,
            }
        )
    with expect_error(ValueError, "http_rollout_config"):
        get_grpo_config({**_base_yaml("ttml_in_process_sync"), "http_rollout_config": valid_http})

    # top_k / top_p validation and legacy remote_rollout_config deprecation/conflict handling.
    with expect_error(ValueError, "top_k"):
        get_grpo_config({**_base_yaml("http_remote_sync", top_k=0), "http_rollout_config": valid_http})
    with expect_error(ValueError, "top_p"):
        get_grpo_config({**_base_yaml("http_remote_sync", top_p=1.5), "http_rollout_config": valid_http})
    with expect_error(ValueError, "not supported on rollout_backend='ttml_in_process_sync'"):
        get_grpo_config(_base_yaml("ttml_in_process_sync", top_k=16))
    with expect_error(ValueError, "not supported on rollout_backend='ttml_in_process_sync'"):
        get_grpo_config(_base_yaml("ttml_in_process_sync", top_p=0.9))

    # Legacy remote_rollout_config.top_k propagates when grpo_config.top_k is unset, conflicts if mismatched.
    cfg_legacy = get_grpo_config(
        {**_base_yaml("ttt_remote_sync"), "remote_rollout_config": {**valid_mpi, "top_k": 16, "top_p": 0.85}}
    )
    assert cfg_legacy.top_k == 16
    assert cfg_legacy.top_p == pytest.approx(0.85)

    with expect_error(ValueError, "different values"):
        get_grpo_config(
            {**_base_yaml("ttt_remote_sync", top_k=32), "remote_rollout_config": {**valid_mpi, "top_k": 16}}
        )


def test_http_distributed_and_validate_remote_inputs(tmp_path, expect_error):
    valid_http = {
        "worker_url": "http://127.0.0.1:30000",
        "weight_sync": {
            "type": "disaggregated",
            "transfer_url": "http://127.0.0.1:18080",
            "weight_table_path": str(tmp_path / "train.pb"),
        },
    }
    cfg = get_grpo_config({**_base_yaml("http_remote_sync"), "http_rollout_config": valid_http})

    # Single-process HTTP backend does not run on rollout rank and passes init_distributed_training.
    assert is_rollout_rank(cfg) is False
    dev_1x1 = types.SimpleNamespace(total_devices=lambda: 1, enable_fsdp=False, enable_ddp=False)
    init_distributed_training(cfg, dev_1x1)

    tc_llama = types.SimpleNamespace(model_type="llama")
    tc_gpt = types.SimpleNamespace(model_type="gpt2")
    local_dir = str(tmp_path / "local_llama")
    os.makedirs(local_dir, exist_ok=True)

    # Local model_source is allowed on HTTP transport.
    _validate_remote_inputs(cfg, tc_llama, dev_1x1, local_dir)

    # Unsupported model_type rejected for HTTP sampler.
    with expect_error(ValueError, "Llama and Qwen3"):
        _validate_remote_inputs(cfg, tc_gpt, dev_1x1, "meta-llama/Llama-3.2-1B-Instruct")

    # FSDP rejected.
    dev_fsdp = types.SimpleNamespace(total_devices=lambda: 1, enable_fsdp=True)
    with expect_error(ValueError, "FSDP"):
        _validate_remote_inputs(cfg, tc_llama, dev_fsdp, "meta-llama/Llama-3.2-1B-Instruct")

    # Multi-device trainer rejected with NotImplementedError(#70992).
    dev_1x2 = types.SimpleNamespace(total_devices=lambda: 2, enable_fsdp=False)
    with expect_error(NotImplementedError, "#70992"):
        _validate_remote_inputs(cfg, tc_llama, dev_1x2, "meta-llama/Llama-3.2-1B-Instruct")


def test_validate_http_worker_info_all_paths(tmp_path, expect_error):
    from ttml.trainers.grpo_trainer.remote_rollout import weight_table

    seen_paths: List[str] = []
    mode = {"val": "ok"}
    ok_digest = "a" * 64
    sender = types.SimpleNamespace(
        summary=types.SimpleNamespace(num_chunks=12, total_bytes=4096, layout_digest=ok_digest)
    )

    local_model_dir = tmp_path / "local_model"
    local_model_dir.mkdir()
    ckpt_dir = tmp_path / "resume_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / CHECKPOINT_FILE).write_bytes(b"ckpt")

    class _InfoHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:  # noqa: N802
            seen_paths.append(self.path)
            m = mode["val"]
            if self.path == "/get_server_info":
                if m == "ok":
                    raw = json.dumps(
                        {
                            "num_chunks": 12,
                            "total_bytes": 4096,
                            "layout_digest": ok_digest,
                            "model_path": "meta-llama/Llama-3.2-1B-Instruct",
                            "max_seq_len": 128,
                        }
                    ).encode("utf-8")
                    code = 200
                elif m == "model_key_fallback":
                    raw = json.dumps(
                        {
                            "num_chunks": 12,
                            "total_bytes": 4096,
                            "layout_digest": ok_digest,
                            "model": str(local_model_dir) + "/",
                        }
                    ).encode("utf-8")
                    code = 200
                elif m == "missing_digest":
                    raw = json.dumps({"num_chunks": 12, "total_bytes": 4096}).encode("utf-8")
                    code = 200
                elif m == "bad_digest":
                    raw = json.dumps({"num_chunks": 12, "total_bytes": 4096, "layout_digest": "b" * 64}).encode("utf-8")
                    code = 200
                elif m == "bad_chunks":
                    raw = json.dumps({"num_chunks": 99, "total_bytes": 4096, "layout_digest": ok_digest}).encode(
                        "utf-8"
                    )
                    code = 200
                elif m == "bool_chunks":
                    raw = json.dumps({"num_chunks": True, "total_bytes": 4096, "layout_digest": ok_digest}).encode(
                        "utf-8"
                    )
                    code = 200
                elif m == "bad_bytes":
                    raw = json.dumps({"num_chunks": 12, "total_bytes": 9999, "layout_digest": ok_digest}).encode(
                        "utf-8"
                    )
                    code = 200
                elif m == "bad_model":
                    raw = json.dumps(
                        {
                            "num_chunks": 12,
                            "total_bytes": 4096,
                            "layout_digest": ok_digest,
                            "model_path": "other/model",
                        }
                    ).encode("utf-8")
                    code = 200
                elif m == "bad_seq_len":
                    raw = json.dumps(
                        {"num_chunks": 12, "total_bytes": 4096, "layout_digest": ok_digest, "max_seq_len": 8}
                    ).encode("utf-8")
                    code = 200
                elif m == "seq_len_below_trainer_max":
                    raw = json.dumps(
                        {"num_chunks": 12, "total_bytes": 4096, "layout_digest": ok_digest, "max_seq_len": 512}
                    ).encode("utf-8")
                    code = 200
                elif m == "non_dict":
                    raw = b"[1, 2]"
                    code = 200
                elif m == "http_404":
                    raw = b"not found"
                    code = 404
                elif m == "http_405":
                    raw = b"method not allowed"
                    code = 405
                elif m == "http_501":
                    raw = b"not implemented"
                    code = 501
                elif m == "http_500_with_404_text":
                    raw = b"upstream failed with HTTP 404 inside body"
                    code = 500
                elif m in (
                    "openai_fallback_ok",
                    "openai_fallback_mismatch",
                    "openai_local_single",
                    "openai_local_multi",
                    "openai_empty_data",
                    "openai_non_string_ids",
                ):
                    raw = b"not found"
                    code = 404
                else:
                    raw = b"{}"
                    code = 200
            elif self.path == "/v1/models":
                if m == "openai_fallback_ok":
                    raw = json.dumps({"data": [{"id": "meta-llama/Llama-3.2-1B-Instruct"}]}).encode("utf-8")
                    code = 200
                elif m == "openai_fallback_mismatch":
                    raw = json.dumps({"data": [{"id": "wrong/model"}]}).encode("utf-8")
                    code = 200
                elif m == "openai_local_single":
                    raw = json.dumps({"data": [{"id": "served-base-model"}]}).encode("utf-8")
                    code = 200
                elif m == "openai_local_multi":
                    raw = json.dumps({"data": [{"id": "model-a"}, {"id": "model-b"}]}).encode("utf-8")
                    code = 200
                elif m == "openai_empty_data":
                    raw = json.dumps({"data": []}).encode("utf-8")
                    code = 200
                elif m == "openai_non_string_ids":
                    raw = json.dumps({"data": [{"id": 123}, {"id": "  "}, {}]}).encode("utf-8")
                    code = 200
                else:
                    raw = b"not found"
                    code = 404
            else:
                raw = b"not found"
                code = 404
            self.send_response(code)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, thread, base_url = _serve_http(_InfoHandler)
    try:
        resolved = validate_http_worker_info(
            base_url,
            sender=sender,
            model_source="meta-llama/Llama-3.2-1B-Instruct",
            timeout_s=5.0,
            max_completion_length=16,
            max_sequence_length=128,
        )
        assert resolved == "meta-llama/Llama-3.2-1B-Instruct"
        assert seen_paths == ["/get_server_info"]

        # Trailing slash / realpath normalization + "model" fallback key.
        mode["val"] = "model_key_fallback"
        validate_http_worker_info(base_url, sender=sender, model_source=str(local_model_dir), timeout_s=5.0)

        # Local checkpoint resume tolerates base HF model ID on worker and returns the worker's served model ID.
        mode["val"] = "ok"
        assert (
            validate_http_worker_info(base_url, sender=sender, model_source=str(ckpt_dir), timeout_s=5.0)
            == "meta-llama/Llama-3.2-1B-Instruct"
        )

        # Missing or mismatched layout_digest fails closed before any write.
        mode["val"] = "missing_digest"
        with expect_error(RuntimeError, "missing canonical weight table layout digest"):
            validate_http_worker_info(
                base_url, sender=sender, model_source="meta-llama/Llama-3.2-1B-Instruct", timeout_s=5.0
            )
        mode["val"] = "bad_digest"
        with expect_error(RuntimeError, "layout digest mismatch"):
            validate_http_worker_info(
                base_url, sender=sender, model_source="meta-llama/Llama-3.2-1B-Instruct", timeout_s=5.0
            )

        # Adversarial fixtures: swapped 32x32 / 32x64 shapes and 8 vs 12 banks on 32x1536
        # share aggregate chunk/byte counts but fail canonical layout_digest handshake.
        d_sender_swap = weight_table.compute_weight_table_layout_digest(
            [
                ("a", (1, 1, 32, 32), (1, 1, 32, 32)),
                ("b", (1, 1, 32, 64), (1, 1, 32, 64)),
            ],
            num_dram_banks=12,
        )
        d_recv_swap = weight_table.compute_weight_table_layout_digest(
            [
                ("a", (1, 1, 32, 64), (1, 1, 32, 64)),
                ("b", (1, 1, 32, 32), (1, 1, 32, 32)),
            ],
            num_dram_banks=12,
        )
        with expect_error(RuntimeError, "layout digest mismatch"):
            weight_table.verify_matching_weight_table_layout(d_sender_swap, d_recv_swap)

        d_banks_8 = weight_table.compute_weight_table_layout_digest(
            [("w", (1, 1, 32, 1536), (1, 1, 32, 1536))],
            num_dram_banks=8,
        )
        d_banks_12 = weight_table.compute_weight_table_layout_digest(
            [("w", (1, 1, 32, 1536), (1, 1, 32, 1536))],
            num_dram_banks=12,
        )
        with expect_error(RuntimeError, "layout digest mismatch"):
            weight_table.verify_matching_weight_table_layout(d_banks_8, d_banks_12)

        for val, msg in (
            ("bad_chunks", "num_chunks"),
            ("bool_chunks", "invalid num_chunks"),
            ("bad_bytes", "total_bytes"),
            ("bad_model", "model mismatch"),
            ("bad_seq_len", "max_seq_len"),
        ):
            mode["val"] = val
            with expect_error(ValueError, msg):
                validate_http_worker_info(
                    base_url,
                    sender=sender,
                    model_source="meta-llama/Llama-3.2-1B-Instruct",
                    timeout_s=5.0,
                    max_completion_length=16,
                )

        # Worker max_seq_len=512 fits max_completion_length=256 but fails trainer max_sequence_length=1024.
        mode["val"] = "seq_len_below_trainer_max"
        with expect_error(ValueError, "max_sequence_length=1024"):
            validate_http_worker_info(
                base_url,
                sender=sender,
                model_source="meta-llama/Llama-3.2-1B-Instruct",
                timeout_s=5.0,
                max_completion_length=256,
                max_sequence_length=1024,
            )

        mode["val"] = "non_dict"
        with expect_error(RuntimeError, "non-object JSON"):
            validate_http_worker_info(
                base_url, sender=sender, model_source="meta-llama/Llama-3.2-1B-Instruct", timeout_s=5.0
            )

        # 404 / 405 / 501 skip cleanly when /v1/models is also unavailable.
        for code_mode in ("http_404", "http_405", "http_501"):
            mode["val"] = code_mode
            validate_http_worker_info(
                base_url, sender=sender, model_source="meta-llama/Llama-3.2-1B-Instruct", timeout_s=5.0
            )

        # HTTP 500 must NOT be swallowed even when error body contains "HTTP 404"!
        mode["val"] = "http_500_with_404_text"
        with expect_error(RuntimeError, "HTTP 500"):
            validate_http_worker_info(
                base_url, sender=sender, model_source="meta-llama/Llama-3.2-1B-Instruct", timeout_s=5.0
            )

        # OpenAI /v1/models fallback validates model identity.
        mode["val"] = "openai_fallback_ok"
        validate_http_worker_info(
            base_url, sender=sender, model_source="meta-llama/Llama-3.2-1B-Instruct", timeout_s=5.0
        )

        mode["val"] = "openai_fallback_mismatch"
        with expect_error(ValueError, "/v1/models reports"):
            validate_http_worker_info(
                base_url, sender=sender, model_source="meta-llama/Llama-3.2-1B-Instruct", timeout_s=5.0
            )

        # OpenAI local checkpoint dir with model_name=None resolves single served ID, rejects ambiguous multi-model,
        # missing /v1/models (404), and /v1/models with empty/non-string IDs.
        mode["val"] = "openai_local_single"
        assert (
            validate_http_worker_info(base_url, sender=sender, model_source=str(ckpt_dir), timeout_s=5.0)
            == "served-base-model"
        )
        mode["val"] = "openai_local_multi"
        with expect_error(ValueError, "set http_rollout_config.model_name explicitly"):
            validate_http_worker_info(base_url, sender=sender, model_source=str(ckpt_dir), timeout_s=5.0)
        mode["val"] = "http_404"
        with expect_error(ValueError, "did not expose /v1/models"):
            validate_http_worker_info(base_url, sender=sender, model_source=str(ckpt_dir), timeout_s=5.0)
        for empty_mode in ("openai_empty_data", "openai_non_string_ids"):
            mode["val"] = empty_mode
            with expect_error(ValueError, "no string model id"):
                validate_http_worker_info(base_url, sender=sender, model_source=str(ckpt_dir), timeout_s=5.0)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)

    # Distinct control_url (404 on /get_server_info and /v1/models) falls back to worker_url for /v1/models.
    split_calls: List[Tuple[str, str]] = []

    class _SidecarControlHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:  # noqa: N802
            split_calls.append(("control", self.path))
            raw = b"not found"
            self.send_response(404)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class _WorkerModelsHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:  # noqa: N802
            split_calls.append(("worker", self.path))
            if self.path == "/v1/models":
                raw = json.dumps({"data": [{"id": "worker-served-model"}]}).encode("utf-8")
                self.send_response(200)
            else:
                raw = b"not found"
                self.send_response(404)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    ctrl_srv, ctrl_thr, ctrl_url = _serve_http(_SidecarControlHandler)
    wrk_srv, wrk_thr, wrk_url = _serve_http(_WorkerModelsHandler)
    try:
        assert (
            validate_http_worker_info(
                ctrl_url,
                worker_url=f"{wrk_url}/v1/completions",
                sender=sender,
                model_source=str(ckpt_dir),
                timeout_s=5.0,
            )
            == "worker-served-model"
        )
        assert split_calls == [("control", "/get_server_info"), ("worker", "/v1/models")]
        with expect_error(ValueError, "model mismatch"):
            validate_http_worker_info(
                ctrl_url,
                worker_url=f"{wrk_url}/v1/completions",
                sender=sender,
                model_source="wrong/model",
                timeout_s=5.0,
            )
    finally:
        for s, t in ((ctrl_srv, ctrl_thr), (wrk_srv, wrk_thr)):
            s.shutdown()
            s.server_close()
            t.join(timeout=5.0)


@pytest.mark.requires_device
def test_grpo_trainer_build_rollout_client_policy_and_batch_source(monkeypatch, tmp_path, expect_error):
    device = _device()
    model = None
    client = None
    src = None
    trainer = None
    calls: List[Tuple[str, str]] = []
    info_mode = {"val": "ok"}
    transfer_health: Dict[str, Any] = {"status": "ok"}

    def _make_srv(tag: str):
        class _H(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return None

            def do_GET(self) -> None:  # noqa: N802
                calls.append((tag, self.path))
                if self.path == "/get_server_info":
                    if info_mode["val"] == "bad_model":
                        raw = json.dumps({"model_path": "wrong/model", "max_seq_len": 128}).encode("utf-8")
                    elif info_mode["val"] == "bad_seq_len":
                        raw = json.dumps({"model_path": "meta-llama/Llama-3.2-1B-Instruct", "max_seq_len": 64}).encode(
                            "utf-8"
                        )
                    else:
                        raw = json.dumps({"model_path": "meta-llama/Llama-3.2-1B-Instruct", "max_seq_len": 128}).encode(
                            "utf-8"
                        )
                elif tag == "transfer" and self.path == "/health":
                    raw = json.dumps(transfer_health).encode("utf-8")
                else:
                    raw = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        return _serve_http(_H)

    worker_srv, worker_thr, worker_url = _make_srv("worker")
    control_srv, control_thr, control_url = _make_srv("control")
    transfer_srv, transfer_thr, transfer_url = _make_srv("transfer")
    try:
        model = _make_tiny_llama()
        nested_pb = str(tmp_path / "nested" / "pb" / "train_weights.pb")
        nested_manifest = str(tmp_path / "nested" / "manifest" / "weights.json")

        cfg = get_grpo_config(
            {
                **_base_yaml("http_remote_sync", top_k=16, top_p=0.9),
                "http_rollout_config": {
                    "worker_url": worker_url + "/",
                    "control_url": control_url,
                    "ready_timeout_s": 5.0,
                    "weight_sync": {
                        "type": "disaggregated",
                        "transfer_url": transfer_url,
                        "weight_table_path": nested_pb,
                        "manifest_path": nested_manifest,
                    },
                },
            }
        )

        trainer = GRPOTrainer.__new__(GRPOTrainer)
        trainer.config = cfg
        trainer.transformer_config = types.SimpleNamespace(max_sequence_length=128)
        trainer.model = model
        trainer.model_source = "meta-llama/Llama-3.2-1B-Instruct"
        trainer._rollout_client = None

        client = trainer._build_rollout_client(device)
        assert isinstance(client, HttpRolloutClient)
        assert client._top_k == 16
        assert client._top_p == pytest.approx(0.9)
        assert client.model_name == "meta-llama/Llama-3.2-1B-Instruct"
        assert client.worker_url == worker_url
        assert client.control_url == control_url
        assert client.protocol == "sglang"
        assert os.path.exists(nested_pb)
        assert os.path.exists(nested_manifest)
        with open(nested_manifest, encoding="utf-8") as mf:
            manifest_data = json.load(mf)
        assert isinstance(manifest_data, list) and len(manifest_data) > 0
        # Readiness polled on transfer, worker, distinct control, and /get_server_info targeted control_url.
        assert ("transfer", "/health") in calls
        assert ("worker", "/health") in calls
        assert ("control", "/health") in calls
        assert ("control", "/get_server_info") in calls

        # build_rollout_batch_source reuses SyncRemoteRolloutBatchSource directly!
        src = build_rollout_batch_source(
            config=cfg,
            prompts=[[1, 2], [3, 4]],
            extra_columns={},
            batch_prompts=2,
            tokenizer=None,
            reward_funcs=[],
            sampler=None,
            client=client,
        )
        assert isinstance(src, SyncRemoteRolloutBatchSource)
        src.close()
        assert client.weight_sender is not None and client.weight_sender.send_pads == {}
        src = None
        client = None

        # Trailing-slash dedup: control_url == worker_url + "/" only polls worker /health once.
        calls.clear()
        cfg_same = get_grpo_config(
            {
                **_base_yaml("http_remote_sync"),
                "http_rollout_config": {
                    "worker_url": worker_url,
                    "control_url": worker_url + "/",
                    "ready_timeout_s": 5.0,
                    "weight_sync": {
                        "type": "disaggregated",
                        "transfer_url": transfer_url,
                        "weight_table_path": str(tmp_path / "same.pb"),
                    },
                },
            }
        )
        trainer.config = cfg_same
        client = trainer._build_rollout_client(device)
        assert calls.count(("worker", "/health")) == 1
        client.shutdown()
        client = None

        # Rollback: if /get_server_info mismatches model or max_sequence_length, or transfer /health reports
        # a stale weight_table_sha256 / train_weight_table_sha256, sender.close() runs and no pads leak.
        closed_senders: List[Any] = []
        orig_close = bridge.DisaggregatedWeightSender.close

        def _track_close(self_sender):
            closed_senders.append(self_sender)
            return orig_close(self_sender)

        monkeypatch.setattr(bridge.DisaggregatedWeightSender, "close", _track_close)
        info_mode["val"] = "bad_model"
        with expect_error(ValueError, "model mismatch"):
            trainer._build_rollout_client(device)
        assert len(closed_senders) == 1
        assert closed_senders[-1].send_pads == {}

        info_mode["val"] = "bad_seq_len"
        with expect_error(ValueError, "max_sequence_length=128"):
            trainer._build_rollout_client(device)
        assert len(closed_senders) == 2
        assert closed_senders[-1].send_pads == {}

        info_mode["val"] = "ok"
        for sha_key in ("weight_table_sha256", "train_weight_table_sha256"):
            transfer_health.clear()
            transfer_health.update({"status": "ok", sha_key: "0" * 64})
            with expect_error(RuntimeError, "stale weight table"):
                trainer._build_rollout_client(device)
            assert closed_senders[-1].send_pads == {}
        assert len(closed_senders) == 4
        transfer_health.clear()
        transfer_health["status"] = "ok"

        # _build_policy skips initialize_distributed_context and exit_on_error for transport="http".
        mpi_called = {"init": False, "exit_on_error": False}
        real_autograd_ctx = ttml.autograd.AutoContext.get_instance()

        class _ProxyAutoContext:
            @staticmethod
            def get_instance():
                return types.SimpleNamespace(
                    get_device=real_autograd_ctx.get_device,
                    reset_graph=real_autograd_ctx.reset_graph,
                    initialize_distributed_context=lambda *a, **k: mpi_called.__setitem__("init", True),
                )

        import ttml.trainers.grpo_trainer.grpo_trainer as gt_mod

        monkeypatch.setattr(gt_mod.ttml.autograd, "AutoContext", _ProxyAutoContext)
        monkeypatch.setattr(gt_mod, "exit_on_error", lambda: mpi_called.__setitem__("exit_on_error", True))
        monkeypatch.setattr(gt_mod, "setup_ttml_model", lambda *a, _m=model, **k: (_m, None))
        monkeypatch.setattr(gt_mod, "resolve_batch_layout", lambda: None)

        setup_called = {"val": False}
        trainer.callbacks = []
        trainer._setup = lambda ds: setup_called.__setitem__("val", True)
        trainer._rollout_client = None
        trainer._build_policy(
            types.SimpleNamespace(model_type="llama"),
            types.SimpleNamespace(total_devices=lambda: 1),
            lambda: [],
        )
        assert setup_called["val"] is True
        assert mpi_called == {"init": False, "exit_on_error": False}
        trainer._rollout_client.shutdown()
        trainer._rollout_client = None
    finally:
        policy_client = getattr(trainer, "_rollout_client", None) if trainer is not None else None
        if policy_client is not None and policy_client is not client:
            policy_client.shutdown()
        if src is not None:
            src.close()
        elif client is not None:
            client.shutdown()
        model = None
        for srv, thr in ((worker_srv, worker_thr), (control_srv, control_thr), (transfer_srv, transfer_thr)):
            srv.shutdown()
            srv.server_close()
            thr.join(timeout=5.0)


def test_http_worker_info_strips_openai_endpoint_and_validates_boolq_yaml(expect_error):
    import yaml

    yaml_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "configs",
        "training_configs",
        "grpo_boolq_llama_1b_http_rollout.yaml",
    )
    with open(yaml_path, encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    parsed = get_grpo_config(cfg_dict)
    assert parsed.rollout_backend == "http_remote_sync"
    assert parsed.per_device_train_batch_size % parsed.num_generations == 0
    assert parsed.http_rollout is not None
    assert parsed.http_rollout.model_name == "meta-llama/Llama-3.2-1B-Instruct"

    seen_paths: List[str] = []

    class _OpenAIOnlyHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:  # noqa: N802
            seen_paths.append(self.path)
            if self.path == "/v1/models":
                raw = json.dumps({"data": [{"id": "served-policy"}]}).encode("utf-8")
                self.send_response(200)
            else:
                raw = b"not found"
                self.send_response(404)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, thr, base_url = _serve_http(_OpenAIOnlyHandler)
    dummy_sender = types.SimpleNamespace(summary=types.SimpleNamespace(num_chunks=1, total_bytes=2048))
    try:
        validate_http_worker_info(
            f"{base_url}/v1/completions",
            sender=dummy_sender,
            model_source="/tmp/local-ckpt",
            timeout_s=5.0,
            expected_model_name="served-policy",
        )
        assert seen_paths == ["/get_server_info", "/v1/models"]

        with expect_error(ValueError, "model mismatch"):
            validate_http_worker_info(
                f"{base_url}/v1/completions",
                sender=dummy_sender,
                model_source="/tmp/local-ckpt",
                timeout_s=5.0,
                expected_model_name="wrong-policy",
            )
    finally:
        srv.shutdown()
        srv.server_close()
        thr.join(timeout=5.0)
