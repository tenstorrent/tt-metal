# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Factory and startup validation for the zero-MPI HTTP rollout backends."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import tempfile
import urllib.error
from typing import Any, Dict, Optional

from ..dcp_io import is_dcp_checkpoint_dir
from ..grpo_ttml_model import CHECKPOINT_FILE, weights_ref_hf_dict
from .disaggregated_weight_bridge import DisaggregatedWeightSender
from .http_client import http_json
from .http_rollout_client import (
    AdapterReloadWeightSync,
    DisaggregatedHttpWeightSync,
    HttpRolloutClient,
    wait_for_worker_ready,
)
from .http_rollout_codec import service_root_url
from .weight_table import verify_matching_weight_table_layout

logger = logging.getLogger(__name__)


def _is_http_unsupported(exc: RuntimeError) -> bool:
    """Return True when ``exc`` wraps an HTTP 404/405/501 response from an optional endpoint."""
    cause = exc.__cause__
    return isinstance(cause, urllib.error.HTTPError) and cause.code in (404, 405, 501)


def _normalize_model_ref(ref: str) -> str:
    return os.path.realpath(ref) if os.path.exists(ref) else ref.strip()


def _is_local_checkpoint_dir(model_source: str) -> bool:
    return os.path.isdir(model_source) and (
        os.path.exists(os.path.join(model_source, CHECKPOINT_FILE)) or is_dcp_checkpoint_dir(model_source)
    )


def _check_worker_model_match(url: str, worker_model: str, model_source: str) -> None:
    if not worker_model:
        return
    if _is_local_checkpoint_dir(model_source):
        # Resuming GRPO from a local checkpoint directory while the rollout worker booted from
        # the base HuggingFace model id is expected; step-0 weight push overwrites the weights.
        if _normalize_model_ref(worker_model) != _normalize_model_ref(model_source):
            logger.warning(
                "Rollout worker at %s reports model %r while trainer resumes from local checkpoint %r; "
                "assuming compatible architecture (weights will be pushed at step 0).",
                url,
                worker_model,
                model_source,
            )
        return
    if _normalize_model_ref(worker_model) != _normalize_model_ref(model_source):
        raise ValueError(
            f"Rollout worker model mismatch at {url}: worker reports {worker_model!r}, trainer has {model_source!r}."
        )


def validate_http_worker_info(
    url: str,
    *,
    sender: Optional[Any],
    model_source: str,
    timeout_s: float,
    max_completion_length: Optional[int] = None,
    max_sequence_length: Optional[int] = None,
    expected_model_name: Optional[str] = None,
) -> str:
    """Validate worker metadata via ``GET /get_server_info`` (with OpenAI ``GET /v1/models`` fallback).

    Returns the resolved ``model_name`` to send on generation requests.
    """
    base = service_root_url(url)
    expected_model = expected_model_name or model_source
    req_timeout = min(float(timeout_s), 10.0)
    info: Optional[Dict[str, Any]] = None
    try:
        info = http_json(f"{base}/get_server_info", method="GET", timeout_s=req_timeout, strict_json=True)
    except RuntimeError as exc:
        if not _is_http_unsupported(exc):
            raise

    if info is not None:
        if sender is not None:
            has_table_meta = any(
                k in info and info[k] is not None
                for k in ("weight_table_layout_digest", "layout_digest", "num_chunks", "total_bytes")
            )
            for field, expected in (
                ("num_chunks", sender.summary.num_chunks),
                ("total_bytes", sender.summary.total_bytes),
            ):
                if field in info and info[field] is not None:
                    val = info[field]
                    if isinstance(val, bool) or not isinstance(val, int):
                        raise ValueError(f"Rollout worker at {url} returned invalid {field}={val!r}; expected integer.")
                    if val != expected:
                        raise ValueError(
                            f"Rollout worker weight table mismatch at {url}: {field}={val} != sender {field}={expected}."
                        )
            if has_table_meta:
                worker_digest = info.get("weight_table_layout_digest") or info.get("layout_digest")
                verify_matching_weight_table_layout(
                    sender.summary.layout_digest,
                    worker_digest if isinstance(worker_digest, str) else None,
                    context=f"Rollout worker at {url}",
                )
        seq_bounds = [v for v in (max_sequence_length, max_completion_length) if v is not None]
        if seq_bounds and info.get("max_seq_len") is not None:
            max_seq = info["max_seq_len"]
            if isinstance(max_seq, bool) or not isinstance(max_seq, int):
                raise ValueError(f"Rollout worker at {url} returned invalid max_seq_len={max_seq!r}; expected integer.")
            required_seq = max(seq_bounds)
            bound_name = (
                "max_sequence_length"
                if max_sequence_length is not None and required_seq == max_sequence_length
                else "max_completion_length"
            )
            if max_seq < required_seq:
                raise ValueError(
                    f"Rollout worker at {url} reports max_seq_len={max_seq} < {bound_name}={required_seq}."
                )
        worker_model = info.get("model_path") or info.get("model")
        if isinstance(worker_model, str):
            _check_worker_model_match(url, worker_model, expected_model)
        return expected_model

    # OpenAI-compatible fallback: check GET /v1/models for model identity.
    models_url = f"{base}/v1/models"
    try:
        models_resp = http_json(models_url, method="GET", timeout_s=req_timeout, strict_json=True)
    except RuntimeError as exc:
        if _is_http_unsupported(exc):
            if expected_model_name is None and _is_local_checkpoint_dir(expected_model):
                raise ValueError(
                    f"Rollout worker at {url} did not expose /v1/models and model_source={expected_model!r} is a "
                    "local checkpoint directory; set http_rollout_config.model_name explicitly."
                ) from exc
            return expected_model
        raise

    data = models_resp.get("data")
    if isinstance(data, list) and data:
        model_ids = [item.get("id") for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)]
        if model_ids and all(_normalize_model_ref(mid) != _normalize_model_ref(expected_model) for mid in model_ids):
            if expected_model_name is None and _is_local_checkpoint_dir(expected_model):
                if len(model_ids) == 1:
                    logger.info(
                        "Resuming from local checkpoint %s against OpenAI worker at %s; using served model id %r.",
                        expected_model,
                        url,
                        model_ids[0],
                    )
                    return model_ids[0]
                raise ValueError(
                    f"Resuming from local checkpoint {expected_model!r} against OpenAI worker at {url} serving "
                    f"multiple models {model_ids!r}; set http_rollout_config.model_name explicitly."
                )
            raise ValueError(
                f"Rollout worker model mismatch at {url}: /v1/models reports {model_ids!r}, "
                f"trainer expects {expected_model!r}."
            )
    return expected_model


def _write_manifest_atomic(manifest: Any, manifest_path: str) -> None:
    manifest_dir = os.path.dirname(os.path.abspath(manifest_path))
    os.makedirs(manifest_dir, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=manifest_dir, prefix=".manifest_", suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf)
        os.replace(tmp_path, manifest_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def build_http_rollout_client(
    hc: Any,
    model: Any,
    mesh_device: Any,
    *,
    model_source: str,
    num_generations: int,
    max_completion_length: int,
    max_sequence_length: Optional[int],
    temperature: float,
    top_k: int,
    top_p: float,
) -> HttpRolloutClient:
    """Build and validate an :class:`HttpRolloutClient` from ``http_rollout_config``."""
    ws = hc.weight_sync
    ws_type = getattr(ws, "type", None)
    if ws_type == "adapter_reload":
        weight_sync: Any = AdapterReloadWeightSync(
            worker_url=hc.worker_url,
            adapter_dir=ws.adapter_dir,
            base_model_name_or_path=model_source,
            adapter_name=ws.adapter_name,
            control_url=hc.control_url,
            reload_endpoint=ws.reload_endpoint,
            load_inplace=ws.load_inplace,
            protocol=hc.protocol,
            agent_orchestrator_url=hc.agent_orchestrator_url,
            keep_last=ws.keep_last,
        )
        try:
            wait_for_worker_ready(hc.worker_url, timeout_s=hc.ready_timeout_s)
            if hc.control_url and service_root_url(hc.control_url) != service_root_url(hc.worker_url):
                wait_for_worker_ready(hc.control_url, timeout_s=hc.ready_timeout_s)
            if hc.agent_orchestrator_url:
                wait_for_worker_ready(hc.agent_orchestrator_url, timeout_s=hc.ready_timeout_s)
            resolved_model_name = validate_http_worker_info(
                hc.control_url or hc.worker_url,
                sender=None,
                model_source=model_source,
                timeout_s=hc.ready_timeout_s,
                max_completion_length=max_completion_length,
                max_sequence_length=max_sequence_length,
                expected_model_name=hc.model_name,
            )
            return HttpRolloutClient(
                worker_url=hc.worker_url,
                control_url=hc.control_url,
                weight_sync=weight_sync,
                num_generations=num_generations,
                max_completion_length=max_completion_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                protocol=hc.protocol,
                model_name=resolved_model_name,
                agent_orchestrator_url=hc.agent_orchestrator_url,
                env_id=hc.env_id,
                max_turns=hc.max_turns,
            )
        except BaseException:
            weight_sync.close()
            raise

    if ws_type != "disaggregated":
        raise ValueError(
            f"Unsupported http_rollout_config.weight_sync.type={ws_type!r}; "
            "expected 'disaggregated' or 'adapter_reload'."
        )

    os.makedirs(os.path.dirname(os.path.abspath(ws.weight_table_path)), exist_ok=True)
    from ttml.modules.lora import LoraModel

    template_weights = (
        weights_ref_hf_dict(model, merge_lora=False) if isinstance(model, LoraModel) else weights_ref_hf_dict(model)
    )
    try:
        sender = DisaggregatedWeightSender(
            mesh_device=mesh_device,
            template_weights=template_weights,
            transfer_url=ws.transfer_url,
            host_name=ws.sender_id,
            receiver_id=ws.receiver_id,
            mesh_id_override=ws.mesh_id,
            max_chunk_bytes=ws.max_chunk_bytes,
            pb_path=ws.weight_table_path,
        )
    finally:
        del template_weights
        gc.collect()

    weight_sync = DisaggregatedHttpWeightSync(
        weight_sender=sender,
        worker_url=hc.worker_url,
        control_url=hc.control_url,
        agent_orchestrator_url=hc.agent_orchestrator_url,
    )
    try:
        if ws.manifest_path:
            _write_manifest_atomic(sender.manifest, ws.manifest_path)

        with open(ws.weight_table_path, "rb") as pb_f:
            pb_sha256 = hashlib.sha256(pb_f.read()).hexdigest()
        transfer_health = sender.wait_ready(timeout_s=hc.ready_timeout_s)
        reported_pb_sha = transfer_health.get("weight_table_sha256") or transfer_health.get("train_weight_table_sha256")
        if isinstance(reported_pb_sha, str) and reported_pb_sha != pb_sha256:
            raise RuntimeError(
                f"Transfer service at {ws.transfer_url} is loaded with stale weight table "
                f"sha256={reported_pb_sha!r} != freshly exported {ws.weight_table_path!r} "
                f"sha256={pb_sha256!r}; restart or reload the transfer service after trainer restart."
            )
        wait_for_worker_ready(hc.worker_url, timeout_s=hc.ready_timeout_s)
        if hc.control_url and service_root_url(hc.control_url) != service_root_url(hc.worker_url):
            wait_for_worker_ready(hc.control_url, timeout_s=hc.ready_timeout_s)
        if hc.agent_orchestrator_url:
            wait_for_worker_ready(hc.agent_orchestrator_url, timeout_s=hc.ready_timeout_s)
        resolved_model_name = validate_http_worker_info(
            hc.control_url or hc.worker_url,
            sender=sender,
            model_source=model_source,
            timeout_s=hc.ready_timeout_s,
            max_completion_length=max_completion_length,
            max_sequence_length=max_sequence_length,
            expected_model_name=hc.model_name,
        )
        return HttpRolloutClient(
            worker_url=hc.worker_url,
            control_url=hc.control_url,
            weight_sync=weight_sync,
            num_generations=num_generations,
            max_completion_length=max_completion_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            protocol=hc.protocol,
            model_name=resolved_model_name,
            agent_orchestrator_url=hc.agent_orchestrator_url,
            env_id=hc.env_id,
            max_turns=hc.max_turns,
        )
    except BaseException:
        weight_sync.close()
        raise
