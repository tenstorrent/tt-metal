# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Thin HTTP rollout client and pluggable weight-sync implementations.

:class:`HttpRolloutClient` plugs directly into
:class:`SyncRemoteRolloutBatchSource` and
:func:`~ttml.trainers.grpo_trainer.grpo_ttml_model.push_weights` without
duplicating batching, cadence, validation, or transient-slice cleanup logic.

Generation and weight synchronization are decoupled into two abstractions:

* :class:`HttpRolloutClient` owns HTTP completion generation
  (``remote_generate``), logical-to-wire ``weight_version`` tracking, and
  delegates ``send_weights(hf_dict, version=...)`` / ``shutdown()`` to an
  injected :class:`WeightSyncClient`.
* :class:`DisaggregatedHttpWeightSync` is one :class:`WeightSyncClient`
  implementation that pushes trainer DRAM weights to rollout DRAM via
  :class:`DisaggregatedWeightSender`, bracketed by rollout control endpoints:
    1. (optional) ``POST {agent_orchestrator_url}/pause_episodes``
    2. ``POST {control_url}/pause_generation`` -> returns ``landing_slot``
       (and optionally the worker's current ``weight_version``)
    3. ``POST {transfer_url}/migrate`` (``src_slot=0 -> dst_slot=landing_slot``)
    4. ``POST {control_url}/commit_weights`` (``{"slot": landing_slot, "weight_version": wire_v}``)
    5. ``POST {worker_root_url}/flush_cache``
    6. ``POST {control_url}/resume_generation``
    7. (optional) ``POST {agent_orchestrator_url}/resume_episodes``

Error recovery in :class:`DisaggregatedHttpWeightSync`:
  - If a failure (including ``KeyboardInterrupt``) occurs after
    ``/pause_episodes`` or ``/pause_generation`` is attempted and **before**
    ``/commit_weights`` is sent, best-effort ``/resume_generation`` (if paused)
    and idempotent ``/resume_episodes`` (whenever ``/pause_episodes`` was
    attempted, including on timeout) are issued with a short bounded timeout
    before re-raising so neither service is left paused.
  - If ``/commit_weights`` fails (transport error or error payload) or
    ``/flush_cache`` fails **after** ``/commit_weights`` is attempted,
    ``/resume_generation`` is intentionally **not** called (leaving the worker
    paused rather than serving new or partially committed weights against a
    stale KV cache).

Async worker contract (``check_version_match=False``, used by ``http_remote_async``):
  - ``remote_generate(..., check_version_match=False)`` returns
    ``min(logical_versions)`` across the concurrent responses in a batch as a
    conservative staleness bound. That bound is only sound when no single
    ``/generate`` response mixes tokens from two weight versions under the
    newer version tag.
  - Workers serving ``http_remote_async`` **must** either:
    1. Drain all running ``/generate`` requests to quiescence inside
       ``POST /pause_generation`` before returning (so ``/commit_weights`` and
       ``/flush_cache`` never overlap an active decode), **or**
    2. If weights are ever swapped mid-request, re-prefill the sequence and
       report the request's **first-token** (start-of-request) ``weight_version``.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Tuple, runtime_checkable

import numpy as np
from ttml.common.utils import repeat_interleave

from .disaggregated_weight_bridge import DisaggregatedWeightSender, WeightTransferStats
from .http_client import http_json, wait_for_http_health
from .http_rollout_codec import generate_tokens_with_mask, resolve_protocol, service_root_url

logger = logging.getLogger(__name__)

_RECOVERY_RESUME_TIMEOUT_S: float = 10.0


@dataclass
class HttpSyncStats:
    """Breakdown of one disaggregated HTTP weight sync."""

    version: int
    wire_version: int
    dst_slot: int
    pause_s: float
    transfer: WeightTransferStats
    commit_s: float
    flush_s: float
    resume_s: float
    total_s: float


@runtime_checkable
class WeightSyncClient(Protocol):
    """Protocol for pluggable weight-update mechanisms used by :class:`HttpRolloutClient`.

    Implementations publish a weight snapshot for logical ``version`` and return
    either the committed integer ``wire_version`` or a stats object exposing an
    integer ``wire_version`` attribute (such as :class:`HttpSyncStats`).
    """

    def send_weights(self, hf_dict: Mapping[str, Any], *, version: int) -> Any:
        """Push ``hf_dict`` for logical ``version`` and return the committed ``wire_version`` or stats."""
        ...

    def close(self) -> None:
        """Release any resources held by the weight-sync transport."""
        ...


def _extract_wire_version(result: Any) -> int:
    if isinstance(result, int) and not isinstance(result, bool):
        return result
    raw = getattr(result, "wire_version", None)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    raise RuntimeError(
        f"WeightSyncClient.send_weights() must return an int or object with int 'wire_version', got {result!r}"
    )


def wait_for_worker_ready(
    worker_url: str, *, timeout_s: float = 180.0, poll_interval_s: float = 0.25
) -> Dict[str, Any]:
    """Poll ``GET {service_root_url(worker_url)}/health`` until HTTP 200."""
    return wait_for_http_health(
        service_root_url(worker_url),
        service_name="Rollout worker",
        timeout_s=timeout_s,
        poll_interval_s=poll_interval_s,
    )


class DisaggregatedHttpWeightSync:
    """Weight-sync client implementing pause -> migrate -> commit -> flush -> resume.

    Maintains an internal ``_version_offset`` so a trainer restarting at
    logical ``version=0`` against a warm rollout worker (which already committed
    some higher ``remote_ver``) monotonically advances wire versions while
    returning the committed ``wire_version`` to :class:`HttpRolloutClient`.
    """

    def __init__(
        self,
        *,
        weight_sender: DisaggregatedWeightSender,
        worker_url: str,
        control_url: Optional[str] = None,
        request_timeout_s: float = 600.0,
        agent_orchestrator_url: Optional[str] = None,
    ) -> None:
        if float(request_timeout_s) <= 0:
            raise ValueError(f"request_timeout_s must be > 0, got {request_timeout_s!r}")
        self.weight_sender = weight_sender
        self.worker_url = worker_url.rstrip("/")
        self._worker_root_url = service_root_url(self.worker_url)
        self.control_url = (control_url or self._worker_root_url).rstrip("/")
        self.agent_orchestrator_url: Optional[str] = (
            agent_orchestrator_url.rstrip("/") if agent_orchestrator_url else None
        )
        self._request_timeout_s = float(request_timeout_s)

        self._pushed_once: bool = False
        self._version_offset: int = 0
        self._last_logical_version: int = 0
        self._last_wire_version: int = 0
        self.sync_history: List[HttpSyncStats] = []

    def pause_commit_flush_resume(
        self,
        *,
        version: int,
        dst_slot: Optional[int] = None,
        pre_commit_fn: Optional[Callable[[int], Any]] = None,
    ) -> Tuple[int, int, float, float, float, float, Any]:
        """Run ``[pause_episodes ->] pause_generation -> [pre_commit_fn] -> commit_weights -> flush_cache -> resume_generation [-> resume_episodes]``."""
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"version must be a non-negative int, got {version!r}")

        t0 = time.perf_counter()
        episodes_paused = False
        generation_paused = False
        commit_attempted = False
        wire_version = version
        pre_commit_result: Any = None
        try:
            if self.agent_orchestrator_url is not None:
                # Mark paused BEFORE issuing /pause_episodes so a client timeout or error still
                # issues idempotent /resume_episodes rather than leaving the orchestrator paused.
                episodes_paused = True
                http_json(
                    f"{self.agent_orchestrator_url}/pause_episodes",
                    {},
                    method="POST",
                    timeout_s=self._request_timeout_s,
                )
            pause_resp = http_json(
                f"{self.control_url}/pause_generation",
                {},
                method="POST",
                timeout_s=self._request_timeout_s,
                strict_json=True,
            )
            generation_paused = True
            pause_s = time.perf_counter() - t0

            if dst_slot is None:
                raw_slot = pause_resp.get("landing_slot")
                if isinstance(raw_slot, bool) or raw_slot is None:
                    raise RuntimeError(f"/pause_generation response missing integer 'landing_slot': {pause_resp!r}")
                landing_slot = int(raw_slot)
            else:
                landing_slot = int(dst_slot)

            if not self._pushed_once:
                remote_ver = pause_resp.get("weight_version")
                if remote_ver is not None:
                    if isinstance(remote_ver, bool):
                        raise RuntimeError(f"/pause_generation returned invalid bool 'weight_version': {pause_resp!r}")
                    pending_offset = max(0, int(remote_ver) + 1 - version)
                else:
                    pending_offset = 0
            else:
                pending_offset = self._version_offset
                if version + pending_offset <= self._last_wire_version:
                    pending_offset = self._last_wire_version + 1 - version
            wire_version = version + pending_offset

            if pre_commit_fn is not None:
                pre_commit_result = pre_commit_fn(landing_slot)

            t0 = time.perf_counter()
            commit_attempted = True
            commit_resp = http_json(
                f"{self.control_url}/commit_weights",
                {"slot": landing_slot, "weight_version": wire_version},
                method="POST",
                timeout_s=self._request_timeout_s,
            )
            if commit_resp.get("status") == "error" or commit_resp.get("ok") is False:
                raise RuntimeError(f"/commit_weights reported failure: {commit_resp!r}")
            commit_s = time.perf_counter() - t0

            # Record committed version immediately so post-commit failures never reuse wire_version.
            self._version_offset = pending_offset
            self._last_logical_version = version
            self._last_wire_version = wire_version
            self._pushed_once = True

            t0 = time.perf_counter()
            flush_resp = http_json(
                f"{self._worker_root_url}/flush_cache",
                {},
                method="POST",
                timeout_s=self._request_timeout_s,
            )
            if flush_resp.get("status") == "error" or flush_resp.get("ok") is False:
                raise RuntimeError(f"/flush_cache reported failure: {flush_resp!r}")
            flush_s = time.perf_counter() - t0
        except BaseException:
            if not commit_attempted:
                recovery_timeout = min(_RECOVERY_RESUME_TIMEOUT_S, self._request_timeout_s)
                if generation_paused:
                    try:
                        http_json(
                            f"{self.control_url}/resume_generation",
                            {},
                            method="POST",
                            timeout_s=recovery_timeout,
                        )
                    except BaseException as resume_exc:  # noqa: BLE001
                        logger.warning(
                            "Best-effort /resume_generation after failed weight sync also failed: %s", resume_exc
                        )
                if episodes_paused and self.agent_orchestrator_url is not None:
                    try:
                        http_json(
                            f"{self.agent_orchestrator_url}/resume_episodes",
                            {},
                            method="POST",
                            timeout_s=recovery_timeout,
                        )
                    except BaseException as resume_exc:  # noqa: BLE001
                        logger.warning(
                            "Best-effort /resume_episodes after failed weight sync also failed: %s", resume_exc
                        )
            else:
                logger.error(
                    "Weight version %d (wire=%d) commit was attempted before failure; "
                    "leaving rollout worker paused to avoid serving new or partially committed weights "
                    "against a stale KV cache.",
                    version,
                    wire_version,
                )
            raise

        t0 = time.perf_counter()
        http_json(
            f"{self.control_url}/resume_generation",
            {},
            method="POST",
            timeout_s=self._request_timeout_s,
        )
        if self.agent_orchestrator_url is not None:
            http_json(
                f"{self.agent_orchestrator_url}/resume_episodes",
                {},
                method="POST",
                timeout_s=self._request_timeout_s,
            )
        resume_s = time.perf_counter() - t0
        return landing_slot, wire_version, pause_s, commit_s, flush_s, resume_s, pre_commit_result

    def send_weights(self, hf_dict: Mapping[str, Any], *, version: int) -> HttpSyncStats:
        """Push ``hf_dict`` as logical ``version`` via the 5-step disaggregated sync protocol."""
        t_all = time.perf_counter()
        (
            landing_slot,
            wire_version,
            pause_s,
            commit_s,
            flush_s,
            resume_s,
            transfer_stats,
        ) = self.pause_commit_flush_resume(
            version=version,
            dst_slot=None,
            pre_commit_fn=lambda slot: self.weight_sender.send_weights(hf_dict, dst_slot=slot),
        )
        total_s = time.perf_counter() - t_all
        stats = HttpSyncStats(
            version=version,
            wire_version=wire_version,
            dst_slot=landing_slot,
            pause_s=pause_s,
            transfer=transfer_stats,
            commit_s=commit_s,
            flush_s=flush_s,
            resume_s=resume_s,
            total_s=total_s,
        )
        self.sync_history.append(stats)
        logger.info(
            "[http_rollout_sync] v=%d (wire=%d) slot=%d bytes=%.2f MiB copy=%.3fs migrate=%.3fs (%.2f GB/s) commit=%.3fs total=%.3fs",
            version,
            wire_version,
            landing_slot,
            transfer_stats.total_bytes / (1024 * 1024),
            transfer_stats.pad_copy_s,
            transfer_stats.migrate_rpc_s,
            transfer_stats.rpc_gbps,
            commit_s,
            total_s,
        )
        return stats

    def close(self) -> None:
        self.weight_sender.close()


@dataclass(frozen=True)
class AdapterReloadStats:
    """Measured timings for one runtime PEFT adapter-reload sync."""

    version: int
    wire_version: int
    adapter_name: str
    adapter_path: str
    export_s: float
    reload_s: float
    total_s: float


def _is_optional_endpoint_unsupported(exc: RuntimeError) -> bool:
    cause = exc.__cause__
    return isinstance(cause, urllib.error.HTTPError) and cause.code in (404, 405, 501)


class AdapterReloadWeightSync:
    """Adapter-only :class:`WeightSyncClient` for LoRA rollout workers.

    Exports only the trained PEFT adapter to ``{adapter_dir}/v{version}`` via
    :func:`~ttml.trainers.grpo_trainer.peft_export.export_peft_adapter` and
    reloads it in place on the serving worker (defaulting to
    ``/load_lora_adapter`` for SGLang or ``/v1/load_lora_adapter`` for
    vLLM/OpenAI servers), avoiding full-model weight merges and transfers.
    """

    def __init__(
        self,
        *,
        worker_url: str,
        adapter_dir: str,
        base_model_name_or_path: str,
        adapter_name: str = "grpo_lora",
        control_url: Optional[str] = None,
        reload_endpoint: Optional[str] = None,
        load_inplace: bool = True,
        protocol: str = "auto",
        request_timeout_s: float = 600.0,
        agent_orchestrator_url: Optional[str] = None,
        keep_last: int = 3,
    ) -> None:
        if float(request_timeout_s) <= 0:
            raise ValueError(f"request_timeout_s must be > 0, got {request_timeout_s!r}")
        if not isinstance(adapter_dir, str) or not adapter_dir.strip():
            raise ValueError(f"adapter_dir must be a non-empty string, got {adapter_dir!r}")
        if not isinstance(adapter_name, str) or not adapter_name.strip():
            raise ValueError(f"adapter_name must be a non-empty string, got {adapter_name!r}")
        if isinstance(keep_last, bool) or not isinstance(keep_last, int) or keep_last < 1:
            raise ValueError(f"keep_last must be an int >= 1, got {keep_last!r}")

        self.worker_url = worker_url.rstrip("/")
        self._worker_root_url = service_root_url(self.worker_url)
        self.control_url = (control_url or self._worker_root_url).rstrip("/")
        self.protocol = resolve_protocol(self.worker_url, protocol)
        self.adapter_dir = os.path.abspath(adapter_dir)
        self.adapter_name = adapter_name
        self.base_model_name_or_path = base_model_name_or_path
        if reload_endpoint is not None:
            ep = reload_endpoint.strip()
            self.reload_endpoint = ep if ep.startswith("/") else f"/{ep}"
        else:
            self.reload_endpoint = "/v1/load_lora_adapter" if self.protocol == "openai" else "/load_lora_adapter"
        self.load_inplace = bool(load_inplace)
        self.agent_orchestrator_url: Optional[str] = (
            agent_orchestrator_url.rstrip("/") if agent_orchestrator_url else None
        )
        self._request_timeout_s = float(request_timeout_s)
        self._keep_last = keep_last

        self._pushed_once: bool = False
        self._version_offset: int = 0
        self._last_logical_version: int = 0
        self._last_wire_version: int = 0
        self._written_dirs: List[Path] = []
        self.sync_history: List[AdapterReloadStats] = []

    def export_adapter(self, model: Any, *, version: int) -> Tuple[Path, float]:
        """Export ``model``'s LoRA adapter to ``{adapter_dir}/v{version}`` and return ``(path, elapsed_s)``."""
        from ..peft_export import export_peft_adapter

        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"version must be a non-negative int, got {version!r}")
        os.makedirs(self.adapter_dir, exist_ok=True)
        out_dir = Path(self.adapter_dir) / f"v{version}"
        t0 = time.perf_counter()
        export_peft_adapter(model, out_dir, self.base_model_name_or_path)
        return out_dir, time.perf_counter() - t0

    def reload_exported_adapter(self, adapter_path: Path, *, version: int, export_s: float = 0.0) -> AdapterReloadStats:
        """Notify the worker to load ``adapter_path`` in place (bracketing optional pause/flush/resume)."""
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"version must be a non-negative int, got {version!r}")

        t_reload = time.perf_counter()
        episodes_paused = False
        generation_paused = False
        reload_attempted = False
        wire_version = version
        try:
            if self.agent_orchestrator_url is not None:
                episodes_paused = True
                http_json(
                    f"{self.agent_orchestrator_url}/pause_episodes",
                    {},
                    method="POST",
                    timeout_s=self._request_timeout_s,
                )
            pause_resp: Optional[Dict[str, Any]] = None
            try:
                pause_resp = http_json(
                    f"{self.control_url}/pause_generation",
                    {},
                    method="POST",
                    timeout_s=self._request_timeout_s,
                    strict_json=True,
                )
                generation_paused = True
            except RuntimeError as exc:
                if not _is_optional_endpoint_unsupported(exc):
                    raise

            if not self._pushed_once:
                remote_ver = pause_resp.get("weight_version") if isinstance(pause_resp, dict) else None
                if remote_ver is not None:
                    if isinstance(remote_ver, bool):
                        raise RuntimeError(f"/pause_generation returned invalid bool 'weight_version': {pause_resp!r}")
                    pending_offset = max(0, int(remote_ver) + 1 - version)
                else:
                    pending_offset = 0
            else:
                pending_offset = self._version_offset
                if version + pending_offset <= self._last_wire_version:
                    pending_offset = self._last_wire_version + 1 - version
            wire_version = version + pending_offset

            payload: Dict[str, Any] = {
                "lora_name": self.adapter_name,
                "lora_path": str(adapter_path),
                "load_inplace": self.load_inplace,
                "weight_version": wire_version,
            }
            reload_attempted = True
            reload_resp = http_json(
                f"{self.control_url}{self.reload_endpoint}",
                payload,
                method="POST",
                timeout_s=self._request_timeout_s,
            )
            if isinstance(reload_resp, dict) and (
                reload_resp.get("status") == "error" or reload_resp.get("ok") is False
            ):
                raise RuntimeError(f"{self.reload_endpoint} reported failure: {reload_resp!r}")

            self._version_offset = pending_offset
            self._last_logical_version = version
            self._last_wire_version = wire_version
            self._pushed_once = True

            try:
                flush_resp = http_json(
                    f"{self._worker_root_url}/flush_cache",
                    {},
                    method="POST",
                    timeout_s=self._request_timeout_s,
                )
                if isinstance(flush_resp, dict) and (
                    flush_resp.get("status") == "error" or flush_resp.get("ok") is False
                ):
                    raise RuntimeError(f"/flush_cache reported failure: {flush_resp!r}")
            except RuntimeError as exc:
                if not _is_optional_endpoint_unsupported(exc):
                    raise
        except BaseException:
            if not reload_attempted:
                recovery_timeout = min(_RECOVERY_RESUME_TIMEOUT_S, self._request_timeout_s)
                if generation_paused:
                    try:
                        http_json(
                            f"{self.control_url}/resume_generation",
                            {},
                            method="POST",
                            timeout_s=recovery_timeout,
                        )
                    except BaseException as resume_exc:  # noqa: BLE001
                        logger.warning(
                            "Best-effort /resume_generation after failed adapter reload also failed: %s", resume_exc
                        )
                if episodes_paused and self.agent_orchestrator_url is not None:
                    try:
                        http_json(
                            f"{self.agent_orchestrator_url}/resume_episodes",
                            {},
                            method="POST",
                            timeout_s=recovery_timeout,
                        )
                    except BaseException as resume_exc:  # noqa: BLE001
                        logger.warning(
                            "Best-effort /resume_episodes after failed adapter reload also failed: %s", resume_exc
                        )
            raise

        if generation_paused:
            http_json(
                f"{self.control_url}/resume_generation",
                {},
                method="POST",
                timeout_s=self._request_timeout_s,
            )
        if episodes_paused and self.agent_orchestrator_url is not None:
            http_json(
                f"{self.agent_orchestrator_url}/resume_episodes",
                {},
                method="POST",
                timeout_s=self._request_timeout_s,
            )

        reload_s = time.perf_counter() - t_reload
        self._prune_old_adapters(adapter_path)
        stats = AdapterReloadStats(
            version=version,
            wire_version=wire_version,
            adapter_name=self.adapter_name,
            adapter_path=str(adapter_path),
            export_s=export_s,
            reload_s=reload_s,
            total_s=export_s + reload_s,
        )
        self.sync_history.append(stats)
        logger.info(
            "[http_adapter_reload] v=%d (wire=%d) adapter=%s path=%s export=%.3fs reload=%.3fs total=%.3fs",
            version,
            wire_version,
            self.adapter_name,
            adapter_path,
            export_s,
            reload_s,
            stats.total_s,
        )
        return stats

    def _prune_old_adapters(self, latest: Path) -> None:
        if latest not in self._written_dirs:
            self._written_dirs.append(latest)
        while len(self._written_dirs) > self._keep_last:
            old_dir = self._written_dirs.pop(0)
            if old_dir != latest:
                shutil.rmtree(old_dir, ignore_errors=True)

    def send_model(self, model: Any, *, version: int) -> AdapterReloadStats:
        """Export ``model``'s LoRA adapter and reload it on the rollout worker."""
        adapter_path, export_s = self.export_adapter(model, version=version)
        return self.reload_exported_adapter(adapter_path, version=version, export_s=export_s)

    def send_weights(self, hf_dict: Mapping[str, Any], *, version: int) -> AdapterReloadStats:
        """Implement :class:`WeightSyncClient` by accepting ``{'__model__': LoraModel}``."""
        model = hf_dict.get("__model__")
        if model is None:
            raise TypeError(
                "AdapterReloadWeightSync requires a LoraModel via send_model(model, version=...) "
                "or push_weights(client, model, version)"
            )
        return self.send_model(model, version=version)

    def close(self) -> None:
        return None


class HttpRolloutClient:
    """Synchronous HTTP rollout client for :class:`SyncRemoteRolloutBatchSource`.

    Implements ``remote_generate(prompts)``, ``send_weights(hf_dict, version=...)``,
    and ``shutdown()`` matching the contract expected by
    :class:`SyncRemoteRolloutBatchSource` and :func:`push_weights`.

    Weight updates are delegated to an injected :class:`WeightSyncClient`
    (``weight_sync``). For convenience, passing ``weight_sender=...`` wraps it
    in :class:`DisaggregatedHttpWeightSync`.
    """

    def __init__(
        self,
        *,
        worker_url: str,
        weight_sync: Optional[WeightSyncClient] = None,
        weight_sender: Optional[DisaggregatedWeightSender] = None,
        num_generations: int,
        max_completion_length: int,
        temperature: float = 1.0,
        top_k: int = 32,
        top_p: float = 1.0,
        request_timeout_s: float = 600.0,
        control_url: Optional[str] = None,
        protocol: str = "auto",
        model_name: Optional[str] = None,
        max_workers: int = 32,
        agent_orchestrator_url: Optional[str] = None,
        env_id: Optional[str] = None,
        max_turns: int = 4,
    ) -> None:
        if weight_sync is not None and weight_sender is not None:
            raise ValueError("Pass either weight_sync or weight_sender, not both")
        if isinstance(num_generations, bool) or not isinstance(num_generations, int) or num_generations < 1:
            raise ValueError(f"num_generations must be an int >= 1, got {num_generations!r}")
        if (
            isinstance(max_completion_length, bool)
            or not isinstance(max_completion_length, int)
            or max_completion_length < 1
        ):
            raise ValueError(f"max_completion_length must be an int >= 1, got {max_completion_length!r}")
        if float(request_timeout_s) <= 0:
            raise ValueError(f"request_timeout_s must be > 0, got {request_timeout_s!r}")
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError(f"max_workers must be an int >= 1, got {max_workers!r}")
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
            raise ValueError(f"max_turns must be an int >= 1, got {max_turns!r}")

        self.worker_url = worker_url.rstrip("/")
        self._worker_root_url = service_root_url(self.worker_url)
        self.control_url = (control_url or self._worker_root_url).rstrip("/")
        self.protocol = resolve_protocol(self.worker_url, protocol)
        self.model_name = model_name
        self.agent_orchestrator_url: Optional[str] = (
            agent_orchestrator_url.rstrip("/") if agent_orchestrator_url else None
        )
        self._env_id = env_id
        self._max_turns = max_turns

        if weight_sync is None and weight_sender is not None:
            weight_sync = DisaggregatedHttpWeightSync(
                weight_sender=weight_sender,
                worker_url=self.worker_url,
                control_url=self.control_url,
                request_timeout_s=float(request_timeout_s),
                agent_orchestrator_url=self.agent_orchestrator_url,
            )
        self.weight_sync: Optional[WeightSyncClient] = weight_sync
        self.weight_sender: Optional[DisaggregatedWeightSender] = (
            weight_sender
            if weight_sender is not None
            else (weight_sync.weight_sender if isinstance(weight_sync, DisaggregatedHttpWeightSync) else None)
        )

        self._num_generations = num_generations
        self._max_completion_length = max_completion_length
        self._temperature = float(temperature)
        self._top_k = int(top_k)
        self._top_p = float(top_p)
        self._request_timeout_s = float(request_timeout_s)
        self._max_workers = max_workers

        self._pushed_once: bool = False
        self._version_offset: int = 0
        self._last_logical_version: int = 0
        self._last_wire_version: int = 0
        self.last_batch_rewards: Optional[np.ndarray] = None
        self.sync_history: List[Any] = []

    def _sampling_params(self) -> Dict[str, Any]:
        return {
            "max_new_tokens": self._max_completion_length,
            "temperature": self._temperature,
            "top_k": self._top_k,
            "top_p": self._top_p,
            "n": 1,
        }

    def _generate_one(
        self, prompt_ids: List[int], *, check_version_match: bool = True
    ) -> Tuple[List[int], List[float], int, Optional[List[float]], Optional[float]]:
        if self.agent_orchestrator_url is not None:
            payload: Dict[str, Any] = {
                "input_ids": [int(t) for t in prompt_ids],
                "sampling_params": self._sampling_params(),
                "max_turns": self._max_turns,
                "max_completion_length": self._max_completion_length,
            }
            if self._env_id is not None:
                payload["env_id"] = self._env_id
            resp = http_json(
                f"{self.agent_orchestrator_url}/v1/rollout/episode",
                payload,
                method="POST",
                timeout_s=self._request_timeout_s,
                strict_json=True,
            )
            raw_ids = resp.get("output_ids")
            raw_lps = resp.get("logprobs")
            raw_mask = resp.get("loss_mask")
            if not isinstance(raw_ids, list) or not isinstance(raw_lps, list) or not isinstance(raw_mask, list):
                raise RuntimeError(
                    f"/v1/rollout/episode response must include list fields 'output_ids', 'logprobs', and 'loss_mask': {resp!r}"
                )
            output_ids = [int(t) for t in raw_ids]
            logprobs = [float(x) for x in raw_lps]
            loss_mask = [float(x) for x in raw_mask]
            if len(logprobs) != len(output_ids) or len(loss_mask) != len(output_ids):
                raise RuntimeError(
                    f"/v1/rollout/episode length mismatch: ids={len(output_ids)}, "
                    f"lps={len(logprobs)}, mask={len(loss_mask)}"
                )
            raw_ver = resp.get("weight_version")
            if raw_ver is None or isinstance(raw_ver, bool) or not isinstance(raw_ver, int):
                raise RuntimeError(f"/v1/rollout/episode response missing integer weight_version: {resp!r}")
            turn_vers = resp.get("turn_weight_versions")
            if turn_vers is not None:
                if not isinstance(turn_vers, list) or any(
                    isinstance(v, bool) or not isinstance(v, int) for v in turn_vers
                ):
                    raise RuntimeError(f"/v1/rollout/episode returned invalid turn_weight_versions: {turn_vers!r}")
                if turn_vers:
                    if raw_ver != min(turn_vers):
                        raise RuntimeError(
                            f"/v1/rollout/episode weight_version={raw_ver} does not match "
                            f"min(turn_weight_versions)={min(turn_vers)} ({turn_vers!r})"
                        )
                    if check_version_match and len(set(turn_vers)) > 1:
                        raise RuntimeError(
                            f"/v1/rollout/episode spanned mixed policy versions across turns: {turn_vers!r}"
                        )
            raw_env_reward = resp.get("env_reward")
            env_reward: Optional[float]
            if raw_env_reward is None:
                env_reward = None
            elif isinstance(raw_env_reward, bool) or not isinstance(raw_env_reward, (int, float)):
                raise RuntimeError(f"/v1/rollout/episode returned invalid env_reward={raw_env_reward!r}")
            else:
                env_reward = float(raw_env_reward)
            return output_ids, logprobs, raw_ver, loss_mask, env_reward

        ids, lps, ver, mask = generate_tokens_with_mask(
            self.worker_url,
            prompt_ids,
            self._sampling_params(),
            protocol=self.protocol,
            model_name=self.model_name,
            timeout_s=self._request_timeout_s,
        )
        return ids, lps, ver, mask, None

    def _record_committed_version(self, *, logical_version: int, wire_version: int) -> None:
        self._version_offset = wire_version - logical_version
        self._last_logical_version = logical_version
        self._last_wire_version = wire_version
        self._pushed_once = True

    def _pause_commit_flush_resume(
        self,
        *,
        version: int,
        dst_slot: Optional[int] = None,
        pre_commit_fn: Optional[Callable[[int], Any]] = None,
    ) -> Tuple[int, int, float, float, float, float, Any]:
        """Delegate pause -> commit -> flush -> resume to :class:`DisaggregatedHttpWeightSync`."""
        if not isinstance(self.weight_sync, DisaggregatedHttpWeightSync):
            raise RuntimeError(
                "HttpRolloutClient._pause_commit_flush_resume requires a DisaggregatedHttpWeightSync weight_sync"
            )
        try:
            res = self.weight_sync.pause_commit_flush_resume(
                version=version,
                dst_slot=dst_slot,
                pre_commit_fn=pre_commit_fn,
            )
        except BaseException:
            if self.weight_sync._pushed_once:
                self._record_committed_version(
                    logical_version=self.weight_sync._last_logical_version,
                    wire_version=self.weight_sync._last_wire_version,
                )
            raise
        self._record_committed_version(logical_version=version, wire_version=res[1])
        return res

    def remote_generate(
        self, prompts: List[List[int]], *, check_version_match: bool = True, daemon_threads: bool = False
    ) -> Tuple[List[List[int]], List[List[float]], int, Optional[List[List[float]]]]:
        """Generate ``num_generations`` completions per prompt and return ``(completions, logprobs, version, loss_mask)``."""
        repeated_prompts = repeat_interleave([list(p) for p in prompts], self._num_generations)
        total = len(repeated_prompts)
        if total == 0:
            self.last_batch_rewards = None
            return [], [], self._last_logical_version, ([] if self.agent_orchestrator_url is not None else None)

        max_workers = min(total, self._max_workers)
        if daemon_threads:
            sem = threading.Semaphore(max_workers)
            results_buf: List[Optional[Tuple[List[int], List[float], int, Optional[List[float]], Optional[float]]]] = [
                None
            ] * total
            errors: List[Optional[BaseException]] = [None] * total

            def _run(idx: int, prompt_ids: List[int]) -> None:
                try:
                    with sem:
                        results_buf[idx] = self._generate_one(prompt_ids, check_version_match=check_version_match)
                except BaseException as exc:  # noqa: BLE001
                    errors[idx] = exc

            threads = [
                threading.Thread(
                    target=_run,
                    args=(idx, p),
                    name=f"http-rollout-gen-{idx}",
                    daemon=True,
                )
                for idx, p in enumerate(repeated_prompts)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for err in errors:
                if err is not None:
                    raise err
            results = [r for r in results_buf if r is not None]
        else:
            pool = ThreadPoolExecutor(max_workers=max_workers)
            futures = [
                pool.submit(self._generate_one, p, check_version_match=check_version_match) for p in repeated_prompts
            ]
            try:
                results = [f.result() for f in futures]
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                pool.shutdown(wait=True)

        completions = [r[0] for r in results]
        token_logprobs = [r[1] for r in results]
        logical_versions = [r[2] - self._version_offset for r in results]
        raw_masks = [r[3] for r in results]
        loss_mask: Optional[List[List[float]]] = (
            None
            if all(m is None for m in raw_masks)
            else [(m if m is not None else [1.0] * len(c)) for m, c in zip(raw_masks, completions)]
        )
        raw_env_rewards = [r[4] for r in results]
        if all(rw is None for rw in raw_env_rewards):
            self.last_batch_rewards = None
        elif any(rw is None for rw in raw_env_rewards):
            raise RuntimeError(
                "Agent orchestrator returned env_reward on only a subset of episodes in the batch; "
                "either every episode must report env_reward or all must omit it."
            )
        else:
            self.last_batch_rewards = np.asarray(raw_env_rewards, dtype=np.float32)

        if not check_version_match:
            return completions, token_logprobs, min(logical_versions), loss_mask

        unique_versions = set(logical_versions)
        if len(unique_versions) != 1:
            raise RuntimeError(
                f"Rollout batch returned mixed weight versions {sorted(unique_versions)} "
                f"(wire offset={self._version_offset})"
            )
        batch_version = next(iter(unique_versions))
        if self._pushed_once and batch_version != self._last_logical_version:
            raise RuntimeError(
                f"Rollout worker generated with weight_version {batch_version} "
                f"(wire={batch_version + self._version_offset}), expected {self._last_logical_version} "
                f"(wire={self._last_wire_version})"
            )
        return completions, token_logprobs, batch_version, loss_mask

    @property
    def uses_adapter_reload(self) -> bool:
        return isinstance(self.weight_sync, AdapterReloadWeightSync)

    def send_model_weights(self, model: Any, *, version: int) -> Any:
        """Push a LoRA model's PEFT adapter directly when configured with :class:`AdapterReloadWeightSync`."""
        if not isinstance(self.weight_sync, AdapterReloadWeightSync):
            raise RuntimeError("HttpRolloutClient.send_model_weights requires AdapterReloadWeightSync")
        try:
            result = self.weight_sync.send_model(model, version=version)
        except BaseException:
            if self.weight_sync._pushed_once:
                self._record_committed_version(
                    logical_version=self.weight_sync._last_logical_version,
                    wire_version=self.weight_sync._last_wire_version,
                )
            raise
        wire_version = _extract_wire_version(result)
        self._record_committed_version(logical_version=version, wire_version=wire_version)
        self.sync_history.append(result)
        return result

    def send_weights(self, hf_dict: Mapping[str, Any], *, version: int) -> Any:
        """Delegate weight push for logical ``version`` to :attr:`weight_sync`."""
        if self.weight_sync is None:
            raise RuntimeError("HttpRolloutClient has no weight_sync configured for send_weights()")
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"version must be a non-negative int, got {version!r}")

        try:
            result = self.weight_sync.send_weights(hf_dict, version=version)
        except BaseException:
            if isinstance(self.weight_sync, DisaggregatedHttpWeightSync) and self.weight_sync._pushed_once:
                self._record_committed_version(
                    logical_version=self.weight_sync._last_logical_version,
                    wire_version=self.weight_sync._last_wire_version,
                )
            raise

        wire_version = _extract_wire_version(result)
        self._record_committed_version(logical_version=version, wire_version=wire_version)
        self.sync_history.append(result)
        return result

    def shutdown(self) -> None:
        if self.weight_sync is not None:
            self.weight_sync.close()

    def close(self) -> None:
        self.shutdown()
