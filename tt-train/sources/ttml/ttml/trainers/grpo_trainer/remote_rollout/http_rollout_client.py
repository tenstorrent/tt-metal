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
    1. ``POST {control_url}/pause_generation`` -> returns ``landing_slot``
       (and optionally the worker's current ``weight_version``)
    2. ``POST {transfer_url}/migrate`` (``src_slot=0 -> dst_slot=landing_slot``)
    3. ``POST {control_url}/commit_weights`` (``{"slot": landing_slot, "weight_version": wire_v}``)
    4. ``POST {worker_root_url}/flush_cache``
    5. ``POST {control_url}/resume_generation``

Error recovery in :class:`DisaggregatedHttpWeightSync`:
  - If a failure (including ``KeyboardInterrupt``) occurs after
    ``/pause_generation`` succeeds and **before** ``/commit_weights`` is sent,
    a best-effort ``POST {control_url}/resume_generation`` with a short bounded
    timeout is issued before re-raising so the worker is not left paused.
  - If ``/commit_weights`` fails (transport error or error payload) or
    ``/flush_cache`` fails **after** ``/commit_weights`` is attempted,
    ``/resume_generation`` is intentionally **not** called (leaving the worker
    paused rather than serving new or partially committed weights against a
    stale KV cache).
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple, runtime_checkable

from ttml.common.utils import repeat_interleave

from .disaggregated_weight_bridge import DisaggregatedWeightSender, WeightTransferStats
from .http_client import http_json, wait_for_http_health
from .http_rollout_codec import _parse_int_not_bool, generate_tokens_with_mask, resolve_protocol, service_root_url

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

    @property
    def committed_version(self) -> Optional[Tuple[int, int]]:
        """Most recently committed ``(logical_version, wire_version)`` pair, or ``None``."""
        ...

    def send_weights(self, hf_dict: Mapping[str, Any], *, version: int) -> Any:
        """Push ``hf_dict`` for logical ``version`` and return the committed ``wire_version`` or stats."""
        ...

    def close(self) -> None:
        """Release any resources held by the weight-sync transport."""
        ...


def _check_control_response(endpoint: str, resp: Dict[str, Any]) -> None:
    if resp.get("status") == "error" or resp.get("ok") is False:
        raise RuntimeError(f"{endpoint} reported failure: {resp!r}")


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
    ) -> None:
        if float(request_timeout_s) <= 0:
            raise ValueError(f"request_timeout_s must be > 0, got {request_timeout_s!r}")
        self.weight_sender = weight_sender
        self.worker_url = worker_url.rstrip("/")
        self._worker_root_url = service_root_url(self.worker_url)
        self.control_url = (control_url or self._worker_root_url).rstrip("/")
        self._request_timeout_s = float(request_timeout_s)

        self._pushed_once: bool = False
        self._version_offset: int = 0
        self._last_logical_version: int = 0
        self._last_wire_version: int = 0
        self.sync_history: List[HttpSyncStats] = []

    @property
    def committed_version(self) -> Optional[Tuple[int, int]]:
        """Most recently committed ``(logical_version, wire_version)`` pair, or ``None``."""
        if not self._pushed_once:
            return None
        return (self._last_logical_version, self._last_wire_version)

    def send_weights(self, hf_dict: Mapping[str, Any], *, version: int) -> HttpSyncStats:
        """Push ``hf_dict`` as logical ``version`` via the 5-step disaggregated sync protocol."""
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"version must be a non-negative int, got {version!r}")

        t_all = time.perf_counter()

        t0 = time.perf_counter()
        pause_resp = http_json(
            f"{self.control_url}/pause_generation",
            {},
            method="POST",
            timeout_s=self._request_timeout_s,
            strict_json=True,
        )
        pause_s = time.perf_counter() - t0
        # Check error payload before entering try so a rejected pause never triggers a spurious resume.
        _check_control_response("/pause_generation", pause_resp)

        commit_attempted = False
        wire_version = version
        try:
            landing_slot = _parse_int_not_bool(
                pause_resp.get("landing_slot"), field_name="/pause_generation landing_slot"
            )
            if landing_slot < 0:
                raise RuntimeError(
                    f"/pause_generation returned negative 'landing_slot': {landing_slot!r} ({pause_resp!r})"
                )

            raw_remote_ver = pause_resp.get("weight_version")
            remote_ver: Optional[int] = (
                None
                if raw_remote_ver is None
                else _parse_int_not_bool(raw_remote_ver, field_name="/pause_generation weight_version")
            )
            candidates = [version + self._version_offset]
            if self._pushed_once:
                candidates.append(self._last_wire_version + 1)
            if remote_ver is not None:
                candidates.append(remote_ver + 1)
            wire_version = max(candidates)
            pending_offset = wire_version - version

            transfer_stats = self.weight_sender.send_weights(hf_dict, dst_slot=landing_slot)

            t0 = time.perf_counter()
            commit_attempted = True
            commit_resp = http_json(
                f"{self.control_url}/commit_weights",
                {"slot": landing_slot, "weight_version": wire_version},
                method="POST",
                timeout_s=self._request_timeout_s,
            )
            _check_control_response("/commit_weights", commit_resp)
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
            _check_control_response("/flush_cache", flush_resp)
            flush_s = time.perf_counter() - t0
        except BaseException:
            if not commit_attempted:
                try:
                    http_json(
                        f"{self.control_url}/resume_generation",
                        {},
                        method="POST",
                        timeout_s=min(_RECOVERY_RESUME_TIMEOUT_S, self._request_timeout_s),
                    )
                except BaseException as resume_exc:  # noqa: BLE001
                    logger.warning(
                        "Best-effort /resume_generation after failed weight sync also failed: %s", resume_exc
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
        resume_resp = http_json(
            f"{self.control_url}/resume_generation",
            {},
            method="POST",
            timeout_s=self._request_timeout_s,
        )
        _check_control_response("/resume_generation", resume_resp)
        resume_s = time.perf_counter() - t0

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
    ) -> None:
        if weight_sync is not None and weight_sender is not None:
            raise ValueError("Pass either weight_sync or weight_sender, not both")
        if weight_sync is not None and control_url is not None:
            raise ValueError(
                "Pass control_url directly on weight_sync rather than on HttpRolloutClient when weight_sync is supplied"
            )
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

        self.worker_url = worker_url.rstrip("/")
        self.protocol = resolve_protocol(self.worker_url, protocol)
        self.model_name = model_name

        if weight_sync is None:
            resolved_control_url = (control_url or service_root_url(self.worker_url)).rstrip("/")
            if weight_sender is not None:
                weight_sync = DisaggregatedHttpWeightSync(
                    weight_sender=weight_sender,
                    worker_url=self.worker_url,
                    control_url=resolved_control_url,
                    request_timeout_s=float(request_timeout_s),
                )
            self.control_url: Optional[str] = resolved_control_url
        else:
            self.control_url = getattr(weight_sync, "control_url", None)

        self.weight_sync: Optional[WeightSyncClient] = weight_sync
        self.weight_sender: Optional[DisaggregatedWeightSender] = (
            weight_sender if weight_sender is not None else getattr(weight_sync, "weight_sender", None)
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
        self.sync_history: List[Any] = []

    def _sampling_params(self) -> Dict[str, Any]:
        return {
            "max_new_tokens": self._max_completion_length,
            "temperature": self._temperature,
            "top_k": self._top_k,
            "top_p": self._top_p,
            "n": 1,
        }

    def _generate_one(self, prompt_ids: List[int]) -> Tuple[List[int], List[float], int, Optional[List[float]]]:
        return generate_tokens_with_mask(
            self.worker_url,
            prompt_ids,
            self._sampling_params(),
            protocol=self.protocol,
            model_name=self.model_name,
            timeout_s=self._request_timeout_s,
        )

    def remote_generate(
        self, prompts: List[List[int]]
    ) -> Tuple[List[List[int]], List[List[float]], int, Optional[List[List[float]]]]:
        """Generate ``num_generations`` completions per prompt and return ``(completions, logprobs, version, loss_mask)``."""
        repeated_prompts = repeat_interleave([list(p) for p in prompts], self._num_generations)
        total = len(repeated_prompts)
        if total == 0:
            return [], [], self._last_logical_version, None

        pool = ThreadPoolExecutor(max_workers=min(total, self._max_workers))
        futures = [pool.submit(self._generate_one, p) for p in repeated_prompts]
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

    def _sync_committed_version_from_transport(self) -> None:
        committed = getattr(self.weight_sync, "committed_version", None)
        if committed is None:
            return
        logical_v, wire_v = committed
        self._last_logical_version = logical_v
        self._last_wire_version = wire_v
        self._version_offset = wire_v - logical_v
        self._pushed_once = True

    def send_weights(self, hf_dict: Mapping[str, Any], *, version: int) -> Any:
        """Delegate weight push for logical ``version`` to :attr:`weight_sync`."""
        if self.weight_sync is None:
            raise RuntimeError("HttpRolloutClient has no weight_sync configured for send_weights()")
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"version must be a non-negative int, got {version!r}")

        try:
            result = self.weight_sync.send_weights(hf_dict, version=version)
        except BaseException:
            self._sync_committed_version_from_transport()
            raise

        wire_version = _extract_wire_version(result)
        self._version_offset = wire_version - version
        self._last_logical_version = version
        self._last_wire_version = wire_version
        self._pushed_once = True
        self.sync_history.append(result)
        return result

    def shutdown(self) -> None:
        if self.weight_sync is not None:
            self.weight_sync.close()

    def close(self) -> None:
        self.shutdown()
