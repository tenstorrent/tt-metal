# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Thin HTTP rollout client compatible with :class:`SyncRemoteRolloutBatchSource`.

Plugs directly into :class:`SyncRemoteRolloutBatchSource` and
:func:`~ttml.trainers.grpo_trainer.grpo_ttml_model.push_weights` without
duplicating batching, cadence, validation, or transient-slice cleanup logic.

Weight sync pushes trainer DRAM weights directly to rollout DRAM via
:class:`DisaggregatedWeightSender`, bracketed by rollout control endpoints:
  1. ``POST {control_url}/pause_generation`` -> returns ``landing_slot``
     (and optionally the worker's current ``weight_version``)
  2. ``POST {transfer_url}/migrate`` (``src_slot=0 -> dst_slot=landing_slot``)
  3. ``POST {control_url}/commit_weights`` (``{"slot": landing_slot, "weight_version": wire_v}``)
  4. ``POST {worker_url}/flush_cache``
  5. ``POST {control_url}/resume_generation``

Error recovery:
  - If a failure (including ``KeyboardInterrupt``) occurs after
    ``/pause_generation`` succeeds and **before** ``/commit_weights`` succeeds,
    a best-effort ``POST {control_url}/resume_generation`` with a short bounded
    timeout is issued before re-raising so the worker is not left paused.
  - If ``/flush_cache`` fails **after** ``/commit_weights`` already succeeded,
    ``/resume_generation`` is intentionally **not** called (leaving the worker
    paused rather than serving new weights against a stale KV cache).
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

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


class HttpRolloutClient:
    """Synchronous HTTP rollout client for :class:`SyncRemoteRolloutBatchSource`.

    Implements ``remote_generate(prompts)``, ``send_weights(hf_dict, version=...)``,
    and ``shutdown()`` matching the contract expected by
    :class:`SyncRemoteRolloutBatchSource` and :func:`push_weights`.

    Maintains an internal ``_version_offset`` so a trainer restarting at
    logical ``version=0`` against a warm rollout worker (which already committed
    some higher ``remote_ver``) monotonically advances wire versions while
    reporting exact logical trainer versions back to ``GRPOTrainer``.
    """

    def __init__(
        self,
        *,
        worker_url: str,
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
        agent_orchestrator_url: Optional[str] = None,
        env_id: Optional[str] = None,
        max_turns: int = 4,
        max_workers: int = 32,
    ) -> None:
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
        self._worker_root_url = service_root_url(self.worker_url)
        self.control_url = (control_url or self._worker_root_url).rstrip("/")
        self.agent_orchestrator_url = agent_orchestrator_url.rstrip("/") if agent_orchestrator_url else None
        self._env_id = str(env_id) if env_id is not None else None
        self._max_turns = int(max_turns)
        self.protocol = resolve_protocol(self.worker_url, protocol)
        self.model_name = model_name
        self.weight_sender: Optional[DisaggregatedWeightSender] = weight_sender
        self._num_generations = num_generations
        self._max_completion_length = max_completion_length
        self._temperature = float(temperature)
        self._top_k = int(top_k)
        self._top_p = float(top_p)
        self._request_timeout_s = float(request_timeout_s)
        self._max_workers = max_workers

        self._pushed_once: bool = False
        self._pd_mode: bool = False
        self._version_offset: int = 0
        self._last_logical_version: int = 0
        self._last_wire_version: int = 0
        self.sync_history: List[HttpSyncStats] = []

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
    ) -> Tuple[List[int], List[float], int, Optional[List[float]]]:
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
            return output_ids, logprobs, raw_ver, loss_mask

        return generate_tokens_with_mask(
            self.worker_url,
            prompt_ids,
            self._sampling_params(),
            protocol=self.protocol,
            model_name=self.model_name,
            timeout_s=self._request_timeout_s,
        )

    def remote_generate(
        self, prompts: List[List[int]], *, check_version_match: bool = True, daemon_threads: bool = False
    ) -> Tuple[List[List[int]], List[List[float]], int, Optional[List[List[float]]]]:
        """Generate ``num_generations`` completions per prompt and return ``(completions, logprobs, version, loss_mask)``.

        When ``check_version_match`` is ``True`` (sync mode), all sequences in
        the batch must report the same logical version matching the last pushed
        version. When ``False`` (async mode, where a background commit can land
        between concurrent requests), returns ``min(logical_versions)`` as a
        conservative staleness bound while still requiring every response to
        carry a valid integer ``weight_version``.

        When ``daemon_threads`` is ``True`` (used by async rollout producers),
        generation requests run on daemon ``threading.Thread`` instances bounded
        by ``max_workers`` rather than ``ThreadPoolExecutor`` so interpreter exit
        never hangs waiting on an in-flight request against a paused worker.
        """
        repeated_prompts = repeat_interleave([list(p) for p in prompts], self._num_generations)
        total = len(repeated_prompts)
        if total == 0:
            return [], [], self._last_logical_version, ([] if self.agent_orchestrator_url is not None else None)

        max_workers = min(total, self._max_workers)
        if daemon_threads:
            sem = threading.Semaphore(max_workers)
            results_buf: List[Optional[Tuple[List[int], List[float], int, Optional[List[float]]]]] = [None] * total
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

    def extract_weights(self, model: Any) -> Any:
        """Extract policy weights via ``weight_sender.extract_weights`` when defined, else ``weights_ref_hf_dict``."""
        extract_fn = getattr(self.weight_sender, "extract_weights", None) if self.weight_sender is not None else None
        if extract_fn is not None:
            return extract_fn(model)
        from ..grpo_ttml_model import weights_ref_hf_dict

        return weights_ref_hf_dict(model)

    @property
    def is_pd_mode(self) -> bool:
        """True once ``/pause_generation`` has reported multi-worker PD ``targets``."""
        return self._pd_mode

    @staticmethod
    def _parse_pd_targets(resp: Mapping[str, Any]) -> Optional[List[Tuple[str, int]]]:
        raw_targets = resp.get("targets")
        if raw_targets is None:
            return None
        if not isinstance(raw_targets, list) or not raw_targets:
            raise RuntimeError(f"PD control response has invalid 'targets': {resp!r}")
        parsed: List[Tuple[str, int]] = []
        for idx, item in enumerate(raw_targets):
            if not isinstance(item, Mapping):
                raise RuntimeError(f"PD control target[{idx}] is not a mapping: {item!r}")
            rid = item.get("receiver_id") or item.get("kvm_id")
            slot = item.get("landing_slot")
            if not isinstance(rid, str) or not rid or isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
                raise RuntimeError(f"PD control target[{idx}] invalid: {item!r}")
            parsed.append((rid, int(slot)))
        return parsed

    def _query_pd_targets(self) -> List[Tuple[str, int]]:
        """Query ``GET {control_url}/landing_slot`` for multi-worker PD landing targets (fail-fast)."""
        resp = http_json(
            f"{self.control_url}/landing_slot",
            method="GET",
            timeout_s=self._request_timeout_s,
            strict_json=True,
        )
        targets = self._parse_pd_targets(resp)
        if targets is None:
            raise RuntimeError(f"{self.control_url}/landing_slot response missing 'targets': {resp!r}")
        return targets

    def _pause_commit_flush_resume(
        self,
        *,
        version: int,
        dst_slot: Optional[int] = None,
        pre_commit_fn: Optional[Callable[[int, Optional[List[Tuple[str, int]]]], Any]] = None,
    ) -> Tuple[int, int, float, float, float, float, Any]:
        """Run ``pause_generation -> [pre_commit_fn] -> commit_weights -> flush_cache -> resume_generation``.

        Shared by sync :meth:`send_weights` and async overlapped publishing so
        version-offset tracking, bounded pre-commit resume recovery, and
        post-commit ``/flush_cache`` no-resume safety exist in one place.
        """
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"version must be a non-negative int, got {version!r}")

        t0 = time.perf_counter()
        episodes_paused = False
        generation_paused = False
        live_dram_write_started = False
        commit_attempted = False
        pre_commit_result: Any = None
        landing_slot = 0
        wire_version = version
        pause_s = 0.0
        commit_s = 0.0
        flush_s = 0.0
        try:
            if self.agent_orchestrator_url is not None:
                http_json(
                    f"{self.agent_orchestrator_url}/pause_episodes",
                    {},
                    method="POST",
                    timeout_s=self._request_timeout_s,
                )
                episodes_paused = True
            pause_resp = http_json(
                f"{self.control_url}/pause_generation",
                {},
                method="POST",
                timeout_s=self._request_timeout_s,
                strict_json=True,
            )
            generation_paused = True
            pause_s = time.perf_counter() - t0

            pd_targets = self._parse_pd_targets(pause_resp)
            if pd_targets is not None:
                self._pd_mode = True
            if dst_slot is None:
                raw_slot = pause_resp.get("landing_slot")
                if raw_slot is None and pd_targets is not None:
                    landing_slot = pd_targets[0][1]
                elif isinstance(raw_slot, bool) or raw_slot is None:
                    raise RuntimeError(f"/pause_generation response missing integer 'landing_slot': {pause_resp!r}")
                else:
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
                if bool(getattr(self.weight_sender, "requires_pause_before_migrate", False)):
                    live_dram_write_started = True
                pre_commit_result = pre_commit_fn(landing_slot, pd_targets)

            t0 = time.perf_counter()
            commit_attempted = True
            http_json(
                f"{self.control_url}/commit_weights",
                {"slot": landing_slot, "weight_version": wire_version},
                method="POST",
                timeout_s=self._request_timeout_s,
            )
            commit_s = time.perf_counter() - t0

            # Record committed version immediately so post-commit failures never reuse wire_version.
            self._version_offset = pending_offset
            self._last_logical_version = version
            self._last_wire_version = wire_version
            self._pushed_once = True

            t0 = time.perf_counter()
            flush_base = (
                self.control_url if (pd_targets is not None or self.protocol == "openai") else self._worker_root_url
            )
            flush_resp = http_json(
                f"{flush_base}/flush_cache",
                {},
                method="POST",
                timeout_s=self._request_timeout_s,
            )
            if flush_resp.get("status") == "error" or flush_resp.get("ok") is False:
                raise RuntimeError(f"/flush_cache reported failure: {flush_resp!r}")
            flush_s = time.perf_counter() - t0
        except BaseException:
            if not commit_attempted and not live_dram_write_started:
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
                    "Weight version %d (wire=%d) failed after live DRAM write or commit started; "
                    "leaving rollout worker paused to avoid serving torn weights or stale KV cache.",
                    version,
                    wire_version,
                )
            raise

        resume_errors: List[BaseException] = []
        t0 = time.perf_counter()
        try:
            http_json(
                f"{self.control_url}/resume_generation",
                {},
                method="POST",
                timeout_s=self._request_timeout_s,
            )
        except BaseException as exc:
            resume_errors.append(exc)
        if episodes_paused and self.agent_orchestrator_url is not None:
            try:
                http_json(
                    f"{self.agent_orchestrator_url}/resume_episodes",
                    {},
                    method="POST",
                    timeout_s=self._request_timeout_s,
                )
            except BaseException as exc:
                resume_errors.append(exc)
        resume_s = time.perf_counter() - t0
        if resume_errors:
            raise resume_errors[0]
        return landing_slot, wire_version, pause_s, commit_s, flush_s, resume_s, pre_commit_result

    def send_weights(self, hf_dict: Mapping[str, Any], *, version: int) -> HttpSyncStats:
        """Push ``hf_dict`` as logical ``version`` via the 5-step disaggregated sync protocol."""
        if self.weight_sender is None:
            raise RuntimeError("HttpRolloutClient has no weight_sender configured for send_weights()")

        def _do_transfer(slot: int, pd_targets: Optional[List[Tuple[str, int]]]) -> WeightTransferStats:
            assert self.weight_sender is not None
            if pd_targets is not None and hasattr(self.weight_sender, "send_weights_multi"):
                return self.weight_sender.send_weights_multi(hf_dict, pd_targets)
            return self.weight_sender.send_weights(hf_dict, dst_slot=slot)

        t_all = time.perf_counter()
        (
            landing_slot,
            wire_version,
            pause_s,
            commit_s,
            flush_s,
            resume_s,
            transfer_stats,
        ) = self._pause_commit_flush_resume(
            version=version,
            dst_slot=None,
            pre_commit_fn=_do_transfer,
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

    def shutdown(self) -> None:
        if self.weight_sender is not None:
            self.weight_sender.close()

    def close(self) -> None:
        self.shutdown()
