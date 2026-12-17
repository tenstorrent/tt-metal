# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Disaggregated HTTP :class:`RolloutBatchSource` for GRPO training.

Weight sync pushes trainer DRAM weights directly to rollout DRAM via
:class:`KvmWeightSender`, bracketed by rollout control endpoints:
  1. ``POST {control_url}/pause_generation`` -> returns ``landing_slot``
     (and optionally PD ``targets`` / the worker's current ``weight_version``)
  2. ``POST {kvm_url}/migrate`` (``src_slot=0 -> dst_slot=landing_slot``,
     or concurrent multi-target fan-out when ``targets`` is present)
  3. ``POST {control_url}/commit_weights`` (``{"slot": landing_slot, "weight_version": v}``)
  4. ``POST {worker_url}/flush_cache`` (or ``control_url`` when ``control_url != worker_url``)
  5. ``POST {control_url}/resume_generation``

If steps 2–4 fail after ``pause_generation`` succeeds, a best-effort
``POST {control_url}/resume_generation`` is sent before re-raising so the
rollout worker is not left paused (a PD coordinator refuses to resume after a
partial commit so mixed-version weights are never served).
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ttml.common.utils import repeat_interleave

from ..grpo_ttml_model import weights_ref_hf_dict
from ..grpo_trainer import RolloutBatch
from ..rollout_batch_source import (
    RolloutBatchSource,
    ScoredRolloutBatch,
    pad_logprobs,
    pad_loss_mask,
    score_rollout,
    validate_rollout_batch,
)
from .frontend_client import generate_tokens
from .http_client import http_json, wait_for_http_health
from .kvm_weight_bridge import KvmWeightSender, WeightTransferStats

logger = logging.getLogger(__name__)


@dataclass
class DGenSyncStats:
    """Breakdown of one disaggregated weight sync."""

    version: int
    dst_slot: int
    pause_s: float
    transfer: WeightTransferStats
    commit_s: float
    flush_s: float
    resume_s: float
    total_s: float


def wait_for_worker_ready(worker_url: str, *, timeout_s: float = 180.0, poll_interval_s: float = 0.25) -> None:
    """Poll ``GET {worker_url}/health`` until HTTP 200."""
    wait_for_http_health(
        worker_url,
        service_name="Rollout worker",
        timeout_s=timeout_s,
        poll_interval_s=poll_interval_s,
    )


def generate_one_sequence(
    worker_url: str,
    prompt_ids: List[int],
    *,
    max_completion_length: int,
    temperature: float,
    top_k: int,
    top_p: float,
    timeout_s: float,
    frontend_kind: str = "sglang",
    frontend_model: Optional[str] = None,
) -> Tuple[List[int], List[float], int]:
    """Send a single-sequence generation request via SGLang or Dynamo and return ``(ids, logprobs, weight_version)``."""
    return generate_tokens(
        worker_url,
        prompt_ids,
        {
            "max_new_tokens": int(max_completion_length),
            "temperature": float(temperature),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "n": 1,
        },
        frontend_kind=frontend_kind,
        frontend_model=frontend_model,
        timeout_s=timeout_s,
    )


class DGenRolloutBatchSource(RolloutBatchSource):
    """Synchronous HTTP :class:`RolloutBatchSource` for disaggregated GRPO rollouts."""

    def __init__(
        self,
        *,
        worker_url: str,
        weight_sender: KvmWeightSender,
        prompts: List[List[int]],
        extra_columns: Dict[str, list],
        batch_prompts: int,
        tokenizer: Any,
        reward_funcs: List[Callable[..., List[float]]],
        num_generations: int,
        max_completion_length: int,
        temperature: float = 1.0,
        top_k: int = 32,
        top_p: float = 1.0,
        weight_sync_every: int = 1,
        request_timeout_s: float = 600.0,
        control_url: Optional[str] = None,
        agent_orchestrator_url: Optional[str] = None,
        env_id: str = "calc",
        max_turns: int = 4,
        frontend_kind: str = "sglang",
        frontend_model: Optional[str] = None,
    ) -> None:
        self.worker_url = worker_url.rstrip("/")
        self.control_url = (control_url or worker_url).rstrip("/")
        self.agent_orchestrator_url = agent_orchestrator_url.rstrip("/") if agent_orchestrator_url else None
        self._env_id = str(env_id)
        self._max_turns = int(max_turns)
        self._frontend_kind = str(frontend_kind)
        self._frontend_model = frontend_model
        self.weight_sender = weight_sender
        self._prompts = prompts
        self._extra_columns = extra_columns
        self._batch_prompts = int(batch_prompts)
        self._tokenizer = tokenizer
        self._reward_funcs = reward_funcs
        self._num_generations = int(num_generations)
        self._max_completion_length = int(max_completion_length)
        self._temperature = float(temperature)
        self._top_k = int(top_k)
        self._top_p = float(top_p)
        self._weight_sync_every = int(weight_sync_every)
        self._request_timeout_s = float(request_timeout_s)
        self._weight_version: int = 0
        self._pushed_once: bool = False
        self._next_batch_idx: int = 0
        self.sync_history: List[DGenSyncStats] = []

    def get_state_dict(self) -> Dict[str, Any]:
        return {
            "next_batch_idx": int(self._next_batch_idx),
            "weight_version": int(self._weight_version),
        }

    def set_state_dict(self, state: Dict[str, Any]) -> None:
        idx = int(state["next_batch_idx"])
        total_batches = len(self._prompts) // self._batch_prompts
        if not (0 <= idx <= total_batches):
            raise ValueError(f"DGenRolloutBatchSource: next_batch_idx {idx} out of range [0, {total_batches}]")
        self._next_batch_idx = idx
        self._weight_version = int(state.get("weight_version", 0))
        # Always push restored weights to a fresh remote rollout worker on resume.
        self._pushed_once = False

    def _generate_one(self, prompt_ids: List[int]) -> Tuple[List[int], List[float], int, Optional[List[float]]]:
        if self.agent_orchestrator_url is not None:
            payload = {
                "input_ids": [int(t) for t in prompt_ids],
                "sampling_params": {
                    "max_new_tokens": self._max_completion_length,
                    "temperature": self._temperature,
                    "top_k": self._top_k,
                    "top_p": self._top_p,
                    "n": 1,
                },
                "env_id": self._env_id,
                "max_turns": self._max_turns,
                "max_completion_length": self._max_completion_length,
            }
            resp = http_json(
                f"{self.agent_orchestrator_url}/v1/rollout/episode",
                payload,
                method="POST",
                timeout_s=self._request_timeout_s,
            )
            output_ids = [int(t) for t in resp.get("output_ids", [])]
            logprobs = [float(x) for x in resp.get("logprobs", [])]
            loss_mask = [float(x) for x in resp.get("loss_mask", [1.0] * len(output_ids))]
            if len(logprobs) != len(output_ids) or len(loss_mask) != len(output_ids):
                raise RuntimeError(
                    f"/v1/rollout/episode length mismatch: ids={len(output_ids)}, lps={len(logprobs)}, mask={len(loss_mask)}"
                )
            raw_ver = resp.get("weight_version")
            if raw_ver is None:
                raise RuntimeError(f"/v1/rollout/episode response missing weight_version: {resp}")
            return output_ids, logprobs, int(raw_ver), loss_mask

        output_ids, logprobs, wver = generate_one_sequence(
            self.worker_url,
            prompt_ids,
            max_completion_length=self._max_completion_length,
            temperature=self._temperature,
            top_k=self._top_k,
            top_p=self._top_p,
            timeout_s=self._request_timeout_s,
            frontend_kind=self._frontend_kind,
            frontend_model=self._frontend_model,
        )
        return output_ids, logprobs, wver, None

    def _generate_batch(self, prompts: List[List[int]]) -> RolloutBatch:
        repeated_prompts = repeat_interleave([list(p) for p in prompts], self._num_generations)
        total = len(repeated_prompts)
        with ThreadPoolExecutor(max_workers=total) as pool:
            futures = [pool.submit(self._generate_one, p) for p in repeated_prompts]
            results = [f.result() for f in futures]

        completions = [r[0] for r in results]
        token_logprobs = [r[1] for r in results]
        versions = [r[2] for r in results]
        masks = [r[3] for r in results]
        padded_lps = pad_logprobs(completions, token_logprobs, self._max_completion_length)
        padded_mask = (
            pad_loss_mask(completions, [m for m in masks if m is not None], self._max_completion_length)
            if any(m is not None for m in masks)
            else None
        )
        return RolloutBatch(
            prompts=repeated_prompts,
            completions=completions,
            logprobs=padded_lps,
            weight_version=min(versions),
            loss_mask=padded_mask,
        )

    def __iter__(self) -> Iterator[ScoredRolloutBatch]:
        n = self._batch_prompts
        total_batches = len(self._prompts) // n
        for batch_idx in range(self._next_batch_idx, total_batches):
            start = batch_idx * n
            prompts = [list(p) for p in self._prompts[start : start + n]]
            extra = {k: list(col[start : start + n]) for k, col in self._extra_columns.items()}
            t0 = time.perf_counter()
            rollout = self._generate_batch(prompts)
            generation_time_s = time.perf_counter() - t0
            validate_rollout_batch(
                rollout,
                num_prompts=len(prompts),
                num_generations=self._num_generations,
                max_completion_length=self._max_completion_length,
            )
            self._next_batch_idx = batch_idx + 1
            yield score_rollout(
                rollout,
                prompts,
                extra,
                tokenizer=self._tokenizer,
                reward_funcs=self._reward_funcs,
                num_generations=self._num_generations,
                generation_time_s=generation_time_s,
            )

    def update_weights(self, model: Any, step: int) -> float:
        if self._pushed_once and (step % self._weight_sync_every != 0):
            return 0.0

        t_all = time.perf_counter()

        t0 = time.perf_counter()
        if self.agent_orchestrator_url is not None:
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
        )
        landing_slot = int(pause_resp["landing_slot"])
        raw_targets = pause_resp.get("targets")
        targets: Optional[List[Tuple[Optional[str], int]]] = (
            [(t.get("kvm_id"), int(t["landing_slot"])) for t in raw_targets]
            if isinstance(raw_targets, list) and raw_targets
            else None
        )
        pause_s = time.perf_counter() - t0

        if not self._pushed_once:
            remote_ver = pause_resp.get("weight_version")
            next_version = max(int(step), int(remote_ver) + 1) if remote_ver is not None else int(step)
        else:
            next_version = self._weight_version + 1

        flush_base = self.control_url if (targets is not None or self._frontend_kind == "dynamo") else self.worker_url
        try:
            weights = weights_ref_hf_dict(model)
            if targets is not None and len(targets) > 1:
                transfer_stats = self.weight_sender.send_weights_multi(weights, targets)
            else:
                transfer_stats = self.weight_sender.send_weights(weights, dst_slot=landing_slot)

            t0 = time.perf_counter()
            http_json(
                f"{self.control_url}/commit_weights",
                {"slot": landing_slot, "weight_version": next_version},
                method="POST",
                timeout_s=self._request_timeout_s,
            )
            commit_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            http_json(
                f"{flush_base}/flush_cache",
                {},
                method="POST",
                timeout_s=self._request_timeout_s,
            )
            flush_s = time.perf_counter() - t0
        except Exception:
            try:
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
            except Exception as resume_exc:  # noqa: BLE001
                logger.warning("Best-effort /resume_generation after failed weight sync also failed: %s", resume_exc)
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

        total_s = time.perf_counter() - t_all
        self._weight_version = next_version
        self._pushed_once = True
        stats = DGenSyncStats(
            version=next_version,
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
            "[dgen_sync] v=%d slot=%d bytes=%.2f MiB copy=%.3fs migrate=%.3fs (%.2f GB/s) commit=%.3fs total=%.3fs",
            next_version,
            landing_slot,
            transfer_stats.total_bytes / (1024 * 1024),
            transfer_stats.pad_copy_s,
            transfer_stats.migrate_rpc_s,
            transfer_stats.rpc_gbps,
            commit_s,
            total_s,
        )
        return total_s

    def close(self) -> None:
        if self.weight_sender is not None:
            self.weight_sender.close()
