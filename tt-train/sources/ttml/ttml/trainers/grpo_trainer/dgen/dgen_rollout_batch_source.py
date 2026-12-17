# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""SGLang-HTTP + ``kv_manager`` :class:`RolloutBatchSource` for GRPO training.

Zero MPI:
  - Weight sync pushes trainer DRAM weights directly to rollout DRAM via
    :class:`KvmWeightSender` (``kv_manager`` ``POST /migrate`` over DRISC +
    Mooncake), bracketed by rollout control endpoints:
      1. ``POST {worker_url}/pause_generation`` -> returns ``landing_slot``
      2. ``POST {kvm_url}/migrate`` (``src_slot=0 -> dst_slot=landing_slot``)
      3. ``POST {worker_url}/commit_weights`` (``{"slot": landing_slot, "weight_version": v}``)
      4. ``POST {worker_url}/flush_cache``
      5. ``POST {worker_url}/resume_generation``
  - Trajectory collection fans out ``num_prompts * num_generations`` concurrent
    SGLang ``POST {worker_url}/generate`` requests with ``return_logprob=true``
    and ``stream=false``, collecting ``output_ids`` + scalar
    ``meta_info.output_token_logprobs`` + ``meta_info.weight_version``.

The exact same client works unchanged against BOTH:
  - Cut 0 (Step 2): thin Python SGLang-HTTP worker (:mod:`.ttt_dgen_worker`)
  - Full ``tt-d-gen`` (Step 3): C++ ``sglang_worker`` + ``BackendRuntime``
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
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
from .frontend_client import generate_tokens, resolve_frontend_kind
from .kvm_weight_bridge import KvmWeightSender, WeightTransferStats

logger = logging.getLogger(__name__)


@dataclass
class DGenSyncStats:
    """Detailed breakdown of one TT-D-Gen weight sync."""

    version: int
    dst_slot: int
    pause_s: float
    transfer: WeightTransferStats
    commit_s: float
    flush_s: float
    resume_s: float
    total_s: float


def _http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    *,
    method: str = "POST",
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else (b"{}" if method == "POST" else None)
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status < 200 or resp.status >= 300:
                raise RuntimeError(f"HTTP {resp.status} from {method} {url}: {raw}")
            if not raw.strip():
                return {}
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {"raw": raw.strip()}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {method} {url}: {body}") from exc


def wait_for_worker_ready(worker_url: str, *, timeout_s: float = 180.0, poll_interval_s: float = 0.25) -> None:
    base = worker_url.rstrip("/")
    deadline = time.monotonic() + timeout_s
    last_err: Optional[str] = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=5.0) as resp:
                if resp.status == 200:
                    return
                last_err = f"HTTP {resp.status}"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        time.sleep(poll_interval_s)
    raise TimeoutError(f"dgen worker at {base} not healthy after {timeout_s}s (last error: {last_err})")


class DGenRolloutBatchSource(RolloutBatchSource):
    """Zero-MPI synchronous :class:`RolloutBatchSource` using TT-D-Gen."""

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
        # In Step 3, SGLang HTTP (/generate, /flush_cache) is served by C++ sglang_worker
        # while weight commit control may live either on the same URL or a dedicated control_url.
        self.control_url = (control_url or worker_url).rstrip("/")
        self.agent_orchestrator_url = agent_orchestrator_url.rstrip("/") if agent_orchestrator_url else None
        self._env_id = str(env_id)
        self._max_turns = int(max_turns)
        self._frontend_kind = resolve_frontend_kind(self.worker_url, frontend_kind)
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
            resp = _http_json(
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
            wver = int(resp.get("weight_version", self._weight_version))
            return output_ids, logprobs, wver, loss_mask

        output_ids, logprobs, wver = generate_tokens(
            self.worker_url,
            prompt_ids,
            {
                "max_new_tokens": self._max_completion_length,
                "temperature": self._temperature,
                "top_k": self._top_k,
                "top_p": self._top_p,
                "n": 1,
            },
            frontend_kind=self._frontend_kind,
            frontend_model=self._frontend_model,
            timeout_s=self._request_timeout_s,
        )
        return output_ids, logprobs, (self._weight_version if wver is None else int(wver)), None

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
            weight_version=min(versions) if versions else self._weight_version,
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
        next_version = int(step) if not self._pushed_once else self._weight_version + 1

        # 1. Pause active episodes (if multi-turn) & pause generation on rollout worker
        t0 = time.perf_counter()
        if self.agent_orchestrator_url is not None:
            _http_json(
                f"{self.agent_orchestrator_url}/pause_episodes",
                {},
                method="POST",
                timeout_s=self._request_timeout_s,
            )
        pause_resp = _http_json(
            f"{self.control_url}/pause_generation",
            {},
            method="POST",
            timeout_s=self._request_timeout_s,
        )
        landing_slot = int(pause_resp["landing_slot"])
        pause_s = time.perf_counter() - t0

        # 2. Direct chip-to-chip DRAM weight migration via kv_manager (DRISC + Mooncake)
        weights = weights_ref_hf_dict(model)
        pd_targets = pause_resp.get("targets")
        if pd_targets:
            target_pairs = [(t.get("kvm_id"), int(t["landing_slot"])) for t in pd_targets]
            transfer_stats = self.weight_sender.send_weights_multi(weights, target_pairs)
        else:
            transfer_stats = self.weight_sender.send_weights(weights, dst_slot=landing_slot)

        # 3. Commit landed weights on rollout worker (on-device update_weights + slot swap)
        t0 = time.perf_counter()
        _http_json(
            f"{self.control_url}/commit_weights",
            {"slot": landing_slot, "weight_version": next_version},
            method="POST",
            timeout_s=self._request_timeout_s,
        )
        commit_s = time.perf_counter() - t0

        # 4. Flush prefix cache (on control_url for PD/Dynamo coordinator, else SGLang worker_url)
        t0 = time.perf_counter()
        flush_base = self.control_url if (pd_targets or self._frontend_kind == "dynamo") else self.worker_url
        _http_json(
            f"{flush_base}/flush_cache",
            {},
            method="POST",
            timeout_s=self._request_timeout_s,
        )
        flush_s = time.perf_counter() - t0

        # 5. Resume generation & episode admission
        t0 = time.perf_counter()
        _http_json(
            f"{self.control_url}/resume_generation",
            {},
            method="POST",
            timeout_s=self._request_timeout_s,
        )
        if self.agent_orchestrator_url is not None:
            _http_json(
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
            "[dgen_sync] v=%d slot=%d bytes=%.2f MiB copy=%.3fs kvm_migrate=%.3fs (%.2f GB/s) commit=%.3fs total=%.3fs",
            next_version,
            landing_slot,
            transfer_stats.total_bytes / (1024 * 1024),
            transfer_stats.pad_copy_s,
            transfer_stats.migrate_rpc_s,
            transfer_stats.wire_gbps,
            commit_s,
            total_s,
        )
        return total_s

    def close(self) -> None:
        pass
