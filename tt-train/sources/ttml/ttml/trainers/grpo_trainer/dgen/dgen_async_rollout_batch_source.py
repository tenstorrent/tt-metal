# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Asynchronous HTTP :class:`RolloutBatchSource` with overlapped weight streaming.

Overlaps rollout generation and disaggregated DRAM weight migration with trainer
forward/backward:

1. **Credit-gated rollout producer thread**: generates and scores batches against
   ``worker_url`` (SGLang ``/generate``, Dynamo ``/v1/completions``, or multi-turn
   agent orchestrator) into a bounded ``queue.Queue``. A semaphore of size
   ``rollout_queue_capacity`` gates batch generation so the producer only starts a
   batch when queue capacity is available.
2. **Overlapped weight sync**:
   - Single-worker mode migrates into receiver ``slot 0`` while the worker serves
     from its model weight buffers.
   - Disaggregated PD mode queries ``GET {control_url}/landing_slot`` for the PD
     member target list and fans out concurrently via ``migrate_packed_multi()``.
     Errors from ``/landing_slot`` fail fast (never silently falling back to
     ``/health`` without targets).
   - Micro-pause swap runs ``pause_generation -> commit_weights -> flush_cache ->
     resume_generation`` with ``resume_generation`` attempted in a ``finally``
     block (a PD coordinator refuses to resume after a partial commit so mixed
     weights are never served).
3. **Staleness gating**: mirrors :class:`AsyncRemoteRolloutBatchSource` —
   drops queued batches with ``step - batch.weight_version > max_staleness``
   and reports ``rollouts_dropped``.
"""

from __future__ import annotations

import logging
import queue
import threading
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
from .dgen_rollout_batch_source import DGenSyncStats, generate_one_sequence
from .http_client import http_json
from .kvm_weight_bridge import KvmWeightSender

logger = logging.getLogger(__name__)

_POLL_INTERVAL_S = 0.25


@dataclass
class DGenAsyncSyncStats(DGenSyncStats):
    """Sync stats distinguishing trainer-blocking time from overlapped background transfer."""

    prev_join_s: float = 0.0
    trainer_block_s: float = 0.0
    overlapped: bool = True


class DGenAsyncRolloutBatchSource(RolloutBatchSource):
    """Asynchronous HTTP :class:`RolloutBatchSource` with overlapped DRAM weight streaming."""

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
        max_staleness: int,
        temperature: float = 1.0,
        top_k: int = 32,
        top_p: float = 1.0,
        weight_sync_every: int = 1,
        rollout_queue_capacity: int = 2,
        request_timeout_s: float = 600.0,
        control_url: Optional[str] = None,
        agent_orchestrator_url: Optional[str] = None,
        env_id: str = "calc",
        max_turns: int = 4,
        frontend_kind: str = "sglang",
        frontend_model: Optional[str] = None,
    ) -> None:
        if rollout_queue_capacity < 1:
            raise ValueError(f"rollout_queue_capacity must be >= 1, got {rollout_queue_capacity}")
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
        self._num_batches = len(prompts) // self._batch_prompts
        self._tokenizer = tokenizer
        self._reward_funcs = reward_funcs
        self._num_generations = int(num_generations)
        self._max_completion_length = int(max_completion_length)
        self._temperature = float(temperature)
        self._top_k = int(top_k)
        self._top_p = float(top_p)
        self._weight_sync_every = int(weight_sync_every)
        self._max_staleness = int(max_staleness)
        self._request_timeout_s = float(request_timeout_s)

        self._step: int = 0
        self._batches_left: int = self._num_batches
        self._prompt_cursor: int = 0
        self._pushed_version: Optional[int] = None
        self._pd_mode: bool = False
        self._queue: "queue.Queue[Optional[ScoredRolloutBatch]]" = queue.Queue(maxsize=int(rollout_queue_capacity))
        self._slots = threading.Semaphore(int(rollout_queue_capacity))
        self._stop_event = threading.Event()
        self._producer_thread: Optional[threading.Thread] = None
        self._producer_error: Optional[BaseException] = None

        self._sync_lock = threading.Lock()
        self._sync_thread: Optional[threading.Thread] = None
        self._sync_error: Optional[BaseException] = None
        self.sync_history: List[DGenAsyncSyncStats] = []
        self._closed = False

    def get_state_dict(self) -> Dict[str, Any]:
        return {
            "batches_left": int(self._batches_left),
            "prompt_cursor": int(self._prompt_cursor),
            "step": int(self._step),
        }

    def set_state_dict(self, state: Dict[str, Any]) -> None:
        batches_left = int(state["batches_left"])
        if not (0 <= batches_left <= self._num_batches):
            raise ValueError(
                f"DGenAsyncRolloutBatchSource: batches_left {batches_left} out of range [0, {self._num_batches}]"
            )
        self._batches_left = batches_left
        self._prompt_cursor = int(state.get("prompt_cursor", 0))
        self._step = int(state.get("step", 0))
        # Always push restored weights to a fresh remote rollout worker on resume.
        self._pushed_version = None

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

    def _generate_batch(self, prompts: List[List[int]], extra: Dict[str, list]) -> RolloutBatch:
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

    def _start_producer_if_needed(self) -> None:
        if self._producer_thread is not None or self._stop_event.is_set():
            return
        self._producer_thread = threading.Thread(
            target=self._produce_loop, name="dgen-async-rollout-producer", daemon=True
        )
        self._producer_thread.start()

    def _produce_loop(self) -> None:
        n = self._batch_prompts
        num_prompts = len(self._prompts)
        if num_prompts == 0 or n <= 0:
            self._queue.put(None)
            return
        cursor = int(self._prompt_cursor) % num_prompts
        try:
            while not self._stop_event.is_set():
                if not self._slots.acquire(timeout=_POLL_INTERVAL_S):
                    continue
                if self._stop_event.is_set():
                    self._slots.release()
                    break

                start = cursor
                cursor = (cursor + n) % num_prompts
                if start + n > num_prompts:
                    start = 0
                    cursor = n % num_prompts
                self._prompt_cursor = cursor
                prompts = [list(p) for p in self._prompts[start : start + n]]
                extra = {k: list(col[start : start + n]) for k, col in self._extra_columns.items()}

                t0 = time.perf_counter()
                rollout = self._generate_batch(prompts, extra)
                generation_time_s = time.perf_counter() - t0
                if self._stop_event.is_set():
                    self._slots.release()
                    break

                validate_rollout_batch(
                    rollout,
                    num_prompts=len(prompts),
                    num_generations=self._num_generations,
                    max_completion_length=self._max_completion_length,
                )
                scored = score_rollout(
                    rollout,
                    prompts,
                    extra,
                    tokenizer=self._tokenizer,
                    reward_funcs=self._reward_funcs,
                    num_generations=self._num_generations,
                    generation_time_s=generation_time_s,
                )
                self._queue.put(scored)
        except BaseException as exc:  # noqa: BLE001
            if not self._stop_event.is_set():
                logger.exception("[dgen_async] rollout producer failed")
                self._producer_error = exc
        finally:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass

    def _raise_if_background_error(self) -> None:
        if self._sync_error is not None:
            raise RuntimeError(f"dgen_async background weight sync failed: {self._sync_error}") from self._sync_error
        if self._producer_error is not None:
            raise RuntimeError(f"dgen_async rollout producer failed: {self._producer_error}") from self._producer_error

    def _join_inflight_sync(self) -> float:
        t0 = time.perf_counter()
        thread = self._sync_thread
        if thread is not None:
            thread.join()
            self._sync_thread = None
        self._raise_if_background_error()
        return time.perf_counter() - t0

    @staticmethod
    def _parse_targets(resp: Dict[str, Any]) -> Optional[List[Tuple[Optional[str], int]]]:
        raw = resp.get("targets")
        if not isinstance(raw, list) or not raw:
            return None
        return [(t.get("kvm_id"), int(t["landing_slot"])) for t in raw]

    def _query_pd_targets(self) -> Tuple[int, Optional[List[Tuple[Optional[str], int]]]]:
        """Query PD landing targets when in PD mode; fail fast on coordinator/member errors."""
        if not self._pd_mode:
            return 0, None
        resp = http_json(
            f"{self.control_url}/landing_slot",
            None,
            method="GET",
            timeout_s=self._request_timeout_s,
        )
        targets = self._parse_targets(resp)
        if not targets:
            raise RuntimeError(f"PD coordinator {self.control_url}/landing_slot returned no targets: {resp}")
        return int(resp["landing_slot"]), targets

    def _commit_and_swap(self, version: int, *, dst_slot: int = 0) -> Tuple[float, float, float, float]:
        flush_base = self.control_url if (self._pd_mode or self._frontend_kind == "dynamo") else self.worker_url
        t0 = time.perf_counter()
        if self.agent_orchestrator_url is not None:
            http_json(
                f"{self.agent_orchestrator_url}/pause_episodes",
                {},
                method="POST",
                timeout_s=self._request_timeout_s,
            )
        http_json(
            f"{self.control_url}/pause_generation",
            {},
            method="POST",
            timeout_s=self._request_timeout_s,
        )
        pause_s = time.perf_counter() - t0

        commit_s = 0.0
        flush_s = 0.0
        resume_s = 0.0
        body_failed = False
        try:
            t0 = time.perf_counter()
            http_json(
                f"{self.control_url}/commit_weights",
                {"slot": int(dst_slot), "weight_version": int(version)},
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
        except BaseException:
            body_failed = True
            raise
        finally:
            t0 = time.perf_counter()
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
                resume_s = time.perf_counter() - t0
            except Exception as resume_exc:  # noqa: BLE001
                if body_failed:
                    logger.warning(
                        "[dgen_async] best-effort /resume_generation after failed commit/flush also failed: %s",
                        resume_exc,
                    )
                else:
                    raise

        return pause_s, commit_s, flush_s, resume_s

    def _sync_initial_v0(self, model: Any) -> float:
        t_all = time.perf_counter()
        t0 = time.perf_counter()
        pause_resp = http_json(
            f"{self.control_url}/pause_generation",
            {},
            method="POST",
            timeout_s=self._request_timeout_s,
        )
        landing_slot = int(pause_resp.get("landing_slot", 0))
        targets = self._parse_targets(pause_resp)
        if targets is not None:
            self._pd_mode = True
        flush_base = self.control_url if (self._pd_mode or self._frontend_kind == "dynamo") else self.worker_url
        pause_s = time.perf_counter() - t0

        commit_s = 0.0
        flush_s = 0.0
        resume_s = 0.0
        body_failed = False
        try:
            weights = weights_ref_hf_dict(model)
            if targets is not None and len(targets) > 1:
                transfer_stats = self.weight_sender.send_weights_multi(weights, targets)
            else:
                transfer_stats = self.weight_sender.send_weights(weights, dst_slot=landing_slot)

            init_version = int(self._step)
            t0 = time.perf_counter()
            http_json(
                f"{self.control_url}/commit_weights",
                {"slot": landing_slot, "weight_version": init_version},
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
        except BaseException:
            body_failed = True
            raise
        finally:
            t0 = time.perf_counter()
            try:
                http_json(
                    f"{self.control_url}/resume_generation",
                    {},
                    method="POST",
                    timeout_s=self._request_timeout_s,
                )
                resume_s = time.perf_counter() - t0
            except Exception as resume_exc:  # noqa: BLE001
                if body_failed:
                    logger.warning(
                        "[dgen_async] best-effort /resume_generation after failed initial v0 sync also failed: %s",
                        resume_exc,
                    )
                else:
                    raise

        total_s = time.perf_counter() - t_all
        self._pushed_version = init_version
        stats = DGenAsyncSyncStats(
            version=init_version,
            dst_slot=landing_slot,
            pause_s=pause_s,
            transfer=transfer_stats,
            commit_s=commit_s,
            flush_s=flush_s,
            resume_s=resume_s,
            total_s=total_s,
            prev_join_s=0.0,
            trainer_block_s=total_s,
            overlapped=False,
        )
        with self._sync_lock:
            self.sync_history.append(stats)
        logger.info(
            "[dgen_async] initial v=0 slot=%d migrate=%.3fs (%.2f GB/s) commit=%.3fs total=%.3fs",
            landing_slot,
            transfer_stats.migrate_rpc_s,
            transfer_stats.rpc_gbps,
            commit_s,
            total_s,
        )
        self._start_producer_if_needed()
        return total_s

    def update_weights(self, model: Any, step: int) -> float:
        self._step = int(step)
        self._raise_if_background_error()

        if self._pushed_version is None:
            return self._sync_initial_v0(model)

        if self._step - self._pushed_version < self._weight_sync_every:
            return 0.0

        t_block = time.perf_counter()
        # Ensure the previous background migrate + commit finishes before overwriting slot 0.
        prev_join_s = self._join_inflight_sync()

        # Pack live trainer weights into the fixed publish pad on the trainer thread.
        weights = weights_ref_hf_dict(model)
        pad_copy_s = self.weight_sender.pack_weights(weights)
        next_version = self._step
        self._pushed_version = next_version
        trainer_block_s = time.perf_counter() - t_block

        def _bg_publish() -> None:
            t_bg = time.perf_counter()
            try:
                landing_slot, targets = self._query_pd_targets()
                if targets is not None and len(targets) > 1:
                    transfer_stats = self.weight_sender.migrate_packed_multi(targets, pad_copy_s=pad_copy_s)
                else:
                    transfer_stats = self.weight_sender.migrate_packed(dst_slot=landing_slot, pad_copy_s=pad_copy_s)
                pause_s, commit_s, flush_s, resume_s = self._commit_and_swap(next_version, dst_slot=landing_slot)
                total_s = pad_copy_s + (time.perf_counter() - t_bg)
                stats = DGenAsyncSyncStats(
                    version=next_version,
                    dst_slot=landing_slot,
                    pause_s=pause_s,
                    transfer=transfer_stats,
                    commit_s=commit_s,
                    flush_s=flush_s,
                    resume_s=resume_s,
                    total_s=total_s,
                    prev_join_s=prev_join_s,
                    trainer_block_s=trainer_block_s,
                    overlapped=True,
                )
                with self._sync_lock:
                    self.sync_history.append(stats)
                logger.info(
                    "[dgen_async] v=%d slot=%d trainer_block=%.3fs (join=%.3fs pack=%.3fs) "
                    "bg_migrate=%.3fs (%.2f GB/s) micro_pause=%.3fs commit=%.3fs bg_total=%.3fs",
                    next_version,
                    landing_slot,
                    trainer_block_s,
                    prev_join_s,
                    pad_copy_s,
                    transfer_stats.migrate_rpc_s,
                    transfer_stats.rpc_gbps,
                    pause_s,
                    commit_s,
                    total_s,
                )
            except BaseException as exc:  # noqa: BLE001
                logger.exception("[dgen_async] background weight publish v=%d failed", next_version)
                self._sync_error = exc

        self._sync_thread = threading.Thread(target=_bg_publish, name=f"dgen-async-sync-v{next_version}", daemon=True)
        self._sync_thread.start()
        return trainer_block_s

    def _pop_fresh(self) -> Tuple[ScoredRolloutBatch, int]:
        dropped = 0
        while True:
            self._raise_if_background_error()
            try:
                scored = self._queue.get(timeout=_POLL_INTERVAL_S)
            except queue.Empty:
                if self._stop_event.is_set():
                    raise RuntimeError("dgen_async rollout source stopped before yielding batch")
                continue
            if scored is None:
                self._raise_if_background_error()
                raise RuntimeError("dgen_async rollout producer exited unexpectedly")
            self._slots.release()
            if self._step - scored.rollout.weight_version <= self._max_staleness:
                return scored, dropped
            dropped += 1

    def __iter__(self) -> Iterator[ScoredRolloutBatch]:
        self._start_producer_if_needed()
        while self._batches_left > 0:
            scored, dropped = self._pop_fresh()
            self._batches_left -= 1
            scored.rollouts_dropped = dropped
            yield scored

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._producer_thread is not None:
            self._producer_thread.join(timeout=10.0)
            self._producer_thread = None
        if self._sync_thread is not None:
            self._sync_thread.join(timeout=30.0)
            self._sync_thread = None
        if self.weight_sender is not None:
            self.weight_sender.close()
