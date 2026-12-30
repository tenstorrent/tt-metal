# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Asynchronous HTTP rollout client compatible with :class:`AsyncRemoteRolloutBatchSource`.

Plugs directly into :class:`AsyncRemoteRolloutBatchSource` and
:func:`~ttml.trainers.grpo_trainer.grpo_ttml_model.push_weights` without
duplicating staleness filtering, sync cadence, batch slicing, batch validation,
reward scoring, HTTP generation codecs, or pause/commit/flush/resume recovery
logic:

1. **Credit-gated rollout producer thread**: wraps :class:`HttpRolloutClient`
   in a thin :class:`_HttpRolloutSampler` adapter and drives
   ``itertools.chain.from_iterable(itertools.repeat(InProcessRolloutBatchSource(...)))``
   into a bounded ``queue.Queue``. A semaphore of size ``rollout_queue_capacity``
   gates each batch so the producer only starts a batch when queue space is
   available (no wasted generation or uncounted drops).
2. **Overlapped single-slot weight streaming**:
   - The initial push (before training begins) completes synchronously before
     starting the rollout producer so the worker never generates on
     uninitialized weights.
   - Subsequent pushes join the previous background sync thread (including its
     commit and resume) before packing live trainer weights into the send pad,
     then spawn a background thread that streams into receiver ``slot 0`` while
     the worker continues generating from its model weight buffers, followed by
     ``HttpRolloutClient._pause_commit_flush_resume(..., dst_slot=0)``.

Async worker contract:
  Because ``/generate`` requests run concurrently with background weight pushes,
  ``min(logical_versions)`` is only a sound staleness bound when no single
  response mixes tokens from two weight versions under the newer version tag.
  Workers serving ``http_remote_async`` **must** either:
  - Drain all running ``/generate`` requests to quiescence inside
    ``POST /pause_generation`` before returning (so ``/commit_weights`` and
    ``/flush_cache`` never overlap an active decode), **or**
  - If weights are swapped mid-request, re-prefill the sequence and report the
    request's **first-token** (start-of-request) ``weight_version``.
"""

from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional

from ttml.common.utils import repeat_interleave

from ..grpo_trainer import RolloutBatch, RolloutSampler
from ..rollout_batch_source import InProcessRolloutBatchSource, ScoredRolloutBatch, pad_logprobs, pad_loss_mask
from .http_rollout_client import HttpRolloutClient, HttpSyncStats

logger = logging.getLogger(__name__)

_POLL_INTERVAL_S = 0.25


@dataclass
class AsyncHttpSyncStats(HttpSyncStats):
    """Sync stats distinguishing trainer-blocking time from overlapped background transfer."""

    prev_join_s: float = 0.0
    trainer_block_s: float = 0.0
    overlapped: bool = True


class _HttpRolloutSampler(RolloutSampler):
    """Thin :class:`RolloutSampler` adapter over :class:`HttpRolloutClient` for async production."""

    def __init__(
        self,
        http_client: HttpRolloutClient,
        *,
        num_generations: int,
        max_completion_length: int,
    ) -> None:
        self._http_client = http_client
        self._num_generations = num_generations
        self._max_completion_length = max_completion_length

    def generate(self, prompts: List[List[int]]) -> RolloutBatch:
        completions, token_logprobs, version, loss_mask = self._http_client.remote_generate(
            prompts,
            check_version_match=False,
            daemon_threads=True,
        )
        repeated_prompts = repeat_interleave([list(p) for p in prompts], self._num_generations)
        padded_lps = pad_logprobs(completions, token_logprobs, self._max_completion_length)
        padded_mask = None if loss_mask is None else pad_loss_mask(completions, loss_mask, self._max_completion_length)
        return RolloutBatch(
            prompts=repeated_prompts,
            completions=completions,
            logprobs=padded_lps,
            weight_version=version,
            loss_mask=padded_mask,
            rewards=getattr(self._http_client, "last_batch_rewards", None),
        )

    @property
    def weight_version(self) -> int:
        return self._http_client._last_logical_version

    def update_weights(self, weights: Any, *, version: int) -> None:
        return None


class AsyncHttpRolloutClient:
    """Async HTTP rollout client implementing ``pop()``, ``send_weights()``, and ``shutdown()``.

    Designed to be passed directly to :class:`AsyncRemoteRolloutBatchSource`.
    """

    def __init__(
        self,
        *,
        http_client: HttpRolloutClient,
        prompts: List[List[int]],
        extra_columns: Dict[str, list],
        batch_prompts: int,
        tokenizer: Any,
        reward_funcs: List[Callable[..., List[float]]],
        num_generations: int,
        max_completion_length: int,
        rollout_queue_capacity: int = 2,
    ) -> None:
        if (
            isinstance(rollout_queue_capacity, bool)
            or not isinstance(rollout_queue_capacity, int)
            or rollout_queue_capacity < 1
        ):
            raise ValueError(f"rollout_queue_capacity must be an int >= 1, got {rollout_queue_capacity!r}")
        if isinstance(batch_prompts, bool) or not isinstance(batch_prompts, int) or batch_prompts < 1:
            raise ValueError(f"batch_prompts must be an int >= 1, got {batch_prompts!r}")
        if isinstance(num_generations, bool) or not isinstance(num_generations, int) or num_generations < 1:
            raise ValueError(f"num_generations must be an int >= 1, got {num_generations!r}")
        if (
            isinstance(max_completion_length, bool)
            or not isinstance(max_completion_length, int)
            or max_completion_length < 1
        ):
            raise ValueError(f"max_completion_length must be an int >= 1, got {max_completion_length!r}")

        self._http_client = http_client
        self._batch_prompts = batch_prompts
        self._num_generations = num_generations
        self._max_completion_length = max_completion_length
        self._sampler = _HttpRolloutSampler(
            http_client,
            num_generations=num_generations,
            max_completion_length=max_completion_length,
        )
        # Drop any trailing partial batch so every wrapped epoch yields full `batch_prompts` slices.
        full_len = (len(prompts) // batch_prompts) * batch_prompts
        self._full_len = full_len
        self._batch_prompts = batch_prompts
        self._batch_source = InProcessRolloutBatchSource(
            sampler=self._sampler,
            prompts=prompts[:full_len],
            extra_columns={k: list(v[:full_len]) for k, v in extra_columns.items()},
            batch_prompts=batch_prompts,
            tokenizer=tokenizer,
            reward_funcs=reward_funcs,
            num_generations=num_generations,
            max_completion_length=max_completion_length,
        )
        self._has_prompts = full_len >= batch_prompts

        self._initial_pushed: bool = False
        self._prompt_cursor: int = 0
        self._queue: "queue.Queue[Optional[Tuple[ScoredRolloutBatch, int]]]" = queue.Queue(
            maxsize=rollout_queue_capacity
        )
        self._slots = threading.Semaphore(rollout_queue_capacity)
        self._stop_event = threading.Event()
        self._producer_thread: Optional[threading.Thread] = None
        self._producer_error: Optional[BaseException] = None

        self._sync_lock = threading.Lock()
        self._sync_thread: Optional[threading.Thread] = None
        self._sync_error: Optional[BaseException] = None
        self.sync_history: List[AsyncHttpSyncStats] = []
        self._closed = False

    def _start_producer_if_needed(self) -> None:
        if self._producer_thread is not None or self._stop_event.is_set():
            return
        self._producer_thread = threading.Thread(
            target=self._produce_loop,
            name="http-async-rollout-producer",
            daemon=True,
        )
        self._producer_thread.start()

    def get_state_dict(self) -> Dict[str, Any]:
        return {"prompt_cursor": int(self._prompt_cursor)}

    def set_state_dict(self, state: Dict[str, Any]) -> None:
        raw_cursor = state.get("prompt_cursor", 0)
        if isinstance(raw_cursor, bool) or not isinstance(raw_cursor, int) or raw_cursor < 0:
            raise ValueError(f"AsyncHttpRolloutClient: prompt_cursor must be a non-negative int, got {raw_cursor!r}")
        if self._full_len > 0:
            self._prompt_cursor = raw_cursor % self._full_len
            self._batch_source._next_batch_idx = self._prompt_cursor // self._batch_prompts
        else:
            self._prompt_cursor = 0
            self._batch_source._next_batch_idx = 0
        self._initial_pushed = False

    def _produce_loop(self) -> None:
        if not self._has_prompts:
            self._queue.put(None)
            return
        batches = itertools.chain.from_iterable(itertools.repeat(self._batch_source))
        try:
            while not self._stop_event.is_set():
                if not self._slots.acquire(timeout=_POLL_INTERVAL_S):
                    continue
                if self._stop_event.is_set():
                    self._slots.release()
                    break

                scored = next(batches)
                next_cursor = (self._batch_source._next_batch_idx * self._batch_prompts) % self._full_len
                if self._stop_event.is_set():
                    self._slots.release()
                    break
                self._queue.put((scored, next_cursor))
        except BaseException as exc:  # noqa: BLE001
            if not self._stop_event.is_set():
                logger.exception("[http_rollout_async] rollout producer failed")
                self._producer_error = exc
        finally:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass

    def _raise_if_background_error(self) -> None:
        if self._sync_error is not None:
            raise RuntimeError(
                f"http_remote_async background weight sync failed: {self._sync_error}"
            ) from self._sync_error
        if self._producer_error is not None:
            raise RuntimeError(
                f"http_remote_async rollout producer failed: {self._producer_error}"
            ) from self._producer_error

    def _join_inflight_sync(self) -> float:
        t0 = time.perf_counter()
        thread = self._sync_thread
        if thread is not None:
            thread.join()
            self._sync_thread = None
        self._raise_if_background_error()
        return time.perf_counter() - t0

    def pop(self) -> Optional[ScoredRolloutBatch]:
        """Pop the next scored rollout batch from the bounded producer queue."""
        self._start_producer_if_needed()
        while True:
            self._raise_if_background_error()
            try:
                item = self._queue.get(timeout=_POLL_INTERVAL_S)
            except queue.Empty:
                if self._stop_event.is_set():
                    return None
                continue
            if item is None:
                self._raise_if_background_error()
                return None
            scored, next_cursor = item
            # Advance the checkpointable cursor only on the trainer thread as batches are consumed.
            self._prompt_cursor = next_cursor
            self._slots.release()
            return scored

    @property
    def uses_adapter_reload(self) -> bool:
        return self._http_client.uses_adapter_reload

    def send_model_weights(self, model: Any, *, version: int) -> None:
        """Export a LoRA adapter on the trainer thread and reload it on the HTTP worker."""
        from .http_rollout_client import AdapterReloadWeightSync

        ws = self._http_client.weight_sync
        if not isinstance(ws, AdapterReloadWeightSync):
            raise RuntimeError("AsyncHttpRolloutClient.send_model_weights requires AdapterReloadWeightSync")
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"version must be a non-negative int, got {version!r}")

        self._raise_if_background_error()
        if not self._initial_pushed:
            stats = self._http_client.send_model_weights(model, version=version)
            self._initial_pushed = True
            with self._sync_lock:
                self.sync_history.append(stats)
            self._start_producer_if_needed()
            return

        self._join_inflight_sync()
        adapter_path, export_s = ws.export_adapter(model, version=version)

        def _bg_reload() -> None:
            try:
                stats = ws.reload_exported_adapter(adapter_path, version=version, export_s=export_s)
                self._http_client._record_committed_version(logical_version=version, wire_version=stats.wire_version)
                with self._sync_lock:
                    self.sync_history.append(stats)
            except BaseException as exc:  # noqa: BLE001
                logger.exception("[http_rollout_async] background adapter reload v=%d failed", version)
                self._sync_error = exc

        self._sync_thread = threading.Thread(
            target=_bg_reload,
            name=f"http-async-adapter-v{version}",
            daemon=True,
        )
        self._sync_thread.start()

    def send_weights(self, hf_dict: Mapping[str, Any], *, version: int) -> None:
        """Push ``hf_dict`` as logical ``version`` (synchronous for initial push, overlapped thereafter)."""
        sender = self._http_client.weight_sender
        if sender is None:
            raise RuntimeError("AsyncHttpRolloutClient has no weight_sender configured for send_weights()")
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"version must be a non-negative int, got {version!r}")

        self._raise_if_background_error()

        if not self._initial_pushed:
            t_all = time.perf_counter()
            transfer_stats = sender.send_weights(hf_dict, dst_slot=0)
            (
                landing_slot,
                wire_version,
                pause_s,
                commit_s,
                flush_s,
                resume_s,
                _,
            ) = self._http_client._pause_commit_flush_resume(version=version, dst_slot=0)
            total_s = time.perf_counter() - t_all
            self._initial_pushed = True
            stats = AsyncHttpSyncStats(
                version=version,
                wire_version=wire_version,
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
                "[http_rollout_async] initial v=%d (wire=%d) slot=%d migrate=%.3fs (%.2f GB/s) commit=%.3fs total=%.3fs",
                version,
                wire_version,
                landing_slot,
                transfer_stats.migrate_rpc_s,
                transfer_stats.rpc_gbps,
                commit_s,
                total_s,
            )
            self._start_producer_if_needed()
            return

        t_block = time.perf_counter()
        # Ensure the previous background migrate + commit finishes before overwriting slot 0.
        prev_join_s = self._join_inflight_sync()

        # Pack live trainer weights into the fixed send pad on the trainer thread.
        pad_copy_s = sender.pack_weights(hf_dict)
        trainer_block_s = time.perf_counter() - t_block

        def _bg_publish() -> None:
            t_bg = time.perf_counter()
            try:
                # 1. Stream weights into receiver slot 0 while the worker generates from its model buffers.
                transfer_stats = sender.migrate_packed(dst_slot=0, pad_copy_s=pad_copy_s)
                # 2. Micro-pause + commit slot 0 into model buffers + prefix cache flush + resume.
                (
                    landing_slot,
                    wire_version,
                    pause_s,
                    commit_s,
                    flush_s,
                    resume_s,
                    _,
                ) = self._http_client._pause_commit_flush_resume(version=version, dst_slot=0)
                total_s = pad_copy_s + (time.perf_counter() - t_bg)
                stats = AsyncHttpSyncStats(
                    version=version,
                    wire_version=wire_version,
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
                    "[http_rollout_async] v=%d (wire=%d) slot=%d trainer_block=%.3fs (join=%.3fs pack=%.3fs) "
                    "bg_migrate=%.3fs (%.2f GB/s) micro_pause=%.3fs commit=%.3fs bg_total=%.3fs",
                    version,
                    wire_version,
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
                logger.exception("[http_rollout_async] background weight publish v=%d failed", version)
                self._sync_error = exc

        self._sync_thread = threading.Thread(
            target=_bg_publish,
            name=f"http-async-sync-v{version}",
            daemon=True,
        )
        self._sync_thread.start()

    def shutdown(self) -> None:
        """Stop the producer, wait for any in-flight weight publish, and close the underlying client."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        # Join any in-flight background sync first so a paused worker resumes before joining the producer.
        sync_still_alive = False
        if self._sync_thread is not None:
            sync_join_timeout = max(30.0, float(self._http_client._request_timeout_s) + 15.0)
            self._sync_thread.join(timeout=sync_join_timeout)
            sync_still_alive = self._sync_thread.is_alive()
            if sync_still_alive:
                logger.error(
                    "Background HTTP weight sync thread did not finish within %.1fs during shutdown; "
                    "skipping weight_sender.close() so publish pads are not freed under an active transfer.",
                    sync_join_timeout,
                )
            else:
                self._sync_thread = None
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._producer_thread is not None:
            # If a background sync failed (e.g. failed commit left the worker paused),
            # in-flight daemon generation threads will not unblock until request_timeout_s;
            # use a short join timeout so shutdown returns promptly without hanging exit.
            producer_join_timeout = 1.0 if self._sync_error is not None else 10.0
            self._producer_thread.join(timeout=producer_join_timeout)
            self._producer_thread = None
        if not sync_still_alive:
            self._http_client.shutdown()

    def close(self) -> None:
        self.shutdown()
