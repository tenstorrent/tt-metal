# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Asynchronous HTTP rollout client compatible with :class:`AsyncRemoteRolloutBatchSource`.

Plugs directly into :class:`AsyncRemoteRolloutBatchSource` and
:func:`~ttml.trainers.grpo_trainer.grpo_ttml_model.push_weights` without
duplicating staleness filtering, sync cadence, batch validation, HTTP
generation codecs, or pause/commit/flush/resume recovery logic:

1. **Credit-gated rollout producer thread**: generates and scores batches via
   :class:`HttpRolloutClient` into a bounded ``queue.Queue``. A semaphore of
   size ``rollout_queue_capacity`` gates batch generation so the producer only
   starts a batch when queue space is available (no wasted generation or
   uncounted drops).
2. **Overlapped single-slot weight streaming**:
   - The initial push (before training begins) completes synchronously before
     starting the rollout producer so the worker never generates on
     uninitialized weights.
   - Subsequent pushes join the previous background sync thread (including its
     commit and resume) before packing live trainer weights into the send pad,
     then spawn a background thread that streams into receiver ``slot 0`` while
     the worker continues generating from its model weight buffers, followed by
     ``HttpRolloutClient._pause_commit_flush_resume(..., dst_slot=0)``.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional

from ttml.common.utils import repeat_interleave

from ..grpo_trainer import RolloutBatch
from ..rollout_batch_source import (
    ScoredRolloutBatch,
    pad_logprobs,
    pad_loss_mask,
    score_rollout,
    validate_rollout_batch,
)
from .http_rollout_client import HttpRolloutClient, HttpSyncStats

logger = logging.getLogger(__name__)

_POLL_INTERVAL_S = 0.25


@dataclass
class AsyncHttpSyncStats(HttpSyncStats):
    """Sync stats distinguishing trainer-blocking time from overlapped background transfer."""

    prev_join_s: float = 0.0
    trainer_block_s: float = 0.0
    overlapped: bool = True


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
        self._prompts = prompts
        self._extra_columns = extra_columns
        self._batch_prompts = batch_prompts
        self._tokenizer = tokenizer
        self._reward_funcs = reward_funcs
        self._num_generations = num_generations
        self._max_completion_length = max_completion_length

        self._initial_pushed: bool = False
        self._queue: "queue.Queue[Optional[ScoredRolloutBatch]]" = queue.Queue(maxsize=rollout_queue_capacity)
        self._slots = threading.Semaphore(rollout_queue_capacity)
        self._stop_event = threading.Event()
        self._producer_thread: Optional[threading.Thread] = None
        self._producer_error: Optional[BaseException] = None

        self._sync_lock = threading.Lock()
        self._sync_thread: Optional[threading.Thread] = None
        self._sync_error: Optional[BaseException] = None
        self.sync_history: List[AsyncHttpSyncStats] = []
        self._closed = False

    def _generate_batch(self, prompts: List[List[int]], extra: Dict[str, list]) -> RolloutBatch:
        completions, token_logprobs, version, token_masks = self._http_client.remote_generate(
            prompts,
            check_version_match=False,
            daemon_threads=True,
        )
        repeated_prompts = repeat_interleave([list(p) for p in prompts], self._num_generations)
        padded_lps = pad_logprobs(completions, token_logprobs, self._max_completion_length)
        padded_mask = (
            pad_loss_mask(completions, token_masks, self._max_completion_length) if token_masks is not None else None
        )
        return RolloutBatch(
            prompts=repeated_prompts,
            completions=completions,
            logprobs=padded_lps,
            weight_version=version,
            loss_mask=padded_mask,
        )

    def _start_producer_if_needed(self) -> None:
        if self._producer_thread is not None or self._stop_event.is_set():
            return
        self._producer_thread = threading.Thread(
            target=self._produce_loop,
            name="http-async-rollout-producer",
            daemon=True,
        )
        self._producer_thread.start()

    def _produce_loop(self) -> None:
        n = self._batch_prompts
        num_prompts = len(self._prompts)
        if num_prompts < n:
            self._queue.put(None)
            return
        cursor = 0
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
                scored = self._queue.get(timeout=_POLL_INTERVAL_S)
            except queue.Empty:
                if self._stop_event.is_set():
                    return None
                continue
            if scored is None:
                self._raise_if_background_error()
                return None
            self._slots.release()
            return scored

    def extract_weights(self, model: Any) -> Any:
        """Delegate policy weight extraction to the underlying :class:`HttpRolloutClient`."""
        return self._http_client.extract_weights(model)

    def send_weights(self, hf_dict: Mapping[str, Any], *, version: int) -> None:
        """Push ``hf_dict`` as logical ``version`` (synchronous for initial push, overlapped thereafter)."""
        sender = self._http_client.weight_sender
        if sender is None:
            raise RuntimeError("AsyncHttpRolloutClient has no weight_sender configured for send_weights()")
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"version must be a non-negative int, got {version!r}")

        self._raise_if_background_error()
        pause_before_migrate = bool(getattr(sender, "requires_pause_before_migrate", False))

        if not self._initial_pushed:
            t_all = time.perf_counter()
            if (
                pause_before_migrate
                or self._http_client.control_url != self._http_client.worker_url
                or self._http_client.protocol == "openai"
            ):
                (
                    landing_slot,
                    wire_version,
                    pause_s,
                    commit_s,
                    flush_s,
                    resume_s,
                    transfer_stats,
                ) = self._http_client._pause_commit_flush_resume(
                    version=version,
                    dst_slot=None,
                    pre_commit_fn=lambda slot, pd_targets: (
                        sender.send_weights_multi(hf_dict, pd_targets)
                        if pd_targets is not None and hasattr(sender, "send_weights_multi")
                        else sender.send_weights(hf_dict, dst_slot=slot)
                    ),
                )
            else:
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
                if pause_before_migrate:
                    # Live-DRAM receivers (e.g. Blaze decode) must pause before DRAM overwrite.
                    (
                        landing_slot,
                        wire_version,
                        pause_s,
                        commit_s,
                        flush_s,
                        resume_s,
                        transfer_stats,
                    ) = self._http_client._pause_commit_flush_resume(
                        version=version,
                        dst_slot=None,
                        pre_commit_fn=lambda slot, pd_targets: (
                            sender.migrate_packed_multi(pd_targets, pad_copy_s=pad_copy_s)
                            if pd_targets is not None and hasattr(sender, "migrate_packed_multi")
                            else sender.migrate_packed(dst_slot=slot, pad_copy_s=pad_copy_s)
                        ),
                    )
                else:
                    # 1. Stream weights into receiver staging slot while the worker generates.
                    if self._http_client.is_pd_mode and hasattr(sender, "migrate_packed_multi"):
                        pd_targets = self._http_client._query_pd_targets()
                        transfer_stats = sender.migrate_packed_multi(pd_targets, pad_copy_s=pad_copy_s)
                        dst_slot_arg: Optional[int] = pd_targets[0][1]
                    else:
                        transfer_stats = sender.migrate_packed(dst_slot=0, pad_copy_s=pad_copy_s)
                        dst_slot_arg = 0
                    # 2. Micro-pause + commit landed slot into model buffers + prefix cache flush + resume.
                    (
                        landing_slot,
                        wire_version,
                        pause_s,
                        commit_s,
                        flush_s,
                        resume_s,
                        _,
                    ) = self._http_client._pause_commit_flush_resume(version=version, dst_slot=dst_slot_arg)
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
