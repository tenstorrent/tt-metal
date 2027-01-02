# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Captured traces, replayed on command queue 0: one (`Trace`), and the vision model as production traces it
(`ModelTraces`).

`ModelTraces` is the one way to trace `TT_MoonViT_Vision_Model`: the service (`service/media.py`) and the traced model
tests use it, so the tests time what the service runs.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

import ttnn

if TYPE_CHECKING:
    from .bucket import Bucket
    from .vision_model import TT_MoonViT_Vision_Model

# DRAM to set aside (`trace_region_size` when opening the mesh) for the captured commands of all of `ModelTraces`'
# traces: per bucket, the encoder's and the small merger and projector ones.
TRACE_REGION_SIZE = 100_000_000


class Trace:
    """One captured trace of `forward()`, replayed on command queue 0.

    `forward` must read only inputs that keep their address (tensors kept alive, or `DeviceInput`s),
    and must have run once untraced first: that compiles its programs and allocates the ring attention
    semaphores and buffers, which cannot happen inside a capture. Every replay writes `output`. Use it
    as a context manager, or call `release`, so the trace is released when a check fails.
    """

    def __init__(self, mesh_device, forward) -> None:
        self.mesh_device = mesh_device
        self.trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        try:
            try:
                self.output = forward()
            finally:
                ttnn.end_trace_capture(mesh_device, self.trace_id, cq_id=0)
            ttnn.synchronize_device(mesh_device)
        except BaseException:
            self.release()
            raise

    def __enter__(self) -> "Trace":
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def release(self) -> None:
        """Release the trace and drop `output`. A second call does nothing."""
        trace_id, self.trace_id = self.trace_id, None
        self.output = None
        if trace_id is not None:
            ttnn.release_trace(self.mesh_device, trace_id)

    def _execute(self) -> None:
        ttnn.execute_trace(self.mesh_device, self.trace_id, cq_id=0, blocking=False)

    def replay(self) -> ttnn.Tensor:
        """Run once on the current inputs and wait for it; returns `output`."""
        self._execute()
        ttnn.synchronize_device(self.mesh_device)
        return self.output


class BucketTraces:
    """The traces of one bucket: the encoder's, and one merge-and-project trace per frame count t the bucket serves,
    which reads the encoder trace's output. `ModelTraces` captures them."""

    def __init__(self, encoder: Trace) -> None:
        self.encoder = encoder
        self.merge_and_project: dict[int, Trace] = {}


class ModelTraces:
    """`TT_MoonViT_Vision_Model.forward` as production traces it. Each bucket gets one encoder trace (`encode`: patch
    embed through the final norm, the same ops for every grid of the bucket, with every collective) and, per frame count
    t it serves, one merge-and-project trace (`merge_and_project`: merger, projector and untilize), which reads the
    encoder trace's output. They are kept in `Bucket.traces`. `replay(bucket, t)` runs the bucket's encoder trace, then
    its merge-and-project trace of t.

    `prepare_inputs` / `prepare_image` write a bucket's inputs in place, so its traces serve every grid it holds. A
    replay of one trace writes over the memory the others freed during their captures, so nothing that must survive a
    replay may be allocated after a capture. Hence every bucket goes through each step here before any goes through the
    next one:

    1. The inputs (`allocate_inputs`; those already written are kept).
    2. Untraced, `encode` and every `merge_and_project`: compiles every program and allocates the ring-attention
       buffers, neither of which can happen inside a capture.
    3. The encoder traces. Each one's output stays allocated while the traces exist, so the allocator gives none of the
       buffers of a later capture its memory.
    4. The merge-and-project traces.

    The outputs of every trace but the first are allocated while a trace exists, so a replay of an earlier trace can
    write over them: these captures are acknowledged to the allocation tracker (`corruptible_allocation_scope`). So a
    merge-and-project trace is only replayed right after its own bucket's encoder trace, and `replay` returns the output
    to read before the next replay, of any bucket.

    Only the encoder traces have collectives. Each ends on another ring-attention slot than the first one of every
    encoder trace (`ccl.ccl_slot_for_layer`), so any bucket may follow any other. Use it as a context manager, or call
    `release`.
    """

    def __init__(self, model: TT_MoonViT_Vision_Model) -> None:
        from ttnn.tools.trace_allocation_tracker import corruptible_allocation_scope

        self.mesh_device = model.mesh_device
        self.buckets = model.buckets
        if any(bucket.traces is not None for bucket in self.buckets):
            raise RuntimeError("the model is traced already: release its ModelTraces first")
        try:
            model.allocate_inputs()
            for bucket in self.buckets:
                encoded = model.encode(bucket)
                for t in bucket.frame_counts:
                    ttnn.deallocate(model.merge_and_project(encoded, bucket, t))
                ttnn.deallocate(encoded)
            for i, bucket in enumerate(self.buckets):
                with corruptible_allocation_scope(self.mesh_device) if i else nullcontext():
                    bucket.traces = BucketTraces(Trace(self.mesh_device, lambda bucket=bucket: model.encode(bucket)))
            with corruptible_allocation_scope(self.mesh_device):
                for bucket in self.buckets:
                    encoded = bucket.traces.encoder.output
                    for t in bucket.frame_counts:
                        bucket.traces.merge_and_project[t] = Trace(
                            self.mesh_device,
                            lambda encoded=encoded, bucket=bucket, t=t: model.merge_and_project(encoded, bucket, t),
                        )
        except BaseException:
            self.release()
            raise

    def __enter__(self) -> "ModelTraces":
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def release(self) -> None:
        """Release every merge-and-project trace, then the encoder traces, whose outputs they read. A second call does
        nothing."""
        buckets, self.buckets = self.buckets, ()
        released = [bucket.traces for bucket in buckets if bucket.traces is not None]
        for bucket in buckets:
            bucket.traces = None
        for traces in released:
            for trace in traces.merge_and_project.values():
                trace.release()
        for traces in released:
            traces.encoder.release()

    def _execute(self, bucket: Bucket, frames: int) -> None:
        """Enqueue both traces without waiting. They run in order on command queue 0, so the second starts after the
        first has finished."""
        bucket.traces.encoder._execute()
        bucket.traces.merge_and_project[frames]._execute()

    def replay(self, bucket: Bucket, frames: int) -> ttnn.Tensor:
        """`forward` on the current inputs of `bucket`, a grid of `frames` frames, and wait for it: the bucket's encoder
        trace, then its merge-and-project trace of `frames`. Takes what `prepare_inputs` / `prepare_image` return.
        Returns the second trace's output, bf16 [1, 1, S/(4*frames*sp), C] row major, valid until the next replay."""
        self._execute(bucket, frames)
        ttnn.synchronize_device(self.mesh_device)
        return bucket.traces.merge_and_project[frames].output
