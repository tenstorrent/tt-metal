# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Captured traces, replayed on command queue 0: one (`Trace`), several that hand tensors on, in order
(`replay_in_order`), and the vision model as production traces it (`ModelTraces`).

`ModelTraces` is the one way to trace `TT_MoonViT_Vision_Model`: the service (`service/media.py`) and the traced model
tests use it, so the tests time what the service runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ttnn

if TYPE_CHECKING:
    from .vision_model import TT_MoonViT_Vision_Model

# DRAM to set aside (`trace_region_size` when opening the mesh) for the captured commands of one forward, split into
# `ModelTraces`' traces (the encoder's, and the small merger and projector ones).
TRACE_REGION_SIZE = 100_000_000
# The keys of `TT_MoonViT_Vision_Model.prepare_inputs`' dict that `encode` takes.
ENCODER_INPUTS = ("patches", "pos_emb", "rope", "logical_n")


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
        return replay_in_order(self)


def replay_in_order(*traces: Trace) -> ttnn.Tensor:
    """Run each trace once, in order on command queue 0, so each starts after the one before has finished, then wait
    once; returns the last one's `output`. For traces that hand a tensor on: a later trace reads an earlier one's
    `output`, which must stay allocated (referenced) for as long as the later trace exists."""
    for trace in traces:
        trace._execute()
    ttnn.synchronize_device(traces[-1].mesh_device)
    return traces[-1].output


class ModelTraces:
    """`TT_MoonViT_Vision_Model.forward` as production traces it: one encoder trace (`encode`: patch embed through the
    final norm, the same ops for every grid, with every collective) and one merge-and-project trace
    (`merge_and_project`: merger, projector and untilize) per frame count t, which reads the encoder trace's output.
    `replay(t)` runs the encoder trace, then the merge-and-project trace of t.

    `inputs` is `prepare_inputs` / `prepare_image`'s dict, written in place on every later call, so the traces serve
    every grid. They must be allocated before this captures (as `prepare_*` allocates them on its first call): a replay
    of one trace writes over the memory the others freed during their captures, so nothing that must survive a replay
    may be allocated after one. Hence the order here:

    1. Untraced, `encode` and every `merge_and_project`: compiles every program and allocates the ring-attention
       buffers, neither of which can happen inside a capture.
    2. The encoder trace. Its output stays allocated while the merge-and-project traces exist, so the allocator gives
       none of their buffers its memory.
    3. The merge-and-project traces. Their outputs are allocated while the encoder trace exists, so a later encoder
       replay can write over them: `replay` returns the output to read before the next replay, and the captures are
       acknowledged to the allocation tracker (`corruptible_allocation_scope`).

    Only the encoder trace has collectives, so no two traces with collectives replay one after the other. Use it as a
    context manager, or call `release`.
    """

    def __init__(self, model: TT_MoonViT_Vision_Model, inputs: dict) -> None:
        from ttnn.tools.trace_allocation_tracker import corruptible_allocation_scope

        self.mesh_device = model.mesh_device
        self.encoder: Trace | None = None
        # The merge-and-project trace of each frame count t.
        self.merge_and_project: dict[int, Trace] = {}
        frame_counts = range(1, model.config.pos_emb_time + 1)
        encoder_inputs = {k: inputs[k] for k in ENCODER_INPUTS}
        try:
            encoded = model.encode(**encoder_inputs)
            for t in frame_counts:
                ttnn.deallocate(model.merge_and_project(encoded, t))
            ttnn.deallocate(encoded)
            encoder = self.encoder = Trace(self.mesh_device, lambda: model.encode(**encoder_inputs))
            with corruptible_allocation_scope(self.mesh_device):
                for t in frame_counts:
                    self.merge_and_project[t] = Trace(
                        self.mesh_device, lambda t=t: model.merge_and_project(encoder.output, t)
                    )
        except BaseException:
            self.release()
            raise

    def __enter__(self) -> "ModelTraces":
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def release(self) -> None:
        """Release the merge-and-project traces, then the encoder trace, whose output they read. A second call does
        nothing."""
        traces, self.merge_and_project = self.merge_and_project, {}
        encoder, self.encoder = self.encoder, None
        for trace in traces.values():
            trace.release()
        if encoder is not None:
            encoder.release()

    def _execute(self, frames: int) -> None:
        self.encoder._execute()
        self.merge_and_project[frames]._execute()

    def replay(self, frames: int = 1) -> ttnn.Tensor:
        """`forward` on the current inputs, a grid of `frames` frames, and wait for it: the encoder trace, then the
        merge-and-project trace of `frames`. Returns that trace's output, bf16 [1, 1, S/(4*frames*sp), C] row major,
        valid until the next replay."""
        return replay_in_order(self.encoder, self.merge_and_project[frames])
