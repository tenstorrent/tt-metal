# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import Callable

import torch

import ttnn


class TtTrace:
    """A device-only ``step`` that returns one tensor, replayed from a trace.

    ``step`` reads its inputs from device tensors its owner allocated before any capture and
    overwrites from the host between calls. The first call runs it op by op and compiles the
    kernels; the next one is captured, and it and every later one replay the trace. ``release``
    frees the trace, so the next call captures again; ``reset`` also recompiles, for a step
    whose shapes changed.
    """

    def __init__(self, device, step: Callable[[], ttnn.Tensor], to_host: Callable[[ttnn.Tensor], torch.Tensor]):
        self.device = device
        self.step = step
        self.to_host = to_host
        self.compiled = False
        self.trace_id = None
        self.output = None

    def __call__(self) -> torch.Tensor:
        if not self.compiled:
            output = self.step()
            self.compiled = True
            out = self.to_host(output)
            ttnn.deallocate(output)
            return out
        if self.trace_id is None:
            self.trace_id = ttnn.begin_trace_capture(self.device, cq_id=0)
            self.output = self.step()
            ttnn.end_trace_capture(self.device, self.trace_id, cq_id=0)
        ttnn.execute_trace(self.device, self.trace_id, cq_id=0, blocking=False)
        return self.to_host(self.output)

    def release(self):
        if self.trace_id is not None:
            ttnn.release_trace(self.device, self.trace_id)
            ttnn.deallocate(self.output)
            self.trace_id = None
            self.output = None

    def reset(self):
        self.release()
        self.compiled = False
