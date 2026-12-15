# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import Callable

import ttnn


class TtTrace:
    """A device-only ``step`` that returns a tensor or a tuple of them, replayed from a trace; each call
    returns ``to_host`` of the outputs, given the call's keyword arguments.

    ``step`` reads its inputs from device tensors its owner overwrites from the host between calls.
    Every buffer a replay reads must be allocated before the capture: a replay writes its
    intermediates where they were at capture time, over anything allocated there since, which
    includes the inputs and outputs of traces captured later. For the same reason the device output
    holds the step's result only until a trace on the device replays again.

    The first call runs ``step`` op by op, so its programs compile outside a capture; the next call
    captures it, and it and every later one replay the trace. ``release`` frees the trace, so the
    next call captures again; ``reset`` also makes the next call run op by op first, for a step whose
    shapes changed.
    """

    def __init__(self, device, step: Callable[[], ttnn.Tensor | tuple], to_host: Callable[..., object]):
        self.device = device
        self.step = step
        self.to_host = to_host
        self.compiled = False
        self.trace_id = None
        self.output = None

    def __call__(self, **to_host_kwargs):
        if not self.compiled:
            output = self.step()
            self.compiled = True
            out = self.to_host(output, **to_host_kwargs)
            for tensor in _tensors(output):
                ttnn.deallocate(tensor)
            return out
        if self.trace_id is None:
            self._capture()
        ttnn.execute_trace(self.device, self.trace_id, cq_id=0, blocking=False)
        return self.to_host(self.output, **to_host_kwargs)

    def _capture(self):
        trace_id = ttnn.begin_trace_capture(self.device, cq_id=0)
        try:
            output = self.step()
        except BaseException:
            ttnn.end_trace_capture(self.device, trace_id, cq_id=0)
            ttnn.release_trace(self.device, trace_id)
            raise
        ttnn.end_trace_capture(self.device, trace_id, cq_id=0)
        self.trace_id, self.output = trace_id, output

    def release(self):
        if self.trace_id is not None:
            ttnn.release_trace(self.device, self.trace_id)
            for tensor in _tensors(self.output):
                ttnn.deallocate(tensor)
            self.trace_id = None
            self.output = None

    def reset(self):
        self.release()
        self.compiled = False


def copy_to_device(host_tensors: list[ttnn.Tensor], device_tensors: list[ttnn.Tensor]):
    """Overwrites a traced step's device inputs in place, so the trace's replays read the new values."""
    for host, device_tensor in zip(host_tensors, device_tensors, strict=True):
        ttnn.copy_host_to_device_tensor(host, device_tensor)


def _tensors(output) -> tuple:
    return output if isinstance(output, tuple) else (output,)
