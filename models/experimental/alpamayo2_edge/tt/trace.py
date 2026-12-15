# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from typing import Callable, NamedTuple

import torch

import ttnn


class TtTrace:
    """A device-only ``step`` that returns a tensor or a tuple of them, replayed from a trace. Each call
    queues the step and returns ``read`` of its outputs; ``read`` runs before anything else is queued, and
    must take what it needs to the host or queue its read there, since the first call frees the outputs
    right after it and each replay overwrites them.

    ``step`` reads its inputs from device tensors that its owner overwrites from the host between calls,
    or that the step itself updates in place: each call runs it exactly once, since the capture records
    the step without running it. Every buffer a replay reads must be allocated before the capture: a
    replay writes its intermediates where they were at capture time, over anything allocated there since,
    which includes the inputs and outputs of traces captured later. For the same reason the device output
    holds the step's result only until a trace on the device replays again.

    The first call runs ``step`` op by op, so its programs compile outside a capture; the next call
    captures it, and it and every later one replay the trace. ``release`` frees the trace, so the
    next call captures again; ``reset`` also makes the next call run op by op first, for a step whose
    shapes changed.
    """

    def __init__(self, device, step: Callable[[], ttnn.Tensor | tuple]):
        self.device = device
        self.step = step
        self.compiled = False
        self.trace_id = None
        self.output = None

    def __call__(self, read: Callable[[object], object] = lambda outputs: None):
        if not self.compiled:
            output = self.step()
            self.compiled = True
            out = read(output)
            for tensor in _tensors(output):
                ttnn.deallocate(tensor)
            return out
        if self.trace_id is None:
            self._capture()
        ttnn.execute_trace(self.device, self.trace_id, cq_id=0, blocking=False)
        return read(self.output)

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


def logits_to_torch(logits: ttnn.Tensor) -> torch.Tensor:
    """Logits ``[1, 1, 1, vocab]`` as float32 ``[vocab]`` on host."""
    return ttnn.to_torch(logits).reshape(-1).float()


class StepOutputs(NamedTuple):
    """What a prefill or a decode step returns: the next token's logits ``[1, 1, 1, vocab]`` row-major, and
    the token the sampler draws from them ``[1, DECODE_ROWS]``. The two readers take them to the host."""

    logits: ttnn.Tensor
    token: ttnn.Tensor

    @staticmethod
    def read_token(outputs: "StepOutputs") -> "PendingToken":
        return PendingToken(outputs.token)

    @staticmethod
    def read_logits(outputs: "StepOutputs") -> torch.Tensor:
        return logits_to_torch(outputs.logits)


class PendingToken:
    """A token on its way to the host. The read is queued behind the step on command queue 0, so it
    completes before any later replay overwrites the token; ``result`` waits for it."""

    def __init__(self, token: ttnn.Tensor):
        self.host = token.cpu(blocking=False, cq_id=0)
        self.event = ttnn.record_event(token.device(), 0)

    def result(self) -> int:
        ttnn.event_synchronize(self.event)
        return int(ttnn.to_torch(self.host).reshape(-1)[0])


def copy_to_device(host_tensors: list[ttnn.Tensor], device_tensors: list[ttnn.Tensor]):
    """Overwrites a traced step's device inputs in place, so the trace's replays read the new values."""
    for host, device_tensor in zip(host_tensors, device_tensors, strict=True):
        ttnn.copy_host_to_device_tensor(host, device_tensor)


def _tensors(output) -> tuple:
    return output if isinstance(output, tuple) else (output,)
