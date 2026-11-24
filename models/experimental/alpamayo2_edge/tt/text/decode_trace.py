# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.tt.model_config import TILE
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel, logits_row
from models.experimental.alpamayo2_edge.tt.text.rope import DecodeRope


def _host_inputs(token: int, cache_index: int, rope_position: int) -> tuple[ttnn.Tensor, ...]:
    """The decode step's inputs on the host: the token and its rotary position repeated over a tile row,
    which the embedding lookups take, and the cache index."""
    return (
        ttnn.from_torch(torch.full((1, TILE), token, dtype=torch.int32), dtype=ttnn.uint32),
        ttnn.from_torch(torch.tensor([cache_index], dtype=torch.int32), dtype=ttnn.int32),
        ttnn.from_torch(torch.full((1, TILE), rope_position, dtype=torch.int32), dtype=ttnn.uint32),
    )


class TracedDecode:
    """The language model's decode step, replayed from a trace.

    The step reads its token, cache index and rotary position from device tensors allocated
    here, before any trace is captured, and overwritten from the host before every step. The
    first step runs op by op and compiles the kernels; the second is captured, and it and every
    later step replay the trace.
    """

    def __init__(self, model: TtLanguageModel, rope: DecodeRope, device):
        self.model = model
        self.rope = rope
        self.device = device
        self.inputs = [ttnn.to_device(t, device) for t in _host_inputs(0, 0, 0)]
        self.compiled = False
        self.trace_id = None
        self.logits = None

    def _step(self):
        token, cache_index, rope_position = self.inputs
        return self.model.decode(self.model.embed(token), *self.rope.cos_sin(rope_position), cache_index)

    def __call__(self, token: int, cache_index: int, rope_position: int) -> torch.Tensor:
        """Writes ``token`` to the KV cache at ``cache_index``; returns the next token's logits ``[vocab]``."""
        for host, device_input in zip(_host_inputs(token, cache_index, rope_position), self.inputs):
            ttnn.copy_host_to_device_tensor(host, device_input)
        if not self.compiled:
            logits = self._step()
            self.compiled = True
            out = logits_row(logits, 0)
            ttnn.deallocate(logits)
            return out
        if self.trace_id is None:
            self.trace_id = ttnn.begin_trace_capture(self.device, cq_id=0)
            self.logits = self._step()
            ttnn.end_trace_capture(self.device, self.trace_id, cq_id=0)
        ttnn.execute_trace(self.device, self.trace_id, cq_id=0, blocking=False)
        return logits_row(self.logits, 0)

    def release(self):
        if self.trace_id is not None:
            ttnn.release_trace(self.device, self.trace_id)
            self.trace_id = None
