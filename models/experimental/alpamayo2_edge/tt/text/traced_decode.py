# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope


class TtTracedDecode:
    """The language model's decode step, replayed from a trace.

    The step reads its token, cache index and rotary position from device tensors allocated
    here, before any trace is captured, and overwritten from the host before every step. The
    first step runs op by op and compiles the kernels; the next one is captured, and it and
    every later one replay the trace. ``release`` frees the trace; the step after it captures
    a new one.
    """

    def __init__(self, device, model: TtLanguageModel, rope: TtDecodeRope):
        self.device = device
        self.model = model
        self.rope = rope
        self.inputs = [ttnn.to_device(t, device) for t in self._host_inputs(0, 0, 0)]
        self.compiled = False
        self.trace_id = None
        self.logits = None

    @staticmethod
    def _host_inputs(token: int, cache_index: int, rope_position: int) -> list[ttnn.Tensor]:
        return [
            TtLanguageModel.host_token(token),
            TtLayerKVCache.host_index(cache_index),
            TtDecodeRope.host_position(rope_position),
        ]

    def _step(self):
        token, cache_index, rope_position = self.inputs
        x = self.model.embed(token, DECODE_MEMORY_CONFIG)
        return self.model.decode(x, *self.rope.cos_sin(rope_position), cache_index)

    def __call__(self, token: int, cache_index: int, rope_position: int) -> torch.Tensor:
        """Writes ``token`` to the KV cache at ``cache_index``; returns the next token's logits ``[vocab]``."""
        for host, device_input in zip(self._host_inputs(token, cache_index, rope_position), self.inputs):
            ttnn.copy_host_to_device_tensor(host, device_input)
        if not self.compiled:
            logits = self._step()
            self.compiled = True
            out = TtLanguageModel.logits_to_torch(logits)
            ttnn.deallocate(logits)
            return out
        if self.trace_id is None:
            self.trace_id = ttnn.begin_trace_capture(self.device, cq_id=0)
            self.logits = self._step()
            ttnn.end_trace_capture(self.device, self.trace_id, cq_id=0)
        ttnn.execute_trace(self.device, self.trace_id, cq_id=0, blocking=False)
        return TtLanguageModel.logits_to_torch(self.logits)

    def release(self):
        if self.trace_id is not None:
            ttnn.release_trace(self.device, self.trace_id)
            ttnn.deallocate(self.logits)
            self.trace_id = None
            self.logits = None
