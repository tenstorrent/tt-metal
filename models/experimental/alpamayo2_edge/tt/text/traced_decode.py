# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope
from models.experimental.alpamayo2_edge.tt.trace import TtTrace


class TtTracedDecode:
    """The language model's decode step, replayed from a trace (``TtTrace``).

    The step reads its token, cache index and rotary position from device tensors allocated
    here, before any trace is captured, and overwritten from the host before every step.
    """

    def __init__(self, device, model: TtLanguageModel, rope: TtDecodeRope):
        self.model = model
        self.rope = rope
        self.inputs = [ttnn.to_device(t, device) for t in self._host_inputs(0, 0, 0)]
        self.trace = TtTrace(device, self._step, TtLanguageModel.logits_to_torch)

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
        return self.trace()

    def release(self):
        self.trace.release()
