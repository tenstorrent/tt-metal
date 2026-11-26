# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler, host_seed, host_settings
from models.experimental.alpamayo2_edge.tt.trace import TtTrace


class TtTracedDecode:
    """The language model's decode step, replayed from a trace (``TtTrace``).

    The step decodes the token in ``sampler.token`` and draws the next one there, so a chain of
    thought never takes its tokens through the host. The host writes the cache index, rotary position
    and seed before every step, and a token of its own when it sets one; it reads back the drawn token,
    and the logits only when asked.
    """

    def __init__(self, device, model: TtLanguageModel, rope: TtDecodeRope, sampler: TtTokenSampler):
        self.model = model
        self.rope = rope
        self.sampler = sampler
        self.inputs = [ttnn.to_device(t, device) for t in self._host_inputs(0, 0)]
        self.settings = None
        self.read_logits = False
        self.trace = TtTrace(device, self._step, self._to_host)

    @staticmethod
    def _host_inputs(cache_index: int, rope_position: int) -> list[ttnn.Tensor]:
        return [TtLayerKVCache.host_index(cache_index), TtDecodeRope.host_position(rope_position)]

    def _step(self):
        cache_index, rope_position = self.inputs
        x = self.model.embed(self.sampler.token, DECODE_MEMORY_CONFIG)
        return self.model.decode(x, *self.rope.cos_sin(rope_position), cache_index, self.sampler)

    def _to_host(self, outputs) -> tuple[int, torch.Tensor | None]:
        logits, token = outputs
        return int(ttnn.to_torch(token).reshape(-1)[0]), (
            TtLanguageModel.logits_to_torch(logits) if self.read_logits else None
        )

    def __call__(
        self,
        cache_index: int,
        rope_position: int,
        seed: int,
        *,
        temperature: float,
        top_p: float,
        token: int | None = None,
        read_logits: bool = False,
    ) -> tuple[int, torch.Tensor | None]:
        """Writes the step's token to the KV cache at ``cache_index``: ``token`` if given, else the one
        the previous step drew. Returns the token drawn after it, which the next step reads, and the
        logits it was drawn from ``[vocab]`` if ``read_logits``."""
        writes = list(zip(self._host_inputs(cache_index, rope_position), self.inputs))
        writes.append((host_seed(seed), self.sampler.seed))
        if token is not None:
            writes.append((TtLanguageModel.host_token(token), self.sampler.token))
        if self.settings != (temperature, top_p):
            writes += zip(host_settings(temperature, top_p), self.sampler.settings)
            self.settings = (temperature, top_p)
        for host, device_input in writes:
            ttnn.copy_host_to_device_tensor(host, device_input)
        self.read_logits = read_logits
        return self.trace()

    def release(self):
        self.trace.release()
