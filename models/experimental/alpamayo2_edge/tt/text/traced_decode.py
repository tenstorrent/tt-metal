# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.text.positions import TtDecodePositions
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope
from models.experimental.alpamayo2_edge.tt.text.sampling import PendingToken, TtTokenSampler
from models.experimental.alpamayo2_edge.tt.trace import TtTrace


class TtTracedDecode:
    """The language model's decode step, replayed from a trace (``TtTrace``).

    The step decodes the token in ``sampler.token`` at ``positions`` and draws the next one there, then
    advances ``positions`` and the sampler's seed, all on device: after ``start`` writes them for a prompt,
    the host writes nothing between steps unless it forces a token. ``launch`` leaves the device running
    while the drawn token comes back, so the host can queue the next step before it looks at this one.
    """

    def __init__(
        self,
        device,
        model: TtLanguageModel,
        rope: TtDecodeRope,
        sampler: TtTokenSampler,
        positions: TtDecodePositions,
    ):
        self.model = model
        self.rope = rope
        self.sampler = sampler
        self.positions = positions
        self.trace = TtTrace(device, self._step, TtLanguageModel.step_to_host)

    def _step(self):
        x = self.model.embed(self.sampler.token, DECODE_MEMORY_CONFIG)
        positions = self.positions
        out = self.model.decode(x, *self.rope.cos_sin(positions.rope_position), positions.cache_index, self.sampler)
        positions.advance()
        ttnn.plus_one(self.sampler.seed)
        return out

    def start(self, cache_index: int, rope_delta: int, seed: int):
        """Makes the next step decode at ``cache_index`` of a prompt with ``rope_delta`` and draw with ``seed``;
        each later step takes the next index and seed."""
        self.positions.write(cache_index, rope_delta)
        self.sampler.set_seed(seed)

    def __call__(self, *, token: int | None = None, read_logits: bool = False) -> tuple[torch.Tensor | None, int]:
        """Decodes ``token`` if given, else the one the previous step drew, and waits for it. Returns the
        logits after it ``[vocab]`` if ``read_logits``, and the token drawn from them, which the next step
        reads."""
        if token is not None:
            self.sampler.set_token(token)
        return self.trace(read_logits=read_logits)

    def launch(self, token: int | None = None) -> PendingToken:
        """Decodes ``token`` if given, else the one the previous step drew, without waiting for it; returns
        its draw on the way."""
        if token is not None:
            self.sampler.set_token(token)
        return self.trace(wait=False)[1]

    def release(self):
        self.trace.release()
