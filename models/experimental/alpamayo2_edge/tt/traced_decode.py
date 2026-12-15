# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from models.experimental.alpamayo2_edge.tt.positions import TtDecodePositions
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler
from models.experimental.alpamayo2_edge.tt.trace import PendingToken, TtTrace


class TtTracedDecode:
    """The language model's decode step, replayed from a trace (``TtTrace``).

    The step decodes the token in ``sampler.token`` at ``positions``, draws the next one there, the anchor
    at ``positions.anchor_position``, and advances ``positions``, all on device: once the host writes the
    positions and the sampler's seed for a prompt, it writes nothing between steps unless it forces a
    token. ``launch`` leaves the device running while the drawn token comes back, so the host can queue the
    next step before it looks at this one; ``queue`` reads nothing back.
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
        self.trace = TtTrace(device, self._step)

    def _step(self):
        x = self.model.embed(self.sampler.token, DECODE_MEMORY_CONFIG)
        positions = self.positions
        logits, drawn = self.model.decode(
            x, *self.rope.cos_sin(positions.rope_position), positions.cache_index, self.sampler
        )
        token = self.sampler.anchor_at(drawn, positions.rope_position, positions.anchor_position)
        positions.advance()
        return logits, token

    def _set_token(self, token: int | None):
        if token is not None:
            self.sampler.set_token(token)

    def launch(self, token: int | None = None) -> PendingToken:
        """Decodes ``token`` if given, else the one the previous step drew, without waiting for it; returns
        the token it draws, on its way to the host."""
        self._set_token(token)
        return self.trace(lambda outputs: PendingToken(outputs[1]))

    def queue(self, token: int | None = None):
        """Decodes ``token`` if given, else the one the previous step drew, reading nothing back."""
        self._set_token(token)
        self.trace()

    def read_logits(self, token: int) -> torch.Tensor:
        """Decodes ``token`` and waits for the logits after it, ``[vocab]``."""
        self._set_token(token)
        return self.trace(lambda outputs: TtLanguageModel.logits_to_torch(outputs[0]))

    def release(self):
        self.trace.release()
