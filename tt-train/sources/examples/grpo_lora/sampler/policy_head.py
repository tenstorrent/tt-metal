# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The policy head an inference worker calls once per decode iteration.

It takes the decoder's hidden states for up to 32 KV slots and returns one sampled token per slot with its log
probability under the temperature in use: the final RMS norm, the tied vocabulary projection and the draw, all
on a 1x2 mesh, with no logits crossing to the host.

    head = PolicyHead(mesh, model_path)
    head.manual_seed(9257)
    actions, logp = head(hidden)
"""

from pathlib import Path

import torch
import ttnn
from safetensors import safe_open

from ..trajectory import VOCAB
from .draw import ROWS, TokenSampler
from .projection import DIM, VocabProjection
from .tables import HELDOUT, TRAIN

__all__ = ["PolicyHead", "TRAIN", "HELDOUT"]

EPSILON = 1e-5  # Llama RMS norm


class PolicyHead:
    def __init__(self, mesh, model_path, temperature=TRAIN):
        self.mesh = mesh
        self.last_check = None
        self.repeat = ttnn.replicate_tensor_to_mesh_mapper(mesh)
        self.join = ttnn.concat_mesh_to_tensor_composer(mesh, 1)
        with safe_open(Path(model_path) / "model.safetensors", framework="pt") as f:
            self.projection = VocabProjection(mesh, f.get_tensor("model.embed_tokens.weight"))
            self.gamma = self.upload(f.get_tensor("model.norm.weight").view(1, DIM))
        self.sampler = TokenSampler(mesh, temperature)

    def upload(self, x):
        return ttnn.from_torch(
            x, device=self.mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=self.repeat
        )

    def manual_seed(self, seed):
        self.sampler.manual_seed(seed)
        return self

    def use(self, temperature):
        """Draw at another temperature, for example ``HELDOUT`` while evaluating."""
        self.sampler.use(temperature)

    def __call__(self, hidden, check=False, stats=False):
        """Sample one token per row of *hidden* (bfloat16 ``[rows, 2048]``, at most 32 rows).

        Returns the tokens and their log probabilities, both ``[rows, 1]``. The log probability is the token's
        score under the integer distribution the draw samples (see ``oracle``), which is the behaviour
        distribution the trainer's importance ratio divides by.

        ``check`` also returns the full float32 logits and audits the draw against that distribution, leaving
        the two distances it measured in ``last_check``; ``stats`` returns instead the mean magnitude of each
        row's logits, which the trainer compares its own against.
        """
        n, d = hidden.shape
        assert d == DIM and 0 < n <= ROWS and torch.isfinite(hidden).all()
        h = self.upload(torch.nn.functional.pad(hidden, (0, 0, 0, ROWS - n)))
        squares = ttnn.multiply(h, h)
        inv = ttnn.rsqrt(ttnn.add(ttnn.mean(squares, dim=-1, keepdim=True), EPSILON))
        scores = self.projection(ttnn.multiply(ttnn.multiply(h, inv), self.gamma))
        a, p = self.sampler(scores, n)
        if check:
            full = ttnn.to_torch(scores, mesh_composer=self.join)[:n, :VOCAB].float().contiguous()
            assert full.shape == (n, VOCAB)
            self.last_check = self.sampler.audit(full)
            return a, p, full
        if stats:
            # The vocabulary tail is zero-padded, so the mean over 128256 needs no masking.
            full = ttnn.to_torch(scores, mesh_composer=self.join)[:n, :VOCAB]
            return a, p, full.abs().mean(dim=1, dtype=torch.float32)
        return a, p
