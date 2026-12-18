# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Random-weight test model. Only the small output projection runs on TT.

Paged CPU token history feeds a four-token random feature model. Constrain
the random text to one bounded Inkling message so the real tokenizer,
parsers, scheduler and host sampler can be exercised. No semantic ability.
"""

import torch

from ..tt.generator_vllm import VOCAB

MODEL, TEXT, END_SAMPLING, END_MESSAGE = 200001, 200004, 200006, 200010


class RandomGenerator:
    def __init__(self, mesh_device, checkpoint, max_batch_size, max_seq_len):
        import ttnn

        self.mesh = mesh_device
        rng = torch.Generator().manual_seed(1337)
        self.embeddings = torch.randn(1024, 8, generator=rng)
        self.weight = ttnn.from_torch(
            torch.randn(32, 128, generator=rng) * 0.25,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=1),
        )

    def allocate_cache(self, num_blocks, block_size):
        self.block_size = block_size
        self.cache = torch.zeros(num_blocks, block_size, dtype=torch.int32)
        return self.cache

    def _project(self, features):
        import ttnn

        x = ttnn.from_torch(
            features,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        return ttnn.to_torch(ttnn.matmul(x, self.weight), mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=1))

    def _step(self, tokens, starts, ends, page_table, *, decode):
        batch = len(tokens)
        x = torch.zeros(32, 32)
        fields = []
        for row, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
            if start < 0:
                fields.append(None)
                continue
            pos = torch.arange(max(0, min(start, end - 4)), end)
            pages = page_table[row, pos // self.block_size].long()
            offsets = pos % self.block_size
            n = end - start
            self.cache[pages[-n:], offsets[-n:]] = tokens[row] if decode else tokens[row, start:end]
            history = self.cache[pages[-4:], offsets[-4:]]
            x[row, -len(history) * 8 :] = self.embeddings[history.long() % 1024].flatten()
            last = int(history[-1])
            if last == END_MESSAGE:
                fields.append(END_SAMPLING if decode else MODEL)
            elif last == MODEL:
                fields.append(TEXT)
            elif decode and end % 32 == 0 and last != TEXT:
                fields.append(END_MESSAGE)
            else:
                fields.append(None)
        scores = self._project(x)
        logits = torch.full((batch, VOCAB), -torch.inf)
        for row, marker in enumerate(fields):
            if marker is None:
                logits[row, :90] = scores[row, :90].float()
            else:
                logits[row, marker] = 0
        return logits

    def prefill(self, tokens, starts, ends, page_table):
        return self._step(tokens, starts, ends, page_table, decode=False)

    def decode(self, tokens, positions, page_table, *, trace):
        if trace:
            raise ValueError("The stand-in uses eager decode")
        return self._step(tokens, positions, positions + 1, page_table, decode=True)

    def warmup_prefill(self):
        self._project(torch.zeros(32, 32))

    def warmup_decode(self, *, trace):
        if trace:
            raise ValueError("The stand-in uses eager decode")
        self._project(torch.zeros(32, 32))

    def close(self):
        self.weight = None
