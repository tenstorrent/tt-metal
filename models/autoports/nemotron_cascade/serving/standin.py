# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A tiny host recurrence to test TT plugin scheduling independently of TT kernels."""

import torch

from ..tt.generator import Generator
from ..tt.generator_vllm import CascadeForCausalLM


class ToyRecurrence:
    def __init__(self, batch_size):
        self.states = [0] * batch_size
        self.weights = torch.randint(0, 256, (256, 256), generator=torch.Generator().manual_seed(389))
        self.logits = torch.full((256, 131072), -100.0)
        self.logits[torch.arange(256), torch.arange(256) + 1000] = 100.0

    def allocate_cache(self, pages, block):
        self.pages = pages
        self.block = block

    def prefill(self, tokens, pos, slot, table):
        if not 0 <= int(table[(pos + tokens.numel() - 1) // self.block]) < self.pages:
            raise ValueError("Invalid KV page")
        state = self.states[slot] if pos else 0
        for token in tokens.tolist():
            state = self.weights[state, token % 256].item()
        self.states[slot] = state
        return self.logits[state]

    def decode(self, tokens, positions, slots, page_table):
        result = []
        for row, (pos, slot) in enumerate(zip(positions.tolist(), slots, strict=True)):
            result.append(self.logits[0] if pos == -1 else self.prefill(tokens[row], pos, slot, page_table[row]))
        return torch.stack(result)


class StandinForCausalLM(CascadeForCausalLM):
    @staticmethod
    def factory(mesh_device, hf_config, batch_size, context):
        return Generator(ToyRecurrence(batch_size), batch_size, context)
