# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prompt K/V reuse of the fast mode (Fast-dLLM, arXiv 2505.22618).

Attention is bidirectional, so the prompt's keys and values change with the answer. They change little from step to
step: most steps can take them from an earlier full step and run the generated positions only.
"""

import ttnn


class PromptKV:
    """One layer's keys (after RoPE) and values of the first ``prompt_length`` positions, on device."""

    def __init__(self, *, num_local_heads, head_dim, prompt_length, total_length, dtype, mesh_device):
        self._prompt_length = prompt_length
        self._total_length = total_length
        shape = ttnn.Shape([1, num_local_heads, prompt_length, head_dim])
        self._stored = [
            ttnn.allocate_tensor_on_device(shape, dtype, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG)
            for _ in range(2)
        ]

    def join(self, k, v):
        """Keys and values of the whole sequence. A full step's prompt part is stored; a short step gets it back."""
        if k.shape[2] == self._total_length:
            for new, stored in zip((k, v), self._stored):
                _, heads, _, width = new.shape
                ttnn.copy(ttnn.slice(new, [0, 0, 0, 0], [1, heads, self._prompt_length, width]), stored)
            return k, v
        return tuple(
            ttnn.concat([stored, new], dim=2, memory_config=ttnn.L1_MEMORY_CONFIG)
            for new, stored in zip((k, v), self._stored)
        )
