# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.expert.model_config import (
    EXPERT_MEMORY_CONFIG,
    expert_norm_memory_config,
    expert_norm_program_config,
)
from models.experimental.alpamayo2_edge.tt.text.rmsnorm import TtTextRMSNorm


class TtExpertRMSNorm(LightweightModule):
    """The RMSNorm over the action tokens' block shards (``expert_norm_memory_config``), its input and output
    interleaved in L1: interleaved, the norm runs on one core per tile row."""

    def __init__(self, device, config: TextConfig, state_dict, prefix):
        super().__init__()
        self.norm = TtTextRMSNorm(device, config, state_dict, prefix)

    def forward(self, x):
        """Does not consume ``x``."""
        rows, hidden = x.shape[-2], x.shape[-1]
        shards = expert_norm_memory_config(rows, hidden)
        sharded = ttnn.to_memory_config(x, shards)
        normed = self.norm(sharded, shards, expert_norm_program_config(rows, hidden))
        ttnn.deallocate(sharded)
        out = ttnn.to_memory_config(normed, EXPERT_MEMORY_CONFIG)
        ttnn.deallocate(normed)
        return out
