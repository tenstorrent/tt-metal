# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.expert.model_config import (
    EXPERT_MEMORY_CONFIG,
    expert_norm_program_config,
    expert_residual_memory_config,
)
from models.experimental.alpamayo2_edge.tt.text.rmsnorm import TtTextRMSNorm


class TtExpertRMSNorm(LightweightModule):
    """The RMSNorm over the action tokens' residual blocks (``expert_residual_memory_config``), its output
    interleaved in L1 for the 1D matmuls that read it."""

    def __init__(self, device, config: TextConfig, state_dict, prefix):
        super().__init__()
        self.norm = TtTextRMSNorm(device, config, state_dict, prefix)

    def forward(self, x):
        """Does not consume ``x``."""
        rows, hidden = x.shape[-2], x.shape[-1]
        normed = self.norm(x, expert_residual_memory_config(rows, hidden), expert_norm_program_config(rows, hidden))
        out = ttnn.to_memory_config(normed, EXPERT_MEMORY_CONFIG)
        ttnn.deallocate(normed)
        return out
