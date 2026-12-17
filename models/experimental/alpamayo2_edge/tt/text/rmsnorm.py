# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import norm_compute_config
from models.experimental.alpamayo2_edge.tt.weights import as_row_major_norm_weight


class TtTextRMSNorm(LightweightModule):
    def __init__(self, device, config: TextConfig, state_dict, prefix):
        super().__init__()
        self.eps = config.eps
        # bf16 accumulation keeps the RMS statistics within bf16 tolerance over the hidden width and runs faster.
        self.compute_config = norm_compute_config(device, fp32_accumulation=False)
        self.weight = as_row_major_norm_weight(state_dict[f"{prefix}weight"], device)

    def forward(self, x, memory_config, program_config=None):
        """Does not consume ``x``. A sharded ``x`` takes a sharded ``program_config`` and keeps its shards."""
        return ttnn.rms_norm(
            x,
            epsilon=self.eps,
            weight=self.weight,
            memory_config=memory_config,
            program_config=program_config,
            compute_kernel_config=self.compute_config,
        )
