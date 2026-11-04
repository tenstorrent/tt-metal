# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""decode_matmul.lm_head_out_block_w_config: validation of the opt-in out_block_w of the decode lm_head (no device)."""

from types import SimpleNamespace

import ttnn
from models.demos.gemma4.tt.decode_matmul import lm_head_out_block_w_config


def test_out_block_w_must_divide_per_core_n(expect_error):
    grid = SimpleNamespace(x=11, y=10)  # 110 cores: per_core_N = ceil(ceil(262144 / 110) / 32) = 75
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: grid)
    with expect_error(ValueError, "must divide per_core_N=75"):
        lm_head_out_block_w_config(device, 1024, 262144, 4, ttnn.bfloat16, ttnn.bfloat16)
