# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import ttnn

from tests.sweep_framework.sweeps.eltwise.binary_complex.add_bw.add_bw import run as run_add_bw
from tests.sweep_framework.sweeps.eltwise.binary_complex.sub_bw.sub_bw import run as run_sub_bw


@pytest.mark.parametrize("run_sweep", [run_add_bw, run_sub_bw], ids=["add_bw", "sub_bw"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bfloat16", "bfloat8_b"])
def test_complex_backward_sweep_matches_torch(run_sweep, dtype, device):
    (passed, diagnostic), _ = run_sweep(
        input_shape=(32, 32),
        grad_dtype=dtype,
        input_a_dtype=dtype,
        input_b_dtype=dtype,
        input_layout=ttnn.TILE_LAYOUT,
        grad_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        input_a_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        input_b_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        device=device,
    )
    assert passed, diagnostic
