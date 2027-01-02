# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

import ttnn
from tests.sweep_framework.sweeps.transformer.split_query_key_value_and_split_heads import (
    split_query_key_value_and_split_heads as sweep,
)


@pytest.mark.parametrize("transpose_key", [False, True])
def test_grouped_query_sweep(device, transpose_key):
    spec = next(
        sweep.gen_split_qkv_heads_spec(
            input_shape_list=[[1, 64, 192]],
            num_heads_list=[4],
            num_kv_heads_list=[1],
            transpose_key_list=[transpose_key],
        )
    )
    assert spec["hidden_size"] == 192
    vector = dict(
        input_spec=spec,
        input_a_dtype=ttnn.bfloat16,
        input_layout=ttnn.TILE_LAYOUT,
        input_a_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    invalid, reason = sweep.invalidate_vector(vector)
    assert not invalid, reason
    (passed, message), _ = sweep.run(**vector, device=device)
    assert passed, message
