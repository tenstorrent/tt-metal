# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the two matmul calls of Llama 3.2 1B: a width-sharded `a` in L1, a width-sharded result, with and
without a 1D program config.

  - both calls, then a program of tt-metal's own (`to_layout` to row-major, untagged transfers) on the sharded
    result, all in one device session (the kernels hand their NoC tag back on the sharded path too);
  - under a 1D config a sharded result's shards are the config's `[per_core_M * 32, per_core_N * 32]`, on the
    caller's cores, even where the caller's shard shape says otherwise.
"""

import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    program_config,
    put,
    read,
    read_untilized,
    reference,
    sharded_memory_config,
)
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul import matmul


def _width_sharded(shard, cores):
    """Width shards on `cores` cores of the first row, from core (0, 0)."""
    return sharded_memory_config(ttnn.ShardStrategy.WIDTH, shard, (cores, 1))


def _llama_operands(device, seed=0):
    torch.manual_seed(seed)
    ta = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16)
    tb = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    a = put(ta, device, memory_config=_width_sharded((32, 32), 2))
    b = put(tb, device)
    return ta, tb, a, b


def _config_1d(per_core_N=2):
    return program_config(
        "1d",
        compute_with_storage_grid_size=(2, 1),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=2,
        per_core_M=1,
        per_core_N=per_core_N,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


def test_llama_calls_one_session(device):
    """Llama's two calls back to back, then tt-metal's untilize of each sharded result, in one session."""
    ta, tb, a, b = _llama_operands(device)
    where = _width_sharded((32, 64), 2)
    expected = reference(ta, tb)
    with_config = matmul(a, b, memory_config=where, dtype=ttnn.bfloat16, program_config=_config_1d())
    without = matmul(a, b, memory_config=where, dtype=ttnn.bfloat16)
    for out in (with_config, without):
        assert out.memory_config() == where
        got = read_untilized(out)
        assert got.shape == expected.shape
        assert_with_pcc(expected, got, 0.99)


def test_shard_shape_from_config(device):
    """A 1D config with per_core_N = 4 and a caller's config of 2 x (32, 64) shards: the result has the config's
    (32, 128) shards on the caller's cores, and the right values."""
    ta, tb, a, b = _llama_operands(device, seed=1)
    out = matmul(
        a,
        b,
        memory_config=_width_sharded((32, 64), 2),
        dtype=ttnn.bfloat16,
        program_config=_config_1d(per_core_N=4),
    )
    assert tuple(out.memory_config().shard_spec.shape) == (32, 128)
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    assert_with_pcc(reference(ta, tb), read(out), 0.99)
