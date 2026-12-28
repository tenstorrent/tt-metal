# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Program-cache regression tests for ttnn.concat (ConcatDeviceOperation).

Pins the cache-keying granularity so it can be verified BEFORE and AFTER
removing ConcatDeviceOperation::compute_program_hash. The custom hash keyed on
dim, groups, output_mem_config, sub_core_grids, factory.index(),
input_tensors.size() and each input/output TensorSpec (full shapes). The
framework default hashes all attributes plus the entire input_tensors vector
(count + each TensorSpec), so entry counts must be identical:

- Same config -> reuse (1 entry); different data alone must NOT re-key.
- Different dim / shape / dtype / number-of-inputs -> distinct entries.

Concat's custom hash was originally added for the weak-boost-hash collision
(PR #45144 / issue #47602); the default combiner is now splitmix64 plus a
collision-free canonical key, so the default is strictly stronger.
"""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_program_cache_flat, assert_with_pcc


@pytest.fixture
def isolate_program_cache(device):
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    yield
    device.disable_and_clear_program_cache()


def run_concat(device, shapes, dim, dtype=ttnn.bfloat16, seed=0):
    """Concat a list of tensors inside the cache counter; return (torch_ref, tt_out)."""
    torch.manual_seed(seed)
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    torch_inputs = [torch.rand(s, dtype=torch_dtype) for s in shapes]
    torch_ref = torch.cat(torch_inputs, dim=dim)

    tt_inputs = [ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device) for t in torch_inputs]
    with device.cache_entries_counter.measure():
        tt_out = ttnn.concat(tt_inputs, dim=dim)
    tt_out = ttnn.to_torch(tt_out)
    return torch_ref, tt_out


def test_concat_cache_reuse_same_config(device, isolate_program_cache):
    """Same shapes/dim/dtype twice with different data -> 1 entry, different outputs."""
    shapes = [(1, 1, 32, 64), (1, 1, 32, 64)]

    ref1, out1 = run_concat(device, shapes, dim=3, seed=0)
    assert_with_pcc(ref1, out1, 0.9999)
    ref2, out2 = run_concat(device, shapes, dim=3, seed=42)
    assert_with_pcc(ref2, out2, 0.9999)

    assert device.cache_entries_counter.total == 1
    assert not torch.equal(out1, out2)


def test_concat_cache_miss_different_dim(device, isolate_program_cache):
    """Different concat dim -> 2 entries."""
    shapes = [(1, 1, 32, 64), (1, 1, 32, 64)]

    ref1, out1 = run_concat(device, shapes, dim=3)
    assert_with_pcc(ref1, out1, 0.9999)
    ref2, out2 = run_concat(device, shapes, dim=2)
    assert_with_pcc(ref2, out2, 0.9999)

    assert device.cache_entries_counter.total == 2


def test_concat_cache_miss_different_input_partition_same_output(device, isolate_program_cache):
    """Different input partitioning, SAME concatenated output shape -> 2 entries.

    Both invocations concat along dim=3 to the identical output (1, 1, 32, 128),
    but partition the inputs differently: [96]+[32] vs [64]+[64]. A key derived
    only from the output spec would collide here; distinct entries prove each
    input TensorSpec (per-input geometry) is part of the cache key.
    """
    ref1, out1 = run_concat(device, [(1, 1, 32, 96), (1, 1, 32, 32)], dim=3)
    assert_with_pcc(ref1, out1, 0.9999)
    ref2, out2 = run_concat(device, [(1, 1, 32, 64), (1, 1, 32, 64)], dim=3)
    assert_with_pcc(ref2, out2, 0.9999)

    assert out1.shape == out2.shape  # identical output spec
    assert device.cache_entries_counter.total == 2


def test_concat_cache_miss_different_dtype(device, isolate_program_cache):
    """Same shapes/dim, different dtype -> 2 entries."""
    shapes = [(1, 1, 32, 64), (1, 1, 32, 64)]

    ref1, out1 = run_concat(device, shapes, dim=3, dtype=ttnn.bfloat16)
    assert_with_pcc(ref1, out1, 0.9999)
    ref2, out2 = run_concat(device, shapes, dim=3, dtype=ttnn.float32)
    assert_with_pcc(ref2, out2, 0.9999)

    assert device.cache_entries_counter.total == 2


def test_concat_cache_miss_different_num_inputs_same_output(device, isolate_program_cache):
    """Different input COUNT, SAME concatenated output shape -> 2 entries.

    Both invocations concat along dim=3 to the identical output (1, 1, 32, 128),
    but differ only in the number of inputs: 2 tensors ([64]+[64]) vs 3 tensors
    ([32]+[32]+[64]). Holding the output constant isolates input-vector LENGTH:
    distinct entries prove the full input_tensors vector (including its size) is
    keyed, not just the derived output.
    """
    ref1, out1 = run_concat(device, [(1, 1, 32, 64), (1, 1, 32, 64)], dim=3)
    assert_with_pcc(ref1, out1, 0.9999)
    ref2, out2 = run_concat(device, [(1, 1, 32, 32), (1, 1, 32, 32), (1, 1, 32, 64)], dim=3)
    assert_with_pcc(ref2, out2, 0.9999)

    assert out1.shape == out2.shape  # identical output spec
    assert device.cache_entries_counter.total == 2


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bf8"])
def test_concat_runtime_rows_flat_cache(device, isolate_program_cache, dtype):
    """With runtime_rows a width concat serves every row count from one program, bit-exact per row count; rows
    below and above one tile row per core included."""
    grid = device.compute_with_storage_grid_size()
    widths = (1344, 192)

    def run(rows):
        torch_inputs = [torch.rand((1, 1, rows, w), dtype=torch.bfloat16) for w in widths]
        tt_inputs = [ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device) for t in torch_inputs]
        expected = torch.cat([ttnn.to_torch(t) for t in tt_inputs], dim=-1)
        assert torch.equal(ttnn.to_torch(ttnn.concat(tt_inputs, dim=-1, runtime_rows=True)), expected), rows

    assert_program_cache_flat(device, run, [512, 32, 288, 32 * (grid.x * grid.y + 3)])
    assert device.num_program_cache_entries() == 1
