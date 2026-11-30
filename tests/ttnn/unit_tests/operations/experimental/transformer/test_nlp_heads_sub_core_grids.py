# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""nlp_create_qkv_heads and nlp_concat_heads with sub_core_grids keep every kernel on the given cores, which need not
be one rectangle at the origin. The placed tests run under a sub-device manager whose only sub-device is those cores,
so Metal refuses any program with a kernel elsewhere."""

import contextlib

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

HEAD_DIM = 64
REFUSED = "in no sub-device of the loaded sub-device manager"

# (batch, seq_len, num_q_heads, num_kv_heads, separate_kv, transpose_k_heads, runtime_rows). 37 or 38 tile rows split
# unevenly over the 16 or 20 cores of two columns; 3 tile rows split per head instead. Over the first and last columns,
# some case ends group 1 inside the first column, one exactly at its end (24 blocks on 8 rows, 30 on 10) and some
# inside the last. Without placement every case uses more cores than two columns hold.
QKV_CASES = {
    "fused": (2, 19 * 32, 8, 2, False, False, False),
    "fused_30_rows": (1, 30 * 32, 8, 2, False, False, False),
    "fused_per_head": (1, 3 * 32, 8, 2, False, False, False),
    "separate_kv": (1, 37 * 32, 8, 2, True, False, False),
    "q_only_per_head": (1, 3 * 32, 8, 0, False, False, False),
    "transpose_k": (1, 37 * 32, 8, 2, False, True, False),
    "runtime_rows": (1, 37 * 32, 8, 2, False, False, True),
    "runtime_rows_per_head": (1, 3 * 32, 8, 2, False, False, True),
}

# (batch, num_heads, seq_len, runtime_rows), with the same row counts as above.
CONCAT_CASES = {
    "rows": (2, 8, 19 * 32, False),
    "rows_30": (1, 8, 30 * 32, False),
    "per_head": (1, 8, 3 * 32, False),
    "runtime_rows": (1, 8, 37 * 32, True),
    "runtime_rows_per_head": (1, 8, 3 * 32, True),
}


def last_two_columns(device):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(grid.x - 2, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})


def first_and_last_columns(device):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, grid.y - 1)),
            ttnn.CoreRange(ttnn.CoreCoord(grid.x - 1, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1)),
        ]
    )


def all_but_last_two_columns(device):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 3, grid.y - 1))})


# One range off the origin, a set of two ranges, and a rectangle at the origin.
PLACEMENTS = {
    "last_two_columns": last_two_columns,
    "first_and_last_columns": first_and_last_columns,
    "all_but_last_two_columns": all_but_last_two_columns,
}


@contextlib.contextmanager
def only_sub_device(device, cores):
    manager = device.create_sub_device_manager([ttnn.SubDevice([cores])], 0)
    try:
        device.load_sub_device_manager(manager)
        yield
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)


def to_device(device, tensor):
    return ttnn.from_torch(
        tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def make_qkv_inputs(device, case):
    batch, seq_len, num_q_heads, num_kv_heads, separate_kv, _, _ = QKV_CASES[case]
    torch.manual_seed(0)
    if separate_kv:
        q = torch.randn(batch, 1, seq_len, num_q_heads * HEAD_DIM, dtype=torch.bfloat16)
        kv = torch.randn(batch, 1, seq_len, 2 * num_kv_heads * HEAD_DIM, dtype=torch.bfloat16)
        return q, kv, to_device(device, q), to_device(device, kv)
    q = torch.randn(batch, 1, seq_len, (num_q_heads + 2 * num_kv_heads) * HEAD_DIM, dtype=torch.bfloat16)
    return q, None, to_device(device, q), None


def run_qkv(case, q, kv, sub_core_grids=None):
    _, _, num_q_heads, num_kv_heads, _, transpose_k_heads, runtime_rows = QKV_CASES[case]
    outputs = ttnn.experimental.nlp_create_qkv_heads(
        q,
        kv,
        num_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        transpose_k_heads=transpose_k_heads,
        runtime_rows=runtime_rows,
        sub_core_grids=sub_core_grids,
    )
    # A Q-only call has no K or V heads.
    return [ttnn.to_torch(output) for output in outputs[: 3 if num_kv_heads else 1]]


def check_qkv(case, q, kv, got):
    batch, seq_len, num_q_heads, num_kv_heads, _, transpose_k_heads, _ = QKV_CASES[case]
    if kv is None:
        q, k, v = torch.split(q, [num_q_heads * HEAD_DIM, num_kv_heads * HEAD_DIM, num_kv_heads * HEAD_DIM], dim=-1)
    else:
        k, v = torch.split(kv, [num_kv_heads * HEAD_DIM, num_kv_heads * HEAD_DIM], dim=-1)

    def heads(x, count):
        return x.reshape(batch, seq_len, count, HEAD_DIM).transpose(1, 2)

    k = heads(k, num_kv_heads)
    expected = [heads(q, num_q_heads), k.transpose(-2, -1) if transpose_k_heads else k, heads(v, num_kv_heads)]
    for name, actual, reference in zip("QKV", got, expected):
        assert torch.equal(actual, reference), f"{case}: {name} heads differ"


def make_heads_input(device, case):
    batch, num_heads, seq_len, _ = CONCAT_CASES[case]
    torch.manual_seed(0)
    x = torch.randn(batch, num_heads, seq_len, HEAD_DIM, dtype=torch.bfloat16)
    return x, to_device(device, x)


def run_concat(case, x, sub_core_grids=None):
    output = ttnn.experimental.nlp_concat_heads(x, runtime_rows=CONCAT_CASES[case][3], sub_core_grids=sub_core_grids)
    return ttnn.to_torch(output)


def check_concat(case, x, got):
    batch, num_heads, seq_len, _ = CONCAT_CASES[case]
    expected = x.transpose(1, 2).reshape(batch, 1, seq_len, num_heads * HEAD_DIM)
    assert torch.equal(got, expected), f"{case}: concatenated heads differ"


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("case", QKV_CASES)
@skip_for_slow_dispatch()
def test_nlp_create_qkv_heads_on_sub_core_grids(device, case, placement):
    cores = PLACEMENTS[placement](device)
    q, kv, q_device, kv_device = make_qkv_inputs(device, case)
    with only_sub_device(device, cores):
        got = run_qkv(case, q_device, kv_device, sub_core_grids=cores)
    check_qkv(case, q, kv, got)


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("case", CONCAT_CASES)
@skip_for_slow_dispatch()
def test_nlp_concat_heads_on_sub_core_grids(device, case, placement):
    cores = PLACEMENTS[placement](device)
    x, x_device = make_heads_input(device, case)
    with only_sub_device(device, cores):
        got = run_concat(case, x_device, sub_core_grids=cores)
    check_concat(case, x, got)


@skip_for_slow_dispatch()
def test_nlp_heads_without_sub_core_grids_are_refused_on_the_split(device, expect_error):
    # The control for the two tests above: the same manager refuses the default placement.
    cores = last_two_columns(device)
    _, _, q_device, kv_device = make_qkv_inputs(device, "fused")
    _, x_device = make_heads_input(device, "rows")
    with only_sub_device(device, cores):
        with expect_error(RuntimeError, REFUSED):
            run_qkv("fused", q_device, kv_device)
        with expect_error(RuntimeError, REFUSED):
            run_concat("rows", x_device)


@pytest.mark.parametrize("case", QKV_CASES)
@skip_for_slow_dispatch()
def test_nlp_create_qkv_heads_without_sub_core_grids(device, case):
    q, kv, q_device, kv_device = make_qkv_inputs(device, case)
    check_qkv(case, q, kv, run_qkv(case, q_device, kv_device))


@pytest.mark.parametrize("case", CONCAT_CASES)
@skip_for_slow_dispatch()
def test_nlp_concat_heads_without_sub_core_grids(device, case):
    x, x_device = make_heads_input(device, case)
    check_concat(case, x, run_concat(case, x_device))


@skip_for_slow_dispatch()
def test_nlp_heads_sub_core_grids_keys_the_program_cache(device):
    # The same call needs one program without sub_core_grids and one per set, even for two sets of the same size.
    # runtime_rows hashes its own field list.
    device.enable_program_cache()
    placements = (None, last_two_columns(device), first_and_last_columns(device))
    for case in ("fused", "runtime_rows"):
        q, kv, q_device, kv_device = make_qkv_inputs(device, case)
        for sub_core_grids in placements:
            entries = device.num_program_cache_entries()
            check_qkv(case, q, kv, run_qkv(case, q_device, kv_device, sub_core_grids))
            assert device.num_program_cache_entries() == entries + 1, f"qkv {case}: reused a program"
    for case in ("rows", "runtime_rows"):
        x, x_device = make_heads_input(device, case)
        for sub_core_grids in placements:
            entries = device.num_program_cache_entries()
            check_concat(case, x, run_concat(case, x_device, sub_core_grids))
            assert device.num_program_cache_entries() == entries + 1, f"concat {case}: reused a program"


@pytest.mark.parametrize("qkv_case, concat_case", [("fused", "rows"), ("runtime_rows", "runtime_rows")])
@skip_for_slow_dispatch()
def test_nlp_heads_empty_sub_core_grids_raise(device, qkv_case, concat_case, expect_error):
    # The runtime_rows programs would otherwise take the empty set and never run.
    empty = ttnn.CoreRangeSet([])
    _, _, q_device, kv_device = make_qkv_inputs(device, qkv_case)
    _, x_device = make_heads_input(device, concat_case)
    with expect_error(RuntimeError, "nlp_create_qkv_heads needs a non-empty sub_core_grids"):
        run_qkv(qkv_case, q_device, kv_device, sub_core_grids=empty)
    with expect_error(RuntimeError, "nlp_concat_heads needs a non-empty sub_core_grids"):
        run_concat(concat_case, x_device, sub_core_grids=empty)


@skip_for_slow_dispatch()
def test_nlp_create_qkv_heads_sub_core_grids_sub_tile_head_dim_raises(device, expect_error):
    # head_dim 16 takes the row-major route, whose permute takes no placement.
    x = to_device(device, torch.randn(1, 1, 32, 6 * 16, dtype=torch.bfloat16))
    with expect_error(RuntimeError, "does not support sub_core_grids with a sub-tile head_dim"):
        ttnn.experimental.nlp_create_qkv_heads(
            x, None, num_heads=2, num_kv_heads=2, transpose_k_heads=False, sub_core_grids=last_two_columns(device)
        )


@skip_for_slow_dispatch()
def test_nlp_create_qkv_heads_sub_core_grids_sharded_input_raises(device, expect_error):
    # A sharded input runs where its shards are.
    num_q_heads, num_kv_heads = 16, 8
    width = (num_q_heads + 2 * num_kv_heads) * HEAD_DIM
    shard_grid = ttnn.num_cores_to_corerangeset(num_kv_heads, device.compute_with_storage_grid_size(), True)
    shard_spec = ttnn.ShardSpec(shard_grid, [32, width // num_kv_heads], ttnn.ShardOrientation.ROW_MAJOR)
    x = ttnn.from_torch(
        torch.randn(1, 1, 32, width, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard_spec),
    )
    output_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    with expect_error(RuntimeError, "does not support sub_core_grids with a sharded input"):
        ttnn.experimental.nlp_create_qkv_heads(
            x,
            None,
            num_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            transpose_k_heads=False,
            memory_config=output_config,
            sub_core_grids=last_two_columns(device),
        )


@skip_for_slow_dispatch()
def test_nlp_concat_heads_sub_core_grids_sub_tile_head_dim_raises(device, expect_error):
    # A head dim of 16 takes the row-major route, whose permute takes no placement.
    x = to_device(device, torch.randn(1, 2, 32, 16, dtype=torch.bfloat16))
    with expect_error(RuntimeError, "sub_core_grids needs a head dim that is a multiple of"):
        ttnn.experimental.nlp_concat_heads(x, sub_core_grids=last_two_columns(device))


@skip_for_slow_dispatch()
def test_nlp_concat_heads_sub_core_grids_sharded_input_raises(device, expect_error):
    # A sharded input runs where its shards are.
    num_heads, rows = 32, 32
    shard_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))])
    x = ttnn.from_torch(
        torch.randn(1, num_heads, rows, HEAD_DIM, dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(shard_grid, [num_heads * rows // 4, HEAD_DIM], ttnn.ShardOrientation.COL_MAJOR),
        ),
    )
    output_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1)
    with expect_error(RuntimeError, "does not support sub_core_grids with a sharded input"):
        ttnn.experimental.nlp_concat_heads(x, memory_config=output_config, sub_core_grids=last_two_columns(device))
