# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
The `memory_config` keyword (interleaved output in L1 or DRAM) and L1-interleaved input.

  * test_l1_interleaved: L1 / DRAM interleaved input x default / L1 interleaved output on the XTTS conditioning shapes
    ([1, 1, S, 1024] G=32, S not tile aligned) and other L1 shapes, both input layouts; plus the Float32 / bfloat8_b
    and C % 32 != 0 paths on an L1 output. The output contract (INTERLEAVED, the requested buffer type, TILE, values)
    is checked by run_group_norm.
  * test_explicit_dram_memory_config: ttnn.DRAM_MEMORY_CONFIG on an L1 input gives a DRAM output.
  * test_interleaved_out_mem_cache: the same shape twice with different output buffer types (the output accessor's
    buffer type is a compile-time arg: two programs, two correct outputs).
  * test_sharded_memory_config_errors: out of place, a sharded input refuses an interleaved memory config
    (ValueError); its own config keeps the shard spec. A sharded config placing every shard on the same core, and in
    place, where memory_config is ignored, are in test_group_norm_native_parity.py.
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    EPS,
    TOLERANCES,
    block_shard_memory_config,
    check_output,
    create_ttnn_input_tensor,
    group_norm_plan,
    run_group_norm,
    torch_group_norm,
)

pytestmark = pytest.mark.use_module_device

AXES = dict(
    dtype=ttnn.bfloat16,
    affine="gamma_beta",
    affine_dtype=ttnn.bfloat16,
    affine_layout=ttnn.ROW_MAJOR_LAYOUT,
    inplace=False,
)

L1_CASES = [
    pytest.param(((1, 1, 505, 1024), 32, "L1"), id="xtts_505x1024_l1"),
    pytest.param(((1, 1, 1024, 1024), 32, "L1"), id="xtts_1024x1024_l1"),
    pytest.param(((1, 1, 33, 1024), 32, "L1"), id="xtts_33x1024_l1"),
    pytest.param(((1, 1, 4096, 320), 32, "L1"), id="4096x320_l1"),
    pytest.param(((2, 1, 100, 128), 1, "L1"), id="2x100x128_g1_l1"),
    pytest.param(((1, 1, 505, 1024), 32), id="xtts_505x1024_dram"),
]
LAYOUTS = [pytest.param(ttnn.TILE_LAYOUT, id="TILE"), pytest.param(ttnn.ROW_MAJOR_LAYOUT, id="RM")]
OUT_MEMS = [pytest.param("default", id="out_default"), pytest.param("L1_INTERLEAVED", id="out_l1")]


@pytest.mark.parametrize("out_mem", OUT_MEMS)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("inputs", L1_CASES)
def test_l1_interleaved(device, inputs, layout, out_mem):
    torch.manual_seed(0)
    run_group_norm(inputs, device=device, layout=layout, out_mem=out_mem, **AXES)


@pytest.mark.parametrize(
    "inputs, dtype, layout, affine_dtype, affine_layout",
    [
        pytest.param(
            ((1, 1, 505, 1024), 32, "L1"), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.float32, ttnn.TILE_LAYOUT, id="fp32"
        ),
        pytest.param(
            ((1, 1, 505, 1024), 32, "L1"),
            ttnn.bfloat8_b,
            ttnn.TILE_LAYOUT,
            ttnn.bfloat8_b,
            ttnn.TILE_LAYOUT,
            id="bf8b",
        ),
        pytest.param(
            ((1, 1, 128, 100), 1, "L1"),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            id="c_non_aligned_rm",
        ),
        pytest.param(
            ((1, 1, 64, 200), 8, "L1"),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            id="c_non_aligned_tile",
        ),
    ],
)
def test_l1_out_formats(device, inputs, dtype, layout, affine_dtype, affine_layout):
    torch.manual_seed(0)
    run_group_norm(
        inputs,
        device=device,
        layout=layout,
        out_mem="L1_INTERLEAVED",
        **{**AXES, "dtype": dtype, "affine_dtype": affine_dtype, "affine_layout": affine_layout},
    )


def _run_direct(device, shape, num_groups, *, in_mem, memory_config):
    torch.manual_seed(0)
    C = shape[-1]
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    g = torch.randn((1, 1, 1, C), dtype=torch.float32).to(torch.bfloat16)
    b = torch.randn((1, 1, 1, C), dtype=torch.float32).to(torch.bfloat16)
    expected = torch_group_norm(x, num_groups, gamma=g, beta=b, eps=EPS)
    tt_x = create_ttnn_input_tensor(x, device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=in_mem)
    tt_g = create_ttnn_input_tensor(g, device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    tt_b = create_ttnn_input_tensor(b, device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    out = ttnn.group_norm(tt_x, num_groups, weight=tt_g, bias=tt_b, epsilon=EPS, memory_config=memory_config)
    check_output(
        out,
        expected,
        shape=list(shape),
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=TOLERANCES[ttnn.bfloat16],
    )
    return out


def test_explicit_dram_memory_config(device):
    out = _run_direct(
        device, (1, 1, 505, 1024), 32, in_mem=ttnn.L1_MEMORY_CONFIG, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM


@pytest.mark.parametrize(
    "first, second",
    [
        pytest.param(ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, id="dram->l1"),
        pytest.param(ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, id="l1->dram"),
    ],
)
def test_interleaved_out_mem_cache(device, first, second):
    """The same shape run twice with different output memory configs: two correct outputs, each in its buffer (a
    stale program-cache hit would write the second output through the first one's bank mapping)."""
    shape, G = (1, 1, 1024, 1024), 32
    # The module-scoped device keeps programs from earlier tests (test_l1_interleaved runs this shape with both
    # output buffer types), so the entry counts are only meaningful from an empty cache.
    device.clear_program_cache()
    entries = []
    for cfg in (first, second, second):
        out = _run_direct(device, shape, G, in_mem=ttnn.L1_MEMORY_CONFIG, memory_config=cfg)
        assert out.memory_config().buffer_type == cfg.buffer_type
        entries.append(device.num_program_cache_entries())

    # The output TensorAccessor's buffer type is a compile-time arg: the second buffer type builds its own program
    # (no cache hit reuses the first one's), and a repeat of it hits that program.
    assert entries[1] > entries[0], f"program cache entries {entries}: the second output buffer type hit the first"
    assert entries[2] == entries[1], f"program cache entries {entries}: a repeated call missed the cache"

    # The plan the op runs records the output placement.
    x = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG
    )
    try:
        assert group_norm_plan(x, G, epsilon=EPS, memory_config=ttnn.L1_MEMORY_CONFIG)["out_l1"]
        assert not group_norm_plan(x, G, epsilon=EPS, memory_config=ttnn.DRAM_MEMORY_CONFIG)["out_l1"]
    finally:
        x.deallocate()


def test_sharded_memory_config_errors(device, expect_error):
    torch.manual_seed(0)
    shape, G = (1, 1, 1024, 1280), 32
    x = (3 * torch.randn(shape, dtype=torch.float32) + 5).to(torch.bfloat16)
    bs_cfg = block_shard_memory_config(shape, (8, 8), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)
    tt_x = create_ttnn_input_tensor(x, device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=bs_cfg)

    # Out of place, a sharded input keeps its shard spec: an interleaved request (L1 or DRAM) is structural.
    for cfg in (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG):
        with expect_error(ValueError, r"(?i)inplace=False, memory_config"):
            ttnn.group_norm(tt_x, G, epsilon=EPS, inplace=False, memory_config=cfg)

    # HEIGHT_SHARDED input with a mismatched config: the same ValueError (before the layout support gate).
    hs_shape = (1, 1, 256, 64)
    hs_cfg = ttnn.create_sharded_memory_config(
        hs_shape, core_grid=ttnn.CoreGrid(y=1, x=8), strategy=ttnn.ShardStrategy.HEIGHT
    )
    tt_h = create_ttnn_input_tensor(
        torch.randn(hs_shape).to(torch.bfloat16),
        device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=hs_cfg,
    )
    with expect_error(ValueError, r"(?i)inplace=False, memory_config"):
        ttnn.group_norm(tt_h, 2, epsilon=EPS, inplace=False, memory_config=ttnn.L1_MEMORY_CONFIG)

    # The input's own config is the default: same shard spec, correct values.
    expected = torch_group_norm(x, G, eps=EPS)
    out = ttnn.group_norm(tt_x, G, epsilon=EPS, memory_config=tt_x.memory_config())
    assert out.memory_config() == tt_x.memory_config()
    check_output(
        out,
        expected,
        shape=list(shape),
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=TOLERANCES[ttnn.bfloat16],
    )
