# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 5: g6_concat answers the call forms ttnn's own unit tests make to ttnn.concat.

One case per refusal reason of ttnn/ttnn/operations/g6_concat/ttnn_unit_test_refusals.md (rank 1/2/5,
sharded inputs and outputs, sub_core_grids, last dims that are not tile multiples, groups, row-major
last-dim joins, integer dtypes, more inputs than K_MAX, zero-size inputs), plus the forms the run found
beyond that list (DRAM-sharded tensors, block sharding, row-major last-dim joins of 128 inputs). Each
case runs g6_concat and ttnn.concat on the same inputs and compares values (bit exact), shape, padded
shape, dtype, layout and memory config. Before Refinement 5 every case was refused.

The whole of ttnn's own concat tests replays with tests/plugins/g6_concat_shim.py:
    scripts/run_safe_pytest.sh <ttnn concat tests> -p tests.plugins.g6_concat_shim
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_concat import g6_concat, g6_concat_plan

TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
BF16 = ttnn.bfloat16


def _torch(shape, dtype):
    if dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    if dtype == ttnn.uint32:
        return torch.randint(0, 2**31 - 1, shape, dtype=torch.int32)
    if dtype == ttnn.uint8:
        return torch.randint(0, 255, shape, dtype=torch.uint8)
    if dtype == ttnn.float32:
        return torch.rand(shape, dtype=torch.float32)
    return torch.rand(shape, dtype=torch.float32).to(torch.bfloat16)


def _grid(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _sharded(shard_shape, grid, layout, buffer=ttnn.BufferType.L1, orientation=ttnn.ShardOrientation.ROW_MAJOR):
    return ttnn.MemoryConfig(layout, buffer, ttnn.ShardSpec(grid, shard_shape, orientation))


HS, WS, BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
G2 = _grid(0, 0, 1, 0)
G4 = _grid(0, 0, 0, 3)
G22 = _grid(0, 0, 1, 1)
G1 = _grid(0, 0, 0, 0)

# (id, [(shape, memory_config)], dim, dtype, layout, kwargs)
CASES = [
    # rank 2 / 1 / 5
    ("rank2_h_unaligned_int32", [((20, 4), None)] * 2, 0, ttnn.int32, TILE, {}),
    ("rank2_w_unaligned_uint32", [((20, 4), None)] * 2, 1, ttnn.uint32, TILE, {}),
    ("rank2_w_unaligned_x3", [((96, 100), None), ((96, 60), None), ((96, 7), None)], -1, BF16, TILE, {}),
    (
        "rank2_w_unaligned_fp32_l1",
        [((50, 100), ttnn.L1_MEMORY_CONFIG)] * 2,
        -1,
        ttnn.float32,
        TILE,
        {"memory_config": ttnn.L1_MEMORY_CONFIG},
    ),
    ("rank1_tile", [((96,), None)] * 2, 0, BF16, TILE, {}),
    ("rank1_rm", [((5,), None), ((7,), None)], 0, BF16, RM, {}),
    ("rank5_tile", [((1, 2, 3, 32, 32), None)] * 2, 1, BF16, TILE, {}),
    ("rank5_rm_w", [((1, 2, 3, 4, 64), None)] * 2, -1, BF16, RM, {}),
    # last dim not a tile multiple (rank 4)
    ("w_unaligned_rank4", [((1, 1, 4, 4), None)] * 2, -1, BF16, TILE, {}),
    (
        "w_unaligned_rank4_l1",
        [((2, 3, 64, 100), ttnn.L1_MEMORY_CONFIG)] * 2,
        -1,
        BF16,
        TILE,
        {"memory_config": ttnn.L1_MEMORY_CONFIG},
    ),
    # integer / 1-byte dtypes
    ("int32_rank4_w", [((1, 1, 4, 4), None)] * 2, -1, ttnn.int32, TILE, {}),
    ("uint8_rm", [((1, 1, 32, 64), None)] * 2, 2, ttnn.uint8, RM, {}),
    ("uint8_tile", [((1, 1, 32, 64), None)] * 2, 3, ttnn.uint8, TILE, {}),
    # row-major last-dim join
    ("rm_w", [((1, 1, 64, 128), None)] * 4, -1, BF16, RM, {}),
    # sharded (L1): height / width / block, tile and row-major
    (
        "hs_tile_w",
        [
            ((1, 1, 256, 96), _sharded((64, 96), _grid(0, 0, 3, 0), HS)),
            ((1, 1, 256, 64), _sharded((64, 64), _grid(0, 0, 3, 0), HS)),
        ],
        3,
        BF16,
        TILE,
        {"memory_config": _sharded((64, 160), _grid(0, 0, 3, 0), HS)},
    ),
    (
        "hs_rm_w",
        [((1, 1, 160, 32), _sharded((80, 32), G2, HS)), ((1, 1, 160, 16), _sharded((80, 16), G2, HS))],
        3,
        BF16,
        RM,
        {"memory_config": _sharded((80, 48), G2, HS)},
    ),
    (
        "ws_rm_h",
        [
            ((1, 1, 8, 64), _sharded((8, 16), G4, WS)),
            ((1, 1, 7, 64), _sharded((7, 16), G4, WS)),
            ((1, 1, 23, 64), _sharded((23, 16), G4, WS)),
        ],
        2,
        ttnn.int32,
        RM,
        {"memory_config": _sharded((38, 16), G4, WS)},
    ),
    (
        "ws_tile_h",
        [((1, 1, 32, 64), _sharded((32, 32), G2, WS))] * 2,
        2,
        ttnn.uint32,
        TILE,
        {"memory_config": _sharded((64, 32), G2, WS)},
    ),
    (
        "bs_tile_h",
        [((1, 1, 64, 128), _sharded((32, 64), G22, BS))] * 2,
        2,
        BF16,
        TILE,
        {"memory_config": _sharded((64, 64), G22, BS)},
    ),
    ("hs_tile_to_interleaved", [((1, 1, 64, 64), _sharded((32, 64), G2, HS))] * 2, 3, BF16, TILE, {}),
    # DRAM-sharded inputs and output
    (
        "dram_hs_tile_w",
        [((1, 1, 64, 64), _sharded((32, 64), G2, HS, ttnn.BufferType.DRAM))] * 2,
        3,
        BF16,
        TILE,
        {"memory_config": _sharded((32, 128), G2, HS, ttnn.BufferType.DRAM)},
    ),
    (
        "dram_ws_rm_h",
        [((1, 1, 32, 64), _sharded((32, 32), G2, WS, ttnn.BufferType.DRAM))] * 2,
        2,
        BF16,
        RM,
        {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
    ),
    # groups (height-sharded, as ttnn's tests call them)
    (
        "groups2_rm",
        [((1, 1, 1, 32), _sharded((1, 32), G1, HS)), ((1, 1, 1, 64), _sharded((1, 64), G1, HS))],
        3,
        BF16,
        RM,
        {"memory_config": _sharded((1, 96), G1, HS), "groups": 2},
    ),
    (
        "groups4_tile",
        [
            ((1, 1, 256, 64), _sharded((32, 64), _grid(0, 0, 7, 0), HS)),
            ((1, 1, 256, 128), _sharded((32, 128), _grid(0, 0, 7, 0), HS)),
        ],
        3,
        ttnn.int32,
        TILE,
        {"memory_config": _sharded((32, 192), _grid(0, 0, 7, 0), HS), "groups": 4},
    ),
    (
        "groups2_bfp8",
        [((1, 1, 32, 64), _sharded((32, 64), G1, HS))] * 2,
        3,
        ttnn.bfloat8_b,
        TILE,
        {"memory_config": _sharded((32, 128), G1, HS), "groups": 2},
    ),
    # sub_core_grids
    (
        "sub_core_grids",
        [((1, 1, 32, 64), None), ((1, 1, 32, 96), None)],
        3,
        BF16,
        TILE,
        {"sub_core_grids": _grid(1, 0, 4, 7)},
    ),
    (
        "sub_core_grids_rm",
        [((1, 1, 256, 512), ttnn.L1_MEMORY_CONFIG), ((1, 1, 256, 256), ttnn.L1_MEMORY_CONFIG)],
        3,
        BF16,
        RM,
        {"memory_config": ttnn.L1_MEMORY_CONFIG, "sub_core_grids": _grid(0, 0, 7, 7)},
    ),
    # more inputs than K_MAX, zero-size inputs
    ("k100_rank1", [((1,), None)] * 100, 0, BF16, TILE, {}),
    (
        "k128_w_unaligned_l1",
        [((1, 1, 1, 33), ttnn.L1_MEMORY_CONFIG), ((1, 1, 1, 5000), ttnn.L1_MEMORY_CONFIG)] * 64,
        -1,
        BF16,
        TILE,
        {},
    ),
    ("k128_rm_w_segments", [((65, 63), None), ((65, 129), None)] * 64, -1, BF16, RM, {}),
    ("zero_size_inputs", [((1, 1, 8, 64), None), ((1, 1, 0, 64), None)] * 4, 2, BF16, RM, {}),
    # bfloat8_b off the tile grid along a non-joined dim stays bfloat8_b
    ("bfp8_h_unaligned_outer", [((1, 1, 40, 64), None)] * 2, 1, ttnn.bfloat8_b, TILE, {}),
    ("bfp8_h_unaligned_w", [((1, 1, 40, 64), None), ((1, 1, 40, 96), None)], 3, ttnn.bfloat8_b, TILE, {}),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_g6_concat_answers_ttnn_call(case, device):
    _, specs, dim, dtype, layout, kwargs = case
    torch_inputs = [_torch(shape, dtype) for shape, _ in specs]
    tt_inputs = [
        ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=mc)
        for t, (_, mc) in zip(torch_inputs, specs)
    ]
    ours = g6_concat(tt_inputs, dim, **kwargs)
    native = ttnn.concat(tt_inputs, dim, **kwargs)
    assert list(ours.shape) == list(native.shape)
    assert list(ours.padded_shape) == list(native.padded_shape)
    assert ours.dtype == native.dtype and ours.layout == native.layout
    assert ours.memory_config() == native.memory_config()
    # Values: the exact join of the inputs as stored on device. ttnn.concat matches it bit for bit on
    # every case here except bfloat8_b joins it re-quantizes (bfp8_h_unaligned_w); g6_concat never does.
    stored = [ttnn.to_torch(t) for t in tt_inputs]
    groups = kwargs.get("groups", 1)
    expected = ttnn.concat.golden_function(stored, dim, groups) if groups > 1 else torch.cat(stored, dim)
    assert torch.equal(ttnn.to_torch(ours), expected)
    if dtype != ttnn.bfloat8_b:
        assert torch.equal(ttnn.to_torch(ours), ttnn.to_torch(native))


def test_g6_concat_groups_zero_raises_like_ttnn(device, expect_error):
    mc = _sharded((32, 64), G1, HS)
    tt_inputs = [ttnn.from_torch(_torch((1, 1, 32, 64), BF16), layout=RM, device=device, memory_config=mc)] * 2
    with expect_error(RuntimeError, "groups must be greater than 0"):
        g6_concat(tt_inputs, -1, memory_config=_sharded((32, 128), G1, HS), groups=0)


def test_g6_concat_groups_dram_sharded_raises_like_ttnn(device, expect_error):
    mc = _sharded((32, 64), G2, HS, ttnn.BufferType.DRAM)
    tt_inputs = [ttnn.from_torch(_torch((1, 1, 64, 64), BF16), layout=TILE, device=device, memory_config=mc)] * 2
    with expect_error(RuntimeError, "Groups > 1 is not supported for DRAM-sharded concat"):
        g6_concat(tt_inputs, 3, memory_config=ttnn.DRAM_MEMORY_CONFIG, groups=2)


def test_g6_concat_bfp8_join_off_tile_grid_refused(device, expect_error):
    """ttnn.concat answers this one in bfloat16; g6_concat keeps the input dtype, so it refuses."""
    from ttnn.operations._op_contract import ExcludedCell

    tt_inputs = [
        ttnn.from_torch(_torch(s, BF16), dtype=ttnn.bfloat8_b, layout=TILE, device=device)
        for s in ((1, 1, 40, 64), (1, 1, 50, 64))
    ]
    with expect_error(ExcludedCell, "bfloat8_b join off the tile grid"):
        g6_concat(tt_inputs, 2)


def test_g6_concat_production_calls_keep_page_regimes(device):
    """The assemble regime only takes calls the page regimes refuse: a production call keeps its program."""
    tt_inputs = [ttnn.from_torch(_torch((1, 4096, 512), BF16), layout=TILE, device=device)] * 2
    assert g6_concat_plan(tt_inputs, 0)["regime"] == "page_copy"
