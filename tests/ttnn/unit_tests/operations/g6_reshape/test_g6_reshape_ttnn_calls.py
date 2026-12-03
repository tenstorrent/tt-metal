# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Refinement 7: the call forms of ttnn's own unit tests that g6_reshape refused (ttnn_unit_test_refusals.md, run
r19), replayed against ttnn.reshape on the same input.

Each form builds its input, calls ttnn.reshape and g6_reshape with the same positional and keyword arguments, and
compares what they return: shape, padded shape, dtype, layout, storage, memory config and values bit for bit (and the
padded buffer where native defines it: pad_value fills and relabel / prefix views). A form native rejects must be
rejected by g6_reshape with the same exception type (RuntimeError, an invalid call, not a support refusal).

Before Refinement 7 every form here raised a support refusal (TypeError, ValueError, NotImplementedError) in
g6_reshape: the public entry point only looked complete because it fell back to ttnn.reshape.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_reshape import g6_reshape

BF16, FP32, I32, U32, U16, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
HOST = "host"

ONE_CORE = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 0))])
TWO_RANGES = ttnn.CoreRangeSet(
    [
        ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
        ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
    ]
)
SUB_GRID = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6))])


def _sharded(shape, grid, strategy, hw=False):
    return ttnn.create_sharded_memory_config(
        shape=list(shape), core_grid=grid, strategy=strategy, use_height_and_width_as_shard_shape=hw
    )


def _block(shard, grid):
    return lambda: _sharded(shard, grid, ttnn.ShardStrategy.BLOCK, hw=True)


# (id, input shape, dtype, layout, placement (MemoryConfig, a zero-argument builder of one, or HOST), args, kwargs)
# args: the arguments after the input tensor. A ttnn.Shape is written as ("Shape", [..]).
FORMS = [
    # TypeError (empty message): host tensors (test_reshape, test_reshape_in_4D, test_grid_sample, ...).
    ("host-rm-32x64", (32, 64), BF16, RM, HOST, [(64, 32)], {}),
    ("host-rm-neg1", (32, 64), BF16, RM, HOST, [(-1,)], {}),
    ("host-rm-4d", (32, 64, 1, 4), BF16, RM, HOST, [(1, 4, 32, 64)], {}),
    ("host-rm-1x2x32x6", (1, 2, 32, 6), BF16, RM, HOST, [(1, 2, 8, 24)], {}),
    ("host-tile-1x2x32x6", (1, 2, 32, 6), BF16, TILE, HOST, [(1, 2, 8, 24)], {}),
    ("host-rm-fp32", (1, 8, 8, 2), FP32, RM, HOST, [(1, 1, 64, 2)], {}),
    # sub_core_grids (test_reshape_subgrid, test_reshape_codegen_*): views and copies on the caller's cores.
    ("sub-view-1445", (1, 1445, 192), BF16, TILE, L1, [(1445, 192)], {"sub_core_grids": ONE_CORE}),
    ("sub-view-256-rm", (1, 256), U32, RM, DRAM, [(1, 1, 256)], {"sub_core_grids": TWO_RANGES}),
    ("sub-same-16x1x32", (16, 1, 32), FP32, TILE, DRAM, [(16, 1, 32)], {"sub_core_grids": TWO_RANGES}),
    (
        "sub-tile-rows",
        (1, 64, 1024),
        BF16,
        TILE,
        DRAM,
        [[1, 64, 8, 128]],
        {"memory_config": DRAM, "sub_core_grids": SUB_GRID},
    ),
    (
        "sub-tile-mapped-fp32",
        (1, 1, 32, 100),
        FP32,
        TILE,
        DRAM,
        [[1, 1, 100, 32]],
        {"memory_config": DRAM, "sub_core_grids": SUB_GRID},
    ),
    (
        "sub-tile-sliced",
        (1, 1, 4, 1000),
        BF16,
        TILE,
        DRAM,
        [[1, 1, 125, 32]],
        {"memory_config": DRAM, "sub_core_grids": SUB_GRID},
    ),
    (
        "sub-lcm-fp32",
        (1, 1, 2048, 64),
        FP32,
        TILE,
        DRAM,
        [[1, 1, 4096, 32]],
        {"memory_config": DRAM, "sub_core_grids": SUB_GRID},
    ),
    (
        "sub-rm-split",
        (1, 256, 4096),
        BF16,
        RM,
        DRAM,
        [[1, 256, 32, 128]],
        {"memory_config": DRAM, "sub_core_grids": SUB_GRID},
    ),
    ("sub-two-ranges-copy", (1, 64, 1024), I32, TILE, L1, [[1, 64, 8, 128]], {"sub_core_grids": TWO_RANGES}),
    (
        "one-core-wrap",
        (1, 1, 1280, 96),
        FP32,
        TILE,
        DRAM,
        [[1, 1, 768, 160]],
        {"memory_config": DRAM, "sub_core_grids": ONE_CORE},
    ),
    (
        "one-core-wrap-bf16",
        (1, 1, 1280, 96),
        BF16,
        TILE,
        DRAM,
        [[1, 1, 768, 160]],
        {"memory_config": DRAM, "sub_core_grids": ONE_CORE},
    ),
    (
        "one-core-multi-block",
        (1, 1, 128, 256),
        FP32,
        TILE,
        DRAM,
        [[1, 1, 256, 128]],
        {"memory_config": DRAM, "sub_core_grids": ONE_CORE},
    ),
    (
        "one-core-uint16",
        (1, 1, 256, 512),
        U16,
        TILE,
        DRAM,
        [[1, 1, 512, 256]],
        {"memory_config": DRAM, "sub_core_grids": ONE_CORE},
    ),
    (
        "one-core-96-192",
        (1, 1, 192, 96),
        FP32,
        TILE,
        DRAM,
        [[1, 1, 96, 192]],
        {"memory_config": DRAM, "sub_core_grids": ONE_CORE},
    ),
    # reshape_tile_mode (test_reshape_tile_program_cache).
    (
        "tile-mode-cache",
        (1, 8, 8),
        BF16,
        TILE,
        DRAM,
        [(1, 16, 4)],
        {"reshape_tile_mode": ttnn.TileReshapeMapMode.CACHE},
    ),
    (
        "tile-mode-recreate",
        (16, 1, 5),
        BF16,
        TILE,
        DRAM,
        [(4, 2, 10)],
        {"reshape_tile_mode": ttnn.TileReshapeMapMode.RECREATE},
    ),
    # ranks above 4 (test_reshape_tile, test_reshape_oob, test_reshape_conv2d, test_reshape_4d_5d_layout).
    ("rank5-out-l1", (1, 32, 4608), BF16, TILE, L1, [(1, 32, 16, 3, 96)], {}),
    ("rank6-out", (2888, 49, 96), BF16, TILE, DRAM, [(8, 19, 19, 7, 7, 96)], {}),
    ("rank5-rm-oob", (1, 1, 90, 20, 768), BF16, RM, DRAM, [(1, 1, 90, 20, 2, 384)], {}),
    ("rank5-conv2d", (1, 1, 8, 8, 1), BF16, TILE, DRAM, [(1, 1, 1, 8, 8)], {}),
    ("rank5-4d5d", (1, 5, 16, 128), FP32, TILE, DRAM, [(1, 5, 8, 2, 128)], {}),
    # zero elements (test_reshape_zero_element).
    *[
        (f"zero-{tag}-{i}x{o}", i, BF16, lay, mc, [o], {})
        for tag, lay, mc in (("rm", RM, DRAM), ("tile", TILE, DRAM), ("rm-l1", RM, L1), ("tile-l1", TILE, L1))
        for i, o in (((0,), (0, 1)), ((0,), (1, 0)), ((0, 5), (0, 0, 5)), ((5, 0), (0, 5, 0)))
    ],
    # uint16 (test_reshape_codegen_routing / lcm / every-bit-pattern, docstring dtypes).
    ("uint16-width", (1, 1, 64, 96), U16, TILE, DRAM, [(1, 1, 32, 192)], {"memory_config": DRAM}),
    ("uint16-lcm", (1, 1, 2048, 64), U16, TILE, DRAM, [[1, 1, 4096, 32]], {"memory_config": DRAM}),
    ("uint16-rm", (1, 2, 50, 64), U16, RM, L1, [(1, 1, 100, 64)], {"memory_config": L1}),
    # DRAM width sharded input (test_matmul_padding[dram_sharded]): a relabel through the padded_shape keyword.
    (
        "dram-ws-relabel",
        (96, 32),
        FP32,
        TILE,
        lambda: ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))]),
                [96, 32],
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        ),
        [(90, 16)],
        {"padded_shape": (96, 32)},
    ),
    ("relabel-1x90", (32, 96), FP32, TILE, DRAM, [(1, 90)], {"padded_shape": (32, 96)}),
    # (16, 32) tiles (test_matmul_reuse_height_sharded_in0_ktile_padding_tile_height_16): the relabel keeps the tile.
    ("relabel-tile16", (2, 1, 32, 64), BF16, TILE, DRAM, [(2, 1, 32, 46)], {"padded_shape": (2, 1, 32, 64)}),
    # ttnn.Shape that shrinks the volume (test_reshape_codegen_view_on_larger_buffer): native's prefix view.
    ("prefix-b1", (1, 128, 1024), BF16, TILE, DRAM, [("Shape", [1, 64, 1024])], {}),
    ("prefix-b2", (2, 128, 1024), BF16, TILE, DRAM, [("Shape", [2, 64, 1024])], {}),
    ("prefix-lcm-fp32", (1, 1, 4096, 64), FP32, TILE, DRAM, [("Shape", [1, 1, 2048, 64])], {}),
    ("prefix-rm-50", (1, 128, 1024), BF16, RM, DRAM, [("Shape", [1, 50, 1024])], {}),
    # pad_value on a padded TILE output (test_explicit_pad_value_on_padded_output_runs_native).
    ("pad-rank1", (32, 32), BF16, TILE, DRAM, [[1024]], {"memory_config": DRAM, "pad_value": 7.0}),
    ("pad-rank2-h50", (50, 64), BF16, TILE, DRAM, [[100, 32]], {"memory_config": DRAM, "pad_value": 7.0}),
    ("pad-fp32-cols", (1, 1, 32, 100), FP32, TILE, DRAM, [[1, 1, 100, 32]], {"pad_value": -2.5}),
    ("pad-int32-both", (3, 50, 20), I32, TILE, L1, [[5, 30, 20]], {"pad_value": 9}),
    # memory_config of another placement (test_reshape_block_shard, test_reshape_width_shard).
    (
        "bs-1024x1",
        (1, 1, 1024, 1),
        BF16,
        TILE,
        _block([1, 1, 1024, 32], ttnn.CoreGrid(x=1, y=8)),
        [[1, 1024]],
        {"memory_config": _block([32, 1024], ttnn.CoreGrid(x=8, y=1))},
    ),
    (
        "bs-1024x1-r3",
        (1, 1024, 1),
        BF16,
        TILE,
        _block([1, 1024, 32], ttnn.CoreGrid(x=1, y=8)),
        [[1, 1024]],
        {"memory_config": _block([32, 1024], ttnn.CoreGrid(x=8, y=1))},
    ),
    (
        "bs-32x512",
        (1, 32, 512),
        BF16,
        TILE,
        _block([32, 128], ttnn.CoreGrid(x=4, y=1)),
        [[512, 32]],
        {"memory_config": _block([128, 32], ttnn.CoreGrid(x=1, y=4))},
    ),
    (
        "bs-128x64",
        (1, 128, 64),
        BF16,
        TILE,
        _block([1, 1, 128, 64], ttnn.CoreGrid(x=1, y=1)),
        [[64, 128]],
        {"memory_config": _block([64, 128], ttnn.CoreGrid(x=1, y=1))},
    ),
    (
        "bs-1024x32x4",
        (1024, 32, 4),
        BF16,
        TILE,
        _block([4096, 32], ttnn.CoreGrid(x=8, y=8)),
        [[32, 4, 1024]],
        {"memory_config": _block([128, 128], ttnn.CoreGrid(x=8, y=8))},
    ),
    *[
        (
            f"ws-{tag}",
            (1, 1, 256, 256),
            BF16,
            lay,
            lambda: _sharded([1, 1, 256, 256], ttnn.CoreGrid(y=1, x=8), ttnn.ShardStrategy.WIDTH),
            [[1, 1, 64, 1024]],
            {"memory_config": _sharded([1, 1, 64, 1024], ttnn.CoreGrid(y=1, x=8), ttnn.ShardStrategy.WIDTH)},
        )
        for tag, lay in (("tile", TILE), ("rm", RM))
    ],
    ("dram-to-l1-rm", (5120, 3), BF16, RM, DRAM, [[640, 24]], {"memory_config": L1}),
    ("l1-to-dram-rm", (64, 97), BF16, RM, L1, [[97, 64]], {"memory_config": DRAM}),
    ("dram-to-l1-tile", (1, 1, 32, 100), FP32, TILE, DRAM, [[1, 1, 100, 32]], {"memory_config": L1}),
    ("same-shape-new-placement", (1, 2, 64, 64), BF16, TILE, DRAM, [(1, 2, 64, 64)], {"memory_config": L1}),
    # ROW_MAJOR height sharded copy (test_reshape_height_shard[ROW_MAJOR]): native's output shard placement.
    (
        "hs-rm-copy",
        (1, 1, 256, 32),
        BF16,
        RM,
        lambda: _sharded([1, 1, 256, 32], ttnn.CoreGrid(y=8, x=1), ttnn.ShardStrategy.HEIGHT),
        [[1, 1, 32, 256]],
        {},
    ),
    (
        "hs-tile-copy",
        (1, 1, 256, 32),
        BF16,
        TILE,
        lambda: _sharded([1, 1, 256, 32], ttnn.CoreGrid(y=8, x=1), ttnn.ShardStrategy.HEIGHT),
        [[1, 1, 32, 256]],
        {},
    ),
    # docstring dtypes (test_reshape_docstring_supported_inputs): (1, 2, 50, 64) -> (1, 1, 100, 64), output placement given.
    *[
        (f"doc-{d}-{l}-{b}", (1, 2, 50, 64), dt, lay, mc, [(1, 1, 100, 64)], {"memory_config": mc})
        for d, dt in (("bf16", BF16), ("fp32", FP32), ("i32", I32), ("u32", U32), ("u16", U16), ("bf8", BF8))
        for l, lay in (("tile", TILE), ("rm", RM))
        for b, mc in (("dram", DRAM), ("l1", L1))
        if not (dt == BF8 and lay == RM)
    ],
]

# Calls native rejects: g6_reshape must reject them with the same exception type.
ERRORS = [
    ("replicated-volume", (32, 256), BF16, TILE, DRAM, [("Shape", [1, 256])], {}),
    ("overflow", (1, 1, 32, 32), BF16, RM, DRAM, [[-1, 65536, 65536, 65536, 65536]], {}),
    ("two-inferred", (1, 1, 32, 32), BF16, RM, DRAM, [[-1, -1]], {}),
    ("volume-list", (1, 128, 1024), BF16, TILE, DRAM, [[1, 64, 1024]], {}),
    ("shape-tile-h50", (1, 128, 1024), BF16, TILE, DRAM, [("Shape", [1, 50, 1024])], {}),
]

_TORCH = {BF16: torch.bfloat16, FP32: torch.float32, BF8: torch.float32}


def _source(shape, dtype):
    torch.manual_seed(0)
    if dtype == I32:
        return torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    if dtype == U32:
        return torch.randint(0, 2**31 - 1, shape, dtype=torch.int32)
    if dtype == U16:
        return torch.randint(0, 2**16 - 1, shape, dtype=torch.int32)
    return torch.randn(shape, dtype=torch.float32).to(_TORCH[dtype])


def _input(device, shape, dtype, layout, placement, tile=None):
    source = _source(shape, dtype)
    if placement == HOST:
        return ttnn.from_torch(source, dtype=dtype, layout=layout)
    mc = placement() if callable(placement) else placement
    return ttnn.from_torch(source, dtype=dtype, layout=layout, device=device, memory_config=mc, tile=tile)


def _args(args):
    return [ttnn.Shape(a[1]) if isinstance(a, tuple) and a and a[0] == "Shape" else a for a in args]


def _kwargs(kwargs):
    return {k: (v() if callable(v) else v) for k, v in kwargs.items()}


def _bits(t):
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t.to(torch.int64)


def _same(got, ref, padded):
    assert list(got.shape) == list(ref.shape)
    assert list(got.padded_shape) == list(ref.padded_shape)
    assert got.dtype == ref.dtype and got.layout == ref.layout
    if ref.layout == TILE:
        assert list(got.tile.tile_shape) == list(ref.tile.tile_shape)
    assert got.storage_type() == ref.storage_type()
    if ref.storage_type() == ttnn.StorageType.DEVICE:
        assert got.memory_config() == ref.memory_config(), f"{got.memory_config()} != {ref.memory_config()}"
        assert str(got.tensor_topology()) == str(ref.tensor_topology())
    if 0 in list(ref.shape):
        return
    g, r = _bits(ttnn.to_torch(got)), _bits(ttnn.to_torch(ref))
    assert g.shape == r.shape and torch.equal(g, r), f"{(g != r).sum().item()} values differ from native"
    if padded:
        g = _bits(got.cpu().to_torch_with_padded_shape())
        r = _bits(ref.cpu().to_torch_with_padded_shape())
        assert torch.equal(g, r), f"{(g != r).sum().item()} padded values differ from native"


@pytest.mark.parametrize("form", FORMS, ids=[f[0] for f in FORMS])
def test_ttnn_call_form_matches_native(device, form):
    name, in_shape, dtype, layout, placement, args, kwargs = form
    x = _input(device, in_shape, dtype, layout, placement, ttnn.Tile((16, 32)) if "tile16" in name else None)
    args, kwargs = _args(args), _kwargs(kwargs)
    ref = ttnn.reshape(x, *args, **kwargs)
    got = g6_reshape(x, *args, **kwargs)
    # Native defines the padding where it fills it (pad_value) and where it returns a view (relabel / prefix: the
    # buffer's own bytes); elsewhere tile padding is unspecified.
    padded = "pad_value" in kwargs or "padded_shape" in kwargs or name.startswith("prefix")
    _same(got, ref, padded)


def test_input_is_native_view_on_larger_buffer(device):
    """test_reshape_codegen_view_on_larger_buffer: the input is native's view on a buffer larger than its volume."""
    x = _input(device, (2, 128, 1024), BF16, TILE, DRAM)
    view = ttnn.reshape(x, ttnn.Shape([2, 64, 1024]))
    ref = ttnn.reshape(view, [2, 64, 8, 128], memory_config=DRAM)
    got = g6_reshape(view, [2, 64, 8, 128], memory_config=DRAM)
    _same(got, ref, False)


@pytest.mark.parametrize("form", ERRORS, ids=[f[0] for f in ERRORS])
def test_ttnn_call_error_matches_native(device, form, expect_error):
    _, in_shape, dtype, layout, placement, args, kwargs = form
    x = _input(device, in_shape, dtype, layout, placement)
    args, kwargs = _args(args), _kwargs(kwargs)
    with expect_error(RuntimeError, ""):
        ttnn.reshape(x, *args, **kwargs)
    with expect_error(RuntimeError, ""):
        g6_reshape(x, *args, **kwargs)
