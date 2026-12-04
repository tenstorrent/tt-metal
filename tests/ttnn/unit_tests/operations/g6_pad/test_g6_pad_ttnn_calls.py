# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: g6_pad answers every call form ttnn's own unit tests make to ttnn.pad (ttnn_unit_test_refusals.md).

Each case builds the same input twice, runs ttnn.pad on one copy and g6_pad on the other (an in-place regime
writes into its input, so the two never share storage) and compares what they return: values (bit-exact; bfloat8_b
within the tolerance ttnn's tests use), shape, padded shape, dtype, layout, memory config, and whether the result
is a view of the input (same buffer) or new storage. Where ttnn.pad raises, g6_pad must raise too.
"""

import pytest
import torch

import ttnn
from ttnn.operations.g6_pad import g6_pad

T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
BF16, FP32, I32, U32, U16, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.bfloat8_b


def _crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _legacy(layout, shard, grid, buffer_type=ttnn.BufferType.L1, orient=ttnn.ShardOrientation.ROW_MAJOR):
    return ttnn.MemoryConfig(layout, buffer_type, ttnn.ShardSpec(grid, shard, orient))


def _nd(shard, grid):
    return ttnn.MemoryConfig(
        buffer_type=ttnn.BufferType.L1,
        nd_shard_spec=ttnn.NdShardSpec(shard_shape=shard, grid=grid, orientation=ttnn.ShardOrientation.ROW_MAJOR),
    )


HS, WS, BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
G2, G4 = _crs(0, 0, 1, 0), _crs(0, 0, 1, 1)
GAP = ttnn.CoreRangeSet(
    {
        ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 7)),
        ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 7)),
    }
)
SCG = [_crs(0, 0, 3, 6), GAP, _crs(0, 0, 1, 3)]


def _torch_input(dtype, shape):
    if dtype == U16:
        return torch.randint(0, 2**16, shape, dtype=torch.int32).to(torch.uint16)
    if dtype == I32:
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32)
    if dtype == U32:
        return torch.randint(0, 2**31, shape, dtype=torch.int32)
    if dtype == FP32:
        return torch.randn(shape, dtype=torch.float32)
    return torch.randn(shape, dtype=torch.float32).bfloat16()


# (id, shape, dtype, layout, input memory config, positional args, keyword args)
CASES = [
    # --- 225x TypeError: (t, output_padded_shape, input_tensor_start, value=...) ---------------------------------
    *[
        (
            f"shape_form_value_kw_{d}_{l}_{m}",
            [1, 1, 18, 13],
            dt,
            lay,
            mc,
            ([1, 1, 32, 32], [0, 0, 0, 0]),
            {"value": 0, "use_multicore": um},
        )
        for d, dt in [("bf16", BF16), ("fp32", FP32), ("i32", I32), ("u32", U32), ("u16", U16), ("bf8", BF8)]
        for l, lay in [("tile", T), ("rm", R)]
        for m, mc in [("dram", DRAM), ("l1", L1)]
        for um in [True]
        if not (dt == BF8 and lay == R)
    ],
    (
        "tile_single_core_grow_both",
        [1, 1, 32, 32],
        BF16,
        T,
        DRAM,
        ([1, 1, 64, 64], [0, 0, 0, 0]),
        {"value": 7.0, "use_multicore": False},
    ),
    (
        "tile_single_core_grow_lead",
        [1, 1, 32, 64],
        U16,
        T,
        L1,
        ([2, 3, 64, 96], [0, 0, 0, 0]),
        {"value": 7.0, "use_multicore": False},
    ),
    (
        "tile_single_core_bf8",
        [2, 1, 64, 32],
        BF8,
        T,
        DRAM,
        ([2, 2, 96, 64], [0, 0, 0, 0]),
        {"value": 0.0, "use_multicore": False},
    ),
    ("shape_form_positional_value", [1, 1, 16, 32], BF16, R, DRAM, ([1, 1, 32, 64], [0, 0, 0, 0], 3.0), {}),
    # --- rank > 4 / rank 1 ------------------------------------------------------------------------------------
    ("rank5_rm_all_dims", [2, 3, 4, 5, 8], BF16, R, DRAM, (((1, 1), (0, 1), (2, 0), (0, 2), (1, 1)), 3.5), {}),
    ("rank6_rm", [2, 2, 3, 4, 4, 16], BF16, R, DRAM, (((0, 1), (0, 0), (1, 0), (0, 0), (0, 0), (0, 2)), 0.0), {}),
    (
        "rank7_rm",
        [2, 2, 2, 2, 2, 4, 16],
        BF16,
        R,
        DRAM,
        (((0, 0), (0, 0), (1, 1), (0, 0), (0, 0), (0, 0), (0, 0)), 3.5),
        {},
    ),
    (
        "rank8_rm",
        [2, 2, 2, 2, 2, 2, 2, 8],
        BF16,
        R,
        DRAM,
        (((0, 0), (1, 1), (0, 0), (0, 0), (0, 0), (0, 1), (0, 0), (0, 0)), 0.0),
        {},
    ),
    ("rank5_rm_unaligned", [3, 3, 5, 7, 13], BF16, R, DRAM, (((0, 0), (1, 2), (0, 0), (0, 0), (0, 0)), 3.5), {}),
    ("rank5_tile_lead", [2, 4, 4, 32, 128], I32, T, DRAM, (((0, 1), (0, 2), (0, 1), (0, 0), (0, 0)), 0.0), {}),
    ("rank5_tile_hw", [1, 4, 4, 32, 128], BF16, T, DRAM, (((0, 0), (0, 1), (0, 0), (0, 32), (0, 64)), 0.0), {}),
    ("rank6_tile", [1, 2, 3, 4, 32, 128], BF16, T, DRAM, (((0, 0), (0, 0), (0, 2), (0, 0), (0, 0), (0, 0)), 0.0), {}),
    ("rank5_tile_odd", [5, 4, 3, 2, 1], BF16, T, DRAM, (((0, 1), (0, 2), (0, 0), (0, 1), (0, 3)), 2.0), {}),
    ("rank5_rm_u16", [2, 4, 4, 4, 128], U16, R, DRAM, (((1, 0), (1, 1), (0, 0), (0, 0), (0, 2)), 0.0), {}),
    (
        "rank5_rm_mem_l1",
        [2, 4, 4, 4, 128],
        BF16,
        R,
        DRAM,
        (((0, 1), (0, 2), (0, 0), (0, 0), (0, 0)), 0.0),
        {"memory_config": L1},
    ),
    (
        "rank5_tile_mem_l1",
        [1, 4, 4, 32, 128],
        BF16,
        T,
        DRAM,
        (((0, 0), (0, 1), (0, 0), (0, 0), (0, 0)), 0.0),
        {"memory_config": L1},
    ),
    ("rank5_shorter_padding", [1, 4, 4, 4, 128], BF16, R, DRAM, ([(0, 2), (0, 0), (0, 0)], 0.0), {}),
    ("rank5_tile_bf8", [1, 4, 4, 32, 128], BF8, T, DRAM, (((0, 0), (0, 1), (0, 0), (0, 0), (0, 0)), 7.0), {}),
    ("rank1_tile", [40], BF16, T, DRAM, ([(0, 24)], 2.0), {}),
    ("rank1_rm", [24], BF16, R, DRAM, ([(0, 24)], 2.0), {}),
    # --- bfloat8_b / uint16 TILE (test_pad_tile, test_pad_with_program_cache) ----------------------------------
    *[
        (f"tile_{d}_{'x'.join(map(str, s))}_{'_'.join(map(str, p))}", s, dt, T, DRAM, ([(0, x) for x in p], 5), {})
        for d, dt in [("bf8", BF8), ("u16", U16), ("i32", I32)]
        for s, p in [
            ([2, 8], [25, 1]),
            ([30, 60], [32, 32]),
            ([1, 2, 3, 4], [32, 32, 32, 64]),
            ([2, 60], [0, 64]),
            ([320, 320], [5, 4]),
        ]
    ],
    ("tile_bf8_prog_cache_v1", [16, 3, 224, 224], BF8, T, DRAM, (((0, 1), (0, 32), (0, 32)), 1), {}),
    ("tile_bf8_prog_cache_v0", [16, 3, 224, 224], BF8, T, DRAM, (((0, 1), (0, 32), (0, 32)), 0), {}),
    # --- ROW_MAJOR low padding (test_pad_rm) and uint16 ---------------------------------------------------------
    ("rm_low_32", [2, 3, 30, 24], BF16, R, DRAM, (((0, 1), (3, 25), (32, 32)), 1), {}),
    ("rm_low_odd_u16", [2, 3, 30, 24], U16, R, DRAM, (((0, 1), (3, 25), (4, 7)), 1), {}),
    ("rm_low_odd_i32", [2, 3, 30, 24], I32, R, DRAM, (((0, 1), (3, 25), (4, 6)), 0), {}),
    (
        "rm_low_big_row",
        [1, 1, 1, 1985],
        BF16,
        R,
        DRAM,
        (((0, 0), (0, 0), (0, 0), (49290, 0)), 0),
        {"use_multicore": True},
    ),
    ("rm_small_to_wide", [8, 1, 1, 1], BF16, R, DRAM, (((0, 0), (0, 0), (0, 0), (0, 191)), 0), {}),
    # --- sub_core_grids ----------------------------------------------------------------------------------------
    *[
        (
            f"scg{i}_{l}",
            [2, 3, 64, 64],
            BF16,
            lay,
            DRAM,
            (),
            {"padding": ((0, 0), (0, 0), (0, 64), (0, 64)), "value": 1, "sub_core_grids": g},
        )
        for i, g in enumerate(SCG)
        for l, lay in [("tile", T), ("rm", R)]
    ],
    ("scg_legacy_api", [1, 1, 32, 32], BF16, T, DRAM, ([1, 1, 64, 96], [0, 0, 0, 0], 0), {"sub_core_grids": SCG[0]}),
    (
        "scg_singlecore_refused",
        [1, 1, 32, 32],
        BF16,
        T,
        DRAM,
        (),
        {"padding": ((0, 0), (0, 0), (0, 32), (0, 32)), "value": 0, "use_multicore": False, "sub_core_grids": SCG[0]},
    ),
    # --- sharded inputs / outputs ------------------------------------------------------------------------------
    (
        "hs_rm_l1_to_hs",
        [2, 3, 24, 256],
        I32,
        R,
        _legacy(HS, (18, 256), _crs(0, 0, 3, 0)),
        (((1, 1), (2, 32), (0, 0)), 8),
        {"memory_config": _legacy(HS, (58, 256), _crs(0, 0, 3, 1))},
    ),
    (
        "hs_rm_dram_to_hs",
        [2, 3, 24, 256],
        U16,
        R,
        _legacy(HS, (18, 256), _crs(0, 0, 3, 0), ttnn.BufferType.DRAM),
        (((1, 1), (2, 32), (0, 0)), 8),
        {"memory_config": _legacy(HS, (29, 256), _crs(0, 0, 7, 0), ttnn.BufferType.DRAM)},
    ),
    (
        "hs_rm_gap_grid",
        [1, 8, 8, 128],
        BF16,
        R,
        _legacy(HS, (32, 128), GAP),
        (((0, 0), (0, 24), (0, 0)), 0),
        {"memory_config": _legacy(HS, (32, 128), GAP)},
    ),
    (
        "hs_rm_gap_straddle",
        [1, 1, 1280, 128],
        I32,
        R,
        _legacy(HS, (32, 128), GAP),
        (((0, 0), (0, 320), (0, 0)), 0),
        {"memory_config": _legacy(HS, (40, 128), GAP)},
    ),
    (
        "hs_rm_stickwise_default_out",
        [1, 2, 3, 4],
        I32,
        R,
        _legacy(HS, (1, 4), _crs(0, 0, 0, 5)),
        ([1, 2, 32, 32], [0, 0, 0, 0], 3.0),
        {},
    ),
    (
        "hs_rm_width_only_default_out",
        [1, 1, 12, 8],
        BF16,
        R,
        _legacy(HS, (1, 8), _crs(0, 0, 1, 5)),
        ([1, 1, 12, 64], (0, 0, 0, 0), -1.5),
        {},
    ),
    (
        "hs_tile_pad_w_default_out",
        [1, 1, 64, 64],
        BF16,
        T,
        _legacy(HS, (32, 64), G2),
        (((0, 0), (0, 0), (0, 0), (0, 32)), 1.5),
        {},
    ),
    (
        "hs_tile_pad_h_default_refused",
        [1, 1, 64, 64],
        BF16,
        T,
        _legacy(HS, (32, 64), G2),
        (((0, 0), (0, 0), (0, 32), (0, 0)), 1.5),
        {},
    ),
    (
        "ws_tile_to_dram",
        [1, 1, 64, 128],
        BF16,
        T,
        _legacy(WS, (64, 64), G2),
        (((0, 0), (0, 0), (0, 32), (0, 64)), 0.0),
        {"memory_config": DRAM},
    ),
    (
        "bs_rm_to_dram",
        [1, 1, 64, 128],
        BF16,
        R,
        _legacy(BS, (32, 64), G4),
        (((0, 0), (0, 0), (0, 32), (0, 64)), 0.0),
        {"memory_config": DRAM},
    ),
    (
        "dram_to_bs_tile",
        [1, 1, 64, 128],
        BF16,
        T,
        DRAM,
        (((0, 0), (0, 0), (0, 64), (0, 128)), 0.0),
        {"memory_config": _legacy(BS, (64, 128), G4)},
    ),
    (
        "dram_to_ws_rm",
        [1, 1, 64, 128],
        BF16,
        R,
        DRAM,
        (((0, 0), (0, 0), (0, 0), (0, 64)), 0.0),
        {"memory_config": _legacy(WS, (64, 96), G2)},
    ),
    (
        "ws_rm_front_pad",
        [1, 1, 64, 128],
        BF16,
        R,
        _legacy(WS, (64, 64), G2),
        (((0, 0), (0, 0), (0, 0), (32, 0)), 0.0),
        {"memory_config": DRAM},
    ),
    (
        "nd_rm_uneven_to_dram",
        [1, 1, 18, 50],
        BF16,
        R,
        _nd([1, 1, 18, 40], G2),
        ([1, 1, 32, 64], [0, 0, 0, 0]),
        {"value": 0, "memory_config": DRAM},
    ),
    (
        "nd_rm_to_nd_odd",
        [5, 4, 160, 160],
        BF16,
        R,
        _nd([2, 3, 64, 96], _crs(0, 0, 3, 2)),
        ([6, 7, 191, 187], [0, 0, 0, 0], 10),
        {"memory_config": _nd([2, 3, 60, 40], _crs(0, 0, 3, 2))},
    ),
    (
        "nd_tile_to_nd",
        [5, 4, 160, 160],
        BF16,
        T,
        _nd([2, 3, 64, 96], _crs(0, 0, 3, 2)),
        ([6, 7, 192, 192], [0, 0, 0, 0], 10),
        {"memory_config": _nd([2, 3, 128, 128], _crs(0, 0, 3, 2))},
    ),
    (
        "nd_tile_to_hs",
        [2, 1, 16, 64],
        BF16,
        T,
        _nd([1, 1, 32, 64], G4),
        ([2, 1, 32, 64], [0, 0, 0, 0], 0),
        {"memory_config": _legacy(HS, (32, 64), G2)},
    ),
    (
        "nd_rm_front_pad_to_nd",
        [5, 3, 17, 24],
        BF16,
        R,
        _nd([3, 2, 9, 16], G4),
        ([6, 5, 32, 64], [1, 2, 7, 20], 7),
        {"memory_config": _nd([4, 4, 17, 24], G4)},
    ),
    (
        "nd_rm_front_pad_even",
        [1, 1, 16, 32],
        BF16,
        R,
        _nd([1, 1, 8, 32], G2),
        ([1, 1, 32, 64], [0, 0, 8, 16], 7),
        {"memory_config": DRAM},
    ),
    (
        "nd_rank1_rm",
        [256],
        BF16,
        R,
        ttnn.MemoryConfig(
            ttnn.BufferType.L1,
            ttnn.NdShardSpec(
                ttnn.Shape([64]),
                _crs(0, 0, 0, 3),
                ttnn.ShardOrientation.ROW_MAJOR,
                ttnn.ShardDistributionStrategy.CONTIGUOUS_1D,
            ),
        ),
        ([(0, 64)], 0.0),
        {"memory_config": L1},
    ),
    (
        "bs_one_row_rank1",
        [1, 1, 1, 32],
        BF16,
        R,
        _legacy(BS, [1, 16], G2),
        ([[0, 3], [0, 0], [0, 0], [0, 0]], 0.0),
        {"memory_config": DRAM},
    ),
    (
        "interleaved_l1_to_dram_tile",
        [1, 2, 45, 70],
        BF16,
        T,
        L1,
        ([[0, 0], [0, 1], [0, 19], [0, 26]], 1.5),
        {"memory_config": DRAM},
    ),
    (
        "interleaved_dram_to_l1_rm",
        [1, 2, 45, 70],
        FP32,
        R,
        DRAM,
        ([[0, 0], [0, 1], [0, 19], [0, 26]], 1.5),
        {"memory_config": L1},
    ),
    # --- in-place views (output inside the input's tile grid) ----------------------------------------------------
    ("view_tile_w_and_h", [1, 1, 18, 13], BF16, T, DRAM, ([1, 1, 32, 32], [0, 0, 0, 0]), {"value": 7}),
    ("view_tile_w_only", [2, 8], BF16, T, DRAM, ([(0, 0), (0, 1)], 5), {}),
    ("view_tile_mem_l1_ignored", [1, 1, 18, 13], FP32, T, DRAM, ([[0, 0], [0, 4]], 2.0), {"memory_config": L1}),
    ("view_tile_bf8", [1, 1, 18, 13], BF8, T, DRAM, ([[0, 4], [0, 4]], 3.0), {}),
    # --- ttnn's own refusals -------------------------------------------------------------------------------------
    ("refuse_front_pad_tile", [32, 64], BF16, T, DRAM, (), {"padding": ((32, 32),), "value": 0}),
    ("refuse_padding_len", [32, 64], BF16, T, DRAM, (), {"padding": ((0, 32), (0, 32), (0, 32)), "value": 0}),
    ("zero_padding_is_input", [1, 1, 18, 13], BF16, R, DRAM, ([(0, 0), (0, 0)], 3.0), {}),
    ("zero_volume", [0, 1, 32, 32], BF16, T, DRAM, ([[0, 0], [0, 0], [0, 0], [0, 32]], 0.0), {}),
]


def _make(torch_x, dtype, layout, mc, device):
    return ttnn.from_torch(torch_x, dtype=dtype, layout=layout, device=device, memory_config=mc)


def _run(fn, x, args, kwargs):
    try:
        return fn(x, *args, **kwargs), None
    except Exception as exc:  # noqa: BLE001 -- the comparison is the test
        return None, exc


# ttnn.pad errors that are limitations of one of its program factories, not a refusal of the call: g6_pad may
# answer those calls (checked against torch).
_NATIVE_LIMITATIONS = ("not yet supported",)


def _torch_reference(x_in, args, kwargs, value_dtype):
    """torch's pad of the input as the device holds it, with the call's padding and value."""
    from ttnn.operations.g6_pad import g6_pad as _g6

    mod = __import__(_g6.__module__, fromlist=["_parse_call"])
    t = ttnn.to_torch(x_in)
    pairs, value, *_ = mod._parse_call(x_in, args, kwargs)
    flat = [v for lo_hi in reversed(pairs) for v in lo_hi]
    if t.dtype in (torch.int32, torch.int16, torch.uint16, torch.uint32):
        out = torch.nn.functional.pad(t.to(torch.int64), flat, value=int(value)).to(t.dtype)
    else:
        out = torch.nn.functional.pad(t.float(), flat, value=float(torch.tensor(value, dtype=value_dtype))).to(t.dtype)
    return out


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_g6_pad_matches_ttnn_pad(device, case):
    name, shape, dtype, layout, mc, args, kwargs = case
    if kwargs.get("sub_core_grids") is not None or mc in (GAP,):
        grid = device.compute_with_storage_grid_size()
        if grid.x < 7 or grid.y < 8:
            pytest.skip("needs a 7x8 compute grid")
    torch.manual_seed(0)
    tx = _torch_input(dtype, shape)
    try:
        x_native = _make(tx, dtype, layout, mc, device)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"input not constructible here: {exc}")

    # ttnn.pad first; keep only what is compared, then free its tensors (L1 room for g6_pad's run).
    y_native, e_native = _run(ttnn.pad, x_native, args, kwargs)
    meta = None
    if e_native is None:
        meta = (
            list(y_native.shape),
            list(y_native.padded_shape),
            y_native.dtype,
            y_native.layout,
            str(y_native.memory_config()),
            y_native.buffer_address() == x_native.buffer_address(),
        )
        native_vals = ttnn.to_torch(y_native)
        if not meta[5]:
            ttnn.deallocate(y_native)
    ttnn.deallocate(x_native)

    x_g6 = _make(tx, dtype, layout, mc, device)
    value_dtype = torch.bfloat16 if dtype in (BF16, BF8) else torch.float32
    try:
        reference = _torch_reference(x_g6, args, kwargs, value_dtype)
    except Exception:  # noqa: BLE001 -- the call is refused; nothing to compare
        reference = None
    y_g6, e_g6 = _run(g6_pad, x_g6, args, kwargs)

    if e_native is not None:
        if any(m in str(e_native) for m in _NATIVE_LIMITATIONS) and e_g6 is None:
            got = ttnn.to_torch(y_g6)
            assert torch.equal(got, reference), "g6_pad answered a call ttnn.pad cannot, with wrong values"
            return
        assert e_g6 is not None, f"ttnn.pad raised {e_native!r} but g6_pad answered"
        assert isinstance(e_g6, (ValueError, RuntimeError)), f"g6_pad raised {e_g6!r}"
        return
    assert e_g6 is None, f"g6_pad refused a call ttnn.pad answers: {e_g6!r}"

    g6_meta = (
        list(y_g6.shape),
        list(y_g6.padded_shape),
        y_g6.dtype,
        y_g6.layout,
        str(y_g6.memory_config()),
        y_g6.buffer_address() == x_g6.buffer_address(),
    )
    assert g6_meta == meta, f"g6_pad {g6_meta} != ttnn.pad {meta}"

    got = ttnn.to_torch(y_g6)
    assert got.shape == reference.shape
    if dtype == BF8:
        torch.testing.assert_close(got.float(), reference.float(), rtol=0.05, atol=0.03)
    else:
        assert torch.equal(got, reference), f"max diff vs torch {(got.double() - reference.double()).abs().max()}"
        if not torch.equal(native_vals, reference):
            print(f"[{name}] note: ttnn.pad differs from torch here; g6_pad matches torch")


# --- Refinement 9: the forms of the 7 ttnn pad tests that still fail with g6_pad (ttnn_unit_test_failures.txt) ---
# Each of those tests asserts a native-internal fact (native's program-cache routing, or a golden taken from native
# where native differs from torch). Here the same calls are checked against torch, plus g6_pad's own cache contract:
# one program-cache entry per distinct program, reused on the second call.
def _past_tile_grid_input(device):
    x = torch.rand([1, 1, 32, 32], dtype=torch.bfloat16)
    rm = ttnn.from_torch(x, dtype=BF16, layout=R, device=device)
    return x, ttnn.tilize_with_val_padding(rm, [1, 1, 64, 64], 7.0)


R9_CASES = [
    # test_pad_rm_small_to_large_width[... (49290, 0) ... use_multicore=False]: native writes the padding after the
    # data (#56323, strict xfail); Refinement 10: g6_pad keeps that single-core quirk (see _r10_reference).
    (
        "rm_front_49290_single_core",
        [1, 1, 1, 1985],
        BF16,
        R,
        DRAM,
        ((0, 0), (0, 0), (0, 0), (49290, 0)),
        0,
        {"use_multicore": False},
    ),
    (
        "rm_front_49290_multicore",
        [1, 1, 1, 1985],
        BF16,
        R,
        DRAM,
        ((0, 0), (0, 0), (0, 0), (49290, 0)),
        0,
        {"use_multicore": True},
    ),
    # test_pad_with_program_cache[TILE-BFLOAT8_B-value=1]: values pass; native counts 3 programs (typecast, pad,
    # typecast), a single dispatch counts 1.
    ("bf8b_tile_value1_16x3x224x224", [16, 3, 224, 224], BF8, T, DRAM, ((0, 1), (0, 32), (0, 32)), 1, {}),
    ("bf8b_tile_value0_16x3x224x224", [16, 3, 224, 224], BF8, T, DRAM, ((0, 1), (0, 32), (0, 32)), 0, {}),
    # test_pad_codegen_auto_keeps_execution_controls_on_native[single_core / sub_core_grids] and
    # test_pad_auto_routes_to_codegen[hw_partial_fp32]: native's single-core fp32 pad fills whole new tiles with
    # 1.5019 (bf16 of 1.5 twice, #54223); Refinement 10: g6_pad keeps that single-core quirk.
    (
        "fp32_hw_partial_single_core",
        [1, 1, 45, 70],
        FP32,
        T,
        DRAM,
        [[0, 0], [0, 0], [0, 30], [0, 30]],
        1.5,
        {"use_multicore": False},
    ),
    (
        "fp32_hw_partial_sub_core_grids",
        [1, 1, 45, 70],
        FP32,
        T,
        DRAM,
        [[0, 0], [0, 0], [0, 30], [0, 30]],
        1.5,
        {"sub_core_grids": _crs(0, 0, 1, 1)},
    ),
    ("fp32_hw_partial_auto", [1, 1, 45, 70], FP32, T, DRAM, [[0, 0], [0, 0], [0, 30], [0, 30]], 1.5, {}),
    # test_pad_auto_routes_to_codegen[falcon7b_decode_c]
    ("falcon7b_decode_c", [1, 71, 32, 64], BF16, T, L1, [[0, 0], [0, 25], [0, 0], [0, 0]], 0.0, {}),
    # test_pad_codegen_declines_input_padded_past_tile_grid: native copies the stale 7.0 tile padding; Refinement 10:
    # so does g6_pad (every tile of the padded grid is a source tile).
    ("input_padded_past_tile_grid", None, BF16, T, DRAM, [[0, 0], [0, 0], [0, 0], [0, 32]], 0.0, {}),
]


def _r10_reference(tx, x, padding, value, kwargs, torch_pad):
    """torch's pad, with ttnn.pad's quirks that g6_pad reproduces since Refinement 10:
    * use_multicore=False, ROW_MAJOR: all padding after the data, per dim;
    * use_multicore=False, float32 TILE: elements outside the input's tile grid hold bf16(value) twice (0xHHHHHHHH);
    * TILE input padded past its tile grid (tile-aligned logical shape): its padded tiles are copied whole."""
    single = kwargs.get("use_multicore", True) is False
    if x.layout == R and single:
        back = [0 if i % 2 == 0 else torch_pad[i - 1] + torch_pad[i] for i in range(len(torch_pad))]
        return torch.nn.functional.pad(tx, back, mode="constant", value=value)
    if x.layout == T and list(x.padded_shape)[-2:] != [-(-d // 32) * 32 for d in list(x.shape)[-2:]]:
        src = torch.full(list(x.padded_shape), 7.0, dtype=tx.dtype)  # tilize_with_val_padding's pad value
        src[..., : tx.shape[-2], : tx.shape[-1]] = tx
        out = torch.nn.functional.pad(src, torch_pad, mode="constant", value=value)
        return out[..., : tx.shape[-2] + torch_pad[3], : tx.shape[-1] + torch_pad[1]]
    ref = torch.nn.functional.pad(tx, torch_pad, mode="constant", value=value)
    if x.layout == T and single and x.dtype == FP32:
        b = int(torch.tensor(value, dtype=torch.bfloat16).view(torch.int16).item()) & 0xFFFF
        packed = torch.tensor([(b << 16) | b], dtype=torch.int64).to(torch.int32).view(torch.float32)
        gh, gw = -(-tx.shape[-2] // 32) * 32, -(-tx.shape[-1] // 32) * 32
        outside = torch.ones(ref.shape, dtype=torch.bool)
        outside[tuple(slice(0, d) for d in tx.shape[:-2]) + (slice(0, gh), slice(0, gw))] = False
        ref[outside] = packed
    return ref


@pytest.mark.parametrize("case", R9_CASES, ids=[c[0] for c in R9_CASES])
def test_g6_pad_r9_failing_ttnn_forms(device, case):
    name, shape, dtype, layout, mc, padding, value, kwargs = case
    torch.manual_seed(0)
    if shape is None:
        tx, x = _past_tile_grid_input(device)
    else:
        tx = _torch_input(dtype, shape)
        x = ttnn.from_torch(tx, dtype=dtype, layout=layout, device=device, memory_config=mc)
        if dtype == BF8:  # reference from the quantised input: only the pad is under test
            tx = ttnn.to_torch(x).float()
    torch_pad = [p for lo_hi in reversed([tuple(p) for p in padding]) for p in reversed(lo_hi)]
    torch_pad = [torch_pad[i ^ 1] for i in range(len(torch_pad))]  # (lo, hi) per dim, last dim first
    ref = _r10_reference(tx, x, padding, value, kwargs, torch_pad)

    device.clear_program_cache()
    for i in range(2):
        got = ttnn.to_torch(g6_pad(x, padding, value, **kwargs))
        assert got.shape == ref.shape
        if dtype == BF8:
            assert torch.equal(got.float(), ref), f"[{name}] max diff vs torch {(got.float() - ref).abs().max()}"
        else:
            assert torch.equal(got, ref), f"[{name}] max diff vs torch {(got.double() - ref.double()).abs().max()}"
        # Refinement 11: a bfloat8_b pad with a nonzero value runs ttnn.pad's three programs (cast to bfloat16, the
        # pad, cast back), each cached once; every other form is one program.
        n_programs = 3 if dtype == BF8 and value != 0 else 1
        assert (
            device.num_program_cache_entries() == n_programs
        ), f"[{name}] call {i}: {n_programs} program(s) expected, cached once"


# --- Refinement 10: ttnn.pad's own quirks that g6_pad reproduces, pinned bit for bit against native -------------
# (native's verification-only entry is called by the test as the reference; g6_pad never calls it).
R10_CASES = [
    # use_multicore=False, ROW_MAJOR: every low padding written after the data (#56323)
    ("rm_single_front_w", [1, 1, 1, 1985], BF16, ((0, 0), (0, 0), (0, 0), (100, 20)), 0.5, False),
    ("rm_single_front_nchw", [1, 2, 4, 64], BF16, ((0, 0), (1, 0), (2, 1), (16, 16)), 0.5, False),
    ("rm_single_front_fp32", [1, 1, 4, 64], FP32, ((0, 0), (0, 0), (0, 0), (32, 0)), 0.5, False),
    ("rm_single_fp32_hw", [1, 1, 45, 70], FP32, ((0, 0), (0, 0), (0, 30), (0, 30)), 1.5, False),
    # use_multicore=False, float32 TILE: fill tiles hold bf16(value) twice, edge patches the exact value (#54223)
    ("tile_single_fp32_hw_partial", [1, 1, 45, 70], FP32, ((0, 0), (0, 0), (0, 30), (0, 30)), -7.3, True),
    ("tile_single_fp32_leading", [2, 1, 64, 64], FP32, ((0, 1), (0, 0), (0, 0), (0, 0)), 1.5, True),
    ("tile_single_fp32_mixed", [2, 3, 40, 50], FP32, ((0, 1), (0, 0), (0, 5), (0, 0)), 2.3, True),
    ("tile_single_int32_unchanged", [1, 1, 45, 70], I32, ((0, 0), (0, 0), (0, 30), (0, 30)), -7, True),
    # TILE input padded past its tile grid: padded tiles copied whole (stale tile padding included)
    ("past_grid_w", None, BF16, ((0, 0), (0, 0), (0, 0), (0, 32)), 0.0, None),
    ("past_grid_hw", None, BF16, ((0, 0), (0, 0), (0, 32), (0, 32)), 0.0, None),
    ("past_grid_leading", "96x64", BF16, ((0, 1), (0, 0), (0, 0), (0, 0)), 0.0, None),
]


def _bits(t):
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


@pytest.mark.parametrize("case", R10_CASES, ids=[c[0] for c in R10_CASES])
def test_g6_pad_r10_native_quirks(device, case):
    name, shape, dtype, padding, value, tile_single = case
    native = ttnn._ttnn.operations.data_movement.pad_force_native
    torch.manual_seed(0)
    kwargs = {} if tile_single is None else {"use_multicore": False}
    if shape is None or shape == "96x64":
        x = torch.rand([1, 1, 32, 32], dtype=torch.bfloat16)
        rm = ttnn.from_torch(x, dtype=BF16, layout=R, device=device)
        tgt = [1, 1, 96, 64] if shape else [1, 1, 64, 64]
        a, b = (ttnn.tilize_with_val_padding(rm, tgt, 7.0) for _ in range(2))
    else:
        tx = _torch_input(dtype, shape)
        layout = T if tile_single else R
        a, b = (ttnn.from_torch(tx, dtype=dtype, layout=layout, device=device) for _ in range(2))
    ref = ttnn.to_torch(native(a, padding, value, **kwargs))
    got = ttnn.to_torch(g6_pad(b, padding, value, **kwargs))
    assert got.shape == ref.shape
    assert torch.equal(_bits(got), _bits(ref)), f"[{name}] differs from ttnn.pad's bits"
