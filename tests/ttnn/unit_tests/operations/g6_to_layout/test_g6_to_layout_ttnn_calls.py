# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 7: g6_to_layout answers every call form of ttnn's own unit tests that it used to refuse
(ttnn/ttnn/operations/g6_to_layout/ttnn_unit_test_refusals.md, run r19), with its own program(s).

Every form runs g6_to_layout and ttnn.to_layout on the same input and compares the two outputs: shape,
padded shape, dtype, layout, memory config, and the bytes (logical values, and for a TILE output the
whole padded tile grid, padding included). A block-float output (bfloat8_b / bfloat4_b, whose rounding is
the packer's) is compared by value within ttnn's own test's PCC instead of bit for bit.
One form per refusal reason of the list (the sample form the shim recorded for it), plus the host-tensor
forms that used to fail outright.
"""

import pytest
import torch

import ttnn
from ttnn.operations.g6_to_layout import g6_to_layout

TILE = ttnn.TILE_LAYOUT
RM = ttnn.ROW_MAJOR_LAYOUT
L1 = ttnn.BufferType.L1
DRAM = ttnn.BufferType.DRAM
TML = ttnn.TensorMemoryLayout


def _grid(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _sharded(layout, grid, shard, buffer=L1):
    return ttnn.MemoryConfig(layout, buffer, ttnn.ShardSpec(grid, list(shard), ttnn.ShardOrientation.ROW_MAJOR))


def _nd(shard, grid, buffer=L1):
    return ttnn.MemoryConfig(buffer, ttnn.NdShardSpec(ttnn.Shape(list(shard)), grid))


def _height_42():
    return ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 4)),
            ttnn.CoreRange(ttnn.CoreCoord(0, 5), ttnn.CoreCoord(1, 5)),
        ]
    )


# (id, shape, dtype, input layout, input memory config (callable: lazily built), target layout, call kwargs (callable))
FORMS = [
    # sub_core_grids (246x)
    (
        "scg_rm_to_tile",
        (1, 1, 128, 512),
        ttnn.bfloat16,
        RM,
        lambda: ttnn.DRAM_MEMORY_CONFIG,
        TILE,
        lambda: {"sub_core_grids": _grid(0, 1, 9, 8)},
    ),
    (
        "scg_tile_to_rm_1core",
        (32, 96),
        ttnn.bfloat16,
        TILE,
        lambda: ttnn.DRAM_MEMORY_CONFIG,
        RM,
        lambda: {"sub_core_grids": _grid(1, 0, 1, 0)},
    ),
    (
        "scg_disjoint",
        (512, 512),
        ttnn.bfloat16,
        RM,
        lambda: ttnn.DRAM_MEMORY_CONFIG,
        TILE,
        lambda: {
            "sub_core_grids": ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                    ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
                ]
            )
        },
    ),
    # rank 1 (227x), rank 0 (3x), rank 5 (21x), rank 6 (4x)
    ("rank1_dram", (1444,), ttnn.bfloat16, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, dict),
    ("rank1_l1", (1444,), ttnn.bfloat16, RM, lambda: ttnn.L1_MEMORY_CONFIG, TILE, dict),
    (
        "rank1_one",
        (1,),
        ttnn.bfloat16,
        RM,
        lambda: ttnn.DRAM_MEMORY_CONFIG,
        TILE,
        lambda: {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
    ),
    ("rank1_tile_to_rm", (143,), ttnn.float32, TILE, lambda: ttnn.DRAM_MEMORY_CONFIG, RM, dict),
    ("rank0_tile_to_rm", (), ttnn.bfloat16, TILE, lambda: ttnn.DRAM_MEMORY_CONFIG, RM, dict),
    ("rank0_fp32_to_tile", (), ttnn.float32, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, dict),
    ("rank5_small", (1, 8, 2, 2, 4), ttnn.bfloat16, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, dict),
    ("rank5_l1", (1, 2, 3, 32, 64), ttnn.bfloat16, RM, lambda: ttnn.L1_MEMORY_CONFIG, TILE, dict),
    ("rank5_wide", (3, 50, 1, 3, 768), ttnn.bfloat16, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, dict),
    ("rank5_tile_to_rm", (3, 50, 1, 3, 768), ttnn.bfloat16, TILE, lambda: ttnn.DRAM_MEMORY_CONFIG, RM, dict),
    ("rank6", (4, 7, 58, 1, 37, 256), ttnn.bfloat16, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, dict),
    # bfloat16 HEIGHT / BLOCK sharded input (125x / 4x)
    (
        "bf16_height_rm_to_tile",
        (1, 1, 32, 64),
        ttnn.bfloat16,
        RM,
        lambda: _sharded(TML.HEIGHT_SHARDED, _grid(0, 0, 0, 0), (32, 64)),
        TILE,
        dict,
    ),
    (
        "bf16_height_tile_to_rm_dram",
        (1, 1, 2640, 64),
        ttnn.bfloat16,
        TILE,
        lambda: _sharded(TML.HEIGHT_SHARDED, _height_42(), (64, 64)),
        RM,
        lambda: {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
    ),
    (
        "bf16_height_tile_to_rm_same",
        (1, 1, 2640, 64),
        ttnn.bfloat16,
        TILE,
        lambda: _sharded(TML.HEIGHT_SHARDED, _height_42(), (64, 64)),
        RM,
        dict,
    ),
    (
        "bf16_block_rm_to_tile",
        (1, 1, 128, 128),
        ttnn.bfloat16,
        RM,
        lambda: _sharded(TML.BLOCK_SHARDED, _grid(0, 0, 1, 1), (64, 64)),
        TILE,
        dict,
    ),
    # bfloat8_b sharded input with no memory_config: the output keeps the shard (2x)
    (
        "bf8b_height_tile_to_rm_same",
        (1, 1, 2640, 64),
        ttnn.bfloat8_b,
        TILE,
        lambda: _sharded(TML.HEIGHT_SHARDED, _height_42(), (64, 64)),
        RM,
        dict,
    ),
    # WIDTH_SHARDED (28x)
    (
        "width_rm_to_tile",
        (32, 256),
        ttnn.bfloat16,
        RM,
        lambda: _sharded(TML.WIDTH_SHARDED, _grid(0, 0, 3, 0), (32, 64)),
        TILE,
        dict,
    ),
    (
        "width_tile_to_rm_big",
        (1, 1, 256, 32768),
        ttnn.bfloat16,
        TILE,
        lambda: _sharded(TML.WIDTH_SHARDED, _grid(0, 0, 3, 7), (256, 1024)),
        RM,
        dict,
    ),
    (
        "width_rm_to_interleaved_l1",
        (32, 256),
        ttnn.bfloat16,
        RM,
        lambda: _sharded(TML.WIDTH_SHARDED, _grid(0, 0, 3, 0), (32, 64)),
        TILE,
        lambda: {"memory_config": ttnn.L1_MEMORY_CONFIG},
    ),
    # ND_SHARDED (104x) and a sharded memory_config for the output (54x)
    ("nd_rm_to_tile", (4, 6, 32, 32), ttnn.bfloat16, RM, lambda: _nd((1, 2, 32, 32), _grid(0, 0, 5, 0)), TILE, dict),
    ("nd_tile_to_rm", (4, 6, 32, 32), ttnn.bfloat16, TILE, lambda: _nd((1, 2, 32, 32), _grid(0, 0, 5, 0)), RM, dict),
    (
        "nd_ragged_to_dram",
        (3, 160, 160),
        ttnn.bfloat16,
        TILE,
        lambda: _nd((1, 64, 64), _grid(0, 0, 3, 3)),
        RM,
        lambda: {"memory_config": ttnn.DRAM_MEMORY_CONFIG},
    ),
    (
        "interleaved_to_nd",
        (1, 1, 64, 64),
        ttnn.bfloat16,
        RM,
        lambda: ttnn.DRAM_MEMORY_CONFIG,
        TILE,
        lambda: {"memory_config": _nd((1, 1, 32, 32), _grid(0, 0, 3, 0))},
    ),
    (
        "interleaved_to_height",
        (1, 1, 128, 64),
        ttnn.bfloat16,
        TILE,
        lambda: ttnn.DRAM_MEMORY_CONFIG,
        RM,
        lambda: {"memory_config": _sharded(TML.HEIGHT_SHARDED, _grid(0, 0, 3, 0), (32, 64))},
    ),
    # dtypes: FLOAT32 (40x), INT32 (9x), UINT16 (9x), INT8 (9x), UINT32 (3x), UINT8 (2x), FP8_E4M3 (12x)
    ("fp32_rm_to_tile", (1, 3, 128, 32), ttnn.float32, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, dict),
    ("fp32_tile_to_rm", (1, 1, 32, 32), ttnn.float32, TILE, lambda: ttnn.DRAM_MEMORY_CONFIG, RM, dict),
    ("fp32_tiny", (4, 2), ttnn.float32, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, dict),
    (
        "fp32_height",
        (1, 1, 64, 32),
        ttnn.float32,
        RM,
        lambda: _sharded(TML.HEIGHT_SHARDED, _grid(0, 0, 1, 0), (32, 32)),
        TILE,
        dict,
    ),
    ("int32_rm_to_tile", (1, 8, 1500, 64), ttnn.int32, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, dict),
    ("int32_tile_to_rm", (64, 128), ttnn.int32, TILE, lambda: ttnn.DRAM_MEMORY_CONFIG, RM, dict),
    ("uint16_tile_to_rm", (1, 1, 32, 32), ttnn.uint16, TILE, lambda: ttnn.DRAM_MEMORY_CONFIG, RM, dict),
    ("uint16_ragged", (9, 32), ttnn.uint16, TILE, lambda: ttnn.DRAM_MEMORY_CONFIG, RM, dict),
    ("uint32_tile_to_rm", (1, 1, 32, 32), ttnn.uint32, TILE, lambda: ttnn.DRAM_MEMORY_CONFIG, RM, dict),
    ("uint8_tile_to_rm", (1, 1, 64, 64), ttnn.uint8, TILE, lambda: ttnn.DRAM_MEMORY_CONFIG, RM, dict),
    (
        "fp8_to_fp32",
        (1, 1, 64, 128),
        ttnn.fp8_e4m3,
        RM,
        lambda: ttnn.DRAM_MEMORY_CONFIG,
        TILE,
        lambda: {"dtype": ttnn.float32},
    ),
    (
        "fp8_to_bf16_ragged",
        (1, 1, 65, 128),
        ttnn.fp8_e4m3,
        RM,
        lambda: ttnn.DRAM_MEMORY_CONFIG,
        TILE,
        lambda: {"dtype": ttnn.bfloat16},
    ),
    (
        "fp8_to_bf8b",
        (1, 32, 64, 512),
        ttnn.fp8_e4m3,
        RM,
        lambda: ttnn.DRAM_MEMORY_CONFIG,
        TILE,
        lambda: {"dtype": ttnn.bfloat8_b},
    ),
    (
        "fp8_to_bf4b",
        (1, 1, 64, 128),
        ttnn.fp8_e4m3,
        RM,
        lambda: ttnn.DRAM_MEMORY_CONFIG,
        TILE,
        lambda: {"dtype": ttnn.bfloat4_b},
    ),
    # pad_value (-2 12x, 1.5 8x, 5 6x, 1 6x, -128 3x, 127 3x)
    ("pad_bf16_m2", (30, 62), ttnn.bfloat16, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, lambda: {"pad_value": -2}),
    ("pad_bf16_1p5", (17, 47), ttnn.bfloat16, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, lambda: {"pad_value": 1.5}),
    ("pad_bf16_1", (65, 33), ttnn.bfloat16, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, lambda: {"pad_value": 1}),
    ("pad_bf16_0", (30, 62), ttnn.bfloat16, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, lambda: {"pad_value": 0}),
    ("pad_default", (1, 1, 30, 62), ttnn.bfloat16, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, dict),
    ("pad_fp32_1p5", (30, 62), ttnn.float32, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, lambda: {"pad_value": 1.5}),
    ("pad_int32_5", (30, 62), ttnn.int32, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, lambda: {"pad_value": 5}),
    ("pad_uint32_5", (30, 62), ttnn.uint32, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, lambda: {"pad_value": 5}),
    ("pad_uint16_5", (30, 62), ttnn.uint16, RM, lambda: ttnn.DRAM_MEMORY_CONFIG, TILE, lambda: {"pad_value": 5}),
]

_INT_TORCH = {
    ttnn.int32: (torch.int32, -1000, 1000),
    ttnn.uint32: (torch.int32, 0, 1000),
    ttnn.uint16: (torch.int32, 0, 1000),
    ttnn.int8: (torch.int8, -128, 128),
    ttnn.uint8: (torch.uint8, 0, 256),
}


def _torch_input(shape, dtype):
    torch.manual_seed(7)
    if dtype in _INT_TORCH:
        tdtype, lo, hi = _INT_TORCH[dtype]
        return torch.randint(lo, hi, shape, dtype=tdtype)
    if dtype == ttnn.float32:
        return torch.randn(shape, dtype=torch.float32)
    if dtype == ttnn.fp8_e4m3:
        return torch.randn(shape, dtype=torch.float32)
    return torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)


def _bits(t):
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


def _padded_host(t):
    return (
        ttnn.from_device(t).to_torch_with_padded_shape()
        if ttnn.is_tensor_storage_on_device(t)
        else t.to_torch_with_padded_shape()
    )


def _pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    if torch.equal(a, b):
        return 1.0
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def _host_view(t):
    """Everything compared, read back to the host (so the device copy can be freed before the other run)."""
    padded = _bits(_padded_host(t)) if t.layout == TILE and t.dtype not in (ttnn.bfloat8_b, ttnn.bfloat4_b) else None
    return {
        "shape": tuple(t.shape),
        "padded_shape": tuple(t.padded_shape),
        "dtype": t.dtype,
        "layout": t.layout,
        "memory_config": str(t.memory_config()),
        "topology": str(t.tensor_topology()),
        "values": ttnn.to_torch(t),
        "padded": padded,
    }


def _compare(got, ref):
    for what in ("shape", "padded_shape", "dtype", "layout", "memory_config", "topology"):
        assert got[what] == ref[what], (what, got[what], ref[what])
    g, r = got["values"], ref["values"]
    if got["dtype"] in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        assert _pcc(g.float(), r.float()) >= (0.999 if got["dtype"] == ttnn.bfloat8_b else 0.98)
        return
    assert torch.equal(_bits(g), _bits(r)), "logical values differ"
    if got["padded"] is not None:
        assert torch.equal(got["padded"], ref["padded"]), "tile padding differs"


@pytest.mark.parametrize("form", FORMS, ids=[f[0] for f in FORMS])
def test_ttnn_call_form(device, form):
    _, shape, dtype, layout, in_memory, target, kwargs = form
    torch_input = _torch_input(shape, dtype)
    tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=layout, device=device, memory_config=in_memory())
    out = g6_to_layout(tt_input, target, **kwargs())
    got = _host_view(out)
    ttnn.deallocate(out)
    out = ttnn.to_layout(tt_input, target, **kwargs())
    ref = _host_view(out)
    ttnn.deallocate(out)
    _compare(got, ref)


@pytest.mark.parametrize("shape", [(32, 32), (30, 62)])
@pytest.mark.parametrize(
    "dtype,pad_value",
    [
        (ttnn.bfloat16, None),
        (ttnn.bfloat16, 1.5),
        (ttnn.int8, None),
        (ttnn.int8, -128),
        (ttnn.int8, 127),
        (ttnn.int8, 5),
    ],
)
@pytest.mark.parametrize("source,target", [(RM, TILE), (TILE, RM)])
def test_host_tensor(shape, dtype, pad_value, source, target):
    """A host tensor (no device): stock re-lays it out on the host, and so does g6_to_layout (no program).
    The int8 forms are ttnn's host-only int8 tests (int8 has no device tilize in stock)."""
    torch_input = _torch_input(shape, dtype)
    tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=source)
    kwargs = {} if pad_value is None else {"pad_value": pad_value}
    got = g6_to_layout(tt_input, target, **kwargs)
    ref = ttnn.to_layout(tt_input, target, **kwargs)
    assert not ttnn.is_tensor_storage_on_device(got)
    assert tuple(got.shape) == tuple(ref.shape) and tuple(got.padded_shape) == tuple(ref.padded_shape)
    assert got.layout == ref.layout and got.dtype == ref.dtype
    assert torch.equal(_bits(got.to_torch_with_padded_shape()), _bits(ref.to_torch_with_padded_shape()))


def test_module_has_no_native_fallback():
    import inspect

    import ttnn.operations.g6_to_layout.g6_to_layout as op_module

    source = inspect.getsource(op_module)
    assert "ttnn.to_layout(" not in source
    assert not hasattr(op_module, "NATIVE_FALLBACK")
