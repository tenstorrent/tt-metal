# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 5: g6_ones answers every ttnn.ones call itself.

Every case runs the same call on stock ttnn.ones and on g6_ones and compares the results:
logical and padded shape, dtype, layout, storage (host / device), memory config, and the values
read back (exactly). Where ttnn.ones raises, g6_ones must raise the same kind of error.

Cases: (1) every call form of ttnn_unit_test_refusals.md (the calls ttnn's own unit tests made that
the op used to refuse), (2) the call styles of ttnn.ones' binding (positional, keyword, defaults,
shape as list / tuple / ttnn.Shape / torch.Size), (3) a grid of dtype x layout x DRAM/L1 x shape,
(4) ranks 0..6 and zero volume, (5) sharded memory configs (height / width / block / ND, L1 and
DRAM), (6) calls ttnn.ones rejects.
"""

import pytest
import torch

import ttnn
from ttnn.operations.g6_ones import g6_ones

ALL_DTYPES = [
    ttnn.bfloat16,
    ttnn.float32,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.uint8,
    ttnn.uint16,
    ttnn.uint32,
    ttnn.int32,
    ttnn.int8,
]
LAYOUTS = [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]


def _describe(t):
    d = {
        "shape": list(t.shape),
        "padded": list(t.padded_shape),
        "dtype": t.dtype,
        "layout": t.layout,
        "on_device": ttnn.is_tensor_storage_on_device(t),
    }
    if d["on_device"]:
        d["memory_config"] = t.memory_config()
    return d


def _call(fn, args, kwargs):
    try:
        return fn(*args, **kwargs), None
    except Exception as e:  # noqa: BLE001 - the kind of error is what is compared
        return None, e


def compare_with_stock(args, kwargs):
    ref, ref_err = _call(ttnn.ones, args, kwargs)
    out, out_err = _call(g6_ones, args, kwargs)
    if ref_err is not None:
        assert out_err is not None, f"ttnn.ones raised {type(ref_err).__name__}, g6_ones returned a tensor"
        assert isinstance(out_err, type(ref_err)) or isinstance(
            ref_err, type(out_err)
        ), f"ttnn.ones raised {type(ref_err).__name__}, g6_ones raised {type(out_err).__name__}: {out_err}"
        return
    assert out_err is None, f"g6_ones refused a call ttnn.ones answers: {type(out_err).__name__}: {out_err}"
    assert _describe(out) == _describe(ref)
    ref_host, out_host = ttnn.to_torch(ref), ttnn.to_torch(out)
    assert out_host.dtype == ref_host.dtype
    assert torch.equal(out_host, ref_host)
    assert out_host.numel() == 0 or bool((out_host == 1).all())


# (1) ttnn_unit_test_refusals.md — every refused call form (and the test calls they come from).
def _refusal_forms(device):
    return [
        ([(1, 32)], dict(device=device, layout=ttnn.TILE_LAYOUT)),
        ([(32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG], {}),
        ([(32, 32)], dict(device=device)),
        ([[5, 96, 64]], dict(device=device)),  # test_creation.py::test_ones
        ([[32]], dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=device)),  # test_manual_seed.py
        ([[1024, 1024]], dict(layout=ttnn.TILE_LAYOUT, device=device)),  # test_graph_report.py
        ([[1, 1024]], dict(layout=ttnn.TILE_LAYOUT, device=device)),
        ([[1, 32]], dict(layout=ttnn.TILE_LAYOUT, device=device)),
        ([[64, 128], ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG], {}),  # test_math.py
    ]


REFUSAL_IDS = [
    "kw_layout_device",
    "positional5_l1",
    "kw_device_only",
    "creation_5x96x64",
    "manual_seed_rank1_rm",
    "graph_1024x1024",
    "graph_1x1024",
    "graph_1x32",
    "math_positional_l1",
]


@pytest.mark.parametrize("idx", range(len(REFUSAL_IDS)), ids=REFUSAL_IDS)
def test_refusal_forms(device, idx):
    args, kwargs = _refusal_forms(device)[idx]
    compare_with_stock(args, kwargs)


# (2) call styles of the binding.
def _call_styles(device):
    return [
        ([[2, 64]], {}),  # no device: host tensor
        ([[2, 64], ttnn.float32], {}),
        ([[2, 64]], dict(layout=ttnn.TILE_LAYOUT)),
        ([[3, 5]], dict(dtype=ttnn.bfloat8_b)),  # host block float defaults to TILE
        ([[2, 64]], dict(memory_config=ttnn.L1_MEMORY_CONFIG)),  # memory config without device: host
        ([], dict(shape=[2, 64], device=device)),
        ([(2, 64), None, None, device, None], {}),
        ([(2, 64), ttnn.uint16], dict(device=device)),
        ([(2, 64), ttnn.float32, ttnn.TILE_LAYOUT], dict(device=device)),
        ([ttnn.Shape([2, 32, 32])], dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)),
        ([torch.Size([2, 32])], dict(device=device)),
        ([(True, 32)], dict(device=device)),
        ([[64, 64]], dict(dtype=ttnn.bfloat8_b, device=device)),  # device block float defaults to TILE
        ([[64, 64]], dict(dtype=ttnn.bfloat4_b, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)),
    ]


STYLE_IDS = [
    "host_default",
    "host_positional_dtype",
    "host_tile",
    "host_bfp8_default_layout",
    "host_memory_config_ignored",
    "kw_shape",
    "positional_nones",
    "positional_dtype_kw_device",
    "positional3_kw_device",
    "ttnn_shape",
    "torch_size",
    "bool_dim",
    "bfp8_default_layout",
    "bfp4_dram",
]


@pytest.mark.parametrize("idx", range(len(STYLE_IDS)), ids=STYLE_IDS)
def test_call_styles(device, idx):
    args, kwargs = _call_styles(device)[idx]
    compare_with_stock(args, kwargs)


# (3) dtype x layout x buffer type x shape.
@pytest.mark.parametrize("shape", [(2, 64, 96), (3, 5, 7)], ids=["aligned", "odd"])
@pytest.mark.parametrize("buffer", ["dram", "l1"])
@pytest.mark.parametrize("layout", LAYOUTS, ids=["tile", "rm"])
@pytest.mark.parametrize("dtype", ALL_DTYPES, ids=[str(d).split(".")[-1].lower() for d in ALL_DTYPES])
def test_grid(device, dtype, layout, buffer, shape):
    mc = ttnn.DRAM_MEMORY_CONFIG if buffer == "dram" else ttnn.L1_MEMORY_CONFIG
    compare_with_stock([shape], dict(dtype=dtype, layout=layout, device=device, memory_config=mc))


# (4) ranks and zero volume.
@pytest.mark.parametrize("layout", LAYOUTS, ids=["tile", "rm"])
@pytest.mark.parametrize(
    "shape",
    [(), (0,), (5,), (0, 32), (2, 0, 32), (1, 2, 3, 4, 5), (1, 1, 1, 2, 3, 32), (1, 1, 1, 5120)],
    ids=["rank0", "zero1", "rank1", "zero2", "zero3", "rank5", "rank6", "rank4_h1"],
)
def test_ranks(device, shape, layout):
    compare_with_stock([shape], dict(dtype=ttnn.bfloat16, layout=layout, device=device))


# (5) sharded memory configs.
def _core_range(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _sharded_cases():
    hs = ttnn.create_sharded_memory_config(
        (64, 64), ttnn.CoreGrid(x=2, y=1), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
    )
    ws = ttnn.create_sharded_memory_config((64, 128), ttnn.CoreGrid(x=2, y=1), ttnn.ShardStrategy.WIDTH)
    bs = ttnn.create_sharded_memory_config((128, 128), ttnn.CoreGrid(x=2, y=2), ttnn.ShardStrategy.BLOCK)
    dram_hs = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(_core_range(0, 0, 3, 0), [32, 64], ttnn.ShardOrientation.ROW_MAJOR),
    )
    nd_l1 = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape([1, 32, 32]), _core_range(0, 0, 1, 1)))
    nd_dram = ttnn.MemoryConfig(
        ttnn.BufferType.DRAM, ttnn.NdShardSpec(ttnn.Shape([1, 32, 32]), _core_range(4, 0, 7, 0))
    )
    return [
        ((128, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, hs),
        ((96, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, hs),  # uneven last shard
        ((128, 64), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, hs),
        ((96, 64), ttnn.float32, ttnn.TILE_LAYOUT, hs),
        ((128, 64), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, hs),
        ((100, 64), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, hs),
        ((64, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT, ws),
        ((128, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT, bs),
        ((128, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, dram_hs),
        ((100, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, dram_hs),
        ((128, 64), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, dram_hs),
        ((3, 64, 96), ttnn.bfloat16, ttnn.TILE_LAYOUT, nd_l1),
        ((3, 64, 96), ttnn.bfloat16, ttnn.TILE_LAYOUT, nd_dram),
    ]


SHARD_IDS = [
    "l1_height",
    "l1_height_uneven",
    "l1_height_bfp8",
    "l1_height_fp32_uneven",
    "l1_height_rm",
    "l1_height_rm_u8_uneven",
    "l1_width",
    "l1_block",
    "dram_height",
    "dram_height_uneven",
    "dram_height_bfp4",
    "nd_l1",
    "nd_dram",
]


@pytest.mark.parametrize("idx", range(len(SHARD_IDS)), ids=SHARD_IDS)
def test_sharded(device, idx):
    shape, dtype, layout, mc = _sharded_cases()[idx]
    compare_with_stock([shape], dict(dtype=dtype, layout=layout, device=device, memory_config=mc))


# (6) calls ttnn.ones rejects: g6_ones raises the same kind of error.
def _rejected(device):
    return [
        ([32], dict(device=device)),  # shape is not a sequence
        ([(32.0, 32)], dict(device=device)),
        ([(-1, 32)], dict(device=device)),
        ([(32, 32)], dict(device=device, foo=1)),
        ([(32, 32)], dict(device=device, out=None)),
        ([(32, 32)], dict(device=device, output_tensor=None)),
        ([(32, 32)], dict(device=device, optional_tensor=None)),
        ([(32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG, None], {}),
        ([(32, 32)], dict(dtype=torch.bfloat16, device=device)),
        ([(64, 64)], dict(dtype=ttnn.bfloat8_b, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)),
        ([(64, 64)], dict(dtype=ttnn.bfloat4_b, layout=ttnn.ROW_MAJOR_LAYOUT)),
        ([(64, 64)], dict(layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)),
    ]


REJECT_IDS = [
    "int_shape",
    "float_dim",
    "negative_dim",
    "unknown_kwarg",
    "out",
    "output_tensor",
    "optional_tensor",
    "six_positional",
    "torch_dtype",
    "bfp8_rm_device",
    "bfp4_rm_host",
    "sharded_without_spec",
]


@pytest.mark.parametrize("idx", range(len(REJECT_IDS)), ids=REJECT_IDS)
def test_rejected_like_stock(device, idx):
    args, kwargs = _rejected(device)[idx]
    compare_with_stock(args, kwargs)
