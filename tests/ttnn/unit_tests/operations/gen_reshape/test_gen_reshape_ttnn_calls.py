# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Refinement 7 acceptance: every call form of ttnn.reshape that ttnn's own unit tests make and that gen_reshape refused
(run r19, native fallback off; ttnn_unit_test_refusals.md) is answered by gen_reshape itself, and its output equals
ttnn.reshape's on the same input: values bit for bit (tile padding too when pad_value asks native to fill it), shape,
padded shape, dtype, layout, memory config and tensor topology. A call native rejects, gen_reshape rejects too, with a
RuntimeError (never a support refusal). gen_reshape launches at most one program (one generic_op) per call.

The forms (ttnn_unit_test_call_forms.json) were recorded from those tests: input spec (storage, shape, dtype, layout,
placement, buffer pages), arguments and keywords. An input recorded with more buffer pages than its shape holds is
native's view on a larger buffer, rebuilt the same way."""

import json
import math
from pathlib import Path

import pytest
import torch

import ttnn
from ttnn.operations.gen_reshape import gen_reshape

FORMS = json.loads((Path(__file__).parent / "ttnn_unit_test_call_forms.json").read_text())

_DTYPES = {
    "BFLOAT16": ttnn.bfloat16,
    "FLOAT32": ttnn.float32,
    "INT32": ttnn.int32,
    "UINT32": ttnn.uint32,
    "UINT16": ttnn.uint16,
    "BFLOAT8_B": ttnn.bfloat8_b,
}
_LAYOUTS = {"TILE": ttnn.TILE_LAYOUT, "ROW_MAJOR": ttnn.ROW_MAJOR_LAYOUT}


def _crs(ranges):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*start), ttnn.CoreCoord(*end)) for start, end in ranges])


def _memory_config(mc):
    buffer_type = getattr(ttnn.BufferType, mc["buffer"])
    layout = getattr(ttnn.TensorMemoryLayout, mc["layout"])
    if "shard" not in mc:
        return ttnn.MemoryConfig(layout, buffer_type)
    shard = mc["shard"]
    spec = ttnn.ShardSpec(_crs(shard["grid"]), shard["shape"], getattr(ttnn.ShardOrientation, shard["orientation"]))
    return ttnn.MemoryConfig(layout, buffer_type, spec)


def _value(v):
    if isinstance(v, dict):
        if "Shape" in v:
            return ttnn.Shape(v["Shape"])
        if "MemoryConfig" in v:
            return _memory_config(v["MemoryConfig"])
        if "CoreRangeSet" in v:
            return _crs(v["CoreRangeSet"])
        if "repr" in v and v["repr"].startswith("TileReshapeMapMode."):
            return getattr(ttnn.TileReshapeMapMode, v["repr"].split(".")[-1])
        raise ValueError(f"unknown recorded value {v}")
    return v


def _torch_values(shape, dtype):
    torch.manual_seed(0)
    if dtype in (ttnn.int32, ttnn.uint32):
        return torch.randint(-(2**31) if dtype == ttnn.int32 else 0, 2**31 - 1, shape, dtype=torch.int32)
    if dtype == ttnn.uint16:
        return torch.randint(0, 2**16 - 1, shape, dtype=torch.int32)
    return torch.randn(shape, dtype=torch.float32)


def _make_input(device, spec):
    dtype, layout = _DTYPES[spec["dtype"]], _LAYOUTS[spec["layout"]]
    shape = spec["shape"]
    tile = ttnn.Tile(spec["tile"]) if spec.get("tile") else None
    if spec["storage"] != "DEVICE":
        return ttnn.from_torch(_torch_values(shape, dtype), dtype=dtype, layout=layout, tile=tile)
    mc = _memory_config(spec["mc"])
    natural = math.prod(shape)
    pages = spec.get("buffer_pages")
    if layout == ttnn.TILE_LAYOUT and pages and shape and pages * 1024 > math.prod(spec["padded"]):
        # Native's view on a larger buffer: a [rows, W] tensor of `pages` tiles, shrunk to `shape` by native.
        width = shape[-1]
        big = ttnn.from_torch(
            _torch_values([1, 1, pages * 1024 // width, width], dtype),
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=mc,
        )
        view = ttnn.reshape(big, ttnn.Shape(shape))
        assert view.buffer_num_pages() == pages
        return view
    del natural
    return ttnn.from_torch(
        _torch_values(shape, dtype), dtype=dtype, layout=layout, device=device, memory_config=mc, tile=tile
    )


def _programs(fn):
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out = fn()
    finally:
        graph = ttnn.graph.end_graph_capture()
    return out, [
        n["params"].get("name", "?")
        for n in graph
        if n.get("node_type") == "function_start" and "program_factory_type" in n.get("params", {})
    ]


def _bits(t, padded=False):
    t = t.cpu().to_torch_with_padded_shape() if padded else ttnn.to_torch(t)
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t.to(torch.int64)


def _form_id(form):
    i = form["input"]
    return (
        f"{i['storage'][:4]}-{'x'.join(map(str, i['shape'])) or 's'}-{i['dtype']}-{i['layout']}-"
        f"{i['mc'].get('layout', '')[:5]}{i['mc'].get('buffer', '')}-to-{json.dumps(form['args'])}-"
        f"{'-'.join(sorted(form['kwargs']))}"
    ).replace(" ", "")


@pytest.mark.parametrize("form", FORMS, ids=[f"{k}-{_form_id(f)}" for k, f in enumerate(FORMS)])
def test_ttnn_call_form_matches_native(device, form, expect_error):
    x = _make_input(device, form["input"])
    args = [_value(a) for a in form["args"]]
    kwargs = {k: _value(v) for k, v in form["kwargs"].items()}
    try:
        ref = ttnn.reshape(x, *args, **kwargs)
    except RuntimeError:
        # Native rejects the call: so must gen_reshape, as native does (a RuntimeError, not a support refusal).
        with expect_error(RuntimeError, ""):
            gen_reshape(x, *args, **kwargs)
        return

    got, progs = _programs(lambda: gen_reshape(x, *args, **kwargs))
    assert set(progs) <= {"GenericOpDeviceOperation"} and len(progs) <= 1, f"gen_reshape launched {progs}"
    assert got.storage_type() == ref.storage_type()
    assert list(got.shape) == list(ref.shape)
    assert list(got.padded_shape) == list(ref.padded_shape)
    assert got.dtype == ref.dtype and got.layout == ref.layout
    assert got.tile.tile_shape == ref.tile.tile_shape
    if got.storage_type() == ttnn.StorageType.DEVICE:
        assert got.memory_config() == ref.memory_config(), f"{got.memory_config()} vs native {ref.memory_config()}"
        assert str(got.tensor_topology()) == str(ref.tensor_topology())
    if math.prod(list(ref.shape)) == 0:
        return
    g, r = _bits(got), _bits(ref)
    assert g.shape == r.shape and torch.equal(g, r), "values differ from native"
    if kwargs.get("pad_value") is not None and ref.layout == ttnn.TILE_LAYOUT:
        # Native fills the tile padding with pad_value when asked; gen_reshape too.
        gp, rp = _bits(got, padded=True), _bits(ref, padded=True)
        assert torch.equal(gp, rp), "tile padding differs from native's pad_value fill"


# Calls gen_reshape answered before Refinement 7 by running native's three-argument reshape (views whose logical volume
# differs from the buffer's). Refinement 7 copied the leading pages (one program); Refinement 9 returns native's view of
# the same buffer with no program, with native's spec, tile shape included.
_RELABELS = [
    # test_matmul_reuse_height_sharded_in0_ktile_padding_tile_height_16: 16x32 tiles, height sharded.
    ((4, 1, 64, 32), ttnn.bfloat16, (16, 32), ("h", (3, 0), [64, 32]), (4, 1, 64, 16), (4, 1, 64, 32)),
    ((4, 1, 64, 64), ttnn.bfloat16, (16, 32), ("h", (3, 0), [64, 64]), (4, 1, 64, 46), (4, 1, 64, 64)),
    # test_matmul_padding: DRAM interleaved and DRAM width sharded.
    ((96, 32), ttnn.float32, (32, 32), None, (90, 16), (96, 32)),
    ((96, 32), ttnn.float32, (32, 32), ("w", (2, 0), [96, 32], ttnn.BufferType.DRAM), (65, 16), (96, 32)),
    # test_matmul_padding[multicast1d_sharded]: one shard holding the whole tensor on a 3-core grid; the relabel keeps it.
    ((32, 96), ttnn.float32, (32, 32), ("w", (2, 0), [32, 96]), (1, 90), (32, 96)),
    # Qwen3.8-27B: reshape(x[16, 32, 1536], (16, 1, 1536), (16, 32, 1536)).
    ((16, 32, 1536), ttnn.bfloat16, (32, 32), None, (16, 1, 1536), (16, 32, 1536)),
]


def _shard_mc(kind, end, shape, buffer_type=ttnn.BufferType.L1):
    layout = {"h": ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "w": ttnn.TensorMemoryLayout.WIDTH_SHARDED}[kind]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*end))])
    return ttnn.MemoryConfig(layout, buffer_type, ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR))


@pytest.mark.parametrize(
    "case", _RELABELS, ids=[f"{'x'.join(map(str, c[0]))}-to-{'x'.join(map(str, c[4]))}" for c in _RELABELS]
)
def test_relabel_is_a_view(device, case):
    in_shape, dtype, tile, shard, shape, padded = case
    mc = ttnn.DRAM_MEMORY_CONFIG if shard is None else _shard_mc(*shard)
    x = ttnn.from_torch(
        _torch_values(list(in_shape), dtype),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
        tile=ttnn.Tile(tile),
    )
    ref = ttnn.reshape(x, list(shape), list(padded))
    got, progs = _programs(lambda: gen_reshape(x, list(shape), list(padded)))
    # Refinement 9: native's view of the same buffer, no program (before: one program copying the pages).
    assert progs == [], f"g6 launched {progs}"
    assert got.buffer_address() == x.buffer_address()
    assert list(got.shape) == list(ref.shape) and list(got.padded_shape) == list(ref.padded_shape)
    assert got.tile.tile_shape == ref.tile.tile_shape
    assert got.memory_config() == ref.memory_config()
    assert str(got.tensor_topology()) == str(ref.tensor_topology())
    # The whole padded buffer moves: logical values and padding bytes alike.
    assert torch.equal(_bits(got, padded=True), _bits(ref, padded=True))


# Refinement 9: ttnn's test_reshape_codegen_view_on_larger_buffer. A ttnn.Shape target with fewer elements (last dim
# kept) is native's view on the input's whole buffer; gen_reshape returns that view (same address, no program).
_LARGER_BUFFER = [
    ([1, 128, 1024], [1, 64, 1024], [1, 64, 8, 128], ttnn.bfloat16),
    ([2, 128, 1024], [2, 64, 1024], [2, 64, 8, 128], ttnn.bfloat16),
    ([1, 1, 4096, 64], [1, 1, 2048, 64], [1, 1, 4096, 32], ttnn.float32),
]


@pytest.mark.parametrize("big_shape,view_shape,out_shape,dtype", _LARGER_BUFFER, ids=["b1", "b2", "lcm_fp32"])
def test_view_on_larger_buffer(device, big_shape, view_shape, out_shape, dtype):
    src = _torch_values(big_shape, dtype)
    x = ttnn.from_torch(src, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ref = ttnn.reshape(x, ttnn.Shape(view_shape))
    got, progs = _programs(lambda: gen_reshape(x, ttnn.Shape(view_shape)))
    assert progs == [], f"g6 launched {progs}"
    assert got.buffer_address() == x.buffer_address()
    assert list(got.shape) == list(ref.shape) and list(got.padded_shape) == list(ref.padded_shape)
    assert got.memory_config() == ref.memory_config()
    assert str(got.tensor_topology()) == str(ref.tensor_topology())
    assert torch.equal(_bits(got), _bits(ref))
    # A reshape of the view reads only the view's pages of the larger buffer.
    out = gen_reshape(got, out_shape, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    expected = ttnn.to_torch(ttnn.from_torch(src, dtype=dtype)).flatten()[: math.prod(view_shape)].reshape(out_shape)
    assert torch.equal(_bits(out), _bits(ttnn.from_torch(expected, dtype=dtype)))


# Refinement 9: ttnn's test_pad_tile_rank1 (through gen_pad): reshape(x[40] TILE, Shape([64]), x.padded_shape = [32, 64])
# is native's rank-1 view of the padded tile tensor; the padded shape has one more dim than the shape.
@pytest.mark.parametrize("n,m", [(40, 64), (5, 32), (33, 64)])
def test_rank1_view_of_padded_tile(device, n, m):
    x = ttnn.from_torch(_torch_values([n], ttnn.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ref = ttnn.reshape(x, ttnn.Shape([m]), x.padded_shape)
    got, progs = _programs(lambda: gen_reshape(x, ttnn.Shape([m]), x.padded_shape))
    assert progs == [], f"g6 launched {progs}"
    assert got.buffer_address() == x.buffer_address()
    assert list(got.shape) == list(ref.shape) == [m]
    assert list(got.padded_shape) == list(ref.padded_shape)
    assert got.memory_config() == ref.memory_config()
    assert str(got.tensor_topology()) == str(ref.tensor_topology())
    assert torch.equal(_bits(got), _bits(ref))
