"""Refinement 6: every call form the models make (Qwen3.8-27B, Panoptic-DeepLab), none of them in the golden suite.

Forms: bfloat8_b TILE input, L1 interleaved input, L1 width / height / block sharded input, and the three-argument
form reshape(x, shape, padded_shape), plus ttnn.Shape arguments. For each form the op must launch no program exactly
where native ttnn.reshape launches none (returning a view of the same buffer), exactly one program where native
launches any, and its output must equal native's: values bit for bit, shape, padded shape, dtype, layout, memory config
and tensor topology. Forms g6_reshape still refuses (ROW_MAJOR sharded copies) must refuse before dispatch with a
SupportRefusal, so a caller falls back to native.
"""
import math

import pytest
import torch
import ttnn

from ttnn.operations._op_contract import SupportRefusal
from ttnn.operations.g6_reshape import g6_reshape

DRAM = "dram"
L1 = "l1"


def _shard(kind, end, shard_shape):
    layout = {
        "w": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        "h": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        "b": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    }[kind]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*end))])
    return ("shard", layout, grid, shard_shape)


def _memory_config(placement):
    if placement == DRAM:
        return ttnn.DRAM_MEMORY_CONFIG
    if placement == L1:
        return ttnn.L1_MEMORY_CONFIG
    _, layout, grid, shard_shape = placement
    return ttnn.MemoryConfig(
        layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


WS_8 = _shard("w", (7, 0), [32, 640])  # Qwen decode, 8 cores
WS_40 = _shard("w", (9, 3), [32, 128])  # Qwen decode, 40 cores

BF16, BF8, I32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.int32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

# (id, input shape, dtype, layout, placement, shape, padded_shape or None, Shape-typed args)
FORMS = [
    # Panoptic-DeepLab: bfloat8_b conv outputs (1, 1, H*W, C) -> (1, H, W, C), DRAM (native: views).
    ("pdl-bf8-2048x256", (1, 1, 2048, 256), BF8, TILE, DRAM, (1, 32, 64, 256), None, False),
    ("pdl-bf8-8192x64", (1, 1, 8192, 64), BF8, TILE, DRAM, (1, 64, 128, 64), None, False),
    ("pdl-bf8-32768x32", (1, 1, 32768, 32), BF8, TILE, DRAM, (1, 128, 256, 32), None, False),
    ("pdl-bf8-32768x256", (1, 1, 32768, 256), BF8, TILE, DRAM, (1, 128, 256, 256), None, False),
    # Qwen3.8-27B: L1 interleaved (native: views, identities included).
    ("qwen-l1-ident-16x4352", (1, 1, 16, 4352), BF16, TILE, L1, (1, 1, 16, 4352), None, False),
    ("qwen-l1-ident-8x2048", (1, 1, 8, 2048), BF16, TILE, L1, (1, 1, 8, 2048), None, False),
    ("qwen-l1-3to4-2048", (1, 1, 2048), BF16, TILE, L1, (1, 1, 1, 2048), None, False),
    ("qwen-l1-4to3-3584", (1, 1, 1, 3584), BF16, TILE, L1, (1, 1, 3584), None, False),
    ("qwen-l1-4to3-4608", (1, 1, 1, 4608), BF16, TILE, L1, (1, 1, 4608), None, False),
    ("qwen-l1-4to3-9216", (1, 1, 1, 9216), BF16, TILE, L1, (1, 1, 9216), None, False),
    # Qwen3.8-27B: width-sharded L1 (native: views).
    ("qwen-ws8-ident-16x5120", (1, 1, 16, 5120), BF16, TILE, WS_8, (1, 1, 16, 5120), None, False),
    ("qwen-ws8-4to4-1x5120", (1, 1, 1, 5120), BF16, TILE, WS_8, (1, 1, 1, 5120), None, False),
    ("qwen-ws40-ident-8x5120", (1, 1, 8, 5120), BF16, TILE, WS_40, (1, 1, 8, 5120), None, False),
    ("qwen-ws40-4to3-5120", (1, 1, 1, 5120), BF16, TILE, WS_40, (1, 1, 5120), None, False),
    ("qwen-ws40-3to4-5120", (1, 1, 5120), BF16, TILE, WS_40, (1, 1, 1, 5120), None, False),
    # Qwen3.8-27B: three-argument form (shape, padded_shape), ttnn.Shape arguments (native: views).
    ("qwen-3arg-16x32to1", (16, 32, 1536), BF16, TILE, DRAM, (16, 1, 1536), (16, 32, 1536), True),
    ("qwen-3arg-16x1to32", (16, 1, 1536), BF16, TILE, DRAM, (16, 32, 1536), (16, 32, 1536), True),
    ("qwen-3arg-3872to3844", (1, 3872, 1536), BF16, TILE, DRAM, (1, 3844, 1536), (1, 3872, 1536), True),
    ("qwen-3arg-same", (1, 128, 1536), BF16, TILE, DRAM, (1, 128, 1536), (1, 128, 1536), True),
    ("qwen-3arg-heads", (1, 6, 3872, 64), BF16, TILE, DRAM, (1, 6, 3844, 64), (1, 6, 3872, 64), True),
    ("qwen-3arg-l1-32to1", (1, 1, 32, 64), BF16, TILE, L1, (1, 1, 1, 64), (1, 1, 32, 64), True),
    ("qwen-3arg-l1-32to6", (1, 1, 32, 64), BF16, TILE, L1, (1, 1, 6, 64), (1, 1, 32, 64), True),
    ("qwen-2arg-shape-obj", (1, 64, 1536), BF16, TILE, DRAM, (1, 64, 1536), None, True),
    # Copies (native launches a program): L1 interleaved, the three-argument form with natural padding.
    ("l1-copy-tile-facerow", (1, 16, 6, 256), BF16, TILE, L1, (1, 1, 16, 1536), None, False),
    ("l1-copy-tile-16x64", (16, 1, 64), BF16, TILE, L1, (1, 1, 16, 64), None, False),
    ("l1-copy-tile-elemrun", (1, 185), ttnn.float32, TILE, L1, (1, 1, 185, 1), None, False),
    ("l1-copy-rm-int32-row2col", (1, 4096), I32, RM, L1, (4096, 1), None, False),
    ("l1-copy-rm-int32-1000", (1, 1000), I32, RM, L1, (1000, 1), None, False),
    ("l1-copy-rm-bf16", (7, 96), BF16, RM, L1, (14, 48), None, False),
    ("dram-3arg-copy", (1, 64, 128), BF16, TILE, DRAM, (1, 128, 64), (1, 128, 64), True),
    # Views on the other sharded layouts and on bfloat8_b L1.
    ("hs-view", (1, 1, 256, 64), BF16, TILE, _shard("h", (7, 0), [32, 64]), (1, 4, 64, 64), None, False),
    ("bs-view", (1, 1, 64, 256), BF16, TILE, _shard("b", (1, 1), [32, 128]), (1, 2, 32, 256), None, False),
    ("hs-rm-view", (1, 1, 64, 64), BF16, RM, _shard("h", (1, 0), [32, 64]), (1, 4, 16, 64), None, False),
    ("bf8-l1-view", (1, 1, 256, 128), BF8, TILE, L1, (1, 8, 32, 128), None, False),
    # bfloat8_b copies of whole face-rows (native: typecast -> reshape -> fill pad -> typecast, lossless here).
    ("bf8-copy-facerow", (1, 16, 6, 256), BF8, TILE, DRAM, (1, 1, 16, 1536), None, False),
    ("bf8-copy-16x64", (16, 1, 64), BF8, TILE, DRAM, (1, 1, 16, 64), None, False),
    ("bf8-copy-16x5120", (16, 1, 5120), BF8, TILE, DRAM, (1, 1, 16, 5120), None, False),
    ("bf8-copy-4608", (1, 1, 16, 4608), BF8, TILE, DRAM, (16, 1, 4608), None, False),
    ("bf8-copy-lastdim", (1, 1, 64, 128), BF8, TILE, DRAM, (1, 1, 128, 64), None, False),
    ("bf8-copy-h48", (2, 48, 64), BF8, TILE, DRAM, (3, 32, 64), None, False),
    ("bf8-copy-l1", (1, 1, 64, 128), BF8, TILE, L1, (1, 1, 128, 64), None, False),
    # Refinement 6c: bfloat8_b partial face-rows, re-quantized as native's bfloat16 round trip does.
    ("bf8-copy-elemrun", (1, 185), BF8, TILE, DRAM, (1, 1, 185, 1), None, False),
    # Refinement 6b: sharded TILE copies, in native's output shard placement.
    ("ws-copy", (1, 1, 16, 5120), BF16, TILE, WS_8, (1, 1, 32, 2560), None, False),
    ("hs-copy", (1, 1, 256, 64), BF16, TILE, _shard("h", (7, 0), [32, 64]), (1, 1, 128, 128), None, False),
    ("bs-copy", (1, 1, 64, 256), BF16, TILE, _shard("b", (1, 1), [32, 128]), (1, 1, 128, 128), None, False),
]

FORMS += [
    # Refinement 7: ROW_MAJOR sharded copies, in native's output shard placement.
    ("hs-rm-copy", (1, 1, 64, 64), BF16, RM, _shard("h", (1, 0), [32, 64]), (1, 1, 32, 128), None, False),
]

# Forms g6_reshape refuses (native copies them in a way it does not reproduce yet): the refusal must come before
# any dispatch, as a SupportRefusal. Refinement 7: none left.
REFUSED = []


def _volume_relabel(in_shape, shape, padded):
    """Native serves a three-argument relabel whose logical volume differs from the input's as a view; Python cannot
    build that view (ttnn.view keeps the logical volume), so g6_reshape copies the buffer's pages in one program
    (Refinement 7)."""
    return padded is not None and math.prod(shape) != math.prod(in_shape)


def _programs(fn):
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out = fn()
    finally:
        graph = ttnn.graph.end_graph_capture()
    progs = [
        n["params"].get("name", "?")
        for n in graph
        if n.get("node_type") == "function_start" and "program_factory_type" in n.get("params", {})
    ]
    return out, progs


def _input(device, shape, dtype, layout, placement):
    torch.manual_seed(0)
    if dtype == I32:
        t = torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    else:
        t = torch.randn(shape, dtype=torch.float32)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=_memory_config(placement))


def _bits(t):
    t = ttnn.to_torch(t)
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else (t.view(torch.int32) if t.is_floating_point() else t)


def _args(shape, padded, shape_objs):
    args = [ttnn.Shape(list(shape)) if shape_objs else list(shape)]
    if padded is not None:
        args.append(ttnn.Shape(list(padded)) if shape_objs else list(padded))
    return args


@pytest.mark.parametrize("form", FORMS, ids=[f[0] for f in FORMS])
def test_model_call_form_matches_native(device, form):
    _, in_shape, dtype, layout, placement, shape, padded, shape_objs = form
    x = _input(device, in_shape, dtype, layout, placement)
    args = _args(shape, padded, shape_objs)

    ref, ref_progs = _programs(lambda: ttnn.reshape(x, *args))
    got, got_progs = _programs(lambda: g6_reshape(x, *args))

    if not ref_progs and _volume_relabel(in_shape, shape, padded):
        assert got_progs == ["GenericOpDeviceOperation"], f"g6 relabel copy launched {got_progs}"
        assert got.buffer_address() != x.buffer_address()
        g, r = ttnn.to_torch(got).contiguous(), ttnn.to_torch(ref).contiguous()
        assert torch.equal(
            got.cpu().to_torch_with_padded_shape().view(torch.int16),
            ref.cpu().to_torch_with_padded_shape().view(torch.int16),
        ), "the relabel copy's buffer differs from native's view"
    elif not ref_progs:
        assert not got_progs, f"native launches no program, g6_reshape launched {got_progs}"
        assert got.buffer_address() == x.buffer_address(), "native returns a view of the input's buffer; g6 copied"
    else:
        assert got_progs == ["GenericOpDeviceOperation"], f"native launches {ref_progs}; g6 launched {got_progs}"
        assert got.buffer_address() != x.buffer_address()

    assert list(got.shape) == list(ref.shape)
    assert list(got.padded_shape) == list(ref.padded_shape)
    assert got.dtype == ref.dtype and got.layout == ref.layout
    assert got.memory_config() == ref.memory_config()
    assert str(got.tensor_topology()) == str(ref.tensor_topology())
    g, r = _bits(got), _bits(ref)
    assert g.shape == r.shape and torch.equal(g, r), "values differ from native"


@pytest.mark.skipif(not REFUSED, reason="Refinement 7: no refused form left")
@pytest.mark.parametrize(
    "form", REFUSED or [("none", None, None, None, None, None)], ids=[f[0] for f in REFUSED] or ["none"]
)
def test_unsupported_copy_refuses_before_dispatch(device, form, expect_error):
    _, in_shape, dtype, layout, placement, shape = form
    x = _input(device, in_shape, dtype, layout, placement)

    def call():
        with expect_error(SupportRefusal, "refinement candidate"):
            g6_reshape(x, list(shape))

    _, progs = _programs(call)
    assert not progs


def test_bad_padded_shape_refuses(device, expect_error):
    x = _input(device, (1, 64, 128), BF16, TILE, DRAM)
    with expect_error(ValueError, "neither the natural padding"):
        g6_reshape(x, [1, 128, 64], [1, 160, 64])  # neither natural padding nor a relabel of (1, 64, 128)
