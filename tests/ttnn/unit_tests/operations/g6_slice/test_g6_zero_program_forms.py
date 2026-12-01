"""Refinement 6: g6_slice and g6_to_memory_config launch no device program exactly where native ttnn launches none,
and their output equals the native output: values (bit for bit), shape, padded shape, dtype, layout, memory config,
buffer and tensor topology.

Native rules (ttnn/cpp/ttnn/operations/data_movement/slice/slice.cpp, core/to_memory_config/to_memory_config_op.cpp):
- slice: every step 1, every RAW begin 0 and every RAW end equal to the logical extent -> the input itself (the
  follow-up to_memory_config / to_layout to the input's own placement and layout are no-ops too).
- to_memory_config: target memory config equal to the input's (and no output tensor) -> the input itself.

Forms: the zero-program forms the Qwen3.8-27B / FLUX.2-dev probe found (/localdev/pmilojevic/e2e/results/zp_probe.json:
148 full-range slices, 47 same-placement to_memory_config calls), one per distinct (dtype, layout, rank, alignment), plus
both sides of each rule (cases where native DOES launch a program: g6 must still launch exactly one).
"""
import pytest
import torch
import ttnn

from ttnn.operations.g6_slice import g6_slice
from ttnn.operations.g6_to_memory_config import g6_to_memory_config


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


def _bits(t):
    t = ttnn.to_torch(t)
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


def _make(device, shape, dtype, layout, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    torch.manual_seed(0)
    if dtype in (ttnn.int32, ttnn.uint32):
        t = torch.randint(0, 100, shape, dtype=torch.int32)
    else:
        t = torch.randn(shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def _compare(x, got, got_progs, ref, ref_progs, name):
    if not ref_progs:
        assert not got_progs, f"native launches no program, {name} launched {got_progs}"
        assert got.buffer_address() == x.buffer_address(), f"native returns the input; {name} copied"
    else:
        assert len(got_progs) == 1, f"native launches {ref_progs}; {name} must launch one program, got {got_progs}"
        assert got.buffer_address() != x.buffer_address()
    assert list(got.shape) == list(ref.shape)
    assert list(got.padded_shape) == list(ref.padded_shape)
    assert got.dtype == ref.dtype and got.layout == ref.layout
    assert got.memory_config() == ref.memory_config()
    assert str(got.tensor_topology()) == str(ref.tensor_topology())
    g, r = _bits(got), _bits(ref)
    assert g.shape == r.shape and torch.equal(g, r), "values differ from native"


TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

# (shape, dtype, layout, starts, ends, steps, native_launches_none)
SLICE_FORMS = [
    # zp_probe.json full-range forms (Qwen / FLUX)
    ((1, 1, 129, 256), ttnn.bfloat16, TILE, None, None, None, True),
    ((1, 6, 77, 256), ttnn.bfloat16, TILE, None, None, None, True),
    ((1, 1, 1, 62080), ttnn.bfloat16, TILE, None, None, None, True),
    ((1, 1, 64), ttnn.bfloat16, TILE, None, None, None, True),
    ((1, 129, 5120), ttnn.bfloat16, TILE, None, None, None, True),
    ((8, 128, 12), ttnn.bfloat16, TILE, None, None, None, True),
    ((8, 128, 12), ttnn.float32, TILE, None, None, None, True),
    ((2, 12, 128, 128), ttnn.float32, TILE, None, None, None, True),
    ((16, 128, 1280), ttnn.bfloat16, TILE, None, None, None, True),
    ((1, 3, 2560), ttnn.bfloat16, RM, None, None, None, True),
    ((8, 1, 2560), ttnn.bfloat16, RM, None, None, None, True),
    ((1, 1, 131072), ttnn.bfloat16, RM, None, None, None, True),
    ((1, 5), ttnn.int32, RM, None, None, None, True),
    ((16, 8192), ttnn.int32, RM, None, None, None, True),
    # explicit unit steps: still the identity
    ((1, 64, 64), ttnn.bfloat16, TILE, None, None, [1, 1, 1], True),
    # the other side of the rule: native launches a program, g6 keeps its copy path
    ((1, 64, 64), ttnn.bfloat16, TILE, [0, 0, 32], None, None, False),  # begin != 0
    ((1, 64, 64), ttnn.bfloat16, TILE, None, [1, 32, 64], None, False),  # end < extent
    ((1, 3, 2560), ttnn.bfloat16, RM, [0, 1, 0], None, None, False),  # ROW_MAJOR, begin != 0
]


def _slice_id(f):
    shape, dtype, layout, s, e, st, none = f
    return f"{'x'.join(map(str, shape))}-{str(dtype).split('.')[-1]}-{str(layout).split('.')[-1]}-{'view' if none else 'copy'}"


@pytest.mark.parametrize("form", SLICE_FORMS, ids=[_slice_id(f) for f in SLICE_FORMS])
def test_slice_no_program_where_stock_returns_input(device, form):
    shape, dtype, layout, starts, ends, steps, native_none = form
    x = _make(device, shape, dtype, layout)
    starts = [0] * len(shape) if starts is None else starts
    ends = list(shape) if ends is None else ends
    ref, ref_progs = _programs(lambda: ttnn.slice(x, starts, ends, steps if steps is not None else [1] * len(shape)))
    assert (not ref_progs) == native_none, f"native rule changed: {ref_progs}"
    got, got_progs = _programs(lambda: g6_slice(x, starts, ends, steps))
    _compare(x, got, got_progs, ref, ref_progs, "g6_slice")


def _width_sharded(shape):
    h = 1
    for d in shape[:-1]:
        h *= d
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
            [h, shape[-1] // 4],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


# (shape, dtype, input placement, target placement, native_launches_none)
TMC_FORMS = [
    # zp_probe.json same-placement forms (DRAM interleaved bfloat16 TILE)
    ((1, 129, 5120), ttnn.bfloat16, "dram", "dram", True),
    ((1, 31, 5120), ttnn.bfloat16, "dram", "dram", True),
    ((1, 8, 6, 256), ttnn.bfloat16, "dram", "dram", True),
    ((8, 128, 5120), ttnn.bfloat16, "dram", "dram", True),
    ((1, 1000, 4352), ttnn.bfloat16, "dram", "dram", True),
    # the same rule on other placements / formats
    ((1, 64, 512), ttnn.bfloat8_b, "dram", "dram", True),
    ((1, 64, 512), ttnn.bfloat16, "l1", "l1", True),
    ((1, 64, 512), ttnn.bfloat16, "ws", "ws", True),
    # the other side of the rule: native launches a program, g6 keeps its copy path
    ((1, 64, 512), ttnn.bfloat16, "dram", "l1", False),
    ((1, 64, 512), ttnn.bfloat16, "dram", "ws", False),
]


def _mc(name, shape):
    return {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}.get(name) or _width_sharded(shape)


@pytest.mark.parametrize(
    "form",
    TMC_FORMS,
    ids=[f"{'x'.join(map(str, f[0]))}-{str(f[1]).split('.')[-1]}-{f[2]}-to-{f[3]}" for f in TMC_FORMS],
)
def test_to_memory_config_no_program_where_stock_returns_input(device, form):
    shape, dtype, src, dst, native_none = form
    x = _make(device, shape, dtype, TILE, _mc(src, shape))
    target = _mc(dst, shape)
    ref, ref_progs = _programs(lambda: ttnn.to_memory_config(x, target))
    assert (not ref_progs) == native_none, f"native rule changed: {ref_progs}"
    got, got_progs = _programs(lambda: g6_to_memory_config(x, target))
    _compare(x, got, got_progs, ref, ref_progs, "g6_to_memory_config")
