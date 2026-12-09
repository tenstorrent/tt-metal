# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2: gen_move answers every ttnn.move call itself.

Every case builds the same input twice on the same allocator state, once for stock ttnn.move
(called as a black box through its public API) and once for gen_move, and compares:
  - values (bit-exact against the stored input, and against stock's output),
  - shape, padded shape, dtype, layout, memory config, tensor topology, one output,
  - the input is released,
  - the number of device programs (a call stock answers without a program stays program-free),
  - where stock raises, gen_move raises the same exception type.

Cases: the call forms of ttnn_unit_test_refusals.md (+ the test_intimg.py usage pattern) and a
systematic grid of ttnn.move's documented forms (arg0: any device tensor, arg1 / memory_config
keyword: default = the input's): dtypes x layouts x DRAM/L1 interleaved, ranks 0..8, zero volume,
L1/DRAM sharding, memory_config changes, and the argument errors.
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_move import gen_move

FLOAT_DTYPES = (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b)
ALL_DTYPES = FLOAT_DTYPES + (ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int32)
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def _sharded(layout, shard_hw, grid_end, buffer_type=ttnn.BufferType.L1):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid_end))})
    return ttnn.MemoryConfig(layout, buffer_type, ttnn.ShardSpec(grid, list(shard_hw), ttnn.ShardOrientation.ROW_MAJOR))


HS = _sharded(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 256), (7, 0))
WS = _sharded(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (256, 32), (7, 0))
BS = _sharded(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (64, 64), (3, 3))
BS_C1 = _sharded(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (256, 32), (7, 7))
HS_DRAM = _sharded(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (64, 256), (3, 0), ttnn.BufferType.DRAM)


def _torch_input(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    if dtype in FLOAT_DTYPES:
        return torch.randn(shape, generator=g)
    hi = 200 if dtype == ttnn.uint8 else 30000
    return torch.randint(0, hi, shape, generator=g).to(torch.int32)


def _hole_mc(mc):
    """A neighbour config sharing mc's address space (interleaved, same buffer type)."""
    return DRAM if mc.buffer_type == ttnn.BufferType.DRAM else L1


def _bits(t):
    if t.dtype in (torch.float32,):
        return t.contiguous().view(torch.int32)
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.contiguous().view(torch.int16)
    return t


def _count_programs(graph):
    return sum(
        1
        for n in graph
        if n.get("node_type") == "function_start"
        and str(n.get("params", {}).get("name", "")).endswith("DeviceOperation")
    )


def _call(device, fn, shape, dtype, layout, mc, hole, kwargs, seed):
    """Setup (hole above x, released before the call), call, capture. Returns a result dict."""
    h = None
    if hole is not None:
        h = ttnn.from_torch(
            torch.zeros(hole), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_hole_mc(mc)
        )
    x = ttnn.from_torch(_torch_input(shape, dtype, seed), dtype=dtype, layout=layout, device=device, memory_config=mc)
    ref = ttnn.to_torch(x)
    if h is not None:
        ttnn.deallocate(h)
    x_addr = x.buffer_address()
    res = {"ref": ref}
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out = fn(x, **kwargs)
    except Exception as e:  # noqa: BLE001 - the exception type is the result
        ttnn.graph.end_graph_capture()
        res["error"] = type(e)
        if x.is_allocated():
            ttnn.deallocate(x)
        return res
    graph = ttnn.graph.end_graph_capture()
    res.update(
        error=None,
        is_tensor=isinstance(out, ttnn.Tensor),
        programs=_count_programs(graph),
        released=not x.is_allocated(),
        shape=list(out.shape),
        padded_shape=list(out.padded_shape),
        dtype=out.dtype,
        layout=out.layout,
        memory_config=out.memory_config(),
        topology=str(out.tensor_topology()),
        values=ttnn.to_torch(out),
        d=out.buffer_address() - x_addr,
    )
    ttnn.deallocate(out)
    return res


def _compare(device, shape, dtype, layout, mc, hole=(1, 1, 32, 32), kwargs=None, stock_wrong=False, seed=0):
    kwargs = kwargs or {}
    stock = _call(device, ttnn.move, shape, dtype, layout, mc, hole, kwargs, seed)
    ours = _call(device, gen_move, shape, dtype, layout, mc, hole, kwargs, seed)
    if stock["error"] is not None and not stock_wrong:
        assert ours["error"] is not None and issubclass(
            ours["error"], stock["error"]
        ), f"stock raised {stock['error'].__name__}, gen_move gave {ours['error']}"
        return
    assert ours["error"] is None, f"gen_move refused a call stock answers: {ours['error']}"
    assert ours["is_tensor"] and ours["released"]
    # stock_wrong: stock skipped the copy (no program), so its topology is the no-program one
    for k in ("shape", "padded_shape", "dtype", "layout", "memory_config") + (() if stock_wrong else ("topology",)):
        assert ours[k] == stock[k], f"{k}: gen_move {ours[k]} vs stock {stock[k]}"
    assert ours["d"] == stock["d"], "same allocator state must give the same destination"
    assert torch.equal(_bits(ours["values"]), _bits(ours["ref"])), "gen_move output differs from the input values"
    if not stock_wrong:
        assert torch.equal(_bits(ours["values"]), _bits(stock["values"])), "gen_move output differs from stock"
        if stock["programs"] == 0:
            assert ours["programs"] == 0, "stock answers this call without a program; gen_move must too"
        else:
            assert ours["programs"] == 1, f"gen_move launched {ours['programs']} programs"


# ---- 1. the refused call forms (ttnn_unit_test_refusals.md) + test_intimg.py's pattern ----------


def test_refusal_dram_interleaved_bf16_tile(device):
    # ('move', (('T', (1, 12, 40, 256), BFLOAT16, TILE, DRAM interleaved),), ())
    _compare(device, (1, 12, 40, 256), ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM, hole=None)
    _compare(device, (1, 12, 40, 256), ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM)


@pytest.mark.parametrize("shape", [(1, 12, 40, 256), (1, 24, 80, 256), (1, 60, 64, 256)], ids=["OFT32", "OFT16", "pd"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_intimg_pattern(device, shape, dtype):
    """features allocated first, tmp after; features released before move(tmp) -> overlap from below."""
    _compare(device, shape, dtype, ttnn.TILE_LAYOUT, DRAM, hole=shape)


# ---- 2. dtype x layout x interleaved buffer type x storage setup -------------------------------

_GRID = [
    (dt, lay, mc_name, hole_name)
    for dt in ALL_DTYPES
    for lay in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT)
    if not (dt in (ttnn.bfloat8_b, ttnn.bfloat4_b) and lay == ttnn.ROW_MAJOR_LAYOUT)
    for mc_name in ("dram", "l1")
    for hole_name in ("none", "tile", "big")
]
_HOLES = {"none": None, "tile": (1, 1, 32, 32), "big": (1, 1, 256, 256)}


@pytest.mark.parametrize("dtype,layout,mc_name,hole_name", _GRID, ids=[f"{a}-{b}-{c}-{d}" for a, b, c, d in _GRID])
def test_grid_interleaved(device, dtype, layout, mc_name, hole_name):
    mc = DRAM if mc_name == "dram" else L1
    _compare(device, (2, 3, 40, 64), dtype, layout, mc, hole=_HOLES[hole_name])


# ---- 3. ranks and zero volume ------------------------------------------------------------------

_SHAPES = [(), (5,), (3, 5), (2, 3, 4, 5, 6), (1, 1, 1, 2, 3, 4, 5, 64), (0,), (1, 0, 32), (0, 32, 32)]


@pytest.mark.parametrize("shape", _SHAPES, ids=[str(s) for s in _SHAPES])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("mc_name", ["dram", "l1"])
def test_ranks(device, shape, layout, mc_name):
    _compare(device, shape, ttnn.bfloat16, layout, DRAM if mc_name == "dram" else L1)


# ---- 4. sharded inputs (same spec) -------------------------------------------------------------

_SHARDED = {"hs": HS, "ws": WS, "bs": BS, "hs_dram": HS_DRAM}


@pytest.mark.parametrize("mc_name", list(_SHARDED))
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("hole_name", ["none", "tile", "big"])
def test_sharded_same_spec(device, mc_name, layout, hole_name):
    _compare(device, (1, 1, 256, 256), ttnn.bfloat16, layout, _SHARDED[mc_name], hole=_HOLES[hole_name])


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat16, ttnn.float32])
def test_production_placement(device, dtype):
    _compare(device, (1, 1, 2048, 256), dtype, ttnn.TILE_LAYOUT, BS_C1, hole=(1, 1, 64, 64))


# ---- 5. memory_config keyword ------------------------------------------------------------------

_MC_FORMS = [
    ("dram", "same", False),
    ("l1", "same", False),
    ("hs", "same", False),
    ("dram", "l1", False),
    ("l1", "dram", False),
    ("dram", "hs", False),
    ("dram", "ws", False),
    ("dram", "bs", False),
    ("l1", "hs", False),
    ("l1", "ws", False),
    ("l1", "bs", False),
    ("l1", "hs_dram", False),
    ("dram", "hs_dram", True),  # stock: d = 0 and no program -> unrelated bytes; gen_move copies
    ("ws", "bs", False),  # sharded input keeps its shard spec: same placement, no program at d = 0
    ("hs", "dram", False),  # both raise (sharded -> interleaved)
    ("hs", "l1", False),
    ("bs", "hs", False),  # both raise (shard spec does not fit)
    ("hs", "hs_dram", False),  # both raise (alignment)
]
_MCS = {"dram": DRAM, "l1": L1, **_SHARDED}


@pytest.mark.parametrize("src,dst,stock_wrong", _MC_FORMS, ids=[f"{a}->{b}" for a, b, _ in _MC_FORMS])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
def test_memory_config_keyword(device, src, dst, stock_wrong, layout):
    mc = _MCS[src]
    out_mc = mc if dst == "same" else _MCS[dst]
    if layout == ttnn.ROW_MAJOR_LAYOUT and dst in ("ws", "bs") and src in ("dram", "l1"):
        # Page cut: stock raises from L1 and returns unrelated bytes from DRAM; gen_move raises.
        res = _call(device, gen_move, (1, 1, 256, 256), ttnn.bfloat16, layout, mc, None, {"memory_config": out_mc}, 0)
        assert res["error"] is RuntimeError
        return
    _compare(
        device,
        (1, 1, 256, 256),
        ttnn.bfloat16,
        layout,
        mc,
        hole=None,
        kwargs={"memory_config": out_mc},
        stock_wrong=stock_wrong,
    )


def test_memory_config_none_keyword(device):
    _compare(device, (2, 3, 40, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM, kwargs={"memory_config": None})


# ---- 6. long hazard chains ---------------------------------------------------------------------


@pytest.mark.parametrize("mc_name", ["dram", "l1"])
@pytest.mark.parametrize("hole", [(1, 1, 32, 32), (1, 1, 512, 512)], ids=["d_small", "d_mid"])
def test_large_overlap(device, mc_name, hole):
    _compare(device, (1, 1, 1024, 1024), ttnn.float32, ttnn.TILE_LAYOUT, DRAM if mc_name == "dram" else L1, hole=hole)


# ---- 7. argument errors ------------------------------------------------------------------------


def _errors(fn, device):
    out = []
    host = ttnn.from_torch(torch.randn(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    for call in (
        lambda: fn(host),
        lambda: fn(ttnn.from_torch(torch.randn(1, 1, 32, 32), dtype=ttnn.bfloat16, device=device), DRAM),
        lambda: fn(ttnn.from_torch(torch.randn(1, 1, 32, 32), dtype=ttnn.bfloat16, device=device), memory_config=3),
        lambda: fn(ttnn.from_torch(torch.randn(1, 1, 32, 32), dtype=ttnn.bfloat16, device=device), output_tensor=None),
    ):
        try:
            call()
            out.append(None)
        except Exception as e:  # noqa: BLE001
            out.append(type(e))
    released = ttnn.from_torch(torch.randn(1, 1, 32, 32), dtype=ttnn.bfloat16, device=device)
    ttnn.deallocate(released)
    try:
        fn(released)
        out.append(None)
    except Exception as e:  # noqa: BLE001
        out.append(type(e))
    return out


def test_argument_errors(device):
    stock = _errors(ttnn.move, device)
    ours = _errors(gen_move, device)
    for s, o in zip(stock, ours):
        if s is None:
            assert o is None
        else:
            assert o is not None and issubclass(o, s), f"stock {s}, gen_move {o}"


# ---- 8. every plan of the op, pinned (each also checked against stock) --------------------------

BS_C1_TEST = BS_C1
_PLAN_CASES = [
    # id, shape, dtype, mc, hole, out_mc, expected (kind, regime)
    # 220-tile hole = 2 tiles per L1 bank -> d = 4096 < B = 8704, chain ~2 -> self-move
    ("l1_self_ordered", (1, 1, 2048, 256), ttnn.bfloat8_b, BS_C1, (1, 1, 32, 7040), None, ("l1_self", None)),
    ("l1_stage", (1, 1, 1024, 1024), ttnn.float32, L1, (1, 1, 32, 32), None, ("l1_stage", None)),
    ("dram_residue", (1, 1, 1024, 1024), ttnn.bfloat16, DRAM, (1, 1, 1024, 1024), None, ("dram_stage", "disjoint")),
    ("dram_sequential", (1, 1, 1024, 1024), ttnn.bfloat16, DRAM, (1, 1, 32, 32), None, ("dram_stage", None)),
    ("push_stream", (1, 1, 1024, 1024), ttnn.bfloat16, DRAM, None, L1, ("relayout", "stream")),
    ("push_stash", (1, 1, 2048, 256), ttnn.bfloat16, L1, None, BS_C1, ("relayout", "stash")),
    ("push_wide_stream", (1, 1, 2048, 256), ttnn.bfloat16, DRAM, None, BS_C1, ("relayout", "stream")),
    ("pull", (1, 1, 256, 256), ttnn.bfloat16, DRAM, None, HS, ("relayout", "pull")),
    ("pull_stash", (1, 1, 256, 256), ttnn.bfloat16, L1, None, HS, ("relayout", "pull_stash")),
    ("two_phase", (1, 1, 256, 256), ttnn.bfloat16, DRAM, None, HS_DRAM, ("relayout", "two_phase")),
]


@pytest.mark.parametrize("case", _PLAN_CASES, ids=[c[0] for c in _PLAN_CASES])
def test_plans(device, case):
    from ttnn.operations.gen_move import last_plan

    _, shape, dtype, mc, hole, out_mc, (kind, regime) = case
    kwargs = {} if out_mc is None else {"memory_config": out_mc}
    _compare(device, shape, dtype, ttnn.TILE_LAYOUT, mc, hole=hole, kwargs=kwargs, stock_wrong=case[0] == "two_phase")
    plan = last_plan()
    assert plan["plan"] == "one_program" and plan["kind"] == kind, plan
    if regime is not None:
        assert plan["regime"] == regime, plan
