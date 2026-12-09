# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: gen_gather answers every ttnn.gather call form itself.

Each case runs the same call on gen_gather and on stock ttnn.gather (as a black box, same inputs) and
compares everything the contract names: shape, padded shape, dtype, layout, memory config and the
values bit for bit. Calls stock rejects must be rejected by gen_gather with the same error kind.
Cases: every call form of ttnn_unit_test_refusals.md, then a systematic grid of the documented forms
(dtypes x layouts x index dtypes x dims, ranks 0..6, DRAM/L1, interleaved/sharded, out=,
memory_config=, sub_core_grids=, zero volume, rejected forms).
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_gather import gen_gather
from ttnn.operations.gen_gather.gen_gather import is_d7_form

_INT_DTYPES = (ttnn.uint16, ttnn.uint32, ttnn.int32)


def _stock():
    stock = ttnn.gather
    return getattr(stock, "_stock", stock)  # the original op even under the gen_gather_shim plugin


def _host_values(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    if dtype in _INT_DTYPES:
        hi = 60000 if dtype == ttnn.uint16 else 2**30
        return torch.randint(0, hi, shape, generator=g, dtype=torch.int64).to(torch.int32)
    t = torch.randn(shape, generator=g)
    return t.to(torch.bfloat16) if dtype == ttnn.bfloat16 else t


def _tensors(
    device,
    x_shape,
    idx_shape,
    dim,
    *,
    dtype=ttnn.bfloat16,
    idx_dtype=ttnn.uint16,
    layout=ttnn.TILE_LAYOUT,
    x_mc=None,
    idx_mc=None,
    seed=0,
):
    x = _host_values(x_shape, dtype, seed)
    D = x_shape[dim] if len(x_shape) else 1
    g = torch.Generator().manual_seed(seed + 1)
    idx = torch.randint(0, max(D, 1), idx_shape, generator=g, dtype=torch.int64).to(torch.int32)
    xt = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=x_mc)
    it = ttnn.from_torch(idx, dtype=idx_dtype, layout=layout, device=device, memory_config=idx_mc)
    return xt, it


def _compare(a, b):
    for what, va, vb in (
        ("shape", list(a.shape), list(b.shape)),
        ("padded_shape", list(a.padded_shape), list(b.padded_shape)),
        ("dtype", a.dtype, b.dtype),
        ("layout", a.layout, b.layout),
        ("memory_config", a.memory_config(), b.memory_config()),
    ):
        assert va == vb, f"{what}: g6 {va} vs stock {vb}"
    ha, hb = ttnn.to_torch(a), ttnn.to_torch(b)
    assert ha.shape == hb.shape
    if ha.numel():
        assert torch.equal(
            ha.contiguous().view(-1).view(torch.uint8), hb.contiguous().view(-1).view(torch.uint8)
        ), "values differ"


def check(device, expect_error, x_shape, idx_shape, dim, **kw):
    """Run the same call on both and compare; or, when stock rejects it, expect the same error kind."""
    call_kw = {k: kw.pop(k) for k in ("memory_config", "sub_core_grids") if k in kw}
    out_spec = kw.pop("out", None)
    try:
        xt, it = _tensors(device, x_shape, idx_shape, dim, **kw)
    except RuntimeError as exc:
        pytest.skip(f"the inputs themselves cannot be built: {str(exc).splitlines()[0][:120]}")

    def make_out():
        if out_spec is None:
            return {}
        dtype, layout = out_spec
        z = torch.zeros(idx_shape, dtype=torch.int32 if dtype in _INT_DTYPES else torch.float32)
        return {"out": ttnn.from_torch(z, dtype=dtype, layout=layout, device=device)}

    if is_d7_form(xt, dim % max(len(x_shape), 1), it):
        # Known deviation: golden regression D7 pins this form's refusal; stock answers it.
        with expect_error(ValueError, "golden regression D7"):
            gen_gather(xt, dim, it, **call_kw, **make_out())
        return
    try:
        expected = _stock()(xt, dim, index=it, **call_kw, **make_out())
    except RuntimeError:
        with expect_error(RuntimeError, ""):
            gen_gather(xt, dim, it, **call_kw, **make_out())
        return
    out_kw = make_out()
    got = gen_gather(xt, dim, it, **call_kw, **out_kw)
    if out_kw:
        got = out_kw["out"]
    _compare(got, expected)


# --- 1. every call form of ttnn_unit_test_refusals.md -----------------------------------------------

_SUB_CORE_GRIDS = ttnn.CoreRangeSet(
    [
        ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
        ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
    ]
)

REFUSAL_FORMS = [
    # (x_shape, idx_shape, dim, kwargs)
    ((1, 2, 128, 1, 768), (1, 2, 8, 1, 768), 2, {}),  # rank 5
    ((4, 4), (4, 4), 1, {}),  # rank 2
    ((1, 4, 4, 2), (1, 4, 128, 2), 2, {}),  # uint16 index (rank 4, dim 2)
    ((1, 1, 2, 8, 2, 768), (1, 1, 2, 8, 2, 128), -2, {}),  # rank 6
    ((8, 8, 8, 8), (8, 8, 8, 8), -1, {"out": (ttnn.bfloat16, ttnn.TILE_LAYOUT)}),  # out=
    ((32, 64, 128), (32, 64, 128), -1, {}),  # rank 3
    ((32, 64, 128), (32, 64, 128), -1, {"sub_core_grids": _SUB_CORE_GRIDS}),
    ((3, 4, 64), (1, 3, 4, 32), -1, {"layout": ttnn.ROW_MAJOR_LAYOUT, "idx_dtype": ttnn.uint32}),  # rank mismatch
    ((1, 2, 3, 4, 64), (2, 3, 4, 64), -1, {"layout": ttnn.ROW_MAJOR_LAYOUT, "idx_dtype": ttnn.uint32}),
    ((), (1,), -1, {"layout": ttnn.ROW_MAJOR_LAYOUT, "idx_dtype": ttnn.uint32}),
    ((2,), (), -1, {"layout": ttnn.ROW_MAJOR_LAYOUT, "idx_dtype": ttnn.uint32}),
]


@pytest.mark.parametrize("x_shape, idx_shape, dim, kw", REFUSAL_FORMS, ids=[str(i) for i in range(len(REFUSAL_FORMS))])
def test_refusal_forms(device, expect_error, x_shape, idx_shape, dim, kw):
    check(device, expect_error, x_shape, idx_shape, dim, **dict(kw))


def test_refusal_form_rank1_nd_sharded(device):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))])
    spec = ttnn.NdShardSpec(
        ttnn.Shape([64]), grid, ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D
    )
    mc = ttnn.MemoryConfig(ttnn.BufferType.L1, spec)
    x = torch.arange(256, dtype=torch.float32).to(torch.bfloat16)
    idx = torch.arange(255, -1, -1, dtype=torch.int32)
    xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
    it = ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
    got = gen_gather(xt, 0, it, memory_config=ttnn.L1_MEMORY_CONFIG)
    _compare(got, _stock()(xt, 0, index=it, memory_config=ttnn.L1_MEMORY_CONFIG))


# --- 2. grid: dtypes x layouts x index dtypes x dims ------------------------------------------------

_DTYPES = [ttnn.bfloat16, ttnn.float32, ttnn.uint16, ttnn.uint32, ttnn.int32]


@pytest.fixture(params=["auto", "element_window"])
def generic_mode(request, monkeypatch):
    """The generic path's two modes: auto (slab_select where its slab fits) and forced windows."""
    import importlib

    op_module = importlib.import_module("ttnn.operations.gen_gather.gen_gather")

    monkeypatch.setattr(op_module, "GENERIC_FORCE_REGIME", None if request.param == "auto" else request.param)
    return request.param


@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("idx_dtype", [ttnn.uint16, ttnn.uint32], ids=["i16", "i32"])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=["bf16", "fp32", "u16", "u32", "i32"])
def test_grid_dtype_layout_dim(device, expect_error, generic_mode, dtype, layout, idx_dtype, dim):
    check(device, expect_error, (2, 40, 70), (2, 33, 50), dim, dtype=dtype, layout=layout, idx_dtype=idx_dtype)


# --- 3. ranks 0..6, every dim ----------------------------------------------------------------------

_RANK_CASES = [
    ((), ()),
    ((70,), (45,)),
    ((40, 70), (33, 50)),
    ((3, 40, 70), (2, 33, 50)),
    ((2, 3, 20, 70), (2, 2, 17, 64)),
    ((2, 3, 2, 20, 40), (1, 3, 2, 9, 40)),
    ((2, 2, 3, 2, 8, 40), (2, 1, 3, 2, 8, 33)),
]


def _rank_params():
    out = []
    for xs, iz in _RANK_CASES:
        for d in range(-max(len(xs), 1), max(len(xs), 1)):
            for lay in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
                out.append(
                    pytest.param(xs, iz, d, lay, id=f"r{len(xs)}-d{d}-{'tile' if lay == ttnn.TILE_LAYOUT else 'rm'}")
                )
    return out


@pytest.mark.parametrize("x_shape, idx_shape, dim, layout", _rank_params())
def test_grid_rank_dim(device, expect_error, generic_mode, x_shape, idx_shape, dim, layout):
    check(device, expect_error, x_shape, idx_shape, dim, layout=layout)


# --- 4. memory placements --------------------------------------------------------------------------


def _sharded(strategy, shard, cores, layout=ttnn.TILE_LAYOUT, buffer=ttnn.BufferType.L1):
    mc = ttnn.create_sharded_memory_config(
        shard,
        core_grid=ttnn.CoreGrid(y=cores[0], x=cores[1]),
        strategy=strategy,
        use_height_and_width_as_shard_shape=True,
    )
    if buffer == ttnn.BufferType.DRAM:
        mc = ttnn.MemoryConfig(mc.memory_layout, ttnn.BufferType.DRAM, mc.shard_spec)
    return mc


def _placements():
    L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
    hs = _sharded(ttnn.ShardStrategy.HEIGHT, (32, 128), (1, 4))
    ws = _sharded(ttnn.ShardStrategy.WIDTH, (128, 32), (1, 4))
    bs = _sharded(ttnn.ShardStrategy.BLOCK, (64, 64), (2, 2))
    hs_dram = _sharded(ttnn.ShardStrategy.HEIGHT, (32, 128), (1, 4), buffer=ttnn.BufferType.DRAM)
    return [
        ("l1_all", L1, L1, None),
        ("l1_x_dram_idx", L1, DRAM, None),
        ("dram_x_l1_out", DRAM, DRAM, L1),
        ("height_sharded", hs, hs, None),
        ("width_sharded", ws, ws, None),
        ("block_sharded", bs, bs, None),
        ("height_sharded_x_only", hs, DRAM, None),
        ("sharded_out", DRAM, DRAM, hs),
        ("dram_height_sharded", hs_dram, hs_dram, None),
    ]


@pytest.mark.parametrize("dim", [-1, 0])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("name, x_mc, idx_mc, out_mc", _placements(), ids=[p[0] for p in _placements()])
def test_grid_memory(device, expect_error, generic_mode, name, x_mc, idx_mc, out_mc, layout, dim):
    kw = {"x_mc": x_mc, "idx_mc": idx_mc, "layout": layout}
    if out_mc is not None:
        kw["memory_config"] = out_mc
    check(device, expect_error, (128, 128), (128, 128), dim, **kw)


# --- 5. optional outputs, sub_core_grids, zero volume ----------------------------------------------


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("dim", [-1, 0])
def test_out_argument(device, expect_error, layout, dim):
    check(device, expect_error, (64, 96), (40, 64), dim, layout=layout, out=(ttnn.bfloat16, layout))


@pytest.mark.parametrize("dim", [-1, 1])
def test_sub_core_grids(device, expect_error, dim):
    check(device, expect_error, (32, 8192), (32, 2048), -1, sub_core_grids=_SUB_CORE_GRIDS)
    check(device, expect_error, (16, 64, 96), (16, 40, 64), dim, sub_core_grids=_SUB_CORE_GRIDS)


@pytest.mark.parametrize(
    "x_shape, idx_shape, layout",
    [
        ((0, 64), (0, 32), ttnn.TILE_LAYOUT),
        ((4, 64), (0, 64), ttnn.TILE_LAYOUT),
        ((0, 64), (0, 32), ttnn.ROW_MAJOR_LAYOUT),
        ((4, 64), (0, 64), ttnn.ROW_MAJOR_LAYOUT),
    ],
)
def test_zero_volume(device, expect_error, x_shape, idx_shape, layout):
    check(device, expect_error, x_shape, idx_shape, -1, layout=layout, idx_dtype=ttnn.uint32)


# --- 6. forms both reject --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    ["layout_mismatch", "idx_int32", "dim_high", "dim_low", "idx_larger", "out_dtype", "out_layout", "sparse", "host"],
)
def test_rejected_forms(device, expect_error, case):
    x = ttnn.from_torch(
        torch.randn(32, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    raw = torch.randint(0, 64, (32, 32), dtype=torch.int32)
    idx = ttnn.from_torch(raw, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device)
    dim, kw = -1, {}
    if case == "layout_mismatch":
        idx = ttnn.from_torch(raw, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    elif case == "idx_int32":
        idx = ttnn.from_torch(raw, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    elif case == "dim_high":
        dim = 2
    elif case == "dim_low":
        dim = -3
    elif case == "idx_larger":
        idx = ttnn.from_torch(
            torch.zeros(64, 32, dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device
        )
    elif case == "out_dtype":
        kw["out"] = ttnn.from_torch(torch.zeros(32, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    elif case == "out_layout":
        kw["out"] = ttnn.from_torch(
            torch.zeros(32, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        )
    elif case == "sparse":
        kw["sparse_grad"] = True
    elif case == "host":
        x = ttnn.from_torch(torch.randn(32, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    with expect_error(RuntimeError, ""):
        _stock()(x, dim, index=idx, **kw)
    with expect_error(RuntimeError, ""):
        gen_gather(x, dim, idx, **kw)


def test_keyword_call_form(device):
    xt, it = _tensors(device, (32, 64), (32, 32), 1)
    _compare(
        gen_gather(input=xt, dim=1, index=it, sparse_grad=False, memory_config=None, queue_id=0),
        _stock()(input=xt, dim=1, index=it),
    )


# --- 7. sizes that move the generic plan between slab depths, chunk sizes and modes ---------------


@pytest.mark.parametrize(
    "x_shape, idx_shape, dim, layout",
    [
        ((256, 64, 64), (256, 64, 64), 0, ttnn.TILE_LAYOUT),  # 256-tile slab: single-buffered
        ((1024, 32, 32), (300, 32, 32), 0, ttnn.TILE_LAYOUT),  # slab over L1: element windows
        ((2, 4096, 300), (2, 1000, 300), 1, ttnn.ROW_MAJOR_LAYOUT),  # tall strip: chunk shrinks
        ((3, 100000), (3, 5000), -1, ttnn.ROW_MAJOR_LAYOUT),  # long row slab
        ((1, 1, 64, 40000), (1, 1, 64, 64), -1, ttnn.TILE_LAYOUT),  # fast path, regime A
    ],
    ids=["tile_dimB_big_slab", "tile_dimB_windows", "rm_dimH_tall", "rm_long_row", "tile_wide_regimeA"],
)
def test_large_forms(device, expect_error, x_shape, idx_shape, dim, layout):
    check(device, expect_error, x_shape, idx_shape, dim, layout=layout)
