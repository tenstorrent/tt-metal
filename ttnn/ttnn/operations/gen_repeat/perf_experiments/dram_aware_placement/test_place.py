"""dram_aware_placement bench (perf round r02): gen_repeat page_replicate with the worker core of each unit chosen
by a NoC hop model of the DRAM banks, host side only (the op's kernels are unchanged).

Env:
  PLACE_CASES   one case id: r<i> of generated/meta/gen_repeat/bench/bench_cases.py, or d<i> (extra cases below)
  PLACE         base (op's row-wise split) | row:<ly> (one-unit-per-core units laid along logical row ly) |
                col:<lx> (units stacked down logical column lx) | opt (hop-model greedy, see _opt)
  READER_NOC / WRITER_NOC   0 or 1: override the NoC of the page reader (default NoC1) / writer (default NoC0)
Output: BENCH_PLACE lines (cores, model cost) and the bench's BENCH_ lines; read the CSV with bench_median.py.

Hop model (Blackhole, 17x12 NoC torus, unidirectional dimension-ordered routing per NoC): a read round trip
(request + response on one NoC) or a write + its ack covers exactly one full lap of x (17 hops) when the
endpoints differ in x and one full lap of y (12 hops) when they differ in y. No Tensix core shares a column
with a DRAM endpoint (DRAM at physical x 0 and 9), so the x lap is fixed and the only lever is putting the
core in the PHYSICAL ROW of the DRAM endpoint that serves its bank on the NoC in use (saves 12 hops per round
trip). Endpoint rows below come from blackhole_140_arch.yaml dram_views worker_endpoint, confirmed by
device.dram_core_from_logical_core (translated y 12 + 3*(bank%4) + port) on this chip.
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import statistics
import sys
import zlib
from pathlib import Path

import pytest
import importlib as _importlib_torch

torch = _importlib_torch.import_module("torch")  # experiment bench: no global torch import under ttnn/
import ttnn

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "generated/meta/gen_repeat/bench"))
os.environ["BENCH_CASES"] = "r0"  # the campaign bench validates this at import; this file reads PLACE_CASES
import bench_cases as BC  # noqa: E402  (the campaign bench: same cases, same launch loop)

# DRAM bank -> physical row of its NoC endpoint, per NoC (ports of dram[] in the soc descriptor).
DRAM_PORTS = {
    0: [(0, 0), (0, 1), (0, 11)],
    1: [(0, 2), (0, 10), (0, 3)],
    2: [(0, 9), (0, 4), (0, 8)],
    3: [(0, 5), (0, 7), (0, 6)],
    4: [(9, 0), (9, 1), (9, 11)],
    5: [(9, 2), (9, 10), (9, 3)],
    6: [(9, 9), (9, 4), (9, 8)],
    7: [(9, 5), (9, 7), (9, 6)],
}
WORKER_ENDPOINT = {0: (2, 1), 1: (0, 1), 2: (0, 1), 3: (0, 1), 4: (2, 1), 5: (2, 1), 6: (2, 1), 7: (2, 1)}
NB = 8
NX, NY = 17, 12


def endpoint(bank, noc):
    return DRAM_PORTS[bank][WORKER_ENDPOINT[bank][noc]]


def round_trip_hops(core_xy, dst_xy):
    (cx, cy), (dx, dy) = core_xy, dst_xy
    return (NX if cx != dx else 0) + (NY if cy != dy else 0)


EXTRA = {
    # d0: 4 RM pages of 4 KB, H x3 -> 12 units; d1: 16 x tiles, H x3 -> 48 units; d2: 32 x tiles, H x3 -> 96 units
    "d0": (
        [1, 1, 4, 2048],
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        None,
        None,
        {"repeat_dims": ttnn.Shape([1, 1, 3, 1])},
    ),
    "d1": ([1, 1, 32, 512], ttnn.bfloat16, ttnn.TILE_LAYOUT, None, None, {"repeat_dims": ttnn.Shape([1, 1, 3, 1])}),
    "d2": ([1, 1, 32, 1024], ttnn.bfloat16, ttnn.TILE_LAYOUT, None, None, {"repeat_dims": ttnn.Shape([1, 1, 3, 1])}),
    "d3": ([1, 1, 64, 64], ttnn.float32, ttnn.TILE_LAYOUT, None, None, {"repeat_dims": ttnn.Shape([1, 2, 1, 1])}),
}


def _unit_pages(dims, units, rep_total):
    """(x page, out page) of every unit u = i * R + j, the writer's mapping."""
    out_dims = [d * r for d, r in dims]
    strides = [BC_prod(out_dims[k + 1 :]) for k in range(len(out_dims))]
    res = []
    for u in range(units):
        i, j = divmod(u, rep_total)
        # decompose i over D_k, j over R_k (row-major)
        page = 0
        ii, jj = i, j
        for k in range(len(dims) - 1, -1, -1):
            d, r = dims[k]
            ik, ii = ii % d, ii // d
            jk, jj = jj % r, jj // r
            page += (ik + jk * d) * strides[k]
        res.append((i, page))
    return res


def BC_prod(v):
    out = 1
    for a in v:
        out *= int(a)
    return out


STATE = {"applies": False}


def _install(device, desc_mod):
    place = os.environ.get("PLACE", "base")
    rnoc = int(os.environ.get("READER_NOC", "1"))
    wnoc = int(os.environ.get("WRITER_NOC", "0"))
    grid = device.compute_with_storage_grid_size()
    phys = {}
    for lx in range(grid.x):
        for ly in range(grid.y):
            v = device.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))
            phys[(lx, ly)] = (int(v.x), int(v.y))  # x virtual (column lap is fixed anyway), y physical

    orig_make = desc_mod._make_page_plan
    orig_build = desc_mod._build_page_descriptor

    def cost(core, xpage, opage):
        p = phys[core]
        return round_trip_hops(p, endpoint(xpage % NB, rnoc)) + round_trip_hops(p, endpoint(opage % NB, wnoc))

    def make(input_tensor, output_tensor, in_shape, reps):
        plan = orig_make(input_tensor, output_tensor, in_shape, reps)
        n = len(plan.core_ranges)
        one_each = all(r[2] == 1 for r in plan.core_ranges)
        pages = _unit_pages(plan.dims, plan.units, plan.rep_total)
        dram_il = all(
            not t.is_sharded() and t.memory_config().buffer_type == ttnn.BufferType.DRAM
            for t in (input_tensor, output_tensor)
        )
        # The rule: one unit per core (placement freedom) and interleaved DRAM in and out (the bank table is DRAM's).
        # Outside it the op's split AND the op's NoCs stay (reader+writer on NoC0 on a busy grid measured
        # r20 45.6 -> 82.6 us).
        applies = place != "base" and one_each and dram_il
        STATE["applies"] = applies or place == "base"  # base honours READER_NOC/WRITER_NOC for the NoC-only control
        if not applies:
            cores = [(c.x, c.y) for c, *_ in plan.core_ranges]
        elif place.startswith("row:"):
            ly = int(place[4:])
            cores = [(k % grid.x, (ly + k // grid.x) % grid.y) for k in range(n)]
        elif place.startswith("col:"):
            lx = int(place[4:])
            cores = [((lx + k // grid.y) % grid.x, k % grid.y) for k in range(n)]
        elif place in ("opt", "worst") or place.startswith("optrot"):
            # Greedy, hardest units first: each unit takes the free core of least model cost, ties broken by
            # least used column, then least used row (spread the links: a column stack measured +10% on r25), then row-wise order.
            free = [(lx, ly) for ly in range(grid.y) for lx in range(grid.x)]
            row_use, col_use = {}, {}
            cores = [None] * n
            sign = -1 if place == "worst" else 1  # worst: the same greedy maximizing the model cost (control)
            order = sorted(range(n), key=lambda u: -min(sign * cost(c, *pages[u]) for c in free))
            for u in order:
                best = min(
                    free,
                    key=lambda c: (sign * cost(c, *pages[u]), col_use.get(c[0], 0), row_use.get(c[1], 0), c[1], c[0]),
                )
                cores[u] = best
                free.remove(best)
                row_use[best[1]] = row_use.get(best[1], 0) + 1
                col_use[best[0]] = col_use.get(best[0], 0) + 1
            if place.startswith("optrot"):  # control: opt's core set, units rotated by k (model-blind assignment)
                k = int(place[6:] or 1)
                cores = cores[k:] + cores[:k]
        else:
            raise ValueError(place)
        costs = [cost(c, *pages[k]) for k, c in enumerate(cores)] if one_each else []
        print(
            f"\nBENCH_PLACE place={place} rnoc={rnoc} wnoc={wnoc} units={plan.units} cores={cores} "
            f"phys={[phys[c] for c in cores]} cost_max={max(costs) if costs else None} "
            f"cost_sum={sum(costs) if costs else None} pages={pages[:8]}",
            flush=True,
        )
        new_ranges = tuple((ttnn.CoreCoord(*cores[k]),) + tuple(r[1:]) for k, r in enumerate(plan.core_ranges))
        used = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
        return dataclasses.replace(plan, core_ranges=new_ranges, all_cores=used)

    def build(plan, input_tensor, output_tensor):
        desc = orig_build(plan, input_tensor, output_tensor)
        nocs = [ttnn.NOC.NOC_0, ttnn.NOC.NOC_1]
        if STATE["applies"] and (rnoc, wnoc) != (
            1,
            0,
        ):  # the op's own configs otherwise (reader RISCV_1 on NoC1, writer RISCV_0 on NoC0)
            P = ttnn.DataMovementProcessor
            desc.kernels[0].config = ttnn.DataMovementConfigDescriptor(processor=P.RISCV_1, noc=nocs[rnoc])
            desc.kernels[1].config = ttnn.DataMovementConfigDescriptor(processor=P.RISCV_0, noc=nocs[wnoc])
        return desc

    desc_mod._make_page_plan = make
    desc_mod._build_page_descriptor = build
    desc_mod._BUILDERS[desc_mod.REGIME_PAGES] = build


def _rows(case_id):
    if case_id in EXTRA:
        return EXTRA[case_id]
    return BC.DIRECT_ROWS[BC.DIRECT_CASE_IDS.index(case_id)]


def _sel():
    wanted = [c.strip() for c in os.environ.get("PLACE_CASES", "").split(",") if c.strip()]
    return [pytest.param(c, id=c) for c in wanted] or [pytest.param("none", marks=pytest.mark.skip)]


@pytest.mark.use_module_device
@pytest.mark.parametrize("case_id", _sel())
def test_place(case_id, device):
    from tracy import signpost

    shape, dtype, layout, placement, tile, kwargs = _rows(case_id)
    torch.manual_seed(zlib.crc32(case_id.encode()) & 0x7FFFFFFF)
    x = torch.rand(shape, dtype=torch.bfloat16)
    upload = {"dtype": dtype, "layout": layout, "device": device}
    if placement is not None:
        upload["memory_config"] = placement
    if tile is not None:
        upload["tile"] = tile
    xt = ttnn.from_torch(x, **upload)
    desc_mod = importlib.import_module("ttnn.operations.gen_repeat.gen_repeat_program_descriptor")
    _install(device, desc_mod)
    op = importlib.import_module("ttnn.operations.gen_repeat").gen_repeat
    tag = f"{case_id}_gen"
    first, _, _ = BC._launch(lambda: op(xt, **kwargs), device)
    signpost(f"BENCH_BEGIN_{tag}")
    for _ in range(2, BC.LAUNCHES + 1):
        result, _, _ = BC._launch(lambda: op(xt, **kwargs), device)
        BC._release(result, [xt, first])
    signpost(f"BENCH_END_{tag}")
    expected = x.repeat(*list(kwargs["repeat_dims"])).to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
    got = ttnn.to_torch(first)
    assert list(got.shape) == list(expected.shape)
    assert torch.equal(got.to(expected.dtype), expected), "output differs from torch x.repeat"
    print(f"BENCH_OK case={case_id} bit-exact", flush=True)
