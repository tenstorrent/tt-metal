"""spread_read_coalesce bake-off: the page_replicate spread split (110 cores, SHARD_STATIONARY off) of gen_repeat,
rebuilt here with a copy of its reader (kernels/page_reader.cpp: the op's reader + a `coalesce` option) and its writer
(kernels/page_writer.cpp, verbatim). The work split and every block extent come from the op's own planner
(_make_page_plan, read-only import), so the baseline IS the op's spread path; only the variant knobs differ.

Variants (BENCH_VARIANT, comma list; each runs in its own signpost window):
  base       op as is: reader NCRISC on NoC0 (ReaderConfigDescriptor), writer BRISC on NoC1, one read per page
  coal       + one read per bank-contiguous run of a block's pages
  swap       reader on NoC1, writer on NoC0 (NoC1 read responses leave a row-0 shard core northwards down its own
             column, instead of eastwards along row 0 shared by every shard)
  swapcoal   swap + coal
  split      even cores as base, odd cores swapped (each NoC carries half the reads)
  splitcoal  split + coal

Run (profiled; median per window via generated/meta/gen_repeat/bench/bench_median.py <csv>):
  BENCH_CASES=r2 BENCH_VARIANT=base,swap scripts/run_safe_pytest.sh --profile --no-py-zones \
      ttnn/ttnn/operations/gen_repeat/perf_experiments/spread_read_coalesce/test_spread_read.py
"""

from __future__ import annotations

import os
import zlib

import pytest
import importlib as _importlib

torch = _importlib.import_module("torch")  # experiment bench: no global torch import under ttnn/
import ttnn

import ttnn.operations.gen_repeat.gen_repeat_program_descriptor as gdesc
from pathlib import Path

KDIR = Path(__file__).parent / "kernels"
LAUNCHES = 12


def _hs(shape, x):
    return ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=ttnn.CoreGrid(x=x, y=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=False,
    )


def _cases():
    rm, tl, f32, bf = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, ttnn.float32, ttnn.bfloat16
    L1, DR = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
    big = [1, 1, 1024, 256]
    return {
        "r2": ([1, 2, 256, 128], f32, rm, _hs((1, 2, 256, 128), 8), [2, 1, 1, 1], L1),
        "r3": ([1, 2, 256, 128], bf, rm, _hs((1, 2, 256, 128), 8), [2, 1, 1, 1], L1),
        "r12": ([1, 2, 2, 131072], bf, rm, DR, [1, 1, 1, 3], DR),
        "r14": (big, bf, tl, _hs(tuple(big), 8), [4, 1, 1, 1], DR),
        # extra domain cells (all > 32 tiles of data)
        "r16": (big, f32, rm, _hs(tuple(big), 8), [2, 1, 1, 1], L1),  # 1 MB fp32 RM HS8, 2048 pages
        "r17": (big, f32, tl, _hs(tuple(big), 8), [4, 1, 1, 1], DR),  # fp32 TILE HS8 -> DRAM
        "i3": ([1, 2, 256, 128], bf, rm, L1, [2, 1, 1, 1], L1),  # interleaved L1 x: no unit-stride runs
    }


CASES = _cases()
VARIANTS = ("base", "coal", "swap", "swapcoal", "split", "splitcoal", "col", "colcoal", "colswap", "colswapcoal")


def _col_major(plan, device):
    """The plan's per-core unit ranges, in the same order, laid on the grid column-major (x outer... y inner): a
    run of consecutive x pages (one shard) lands in one grid column, so NoC0 read responses from a row-0 shard core
    travel south down (about) their own column instead of east along row 0."""
    grid = device.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(cx, cy) for cx in range(grid.x) for cy in range(grid.y)]
    return tuple((cores[i],) + tuple(r[1:]) for i, r in enumerate(plan.core_ranges))


def _cfg(processor, noc):
    return ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc)


def build(plan, x, out, variant):
    coalesce = int(variant.endswith("coal"))
    core_ranges = _col_major(plan, x.device()) if variant.startswith("col") else plan.core_ranges
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(c[0], c[0]) for c in core_ranges])
    cb = ttnn.CBDescriptor(
        total_size=plan.buffer_depth * plan.block_pages * plan.slot_bytes,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=out.dtype, page_size=plan.slot_bytes)],
    )
    reader_ct = [
        0,
        plan.block_pages,
        plan.x_page_size,
        plan.x_page_bytes,
        plan.slot_bytes,
        plan.rep_w // plan.write_reps,
        plan.widen_by_noc,
        plan.x_row_pages,
        plan.x_seg_bytes,
        plan.x_seg_stride,
        plan.out_row_pages,
        plan.out_seg_bytes,
        plan.out_seg_stride,
        coalesce,
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    writer_ct = [
        0,
        plan.block_pages,
        plan.out_page_size,
        plan.out_page_bytes,
        plan.slot_bytes,
        len(plan.dims),
        plan.out_row_pages,
        plan.out_seg_bytes,
        plan.out_seg_stride,
        plan.write_reps,
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    out_dims = [d * r for d, r in plan.dims]
    strides = [gdesc._prod(out_dims[k + 1 :]) for k in range(len(out_dims))]
    dim_args = []
    for (d, r), st in zip(plan.dims, strides):
        dim_args.extend([d, r, st, d * st])
    addresses = [x.buffer_address(), out.buffer_address()]

    # core groups: (cores, reader noc, writer noc)
    N0, N1 = ttnn.NOC.NOC_0, ttnn.NOC.NOC_1
    if "swap" in variant:
        groups = [(core_ranges, N1, N0)]
    elif variant.startswith("split"):
        groups = [(core_ranges[0::2], N0, N1), (core_ranges[1::2], N1, N0)]
    else:  # base, coal, col, colcoal: the op's NoC assignment
        groups = [(core_ranges, N0, N1)]
    kernels = []
    for ranges, rnoc, wnoc in groups:
        if not ranges:
            continue
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c[0], c[0]) for c in ranges])
        rrt, wrt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for core, uf, uc, pf, pc in ranges:
            rrt[core.x][core.y] = [pf, pc]
            wrt[core.x][core.y] = [uf, uc, pc]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "page_reader.cpp"),
                core_ranges=crs,
                compile_time_args=reader_ct,
                runtime_args=rrt,
                common_runtime_args=list(addresses),
                config=_cfg(ttnn.DataMovementProcessor.RISCV_1, rnoc),
            )
        )
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "page_writer.cpp"),
                core_ranges=crs,
                compile_time_args=writer_ct,
                runtime_args=wrt,
                common_runtime_args=list(addresses) + [plan.rep_total] + dim_args,
                config=_cfg(ttnn.DataMovementProcessor.RISCV_0, wnoc),
            )
        )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb])


def _selected():
    wanted = [c.strip() for c in os.environ.get("BENCH_CASES", "r2").split(",") if c.strip()]
    vs = [v.strip() for v in os.environ.get("BENCH_VARIANT", ",".join(VARIANTS)).split(",") if v.strip()]
    return [pytest.param(c, v, id=f"{c}-{v}") for c in wanted for v in vs]


@pytest.mark.parametrize("case_id,variant", _selected())
def test_spread(case_id, variant, device):
    from tracy import signpost

    assert variant in VARIANTS, variant
    shape, dtype, layout, placement, reps, out_mc = CASES[case_id]
    torch.manual_seed(zlib.crc32(case_id.encode()) & 0x7FFFFFFF)
    x = torch.rand(shape, dtype=torch.bfloat16)
    xt = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=placement)
    out_shape = [d * r for d, r in zip(shape, reps)]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), dtype, layout, device, out_mc)

    gdesc.SHARD_STATIONARY = False  # the spread split (this process only)
    assert gdesc._select_regime_for(xt, shape, reps) == gdesc.REGIME_PAGES
    plan = gdesc._make_page_plan(xt, out, shape, reps)
    desc = build(plan, xt, out, variant)
    print(
        f"\nSPREAD case={case_id} variant={variant} cores={plan.num_cores} block={plan.block_pages} "
        f"slot={plan.slot_bytes} xpage={plan.x_page_size}/{plan.x_page_bytes} rep_w={plan.rep_w}",
        flush=True,
    )

    ttnn.generic_op([xt, out], desc)
    ttnn.synchronize_device(device)
    expected = x.repeat(*reps).to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
    got = ttnn.to_torch(out)
    assert list(got.shape) == list(expected.shape)
    assert torch.equal(got.to(expected.dtype), expected), "output differs from torch x.repeat"
    print(f"SPREAD_OK case={case_id} variant={variant} bit-exact", flush=True)

    signpost(f"BENCH_BEGIN_{case_id}_{variant}")
    for _ in range(LAUNCHES - 1):
        ttnn.generic_op([xt, out], desc)
        ttnn.synchronize_device(device)
    signpost(f"BENCH_END_{case_id}_{variant}")
    got = ttnn.to_torch(out)
    assert torch.equal(got.to(expected.dtype), expected), "output differs after the timed launches"
