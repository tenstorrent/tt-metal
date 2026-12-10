# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf experiment: gen_repeat page_replicate, shard-stationary split that writes straight from the resident x shard.

Isolated descriptor (the op is untouched). Eligible calls: height-sharded L1 x whose shard spans the full width
(pages of a shard are a contiguous page run), <= STATIONARY_MAX_SHARDS shards, page_replicate regime (TILE whose
repeated dims keep whole tiles, or ROW_MAJOR), out INTERLEAVED (L1 or DRAM). ROW_MAJOR reps[-1] > 1 is handled by
writing the stick reps[-1] times at its offsets when the stick keeps the out's NoC alignment; otherwise refused.

Knobs:
  mode   0: TensorAccessor::get_noc_addr + noc_async_write; 1: incremental bank walk + noc_async_write;
         2: bank walk + raw command-buffer issue (state set once).
  riscs  1: BRISC alone; 2: NCRISC + BRISC, each one half of the core's units.
"""

from __future__ import annotations

from pathlib import Path

import ttnn
from ttnn.operations.gen_repeat import gen_repeat_program_descriptor as gd

HYBRID_DRAM_SECOND_SHARE = 0.2
# ... only for writes of at least this many bytes (bandwidth-bound); smaller writes are issue-bound and take the L1-out
# plan (measured: 512 B sticks r19 9.74 us both-on-NoC1 vs 14.81 us at 80/20; 2 KB tiles r14 6.69 us at 80/20 vs 9.25 us).
HYBRID_DRAM_SPLIT_MIN_BYTES = 1024
KERNEL = Path(__file__).parent / "kernels" / "stationary_direct_writer.cpp"


def _noc_alignment(tensor):
    if tensor.memory_config().buffer_type == ttnn.BufferType.DRAM:
        return int(ttnn.get_dram_alignment())
    return int(ttnn.get_l1_alignment())


def primary_noc(cores):
    """NoC1 when the cores sit on one row (NoC1 leaves each core along its own column first), NoC0 when they sit on
    one column; NoC1 otherwise (a 2-D shard grid: untested)."""
    cs = ttnn.corerange_to_cores(cores, row_wise=True)
    if len({c.x for c in cs}) == 1 and len(cs) > 1:
        return ttnn.NOC.NOC_0
    return ttnn.NOC.NOC_1


def build(input_tensor, output_tensor, in_shape, reps, mode=2, riscs="h", ncrisc_share=None, noc=1):
    in_shape = [int(d) for d in in_shape]
    reps = [int(r) for r in reps]
    assert gd._select_regime_for(input_tensor, in_shape, reps) == gd.REGIME_PAGES, "not page_replicate"
    assert not output_tensor.is_sharded(), "direct stationary writer: interleaved out only"
    out_dram = output_tensor.memory_config().buffer_type == ttnn.BufferType.DRAM

    x_page_size = int(input_tensor.buffer_aligned_page_size())
    out_page_size = int(output_tensor.buffer_aligned_page_size())
    if input_tensor.layout == ttnn.TILE_LAYOUT:
        tile_h, tile_w = (int(v) for v in input_tensor.tile.tile_shape)
        outer, outer_reps, H, W, r_h, r_w = gd._hw(in_shape, reps)
        page_dims = outer + [gd._div_up(H, tile_h), gd._div_up(W, tile_w)]
        page_reps = outer_reps + [r_h, r_w]
        stick_bytes, write_reps = x_page_size, 1
    else:
        page_dims = in_shape[:-1]
        page_reps = reps[:-1]
        write_reps = reps[-1]
        stick_bytes = in_shape[-1] * int(input_tensor.element_size())
        if write_reps > 1 and stick_bytes % _noc_alignment(output_tensor) != 0:
            raise ValueError("ROW_MAJOR reps[-1] > 1 with a stick that breaks the out NoC alignment")
    dims = gd.merge_page_dims(page_dims, page_reps)
    num_x_pages = gd._prod(d for d, _ in dims)
    rep_total = gd._prod(r for _, r in dims)

    saved = gd.STATIONARY_MIN_RM_BYTES  # the eligibility threshold is the routing's business, not this writer's
    gd.STATIONARY_MIN_RM_BYTES = 0
    try:
        split = gd._shard_stationary_split(input_tensor, num_x_pages, rep_total)
    finally:
        gd.STATIONARY_MIN_RM_BYTES = saved
    assert split is not None, "x is not a stationary-eligible height-sharded L1 tensor"
    num_cores, all_cores, ranges = split
    x_addr = int(input_tensor.buffer_address())

    out_dims = [d * r for d, r in dims]
    strides = [gd._prod(out_dims[k + 1 :]) for k in range(len(out_dims))]
    dim_args = []
    for (d, r), s in zip(dims, strides):
        dim_args.extend([d, r, s, d * s])
    common = [int(output_tensor.buffer_address()), rep_total] + dim_args

    ct = [x_page_size, out_page_size, stick_bytes, write_reps, len(dims), int(mode), int(out_dram)]
    ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    # NoC plan: [(processor, noc, share of the core's units)], dynamic NoC mode when both RISCs share one NoC.
    B, N = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
    N0, N1 = ttnn.NOC.NOC_0, ttnn.NOC.NOC_1
    if riscs == "n":  # diagnostic: NCRISC alone on NoC0
        plan, dynamic = [(N, N0, 1.0)], False
    elif riscs == 1:  # BRISC alone on NoC1
        plan, dynamic = [(B, N1, 1.0)], False
    elif riscs == 2:  # dedicated: BRISC NoC1, NCRISC NoC0
        s = 0.5 if ncrisc_share is None else ncrisc_share
        plan, dynamic = [(B, N1, 1.0 - s), (N, N0, s)], False
    elif riscs == "d":  # both RISCs on one NoC (dynamic NoC mode)
        s = 0.5 if ncrisc_share is None else ncrisc_share
        n = N1 if noc == 1 else N0
        plan, dynamic = [(B, n, 1.0 - s), (N, n, s)], True
    elif riscs == "h":
        # The recommended plan. Every shard core's traffic should leave on the NoC whose FIRST routing leg is
        # orthogonal to the line the shard cores sit on (NoC1 for a row of cores, NoC0 for a column): the other NoC
        # funnels every core's writes through the shared links of that line (~3.5x slower for >= 1 KB pages).
        # L1 out (and DRAM out of small writes): both RISCs on that primary NoC (dynamic NoC mode), halves. DRAM out of
        # >= 1 KB writes: the primary NoC alone saturates its DRAM-side links, so the second RISC takes
        # HYBRID_DRAM_SECOND_SHARE of the units on the other NoC.
        primary = primary_noc(all_cores)
        other = N0 if primary == N1 else N1
        if out_dram and stick_bytes >= HYBRID_DRAM_SPLIT_MIN_BYTES:
            s = HYBRID_DRAM_SECOND_SHARE if ncrisc_share is None else ncrisc_share
            plan, dynamic = [(B, primary, 1.0 - s), (N, other, s)], False
        else:
            s = 0.5 if ncrisc_share is None else ncrisc_share
            plan, dynamic = [(B, primary, 1.0 - s), (N, primary, s)], True
    else:
        raise ValueError(f"riscs={riscs!r}")

    parts = [ttnn.RuntimeArgs() for _ in plan]
    for core, unit_first, unit_count in ranges:
        shard_page_first = unit_first // rep_total  # a shard core's range starts at its shard's first page
        uf = unit_first
        left = unit_count
        for p, (_, _, share) in enumerate(plan):
            uc = left if p == len(plan) - 1 else min(left, int(round(unit_count * share)))
            src = x_addr + (uf // rep_total - shard_page_first) * x_page_size
            parts[p][core.x][core.y] = [uf, uc, src]
            uf += uc
            left -= uc

    mode_noc = ttnn.NOC_MODE.DM_DYNAMIC_NOC if dynamic else ttnn.NOC_MODE.DM_DEDICATED_NOC
    configs = [ttnn.DataMovementConfigDescriptor(processor=proc, noc=n, noc_mode=mode_noc) for proc, n, _ in plan]
    riscs = len(plan)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL),
            core_ranges=all_cores,
            compile_time_args=ct,
            runtime_args=parts[p],
            common_runtime_args=common,
            config=configs[p],
        )
        for p in range(riscs)
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[])


def run(input_tensor, reps, memory_config, mode=2, riscs="h", ncrisc_share=None, noc=1):
    shape = [int(d) for d in input_tensor.shape]
    reps = [int(r) for r in reps]
    out_shape = [d * r for d, r in zip(shape, reps)]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), input_tensor.dtype, input_tensor.layout, input_tensor.device(), memory_config
    )
    desc = build(input_tensor, out, shape, reps, mode=mode, riscs=riscs, ncrisc_share=ncrisc_share, noc=noc)
    return ttnn.generic_op([input_tensor, out], desc)
