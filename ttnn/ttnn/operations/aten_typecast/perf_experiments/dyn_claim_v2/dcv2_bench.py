# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""dyn_claim_v2: dynamic work claiming ported onto the op's latency_chain kernels (e61f0e968ae), as ONE program shape.

create_program_descriptor(x, out, recipe, base_frac=..., ...) always builds the same program: kernels/dcv2_*.cpp, the
op's two data CBs plus two 16 B-page control CBs, two semaphores, fixed runtime-arg counts. Only the per-core
runtime args (and so the work split) depend on the pool:

  empty pool (base_frac >= 1, or no pages left over after every core's minimum static block):
      exactly the op's work split (plan_work / range_group / core_segments / affinity_cores, unchanged), every core
      num_pools = 0 -> the kernels run the op's static code path.
  grouped regime (range_group < nb: multi-block cores, DRAM input) — dyn_claim's scheme:
      each DRAM column's pages: the cores homed on it keep a static run of s = floor(f * column_pages / members / bt)
      * bt positions (op-style bank-stagger walk), the column's remaining positions are its pool; a core claims from
      its own column's pool first, then (steal) the other column's.
  contiguous regime (range_group == nb: 1-4 tiles per core, or L1 input):
      every core keeps s = max(bt, floor(f * tiles_per_core / bt) * bt) tiles: the op's own split of the first
      num_cores * s pages (core_segments + bank stagger + affinity on those base ranges), and ONE pool holds the tail
      pages [num_cores * s, num_tiles), claimed in chunks of chunk_blocks blocks. At 1 tile per core the minimum
      static block leaves no pool: the empty-pool program.

Pool counter: the pool_sem semaphore word on one core of the pool (the central member); claims are noc_semaphore_inc
fetch-and-adds whose old value lands in the claimer's MEM_NOC_ATOMIC_RET_VAL_ADDR (Blackhole, see the reader).

Runtime-arg counts are FIXED per kernel (reader 13 + POOL_WORDS * MAX_POOLS, writer 10, compute 3): generic_op's
program cache keys on the arg COUNT, not values, so a static-only call and a dynamic call share one cached program and
a cache hit rewrites the args in place (a count mismatch overflowed the cached slot and hung the device in dyn_claim).
"""

from __future__ import annotations

import os
from pathlib import Path

import ttnn

from ttnn.operations.aten_typecast import aten_typecast_program_descriptor as op_pd

KDIR = Path(__file__).parent / "kernels"
CB_CTRL_C = 2  # reader -> compute: blocks per claimed chunk
CB_CTRL_W = 3  # reader -> writer: {page, run_pos, count} per dynamic block
CTRL_PAGE = 16
CTRL_DEPTH = 16
POOL_SEM_ID = 0  # chunk counter (used on each pool's counter core)
WRITTEN_SEM_ID = 1  # core-local: blocks written (writer -> reader claim throttle)
MAX_POOLS = 2  # own DRAM column + one steal pool (BH p150b: two DRAM columns)
POOL_WORDS = 6

# dyn_claim's knobs: static share, chunk (blocks), steal, claim throttle (unwritten blocks); contiguous_pool engages
# the pool in the contiguous regime too ("dyn" in test_dcv2_perf: everywhere)
DEFAULT_KNOBS = dict(base_frac=0.6, chunk_blocks=1, steal=True, max_pending=3, contiguous_pool=True)
# the recommendation: the same kernels everywhere, pool only in the grouped regime (the contiguous regime measured
# +7..+39% with a pool: results/summary_dom3b.txt), i.e. the contiguous regime runs the empty pool = the op's split
RECOMMENDED_KNOBS = {**DEFAULT_KNOBS, "contiguous_pool": False}


def _plan(x, out):
    """Everything the op's descriptor derives for this call (op functions, unchanged)."""
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    num_tiles = x.buffer_num_pages()
    plan = op_pd.plan_work(num_tiles, grid.x * grid.y)
    anchors = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    nb = len(anchors)
    group = op_pd.range_group(
        op_pd.RANGE_ORDER,
        tuple(a.x for a in anchors),
        num_tiles,
        plan["tiles_per_core"],
        x.memory_config().buffer_type == ttnn.BufferType.DRAM,
    )
    in_page, out_page = x.buffer_page_size(), out.buffer_page_size()
    anchor_xy = tuple((a.x, a.y) for a in anchors)

    def place(segments, tiles_per_core):
        return op_pd.affinity_cores(
            tuple(ppb for _, ppb in segments),
            grid.x,
            grid.y,
            anchor_xy,
            anchor_xy,
            in_page,
            out_page,
            op_pd.BANK_AFFINITY and tiles_per_core >= op_pd.BANK_AFFINITY_MIN_TILES,
            op_pd.AFFINITY_ROWS and group < nb,
        )

    segments = op_pd.core_segments(num_tiles, plan["tiles_per_core"], plan["num_cores"], nb, group)
    placed = place(segments, plan["tiles_per_core"])
    return dict(
        plan=plan, nb=nb, group=group, segments=segments, placed=placed, grid=grid, num_tiles=num_tiles, place=place
    )


def group_counts(num_tiles, nb, group):
    base, rem = divmod(num_tiles, nb)
    return [sum(base + (1 if b < rem else 0) for b in range(g * group, (g + 1) * group)) for g in range(nb // group)]


def page_of(g, q, nb, group):
    return (q // group) * nb + g * group + q % group


def _base_walk(g, j, n, k_in_group, nb, group):
    """Static run [j, j + n) of group g (n >= 1), rotated by the op's bank-stagger offset (walk words, 6)."""
    off = op_pd.walk_offset(k_in_group, n, n, group)
    return (page_of(g, j + off, nb, group), n - off, (j + off) % group, page_of(g, j, nb, group), off, j % group)


def layout(x, out, *, base_frac, chunk_blocks=1, steal=True, contiguous_pool=True, **_):
    """Per-core assignment [{core, walk, base_blocks, pools}] and the pool table (pure host math; coverage_check
    simulates the kernels' walks over it)."""
    p = _plan(x, out)
    nb, group, plan = p["nb"], p["group"], p["plan"]
    bt, tpc, num_cores, num_tiles = plan["block_tiles"], plan["tiles_per_core"], plan["num_cores"], p["num_tiles"]

    def op_layout():
        per_core = []
        for core, (walk, _) in zip(p["placed"], p["segments"]):
            per_core.append(dict(core=core, walk=walk, base_blocks=op_pd._div_up(walk[1] + walk[4], bt), pools=[]))
        return p, per_core, [], "empty"

    if base_frac >= 1.0:
        return op_layout()

    if group < nb:
        # grouped regime: dyn_claim's per-DRAM-column pools
        ng = nb // group
        counts = group_counts(num_tiles, nb, group)
        homes = []
        for _, ppb in p["segments"]:
            per_g = [sum(ppb[g * group : (g + 1) * group]) for g in range(ng)]
            homes.append(max(range(ng), key=lambda g: per_g[g]))
        members = [[k for k in range(num_cores) if homes[k] == g] for g in range(ng)]
        pools = []
        for g in range(ng):
            kg = len(members[g])
            s = max(bt, int(base_frac * counts[g] / kg) // bt * bt) if kg else 0
            assert kg * s <= counts[g], "static bases exceed the column"
            ctr = p["placed"][members[g][kg // 2]] if kg else p["placed"][0]
            pools.append(dict(g=g, start=kg * s, end=counts[g], chunk=chunk_blocks * bt, ctr=ctr, s=s))
        if all(q["start"] >= q["end"] for q in pools):
            return op_layout()
        per_core = [None] * num_cores
        for g in range(ng):
            s = pools[g]["s"]
            own = [pools[g]] + ([pools[h] for h in range(ng) if h != g] if steal else [])
            own = [q for q in own if q["start"] < q["end"]]
            for i, k in enumerate(members[g]):
                per_core[k] = dict(
                    core=p["placed"][k], walk=_base_walk(g, i * s, s, i, nb, group), base_blocks=s // bt, pools=own
                )
        return p, per_core, pools, "grouped"

    # contiguous regime: the op's split of the first num_cores * s pages, one pool over the tail pages
    if not contiguous_pool:
        return op_layout()
    s = max(bt, int(base_frac * tpc) // bt * bt)
    if num_cores * s >= num_tiles:
        return op_layout()
    base_segments = op_pd.core_segments(num_cores * s, s, num_cores, nb, nb)
    placed = p["place"](base_segments, s)
    ctr = placed[num_cores // 2]
    pool = dict(g=0, start=num_cores * s, end=num_tiles, chunk=chunk_blocks * bt, ctr=ctr, s=s)
    per_core = [
        dict(core=core, walk=walk, base_blocks=op_pd._div_up(walk[1] + walk[4], bt), pools=[pool])
        for core, (walk, _) in zip(placed, base_segments)
    ]
    return p, per_core, [pool], "contiguous"


def create_program_descriptor(x, out, recipe, **knobs) -> ttnn.ProgramDescriptor:
    knobs = {**DEFAULT_KNOBS, **knobs}
    device = x.device()
    p, per_core, pools, _ = layout(x, out, **knobs)
    plan, nb, group = p["plan"], p["nb"], p["group"]
    bt, cb_depth, read_depth = plan["block_tiles"], plan["cb_depth_blocks"], plan["read_depth"]
    num_cores = plan["num_cores"]
    core_set = ttnn.num_cores_to_corerangeset(num_cores, p["grid"], True)
    assert core_set.num_cores() == num_cores
    in_page, out_page = x.buffer_page_size(), out.buffer_page_size()

    cbs = [
        ttnn.CBDescriptor(
            total_size=cb_depth * bt * in_page,
            core_ranges=core_set,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=op_pd.CB_INPUT_TILES, data_format=x.dtype, page_size=in_page)
            ],
        ),
        ttnn.CBDescriptor(
            total_size=cb_depth * bt * out_page,
            core_ranges=core_set,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=op_pd.CB_OUTPUT_TILES, data_format=out.dtype, page_size=out_page)
            ],
        ),
    ]
    for idx in (CB_CTRL_C, CB_CTRL_W):
        cbs.append(
            ttnn.CBDescriptor(
                total_size=CTRL_DEPTH * CTRL_PAGE,
                core_ranges=core_set,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.uint32, page_size=CTRL_PAGE)
                ],
            )
        )

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    x_addr, out_addr = x.buffer_address(), out.buffer_address()
    seen = set()
    for c in per_core:
        cx, cy = c["core"]
        seen.add((cx, cy))
        assert c["base_blocks"] >= 1 and c["walk"][1] >= 1, "every core's static base owns >= 1 page"
        pool_words = []
        for q in c["pools"]:
            v = device.worker_core_from_logical_core(ttnn.CoreCoord(*q["ctr"]))
            pool_words += [v.x, v.y, q["g"], q["start"], q["end"], q["chunk"]]
        assert len(c["pools"]) <= MAX_POOLS
        pool_words += [0] * (POOL_WORDS * MAX_POOLS - len(pool_words))  # fixed RT-arg count (see module doc)
        has_pools = 1 if c["pools"] else 0
        reader_rt[cx][cy] = [
            x_addr,
            c["base_blocks"],
            bt,
            cb_depth,
            read_depth,
            *c["walk"],
            knobs["max_pending"],
            len(c["pools"]),
            *pool_words,
        ]
        writer_rt[cx][cy] = [out_addr, c["base_blocks"], bt, *c["walk"], has_pools]
        compute_rt[cx][cy] = [c["base_blocks"], bt, has_pools]
    assert len(seen) == num_cores == len(per_core)

    walk_ct = op_pd.walk_ct_args(nb, group)
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "dcv2_reader.cpp"),
        core_ranges=core_set,
        compile_time_args=[op_pd.CB_INPUT_TILES, in_page, CB_CTRL_W, CB_CTRL_C, POOL_SEM_ID, WRITTEN_SEM_ID]
        + list(ttnn.TensorAccessorArgs(x).get_compile_time_args()),
        named_compile_time_args=walk_ct + [("ctrl_depth", CTRL_DEPTH)],
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "dcv2_writer.cpp"),
        core_ranges=core_set,
        compile_time_args=[op_pd.CB_OUTPUT_TILES, out_page, CB_CTRL_W, WRITTEN_SEM_ID]
        + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
        named_compile_time_args=walk_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    if x.dtype in (ttnn.float32, ttnn.int32):
        modes = [ttnn.UnpackToDestMode.Default] * op_pd.NUM_CIRCULAR_BUFFERS
        modes[op_pd.CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "dcv2_compute.cpp"),
        core_ranges=core_set,
        compile_time_args=[op_pd.CB_INPUT_TILES, op_pd.CB_OUTPUT_TILES, recipe, CB_CTRL_C],
        named_compile_time_args=op_pd._recipe_named_ct_args(),
        runtime_args=compute_rt,
        config=cfg,
    )
    # diagnostic only: extra reader defines from the environment (e.g. DCV2_NO_RET_SENTINEL, test_dcv2_stress)
    extra = [d for d in os.environ.get("DCV2_READER_DEFINES", "").split(",") if d]
    if extra:
        reader.defines = [(d, "1") for d in extra]
    sems = [
        ttnn.SemaphoreDescriptor(id=POOL_SEM_ID, core_ranges=core_set, initial_value=0),
        ttnn.SemaphoreDescriptor(id=WRITTEN_SEM_ID, core_ranges=core_set, initial_value=0),
    ]
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)


def coverage_check(p, per_core, pools):
    """Host check: base walks + pool positions visit every page exactly once (simulates the kernels' walks)."""
    nb, group = p["nb"], p["group"]
    skip = nb - group
    seen = [0] * p["num_tiles"]

    def run(page, run_pos, n):
        for _ in range(n):
            seen[page] += 1
            page += 1
            if skip:
                run_pos += 1
                if run_pos == group:
                    run_pos = 0
                    page += skip

    for c in per_core:
        w = c["walk"]
        run(w[0], w[2], w[1])
        run(w[3], w[5], w[4])
    for q in pools:
        for pos in range(q["start"], q["end"]):
            seen[page_of(q["g"], pos, nb, group)] += 1
    bad = [i for i, s in enumerate(seen) if s != 1]
    assert not bad, f"coverage: {len(bad)} pages not visited exactly once, e.g. {bad[:8]}"
