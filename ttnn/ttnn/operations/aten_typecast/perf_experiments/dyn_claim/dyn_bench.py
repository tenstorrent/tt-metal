# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""dyn_claim bake-off: program descriptors for the multi-block regime's load-balancing variants.

  baseline      the op's own create_program_descriptor (static equal ranges, dram_column order, bank affinity).
  dyn           per-DRAM-column chunk pools claimed by NoC fetch-and-add (kernels/dyn_*.cpp):
                  base_frac   share of each column's pages cut statically (op-style ranges on the same cores);
                              the rest is the column's pool
                  chunk       pool chunk in blocks (one claim = chunk * block_tiles positions)
                  steal       after its own column's pool, a core claims from the other column's pool
  static_w      static unequal ranges: core k's tile count proportional to a per-core rate (weights by core, e.g.
                measured 1 / end time of a baseline run), same dyn kernels with no pools.

                  max_pending (descriptor kwarg) claim throttle: claim only while < max_pending of this core's
                              claimed blocks are unwritten (0 = off, claim-ahead by one instead)
Recommended (BH p150b, chip 6, 3-run medians): dyn base_frac=0.6, chunk=1, steal=True, max_pending=3 ->
(1,1,2048,2048) f32->bf16 58152 -> 56394 ns (-3.0%), bf16->f32 59487 -> 56993 ns (-4.2%), all exact.

Every variant keeps the op's core set, bank-column page order, CB sizes, block size and read depth; only who
converts which pages changes. The scheme engages only where the op uses grouped ranges (range_group < nb, the
multi-block regime); elsewhere every variant IS the baseline descriptor.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from ttnn.operations.aten_typecast import aten_typecast_program_descriptor as op_pd

KDIR = Path(__file__).parent / "kernels"
CB_CTRL_C = 2  # reader -> compute: blocks per claimed chunk
CB_CTRL_W = 3  # reader -> writer: {page, run_pos, count} per dynamic block
CTRL_PAGE = 16
CTRL_DEPTH = 16
SEM_ID = 0  # chunk counter (used on each pool's counter core)
WRITTEN_SEM_ID = 1  # core-local: blocks written (writer -> reader claim throttle)
MAX_POOLS = 2  # own DRAM column + one steal pool (BH p150b: two DRAM columns)


def _plan(x, out):
    """Everything the op's descriptor derives, returned instead of built."""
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
    segments = op_pd.core_segments(num_tiles, plan["tiles_per_core"], plan["num_cores"], nb, group)
    placed = op_pd.affinity_cores(
        tuple(ppb for _, ppb in segments),
        grid.x,
        grid.y,
        tuple((a.x, a.y) for a in anchors),
        tuple((a.x, a.y) for a in anchors),
        x.buffer_page_size(),
        out.buffer_page_size(),
        op_pd.BANK_AFFINITY and plan["tiles_per_core"] >= op_pd.BANK_AFFINITY_MIN_TILES,
        False,
    )
    return dict(plan=plan, nb=nb, group=group, segments=segments, placed=placed, grid=grid, num_tiles=num_tiles)


def engages(x, out) -> bool:
    p = _plan(x, out)
    return p["group"] < p["nb"]


def group_counts(num_tiles, nb, group):
    base, rem = divmod(num_tiles, nb)
    return [sum(base + (1 if b < rem else 0) for b in range(g * group, (g + 1) * group)) for g in range(nb // group)]


def page_of(g, q, nb, group):
    return (q // group) * nb + g * group + q % group


def _home_groups(segments, nb, group):
    homes = []
    for _, ppb in segments:
        per_g = [sum(ppb[g * group : (g + 1) * group]) for g in range(nb // group)]
        homes.append(max(range(len(per_g)), key=lambda g: per_g[g]))
    return homes


def _base_walk(g, j, n, k_in_group, nb, group):
    """Static run [j, j + n) of group g, rotated by the op's bank stagger offset (walk words, 6)."""
    if n == 0:
        return (0, 0, 0, 0, 0, 0)
    off = op_pd.walk_offset(k_in_group, n, n, group)
    return (
        page_of(g, j + off, nb, group),
        n - off,
        (j + off) % group,
        page_of(g, j, nb, group),
        off,
        j % group,
    )


def layout(x, out, *, variant, base_frac=0.0, chunk=1, steal=True, weights=None, max_pending=0):
    """Per-core assignment: list of dicts {core, base_walk, base_tiles, pools}, plus the pool table. Pure host math
    (also used by the offline coverage check)."""
    p = _plan(x, out)
    nb, group, plan = p["nb"], p["group"], p["plan"]
    bt = plan["block_tiles"]
    ng = nb // group
    counts = group_counts(p["num_tiles"], nb, group)
    homes = _home_groups(p["segments"], nb, group)
    members = [[k for k in range(len(homes)) if homes[k] == g] for g in range(ng)]
    cores = p["placed"]
    out_cores = []
    pools = []
    if variant == "dyn":
        for g in range(ng):
            kg = len(members[g])
            s = int(base_frac * counts[g] / kg) // bt * bt if kg else 0
            # counter on the group's middle member (an arbitrary but central core of the column's cores)
            ctr = cores[members[g][kg // 2]] if kg else cores[0]
            pools.append(dict(g=g, start=kg * s, end=counts[g], chunk=chunk * bt, ctr=ctr, s=s))
        for g in range(ng):
            for i, k in enumerate(members[g]):
                s = pools[g]["s"]
                own = [pools[g]] + ([pools[h] for h in range(ng) if h != g] if steal else [])
                own = [q for q in own if q["start"] < q["end"]]
                out_cores.append(
                    dict(core=cores[k], g=g, base_walk=_base_walk(g, i * s, s, i, nb, group), base_tiles=s, pools=own)
                )
    elif variant == "static_w":
        # weights: {(x, y) logical: rate}; each group's pages split over its members proportionally (largest remainder)
        for g in range(ng):
            mem = members[g]
            w = [weights.get(cores[k], 1.0) for k in mem]
            tot = sum(w)
            raw = [counts[g] * wi / tot for wi in w]
            n = [int(r) for r in raw]
            for idx in sorted(range(len(mem)), key=lambda i: raw[i] - n[i], reverse=True)[: counts[g] - sum(n)]:
                n[idx] += 1
            j = 0
            for i, k in enumerate(mem):
                out_cores.append(
                    dict(core=cores[k], g=g, base_walk=_base_walk(g, j, n[i], i, nb, group), base_tiles=n[i], pools=[])
                )
                j += n[i]
    else:
        raise ValueError(variant)
    return p, out_cores, pools


def descriptor(x, out, recipe, *, variant="baseline", defines=None, max_pending=0, **kw):
    if variant == "baseline" or not engages(x, out):
        return op_pd.create_program_descriptor(x, out, recipe)
    device = x.device()
    p, per_core, pools = layout(x, out, variant=variant, **kw)
    plan, nb, group = p["plan"], p["nb"], p["group"]
    bt, cb_depth = plan["block_tiles"], plan["cb_depth_blocks"]
    read_depth = max(1, cb_depth - 1)  # a core may own more blocks than the CB holds
    num_cores = plan["num_cores"]
    core_set = ttnn.num_cores_to_corerangeset(num_cores, p["grid"], True)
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
        base_blocks = -(-c["base_tiles"] // bt)
        pool_words = []
        for q in c["pools"]:
            v = device.worker_core_from_logical_core(ttnn.CoreCoord(*q["ctr"]))
            pool_words += [v.x, v.y, q["g"], q["start"], q["end"], q["chunk"]]
        # Fixed-length runtime args: generic_op's program cache keys on kernels / CT args / CBs / semaphores and the
        # RT-arg count, NOT values, so every variant of these kernels shares one cached program and a cache hit
        # rewrites the RT args in place; a different RT-arg length would overflow the cached slot (seen: a hang).
        assert len(c["pools"]) <= MAX_POOLS
        pool_words += [0] * (6 * MAX_POOLS - len(pool_words))
        reader_rt[cx][cy] = [
            x_addr,
            bt,
            cb_depth,
            read_depth,
            base_blocks,
            *c["base_walk"],
            max_pending,
            len(c["pools"]),
            *pool_words,
        ]
        writer_rt[cx][cy] = [out_addr, bt, base_blocks, *c["base_walk"]]
        compute_rt[cx][cy] = [base_blocks, bt]
    assert len(seen) == num_cores == len(per_core)

    walk_ct = op_pd.walk_ct_args(nb, group)
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "dyn_reader.cpp"),
        core_ranges=core_set,
        compile_time_args=[op_pd.CB_INPUT_TILES, in_page, CB_CTRL_W, CB_CTRL_C, SEM_ID, WRITTEN_SEM_ID]
        + list(ttnn.TensorAccessorArgs(x).get_compile_time_args()),
        named_compile_time_args=walk_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "dyn_writer.cpp"),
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
        kernel_source=str(KDIR / "dyn_compute.cpp"),
        core_ranges=core_set,
        compile_time_args=[op_pd.CB_INPUT_TILES, op_pd.CB_OUTPUT_TILES, recipe, CB_CTRL_C],
        named_compile_time_args=op_pd._recipe_named_ct_args(),
        runtime_args=compute_rt,
        config=cfg,
    )
    if defines:
        reader.defines = defines
    sems = [
        ttnn.SemaphoreDescriptor(id=SEM_ID, core_ranges=core_set, initial_value=0),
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
        w = c["base_walk"]
        if c["base_tiles"]:
            run(w[0], w[2], w[1])
            run(w[3], w[5], w[4])
    for q in pools:
        for pos in range(q["start"], q["end"]):
            seen[page_of(q["g"], pos, nb, group)] += 1
    bad = [i for i, s in enumerate(seen) if s != 1]
    assert not bad, f"coverage: {len(bad)} pages not visited exactly once, e.g. {bad[:8]}"
