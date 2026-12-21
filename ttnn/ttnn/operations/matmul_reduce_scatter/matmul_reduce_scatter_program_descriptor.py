# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Program descriptors for matmul_reduce_scatter (op_design.md).

Per chip (identical layout on every chip, so a logical core means the same NoC coordinates everywhere):
  * matmul region: grid columns 0..Gc-1 x rows 0..R-1 (Gc = grid width - 1). Core (g, r) owns output rows
    r*Mloc .. and, pass by pass, the transport units u = j*Gc + g. A is resident per grid row, loaded in pass 0 as
    a row all-gather by the writers (BRISC, NoC1): K-window b of row r is read and row-multicast by grid column
    (b + A_STAGGER * r) mod Gc; W streams per K-window down each column: row 0's reader reads it from DRAM (NoC0);
    in pass 0 the reader multicasts it too (channel "w0", NoC0: the writers run the A all-gather on NoC1 then), later
    row 0's writer multicasts it (channel "w", NoC1), handed over through two local semaphores (W_LANDED_SEM,
    W_SENT_SEM).
  * fused leading passes (perf_experiments/pass01_fusion): each grid column computes its first FUSE_DEPTH passes
    (step-0 units of one width) together, window by window as pass 0's A lands, accumulating each unit in fp32 L1
    (CB_ACC); their W windows go unit-interleaved on "w0". Every relay / final pass adds its landed partial after its
    windows (one identity K step per output row, CB_IDENT), so an arrival has a whole pass of slack.
  * transport strip: the last grid column. Ports (direction d, link l) sit at strip rows 0..2*num_links-1.
Transport order on chip s: step t = 0..G-1, chunk c, direction d (E = toward s+1, W = toward s-1); the unit's
columns belong to owner (s - sign_d * (1 + t)) mod G (E half = the block's first ceil(Bt/2) tile columns).
Unit u (step t < G-1) is sent to the next chip in its direction, where unit u + U (same columns, step t+1) seeds its
DEST with it; at step G-1 the owner writes its block.
"""

from __future__ import annotations

import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

CB_A_STRIP, CB_W_WINDOW, CB_LANDING, CB_PORT_STAGE, CB_ACC, CB_IDENT, CB_STAGE = 0, 1, 2, 3, 4, 5, 16
TILE = 32
DEST_TILES_FP32 = 4  # half-sync DEST with fp32 accumulation
# Knobs (one source of truth each; op_design.md "Blocking Model")
UNIT_COLS = 2  # output tile columns per transport unit and per matmul pass (C = half width / UNIT_COLS)
K_BLOCK = 24  # K tiles per multicast window (largest divisor of Kt at most this)
W_DEPTH = 3  # W windows in flight per core (prefetch + double buffer)
PORT_UNITS = 2  # units buffered on a port core
PORT_HEADERS = 8  # packet headers per port sender (<= 12 per RISC)
L1_SLACK = 4096  # bytes kept free beside the planned footprint (semaphores, mailbox pages)
# Cost model of one matmul pass of ct columns, in tile-column times: PASS_FIXED_COLS + ct. It only ranks the last-round
# cuts in _schedule. Measured (Blackhole, kimi_k3 ffn down, stage zones): ct 2 pass 27.0-27.4 us, ct 1 pass 15.0-16.6 us
# plus ~0.9 us on the ct 2 pass after it, so a ct 1 pass costs ~0.62 of a ct 2 pass.
PASS_FIXED_COLS = 0.6
# A load (pass 0) as a row all-gather on the writers: K-window b of grid row r is read and row-multicast by grid
# column (b + A_STAGGER * r) mod Gc (diagonal: the cores reading at one time sit in different grid columns). A sender
# issues a window's DRAM reads A_LOOKAHEAD rounds before it multicasts it (measured, kimi_k3_dense_ffn_down_ring:
# 1 = 324.9 us, 2 = 326.0, 3 = 328.2, every read at kernel start = 344.7; the round-0 window then competes with
# all of A for DRAM).
A_LOOKAHEAD = 1
A_STAGGER = 1
# Fused leading passes (perf_experiments/pass01_fusion): a column computes its first FUSE_DEPTH passes together, window
# by window as pass 0's A lands (only step-0 units of one width: no arrival), each unit accumulating in fp32 L1
# (CB_ACC, packer L1 accumulation). 1 = off. Measured, kimi_k3_dense_ffn_down_ring (fastest / slowest us): unfused
# 297.1 / 313.6, depth 2 287.0 / 299.3, depth 3 292.1-293.3 / 319.4-323.5 (the group's W reads then stall the A load).
FUSE_DEPTH = 2
FP32_TILE = TILE * TILE * 4
W_LANDED_SEM, W_SENT_SEM = 0, 1  # grid row 0: reader -> writer "window i landed", writer -> reader "slot i sent"

_PLAN_CACHE, _SCRATCH_CACHE, _SEM_CACHE = {}, {}, {}
_E, _W = 0, 1


def _cached(cache, key, mesh_device, build):
    hit = cache.get(key)
    if hit is not None and hit[0] is mesh_device:
        return hit[1]
    value = build()
    cache[key] = (mesh_device, value)
    return value


def _cset(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _fabric_config(mesh_device):
    try:
        return ttnn.get_fabric_config(mesh_device)
    except TypeError:
        return ttnn.get_fabric_config()


def _wraps(fabric_config, cluster_axis):
    fc = ttnn.FabricConfig
    if fabric_config in (fc.FABRIC_2D_TORUS_XY, fc.FABRIC_1D_RING):
        return True
    if fabric_config == fc.FABRIC_2D_TORUS_X:
        return cluster_axis == 1
    if fabric_config == fc.FABRIC_2D_TORUS_Y:
        return cluster_axis == 0
    return False


# ----------------------------------------------------------------------------------------------------------------------
# Plan: chips, ring neighbours, links, core layout (device-discovered, cached per mesh)
# ----------------------------------------------------------------------------------------------------------------------


def _plan(mesh_device, cluster_axis, topology, num_links):
    def build():
        rows, cols = tuple(mesh_device.shape)
        G = (rows, cols)[cluster_axis]
        if G < 2:
            raise ValueError(f"matmul_reduce_scatter: cluster_axis={cluster_axis} has {G} chip(s); nothing to reduce")
        ring = topology == ttnn.Topology.Ring
        if ring and not _wraps(_fabric_config(mesh_device), cluster_axis):
            raise ValueError(
                f"matmul_reduce_scatter: Ring along cluster_axis={cluster_axis} needs a fabric config that wraps it, "
                f"got {_fabric_config(mesh_device)}"
            )
        grid = mesh_device.compute_with_storage_grid_size()
        gx, gy = int(grid.x), int(grid.y)
        links_used = num_links
        node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
        chips = {}
        for r in range(rows):
            for c in range(cols):
                coord = (r, c)
                p = coord[cluster_axis]

                def at(q):
                    cc = [r, c]
                    cc[cluster_axis] = q % G
                    return tuple(cc)

                nxt = at(p + 1) if ring or p < G - 1 else None
                prv = at(p - 1) if ring or p > 0 else None
                links = {}
                for d, peer in ((_E, nxt), (_W, prv)):
                    if peer is None:
                        continue
                    li = list(ttnn.get_forwarding_link_indices(mesh_device, node(coord), node(peer)))
                    if links_used is None:
                        links_used = len(li)
                    if len(li) < max(1, links_used):
                        raise ValueError(
                            f"matmul_reduce_scatter: {coord} -> {peer} has {len(li)} usable link(s), {links_used} "
                            f"requested (topology={topology}, fabric={_fabric_config(mesh_device)})"
                        )
                    links[d] = li[:links_used]
                chips[coord] = dict(p=p, peers={_E: nxt, _W: prv}, links=links, node=node(coord))
        if gy < 2 * links_used or gx < 2:
            raise ValueError(f"matmul_reduce_scatter: grid {gx}x{gy} too small for {links_used} links")
        strip_x = gx - 1
        ports = {(d, l): ttnn.CoreCoord(strip_x, d * links_used + l) for d in (_E, _W) for l in range(links_used)}
        vx = [int(mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x) for x in range(gx)]
        vy = [int(mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y) for y in range(gy)]
        return dict(G=G, gx=gx, gy=gy, Gc=gx - 1, strip_x=strip_x, ports=ports, chips=chips, num_links=links_used,
                    vx=vx, vy=vy, node=node)

    return _cached(_PLAN_CACHE, (id(mesh_device), cluster_axis, str(topology), num_links), mesh_device, build)


# ----------------------------------------------------------------------------------------------------------------------
# Schedule: units in transport order, passes per grid column, landing slots, arrival thresholds
# ----------------------------------------------------------------------------------------------------------------------


def _step_units(half, half_off, unit_cols, n_split):
    """One step's units, chunk-major then direction: each half in unit_cols-wide pieces, its last n_split chunks cut
    into 1-column pieces. The same cut at every step keeps every chain one producer -> one consumer per hop."""
    pieces = []
    for d in (_E, _W):
        whole = [(o, min(unit_cols, half[d] - o)) for o in range(0, half[d], unit_cols)]
        cut = len(whole) - n_split
        pieces.append([q for i, (o, w) in enumerate(whole)
                       for q in ([(o, w)] if i < cut else [(o + x, 1) for x in range(w)])])
    step_units = []
    for c in range(max(len(pieces[_E]), len(pieces[_W]))):
        for d in (_E, _W):
            if c < len(pieces[d]):
                o, w = pieces[d][c]
                step_units.append((d, half_off[d] + o, w))
    return step_units


def _busiest_column(step_units, G, Gc):
    """Modeled time of the busiest grid column under the round-robin (tile-column times, PASS_FIXED_COLS per pass)."""
    load = [0.0] * Gc
    for u in range(G * len(step_units)):
        load[u % Gc] += PASS_FIXED_COLS + step_units[u % len(step_units)][2]
    return max(load)


def _schedule(Mt, Kt, Nt, G, Gc, gy, unit_cols=UNIT_COLS, k_block=K_BLOCK):
    Mloc = -(-Mt // gy)
    if Mloc > DEST_TILES_FP32:
        raise ValueError(f"matmul_reduce_scatter: {Mt} tile rows over {gy} grid rows exceed the fp32 DEST")
    R = -(-Mt // Mloc)
    unit_cols = max(1, min(unit_cols, DEST_TILES_FP32 // Mloc))
    kb = max(d for d in range(1, min(k_block, Kt) + 1) if Kt % d == 0)
    Bt = Nt // G
    half = (Bt - Bt // 2, Bt // 2)  # E half first
    half_off = (0, half[0])
    # Last-round balance: the fewest 1-column cuts that give the least loaded busiest column (op_design.md
    # "Work Distribution"). The cut is the same on every chip and every step, so the transport is unchanged.
    n_chunks = -(-half[0] // unit_cols)
    options = [_step_units(half, half_off, unit_cols, n) for n in range(n_chunks + 1 if unit_cols > 1 else 1)]
    step_units = min(options, key=lambda su: (round(_busiest_column(su, G, Gc), 6), len(su)))
    U = len(step_units)
    units = [(t, d, off, w) for t in range(G) for (d, off, w) in step_units]
    n_units = len(units)
    passes_max = -(-n_units // Gc)
    land_idx, thr = {}, {}
    land_count = [0] * Gc
    n_arr = [[0, 0] for _ in range(Gc)]
    for u, (t, d, _, _) in enumerate(units):
        g = u % Gc
        if t >= 1:
            land_idx[u] = land_count[g]
            land_count[g] += 1
            n_arr[g][d] += 1
            thr[u] = n_arr[g][d]
    return dict(Mt=Mt, Kt=Kt, Nt=Nt, G=G, Gc=Gc, Mloc=Mloc, R=R, unit_cols=unit_cols, kb=kb, nkb=Kt // kb, Bt=Bt,
                U=U, units=units, n_units=n_units, passes_max=passes_max, land_idx=land_idx, thr=thr, n_arr=n_arr,
                land_max=max(1, max(land_count)))


def _owner(s, t, d, G):
    sign = 1 if d == _E else -1
    return (s - sign * (1 + t)) % G


def _fused(sch, g):
    """Leading passes of grid column g computed together: step-0 units (no arrival) of pass 0's width, <= the
    schedule's fuse depth (FUSE_DEPTH, or 1 when its fp32 accumulators do not fit in L1: build_and_run)."""
    units, Gc = sch["units"], sch["Gc"]
    depth = sch.get("fuse_depth", FUSE_DEPTH)
    n = 0
    while n < depth and g + n * Gc < sch["n_units"]:
        t, _, _, w = units[g + n * Gc]
        if t != 0 or w != units[g][3]:
            break
        n += 1
    return n


def _fuse_max(sch):
    return max(_fused(sch, g) for g in range(sch["Gc"]))


def _any_seeded(sch):
    """Any pass adds a landed partial (then every matmul core holds the identity tile of the seed)."""
    return any(sum(n) for n in sch["n_arr"])


def _l1_footprint(sch, a_tile, w_tile, out_tile, w_depth):
    slot = sch["Mloc"] * sch["unit_cols"]
    fuse = _fuse_max(sch)
    return (sch["Mloc"] * sch["Kt"] * a_tile + w_depth * sch["kb"] * sch["unit_cols"] * w_tile
            + (sch["passes_max"] + sch["land_max"]) * slot * out_tile + (fuse * slot * FP32_TILE if fuse > 1 else 0)
            + (out_tile if _any_seeded(sch) else 0) + L1_SLACK)


# ----------------------------------------------------------------------------------------------------------------------
# Cached device resources: scratch L1 tensors (same address on every chip) and global semaphores
# ----------------------------------------------------------------------------------------------------------------------


def _region_cores(Gc, R):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(Gc - 1, R - 1))])


def _sharded_tiles(mesh_device, cores, n_cores, tiles_per_core):
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, (tiles_per_core * TILE, TILE), ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n_cores * tiles_per_core * TILE, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, mem
    )


def _scratch(mesh_device, plan, sch):
    Gc, R = sch["Gc"], sch["R"]
    slot = sch["Mloc"] * sch["unit_cols"]
    rows_per_link = -(-R // plan["num_links"])
    words = -(-(rows_per_link * Gc) // 16) * 16

    def build():
        import torch

        region = _region_cores(Gc, R)
        stage = _sharded_tiles(mesh_device, region, Gc * R, sch["passes_max"] * slot)
        landing = _sharded_tiles(mesh_device, region, Gc * R, sch["land_max"] * slot)
        port_cores = list(plan["ports"].values())
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_cset(port_cores), (1, words), ttnn.ShardOrientation.ROW_MAJOR),
        )
        mailbox = ttnn.from_torch(
            torch.zeros((len(port_cores), words), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=mem,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        return stage, landing, mailbox

    key = (id(mesh_device), Gc, R, sch["passes_max"], sch["land_max"], slot, words, plan["num_links"])
    return _cached(_SCRATCH_CACHE, key, mesh_device, build)


def _semaphores(mesh_device, plan, sch):
    """(arrival E, arrival W) on the matmul cores, ready on the ports. Created once with a blocking initial write (the
    global semaphore's own), so every chip holds 0 before any chip's first call can increment a peer's counter."""
    Gc, R = sch["Gc"], sch["R"]
    port_cores = tuple(sorted((c.x, c.y) for c in plan["ports"].values()))

    def build():
        region = _region_cores(Gc, R)
        ports = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in port_cores])
        return tuple(ttnn.create_global_semaphore(mesh_device, cs, 0) for cs in (region, region, ports))

    return _cached(_SEM_CACHE, (id(mesh_device), Gc, R, port_cores), mesh_device, build)


# ----------------------------------------------------------------------------------------------------------------------
# Per-chip program
# ----------------------------------------------------------------------------------------------------------------------


def _program(mesh_device, plan, sch, coord, tensors, addrs, compute_config, w_depth):
    A, W, out, stage, landing = tensors
    G, Gc, R, Mloc, U = sch["G"], sch["Gc"], sch["R"], sch["Mloc"], sch["U"]
    units, kb, nkb, uc = sch["units"], sch["kb"], sch["nkb"], sch["unit_cols"]
    slot = Mloc * uc
    nl = plan["num_links"]
    vx, vy = plan["vx"], plan["vy"]
    a_lookahead = min(A_LOOKAHEAD, nkb)
    ch = plan["chips"][coord]
    s = ch["p"]
    a_tile, w_tile, out_tile = (int(t.buffer_aligned_page_size()) for t in (A, W, out))

    program = ttnn.ProgramDescriptor()
    region = _region_cores(Gc, R)
    cbs = [
        ttnn.CBDescriptor(
            total_size=Mloc * sch["Kt"] * a_tile,
            core_ranges=region,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_A_STRIP, data_format=A.dtype, page_size=a_tile)],
        ),
        ttnn.CBDescriptor(
            total_size=w_depth * kb * uc * w_tile,
            core_ranges=region,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_W_WINDOW, data_format=W.dtype, page_size=w_tile)],
        ),
        ttnn.cb_descriptor_from_sharded_tensor(CB_LANDING, landing),
        ttnn.cb_descriptor_from_sharded_tensor(CB_STAGE, stage),
    ]
    fuse_max = _fuse_max(sch)
    if fuse_max > 1:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=fuse_max * slot * FP32_TILE,
                core_ranges=region,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_ACC, data_format=ttnn.float32, page_size=FP32_TILE)
                ],
            )
        )
    if _any_seeded(sch):
        cbs.append(
            ttnn.CBDescriptor(
                total_size=out_tile,
                core_ranges=region,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_IDENT, data_format=ttnn.bfloat16, page_size=out_tile)
                ],
            )
        )
    rows_per_link = -(-R // nl)
    port_cores = list(plan["ports"].values())
    cbs.append(
        ttnn.CBDescriptor(
            total_size=PORT_UNITS * rows_per_link * slot * out_tile,
            core_ranges=_cset(port_cores),
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_PORT_STAGE, data_format=ttnn.bfloat16, page_size=out_tile)
            ],
        )
    )
    program.cbs = cbs
    row0_cores = _cset([ttnn.CoreCoord(g, 0) for g in range(Gc)])
    program.semaphores = [ttnn.SemaphoreDescriptor(id=sid, core_ranges=row0_cores, initial_value=0)
                          for sid in (W_LANDED_SEM, W_SENT_SEM)]

    # --- per grid column pass tables (chip-dependent only through the owner's W columns) ---
    def column_passes(g):
        return [u for u in range(g, sch["n_units"], Gc)]

    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    a_ct = list(ttnn.TensorAccessorArgs(A).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(W).get_compile_time_args())
    out_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    pad = sch["passes_max"]
    for g in range(Gc):
        passes = column_passes(g)
        rd_words, cp_words, wr_words = [], [], []
        for u in passes:
            t, d, off, w = units[u]
            owner = _owner(s, t, d, G)
            arrival = t >= 1
            rd_words += [owner * sch["Bt"] + off, w | (int(arrival) << 8) | (d << 9) | (sch["thr"].get(u, 0) << 16)]
            cp_words.append(w | (int(arrival) << 8))
            wr_words.append(w | (int(t == G - 1) << 8) | (d << 9) | (off << 16))
        rd_words += [0, 0] * (pad - len(passes))
        cp_words += [0] * (pad - len(passes))
        wr_words += [0] * (pad - len(passes))
        n_e, n_w = sch["n_arr"][g]
        n_fused = _fused(sch, g)
        for r in range(R):
            row0 = r * Mloc
            rt = min(Mloc, sch["Mt"] - row0)
            l = r % nl
            pe, pw = plan["ports"][(_E, l)], plan["ports"][(_W, l)]
            reader_rt[g][r] = [addrs["W"], sch["Nt"], addrs["arr"][_E], addrs["arr"][_W], n_e, n_w,
                               len(passes), n_fused, n_e + n_w] + rd_words
            compute_rt[g][r] = [rt, len(passes), n_fused, n_e + n_w] + cp_words
            writer_rt[g][r] = [addrs["out"], sch["Bt"], row0, rt, addrs["mailbox"], (r // nl) * Gc + g, vx[pe.x],
                               vy[pe.y], vx[pw.x], vy[pw.y], len(passes), addrs["A"], sch["Kt"],
                               (A_STAGGER * r) % Gc, n_fused] + wr_words

    # Readers: grid row 0 reads W from DRAM (W_FEED_SENDER), the other rows receive its multicast.
    reader_src = str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp")
    groups = {
        1: [(g, 0) for g in range(Gc)],
        0: [(g, r) for r in range(1, R) for g in range(Gc)],
    }
    readers, w_receivers = [], []
    for w_s, members in groups.items():
        if not members:
            continue
        rt_args = ttnn.RuntimeArgs()
        for g, r in members:
            rt_args[g][r] = reader_rt[g][r]
        reader = ttnn.KernelDescriptor(
            kernel_source=reader_src,
            core_ranges=_cset([ttnn.CoreCoord(g, r) for g, r in members]),
            compile_time_args=[CB_W_WINDOW, CB_LANDING, Mloc, kb, nkb, uc, w_depth, w_tile, out_tile, W_LANDED_SEM,
                               W_SENT_SEM] + w_ct + [CB_IDENT],
            runtime_args=rt_args,
            config=ttnn.ReaderConfigDescriptor(),
        )
        if w_s:
            reader.defines = [("W_FEED_SENDER", "1")]
        else:
            w_receivers.append(reader)
        readers.append(reader)

    compute_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=compute_config.math_fidelity,
        fp32_dest_acc_en=True,  # a precision floor: every cross-chip add accumulates in fp32 DEST
        math_approx_mode=False,
    )
    # The fused group's fp32 accumulators reload straight into DEST (exact), never through srcA (TF32).
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_ACC] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp"),
        core_ranges=region,
        compile_time_args=[CB_A_STRIP, CB_W_WINDOW, CB_LANDING, CB_STAGE, Mloc, kb, nkb, uc, CB_ACC, CB_IDENT],
        runtime_args=compute_rt,
        config=compute_cfg,
    )
    # Writers (BRISC, NoC1): every row's A all-gather; grid row 0's writer is also the W multicast's sender.
    writer_src = str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp")
    writer_ct = [CB_STAGE, slot, out_tile, CB_A_STRIP, Mloc, kb, nkb, a_tile, a_lookahead] + out_ct + a_ct
    writers = []
    for rows, w_s in (((0, 0), True), ((1, R - 1), False)):
        if rows[0] > rows[1]:
            continue
        rt_args = ttnn.RuntimeArgs()
        for g in range(Gc):
            for r in range(rows[0], rows[1] + 1):
                rt_args[g][r] = writer_rt[g][r]
        writer = ttnn.KernelDescriptor(
            kernel_source=writer_src,
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, rows[0]), ttnn.CoreCoord(Gc - 1, rows[1]))]),
            compile_time_args=writer_ct + ([CB_W_WINDOW, uc, w_depth, w_tile, W_LANDED_SEM, W_SENT_SEM, R - 1]
                                           if w_s else []),
            runtime_args=rt_args,
            config=ttnn.WriterConfigDescriptor(),
        )
        if w_s:
            writer.defines = [("W_FEED_SENDER", "1")]
        writers.append(writer)
    # A: one rotating-sender row all-gather per grid row on the writers' NoC1 (round b's sender = row-major phase
    # b mod Gc; the kernel offsets the round by the row's stagger). W: fixed-sender column multicasts per grid column
    # from row 0, received by the other rows' readers: pass 0 sent by row 0's reader on NoC0 ("w0"), later passes by
    # row 0's writer on NoC1 ("w").
    mc_a = ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=True), region, Gc,
                      ttnn.McastRotatingSenderConfig(), ttnn.McastCoreOrder.RowMajor)
    mc_w = ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=True), region, R,
                      ttnn.McastFixedSenderConfig(), ttnn.McastCoreOrder.ColumnMajor)
    mc_w0 = ttnn.Mcast(mesh_device, ttnn.McastConfig(handshake=True), region, R, ttnn.McastFixedSenderConfig(),
                       ttnn.McastCoreOrder.ColumnMajor)
    mc_a.attach(program, "a", writers, W_SENT_SEM + 1)
    mc_w0.attach(program, "w0", readers, mc_a.next_semaphore_id())
    mc_w.attach(program, "w", writers[:1] + w_receivers, mc_w0.next_semaphore_id())

    # --- ports ---
    port_rd_rt, port_tx_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    xs = [vx[g] for g in range(Gc)]
    for (d, l), core in plan["ports"].items():
        rows = [r for r in range(R) if r % nl == l]
        row_words = [vy[r] | (min(Mloc, sch["Mt"] - r * Mloc) << 16) for r in rows]
        mine = [u for u in range(sch["n_units"]) if units[u][1] == d and units[u][0] < G - 1]
        src_words = [(u % Gc) | ((u // Gc) << 8) | (units[u][3] << 16) for u in mine]
        dst_words = [((u + U) % Gc) | (sch["land_idx"][u + U] << 8) | (units[u][3] << 16) for u in mine]
        port_rd_rt[core.x][core.y] = [addrs["stage"], addrs["mailbox"], Gc, len(rows)] + row_words + xs + [
            len(mine)] + src_words
        peer = ch["peers"][d]
        assert peer is not None and len(rows) <= PORT_HEADERS
        ready_peer = plan["ports"][(1 - d, l)]
        pnode = plan["node"](peer)
        args = [addrs["landing"], addrs["arr"][d], addrs["ready"], vx[ready_peer.x], vy[ready_peer.y],
                int(pnode.mesh_id), int(pnode.chip_id), Gc, len(rows)] + row_words + xs + [len(mine)] + dst_words
        args += list(ttnn.setup_fabric_connection(mesh_device, ch["node"], pnode, ch["links"][d][l], program, core))
        port_tx_rt[core.x][core.y] = args
    port_set = _cset(port_cores)
    port_reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_reader.cpp"),
        core_ranges=port_set,
        compile_time_args=[CB_PORT_STAGE, slot, out_tile],
        runtime_args=port_rd_rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
    )
    port_sender = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_sender.cpp"),
        core_ranges=port_set,
        compile_time_args=[CB_PORT_STAGE, slot, out_tile, PORT_HEADERS],
        runtime_args=port_tx_rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
    )
    kernels = readers + [compute] + writers + [port_reader, port_sender]
    if os.environ.get("TT_MRS_STAGE_ZONES") == "1":  # per-stage breakdown run: compile the stage zones in
        for kernel in kernels:
            kernel.defines = list(kernel.defines) + [("MRS_STAGE_ZONES", "1")]
    program.kernels = kernels
    return program


# ----------------------------------------------------------------------------------------------------------------------
# Entry: caller-error checks, resources, one generic_op
# ----------------------------------------------------------------------------------------------------------------------


def _check_interleaved_dram(t, what):
    mc = t.memory_config()
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or mc.buffer_type != ttnn.BufferType.DRAM:
        raise ValueError(f"matmul_reduce_scatter: {what} must be DRAM interleaved, got {mc}")


def build_and_run(input_tensor, weight, *, cluster_axis, scatter_dim, topology, num_links, compute_kernel_config,
                  memory_config):
    mesh_device = input_tensor.device()
    a_shape, w_shape = list(input_tensor.shape), list(weight.shape)
    if not 2 <= len(a_shape) <= 4 or any(d != 1 for d in a_shape[:-2]):
        raise ValueError(f"matmul_reduce_scatter: A must be rank 2-4 with leading dims 1, got {a_shape}")
    if len(w_shape) != 2 or w_shape[0] != a_shape[-1]:
        raise ValueError(f"matmul_reduce_scatter: W must be (K, N) with K = A[-1], got A {a_shape} W {w_shape}")
    _check_interleaved_dram(input_tensor, "input_tensor")
    _check_interleaved_dram(weight, "weight")
    if memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"matmul_reduce_scatter: output must be interleaved, got {memory_config}")
    plan = _plan(mesh_device, cluster_axis, topology, num_links)
    G = plan["G"]
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    if N % (TILE * G):
        raise ValueError(f"matmul_reduce_scatter: N={N} does not split into {G} tile-aligned blocks")
    sch = _schedule(M // TILE, K // TILE, N // TILE, G, plan["Gc"], plan["gy"])
    a_tile, w_tile = int(input_tensor.buffer_aligned_page_size()), int(weight.buffer_aligned_page_size())
    budget = 1572864 - int(ttnn._ttnn.device.GetAllocatorBaseAddress(mesh_device, ttnn.BufferType.L1))
    w_depth = W_DEPTH
    if _fuse_max(sch) > 1 and _l1_footprint(sch, a_tile, w_tile, TILE * TILE * 2, w_depth) > budget:
        sch["fuse_depth"] = 1  # the fused group's fp32 accumulators go before the W prefetch depth
    while w_depth > 2 and _l1_footprint(sch, a_tile, w_tile, TILE * TILE * 2, w_depth) > budget:
        w_depth -= 1
    need = _l1_footprint(sch, a_tile, w_tile, TILE * TILE * 2, w_depth)
    if need > budget:
        raise NotImplementedError(
            f"matmul_reduce_scatter: resident-A plan needs {need} B of L1 per core, {budget} available "
            f"(the A-streamed regime is not built; op_design.md 'Regimes')"
        )

    out_shape = list(a_shape[:-1]) + [N // G]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device,
                                         memory_config)
    stage, landing, mailbox = _scratch(mesh_device, plan, sch)
    sems = _semaphores(mesh_device, plan, sch)
    addrs = dict(
        A=int(input_tensor.buffer_address()),
        W=int(weight.buffer_address()),
        out=int(out.buffer_address()),
        stage=int(stage.buffer_address()),
        landing=int(landing.buffer_address()),
        mailbox=int(mailbox.buffer_address()),
        arr=[int(ttnn.get_global_semaphore_address(sems[0])), int(ttnn.get_global_semaphore_address(sems[1]))],
        ready=int(ttnn.get_global_semaphore_address(sems[2])),
    )
    mesh_desc = ttnn.MeshProgramDescriptor()
    for coord in plan["chips"]:
        program = _program(mesh_device, plan, sch, coord, (input_tensor, weight, out, stage, landing), addrs,
                           compute_kernel_config, w_depth)
        mc = ttnn.MeshCoordinate(*coord)
        mesh_desc[ttnn.MeshCoordinateRange(mc, mc)] = program
    return ttnn.generic_op([input_tensor, weight, stage, landing, mailbox, out], mesh_desc)
