# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""swa_halo_attention mesh program descriptor: one ProgramDescriptor per chip, one generic_op dispatch.

Per chip (op_design.md), every core role derived from the device grid:
  workers : 4 streams (kv group x head half, HEADS_PER_CORE q heads each) x cores_per_stream cores; a core owns a
            band of query tiles. reader (NCRISC) loads the band's kv rows (local kv, or scratch rows: the ring-old
            copy / the peer's halo), masks and q; compute runs the window attention; writer (BRISC) stores out.
  ring    : one core. Copies the slot's old ring (bf8) to scratch rows 0-3 as bf16 (signals RING_OLD to every
            worker), then rewrites the ring rows of [max(start, end - 128), end) (bf16 -> bf8, per-row merge).
  fabric  : num_links cores, one fabric connection each to the SP peer. Ready handshake, send this chip's rows
            the peer needs (its halo + its share of the new ring rows) into the peer's scratch, arrived inc, then
            signal HALO to every worker and the ring core once the peer's rows for this link have landed.
The host program does not depend on slot / start / end: every kernel reads them from the device.
"""

from __future__ import annotations
import os

import struct
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE = 32
TILE_BF16 = 2 * TILE * TILE
TILE_FP32 = 4 * TILE * TILE

# Block knobs (op_design.md, Blocking Model). One source of truth each.
HEADS_PER_CORE = 4  # q heads per worker core (2 head halves per kv group)
HEADS_BLOCK = 4  # heads per compute block: the QK / PV matmul M and the softmax block height
Q_DEPTH = 1  # cb_q head blocks (the QK matmul pops q first: the next block reads under the rest of the softmax)
MASK_DEPTH = 2  # cb_mask query tiles
OUT_DEPTH = 1  # cb_out head blocks (drained by the writer under the next block's compute)
HALO_ROWS = 4  # window / 32 rows before a query tile
WIN_TILES = HALO_ROWS + 1  # key tiles per query tile

# Scratch row slots (tile-rows of [kv_heads, NSLOTS * 32, kv_width] bf16), shared with the kernels (swa_common.hpp)
SLOT_RING_OLD = 0  # 4: positions [start - 128, start) from the ring, as bf16
SLOT_HALO = 4  # 2 runs x 4: the peer's rows before each of this chip's runs
SLOT_RING_NEW = 12  # 5: the peer's rows of the new ring positions
NSLOTS = 17

# Constant tiles, built by each worker's reader in its own L1 (no DRAM tensor): the mask table of key tiles 1..4
# (zero / diag / full) and cb_col0 = [E0, Z, FIRST0, FULL0] (key tile 0's mask + the sink column, see the compute)
NUM_MASK_TBL = 3
NUM_COL0 = 4

# Worker CBs
CB_Q, CB_K, CB_V, CB_MASK, CB_COL0, CB_SINK_IN, CB_SCALER, CB_META = 0, 1, 2, 3, 4, 5, 6, 7
CB_SINKT, CB_S, CB_SM, CB_MAX, CB_P, CB_RSUM, CB_O, CB_OUT = 8, 9, 10, 11, 12, 13, 14, 15
CB_SCALAR_RD, CB_MASK_TBL, CB_PSINK = 16, 17, 18
# Ring core CBs
CB_RIN, CB_ROUT, CB_NIN, CB_NOUT, CB_RMW, CB_RSCALAR = 0, 1, 2, 3, 4, 5
RING_DEPTH_ROWS = 2  # kv tile-rows (one kv head, all columns) in flight per ring CB
# Fabric core CBs
CB_STAGE, CB_FSCALAR = 0, 1

# Program semaphores
SEM_HALO, SEM_RING_OLD, SEM_ARRIVED, SEM_ROWS, SEM_CFG, SEM_QREADY = 0, 1, 2, 3, 4, 5
NUM_PROGRAM_SEMS = 6

SCALAR_SLOT_BYTES = 64


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


# ---------------------------------------------------------------------------
# Persistent per-mesh state: scratch rows, the cross-chip ready semaphore.
# Allocated on the first call (eager), reused by every later call and by traces.
# ---------------------------------------------------------------------------
class _State:
    pass


_STATE = {}


def persistent_state(mesh_device, *, num_kv_heads, kv_width):
    key = id(mesh_device)
    st = _STATE.get(key)
    if st is not None and st.mesh is mesh_device:
        return st
    _STATE.clear()
    st = _State()
    st.mesh = mesh_device
    st.scratch = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, num_kv_heads, NSLOTS * TILE, kv_width]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh_device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    grid = mesh_device.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    st.ready = ttnn.create_global_semaphore(mesh_device, all_cores, 0)
    st.ready_addr = ttnn.get_global_semaphore_address(st.ready)
    _STATE[key] = st
    return st


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _crs(cores):
    """CoreRangeSet from logical cores, merging runs along x within a row."""
    ranges = []
    by_row = {}
    for c in cores:
        by_row.setdefault(c.y, []).append(c.x)
    for y in sorted(by_row):
        xs = sorted(by_row[y])
        start = prev = xs[0]
        for x in xs[1:] + [None]:
            if x is not None and x == prev + 1:
                prev = x
                continue
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(start, y), ttnn.CoreCoord(prev, y)))
            if x is not None:
                start = prev = x
    return ttnn.CoreRangeSet(ranges)


def _coord_with(coord, axis, pos):
    vals = [coord[i] for i in range(coord.dims())]
    vals[axis] = pos
    return ttnn.MeshCoordinate(*vals)


def _split_bands(num_tiles, num_cores):
    """[(first tile, count)] per core: the LAST num_tiles % num_cores cores get one more query tile. The first bands of
    a run (local row 0 for a chunk start on a 2560 boundary, the steady state) wait for the fabric halo, so they get
    the shorter bands."""
    base, extra = divmod(num_tiles, num_cores)
    out, t = [], 0
    for i in range(num_cores):
        n = base + (1 if i >= num_cores - extra else 0)
        out.append((t, n))
        t += n
    return out


def _accessor_ct(t):
    args = ttnn.TensorAccessorArgs(t)
    assert not list(args.get_common_runtime_args()), "accessor expects all-compile-time args"
    return list(args.get_compile_time_args())


def _cb(index, fmt, page, pages, crs):
    return ttnn.CBDescriptor(
        total_size=page * pages,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)],
    )


def _pack_xy(c):
    return (c.y << 16) | c.x


# ---------------------------------------------------------------------------
# The mesh program
# ---------------------------------------------------------------------------
def _sbs_variant():
    """setup_burst_shrink switches (env SBS_VARIANT, comma list): mcast = the ring core reads start / end + every
    head's sink datum row once and multicasts them into the workers' L1 (no 116-way same-page DRAM read); col0 = build
    only the distinct constant faces by stores and replicate the rest by local NoC copies."""
    return {n.strip().lower() for n in os.environ.get("SBS_VARIANT", "").split(",") if n.strip()}


def _variant_defines():
    return [(f"SBS_{n.upper()}", "1") for n in sorted(_sbs_variant())]


def _mcast_rects(mesh_device, cores):
    """Worker cores as NoC-coordinate rectangles [(x0, y0, x1, y1, count)]: rows with the same x-span merged."""
    by_row = {}
    for c in cores:
        by_row.setdefault(c.y, []).append(c.x)
    spans = []  # (x0, x1, y0, y1)
    for y in sorted(by_row):
        xs = sorted(by_row[y])
        runs, a = [], xs[0]
        for p, x in zip(xs, xs[1:] + [None]):
            if x != p + 1:
                runs.append((a, p))
                a = x
        for x0, x1 in runs:
            for i, (sx0, sx1, sy0, sy1) in enumerate(spans):
                if (sx0, sx1) == (x0, x1) and sy1 == y - 1:
                    spans[i] = (sx0, sx1, sy0, y)
                    break
            else:
                spans.append((x0, x1, y, y))
    out = []
    for x0, x1, y0, y1 in spans:
        a = mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x0, y0))
        b = mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x1, y1))
        out.append((a.x, a.y, b.x, b.y, (x1 - x0 + 1) * (y1 - y0 + 1)))
    assert sum(r[4] for r in out) == len(cores)
    return out


def _ablation_defines():
    """Perf ablation switches (SWA_ABLATE=compute,exp,softmax,read,write): stub a stage's payload, keep its sync.
    Measurement only; never set in production."""
    names = [n.strip().upper() for n in os.environ.get("SWA_ABLATE", "").split(",") if n.strip()]
    return [(f"SWA_ABL_{n}", "1") for n in names]


def build_mesh_program_descriptor(
    q,
    kv,
    key_ring,
    value_ring,
    sink,
    slot,
    start,
    end,
    out,
    state,
    *,
    scale,
    cluster_axis,
    num_links,
    compute_kernel_config,
):
    mesh_device = q.device()
    mesh_shape = tuple(mesh_device.shape)

    _, num_q_heads, rows, head_dim = q.shape
    num_kv_heads = kv.shape[1]
    kv_width = kv.shape[3]
    v_head_dim = kv_width - head_dim
    slots = key_ring.shape[0]
    window = key_ring.shape[2]
    q_rows_t = rows // TILE  # query tiles per chip (80)
    d_t = head_dim // TILE  # 6
    v_t = v_head_dim // TILE  # 4
    kv_t = d_t + v_t  # 10
    ring_t = window // TILE  # 4
    heads_per_group = num_q_heads // num_kv_heads
    assert heads_per_group % HEADS_PER_CORE == 0
    halves = heads_per_group // HEADS_PER_CORE
    num_streams = num_kv_heads * halves
    out_row_tiles = num_q_heads * v_t

    # ---- cores (from the device grid) ----
    grid = mesh_device.compute_with_storage_grid_size()
    all_cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
    n_special = num_links + 1
    cps = (len(all_cores) - n_special) // num_streams
    if cps < 1:
        raise ValueError(f"swa_halo_attention: grid {grid.x}x{grid.y} too small")
    cps = min(cps, q_rows_t)
    fabric_cores = all_cores[-num_links:]
    ring_core = all_cores[-num_links - 1]
    bands = _split_bands(q_rows_t, cps)
    band_max = max(n for _, n in bands)
    r_max = band_max + 2 * HALO_ROWS  # band rows + halo rows of at most two runs

    # (core, stream, qt0, band, partner NoC coords): the head halves of a kv group share band i; the half-0 core
    # (leader) reads the rows, the other copies them from its L1
    assert halves == 2, "band sharing pairs exactly two head halves per kv group"
    workers = []
    for s in range(num_streams):
        for i, (qt0, n) in enumerate(bands):
            if n:
                partner = all_cores[(s ^ 1) * cps + i]
                workers.append((all_cores[s * cps + i], s, qt0, n, mesh_device.worker_core_from_logical_core(partner)))
    worker_cores = [w[0] for w in workers]
    worker_crs = _crs(worker_cores)
    ring_crs = _crs([ring_core])
    fabric_crs = _crs(fabric_cores)
    union_crs = _crs(worker_cores + [ring_core] + fabric_cores)

    worker_noc = [mesh_device.worker_core_from_logical_core(c) for c in worker_cores]
    ring_noc = mesh_device.worker_core_from_logical_core(ring_core)
    fabric_noc = [mesh_device.worker_core_from_logical_core(c) for c in fabric_cores]

    l1_alignment = ttnn.get_l1_alignment()
    meta_page = max(64, ((4 * band_max + 63) // 64) * 64)
    bf8_tile = ttnn.tile_size(ttnn.bfloat8_b)

    # ---- CBs ----
    cbs = [
        _cb(CB_Q, ttnn.bfloat16, TILE_BF16, HEADS_BLOCK * d_t * Q_DEPTH, worker_crs),
        _cb(CB_K, ttnn.bfloat16, TILE_BF16, d_t * r_max, worker_crs),
        _cb(CB_V, ttnn.bfloat16, TILE_BF16, v_t * r_max, worker_crs),
        _cb(CB_MASK, ttnn.bfloat16, TILE_BF16, WIN_TILES * MASK_DEPTH, worker_crs),
        _cb(CB_COL0, ttnn.bfloat16, TILE_BF16, NUM_COL0, worker_crs),
        _cb(CB_SINK_IN, ttnn.float32, TILE_FP32, HEADS_PER_CORE, worker_crs),
        _cb(CB_SCALER, ttnn.bfloat16, TILE_BF16, 1, worker_crs),
        _cb(CB_META, ttnn.uint32, meta_page, 1, worker_crs),
        _cb(CB_SINKT, ttnn.float32, TILE_FP32, HEADS_PER_CORE, worker_crs),
        _cb(CB_S, ttnn.float32, TILE_FP32, HEADS_BLOCK * WIN_TILES, worker_crs),
        _cb(CB_SM, ttnn.float32, TILE_FP32, HEADS_BLOCK * WIN_TILES, worker_crs),
        _cb(CB_MAX, ttnn.float32, TILE_FP32, HEADS_BLOCK, worker_crs),
        _cb(CB_P, ttnn.float32, TILE_FP32, HEADS_BLOCK * WIN_TILES, worker_crs),
        _cb(CB_PSINK, ttnn.float32, TILE_FP32, 2 * HEADS_PER_CORE, worker_crs),  # msink[FIRST0 / FULL0][head]
        _cb(CB_RSUM, ttnn.float32, TILE_FP32, HEADS_BLOCK, worker_crs),
        _cb(CB_O, ttnn.float32, TILE_FP32, HEADS_BLOCK * v_t, worker_crs),
        _cb(CB_OUT, ttnn.bfloat16, TILE_BF16, HEADS_BLOCK * v_t * OUT_DEPTH, worker_crs),
        # mcast: [start 64 B][end 64 B][sink datum row (64 B) of every q head], written by the ring core
        _cb(CB_SCALAR_RD, ttnn.uint32, SCALAR_SLOT_BYTES, 2 + num_q_heads, _crs(worker_cores + [ring_core])),
        _cb(CB_MASK_TBL, ttnn.bfloat16, TILE_BF16, NUM_MASK_TBL, worker_crs),
        # ring core
        _cb(CB_RIN, ttnn.bfloat8_b, bf8_tile, kv_t * RING_DEPTH_ROWS, ring_crs),
        _cb(CB_ROUT, ttnn.bfloat16, TILE_BF16, kv_t * RING_DEPTH_ROWS, ring_crs),
        _cb(CB_NIN, ttnn.bfloat16, TILE_BF16, kv_t * RING_DEPTH_ROWS, ring_crs),
        _cb(CB_NOUT, ttnn.bfloat8_b, bf8_tile, kv_t * RING_DEPTH_ROWS, ring_crs),
        _cb(CB_RMW, ttnn.bfloat8_b, bf8_tile, kv_t, ring_crs),
        _cb(CB_RSCALAR, ttnn.uint32, SCALAR_SLOT_BYTES, 3, ring_crs),
        # fabric cores
        _cb(CB_STAGE, ttnn.bfloat16, TILE_BF16, num_kv_heads * kv_t, fabric_crs),
        _cb(CB_FSCALAR, ttnn.uint32, SCALAR_SLOT_BYTES, 3, fabric_crs),
    ]

    geom_ct = [rows, q_rows_t, d_t, v_t, kv_t, ring_t, num_kv_heads, NSLOTS, num_links]

    # ---- worker kernels ----
    reader_ct = (
        [
            CB_Q,
            CB_K,
            CB_V,
            CB_MASK,
            CB_COL0,
            CB_SINK_IN,
            CB_SCALER,
            CB_META,
            CB_SCALAR_RD,
            CB_MASK_TBL,
            SEM_HALO,
            SEM_RING_OLD,
            HEADS_PER_CORE,
        ]
        + geom_ct
        + [r_max, HEADS_BLOCK, SEM_ROWS, SEM_CFG, SEM_QREADY]
    )
    for t in (q, kv, state.scratch, sink, start, end):
        reader_ct += _accessor_ct(t)
    compute_ct = [
        CB_Q,
        CB_K,
        CB_V,
        CB_MASK,
        CB_COL0,
        CB_SINK_IN,
        CB_SCALER,
        CB_META,
        CB_SINKT,
        CB_S,
        CB_SM,
        CB_MAX,
        CB_P,
        CB_RSUM,
        CB_O,
        CB_OUT,
        HEADS_PER_CORE,
        d_t,
        v_t,
        _f32_bits(scale),
        _f32_bits(1.0 / scale),
        r_max,
        HEADS_BLOCK,
        CB_PSINK,
    ]
    writer_ct = [CB_OUT, HEADS_PER_CORE, v_t, out_row_tiles, HEADS_BLOCK, CB_Q, d_t, q_rows_t, SEM_QREADY]
    writer_ct += _accessor_ct(out) + _accessor_ct(q)

    # ---- ring core kernels ----
    ring_reader_ct = (
        [CB_RIN, CB_NIN, CB_RSCALAR, SEM_HALO, slots] + geom_ct + [CB_SCALAR_RD, SEM_CFG, num_q_heads, TILE_FP32]
    )
    for t in (key_ring, value_ring, kv, state.scratch, slot, start, end, sink):
        ring_reader_ct += _accessor_ct(t)
    ring_compute_ct = [CB_RIN, CB_ROUT, CB_NIN, CB_NOUT, kv_t, ring_t * num_kv_heads, (HALO_ROWS + 1) * num_kv_heads]
    ring_writer_ct = [CB_ROUT, CB_NOUT, CB_RMW, CB_RSCALAR, SEM_RING_OLD, slots, bf8_tile] + geom_ct
    for t in (key_ring, value_ring, state.scratch, slot, start, end):
        ring_writer_ct += _accessor_ct(t)

    # ---- fabric kernel ----
    fabric_ct = [CB_STAGE, CB_FSCALAR, SEM_ARRIVED, SEM_HALO, l1_alignment] + geom_ct
    for t in (kv, state.scratch, start, end):
        fabric_ct += _accessor_ct(t)

    worker_notify = [_pack_xy(c) for c in worker_noc]
    rects = _mcast_rects(mesh_device, worker_cores)
    fabric_notify = worker_notify + [_pack_xy(ring_noc)]

    fabric_2d = "1D" not in str(ttnn.get_fabric_config())
    mesh_program = ttnn.MeshProgramDescriptor()
    for row in range(mesh_shape[0]):
        for col in range(mesh_shape[1]):
            coord = ttnn.MeshCoordinate(row, col)
            sp_row = coord[cluster_axis]
            peer = _coord_with(coord, cluster_axis, 1 - sp_row)

            reader_rt = ttnn.RuntimeArgs()
            compute_rt = ttnn.RuntimeArgs()
            writer_rt = ttnn.RuntimeArgs()
            for core, s, qt0, n, partner in workers:
                g = s // halves
                head0 = g * heads_per_group + (s % halves) * HEADS_PER_CORE
                reader_rt[core.x][core.y] = [
                    q.buffer_address(),
                    kv.buffer_address(),
                    state.scratch.buffer_address(),
                    sink.buffer_address(),
                    start.buffer_address(),
                    end.buffer_address(),
                    sp_row,
                    g,
                    head0,
                    qt0,
                    n,
                    int(s % halves == 0),
                    partner.x,
                    partner.y,
                ]
                compute_rt[core.x][core.y] = [n]
                writer_rt[core.x][core.y] = [
                    out.buffer_address(),
                    qt0,
                    n,
                    head0,
                    q.buffer_address(),
                    int(s % halves == 0),
                ]

            ring_reader_rt = ttnn.RuntimeArgs()
            ring_reader_rt[ring_core.x][ring_core.y] = [
                key_ring.buffer_address(),
                value_ring.buffer_address(),
                kv.buffer_address(),
                state.scratch.buffer_address(),
                slot.buffer_address(),
                start.buffer_address(),
                end.buffer_address(),
                sp_row,
                sink.buffer_address(),
                len(rects),
            ] + [v for r in rects for v in r]
            ring_writer_rt = ttnn.RuntimeArgs()
            ring_writer_rt[ring_core.x][ring_core.y] = [
                key_ring.buffer_address(),
                value_ring.buffer_address(),
                state.scratch.buffer_address(),
                slot.buffer_address(),
                start.buffer_address(),
                end.buffer_address(),
                len(worker_notify),
            ] + worker_notify
            fabric_rt = ttnn.RuntimeArgs()
            for c in fabric_cores:
                fabric_rt[c.x][c.y] = []

            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "swa_halo_attention_reader.cpp"),
                    core_ranges=worker_crs,
                    defines=_ablation_defines() + _variant_defines(),
                    compile_time_args=reader_ct,
                    runtime_args=reader_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "swa_halo_attention_compute.cpp"),
                    core_ranges=worker_crs,
                    defines=_ablation_defines() + _variant_defines(),
                    compile_time_args=compute_ct,
                    runtime_args=compute_rt,
                    config=compute_kernel_config,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "swa_halo_attention_writer.cpp"),
                    core_ranges=worker_crs,
                    defines=_ablation_defines() + _variant_defines(),
                    compile_time_args=writer_ct,
                    runtime_args=writer_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "swa_halo_attention_ring_reader.cpp"),
                    core_ranges=ring_crs,
                    defines=_variant_defines(),
                    compile_time_args=ring_reader_ct,
                    runtime_args=ring_reader_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "swa_halo_attention_ring_compute.cpp"),
                    core_ranges=ring_crs,
                    compile_time_args=ring_compute_ct,
                    runtime_args=[],
                    config=compute_kernel_config,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "swa_halo_attention_ring_writer.cpp"),
                    core_ranges=ring_crs,
                    compile_time_args=ring_writer_ct,
                    runtime_args=ring_writer_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "swa_halo_attention_fabric.cpp"),
                    core_ranges=fabric_crs,
                    compile_time_args=fabric_ct,
                    runtime_args=fabric_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ]
            fabric_kernel_idx = len(kernels) - 1
            semaphores = [
                ttnn.SemaphoreDescriptor(id=i, core_ranges=union_crs, initial_value=0) for i in range(NUM_PROGRAM_SEMS)
            ]
            program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)

            src_id = mesh_device.get_fabric_node_id(coord)
            route = ttnn._ttnn.ccl_host.ccl_dm_route(mesh_device, coord, peer, ttnn.Topology.Linear)
            if fabric_2d:
                peer_id = mesh_device.get_fabric_node_id(peer)
                route_words = [int(peer_id.mesh_id), int(peer_id.chip_id)]
            else:
                route_words = [0, route.num_hops]
            for link, core in enumerate(fabric_cores):
                args = list(
                    ttnn._ttnn.ccl_host.build_ccl_fabric_rt_args(
                        mesh_device, src_id, route.neighbor_id, link, program, core, route.is_forward
                    )
                )
                partner = fabric_noc[link]
                args += [
                    state.ready_addr,
                    partner.x,
                    partner.y,
                    *route_words,
                    kv.buffer_address(),
                    state.scratch.buffer_address(),
                    start.buffer_address(),
                    end.buffer_address(),
                    sp_row,
                    link,
                    len(fabric_notify),
                ] + fabric_notify
                program.kernels[fabric_kernel_idx].runtime_args[core.x][core.y].extend(args)

            mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = program
    return mesh_program
