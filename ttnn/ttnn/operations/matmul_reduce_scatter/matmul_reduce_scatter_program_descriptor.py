# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — host planner and per-chip program descriptors (see op_design.md).

Grid (logical, from the device): the matmul region is columns 0 .. gx-2 x rows 0 .. gy-1 (Gc x Gr cores); the last
column is the transport strip, whose first 2 L cores are the ports (direction d, link l) -> (gx-1, d L + l).
Direction 0 = East (to the next chip of the group, position s+1), 1 = West (to s-1).

Ring schedule (G chips, chip at group position s): step t = 0 .. G-1 computes the East half of owner (s-1-t) mod G
on the East region (grid columns 0 .. Gc_E-1) and the West half of owner (s+1+t) mod G on the West region; step 0
starts both chains, steps 1 .. G-2 relay (add the arrival, forward), step G-1 is the chip's own block (add, write).
A core's step block is m_c x n_c tiles (row stride n_c), the same core coordinates on every chip, so the
arrival of core (x, y) at step t is core (x, y)'s step t-1 output on the upstream chip, landed straight into this
core's arrival CB (slot t-1) by the upstream port, one packet per block row with a fused +1 on the core's counter.

Grid balance (Perf 1 + Perf 2 perf_experiments/balance_shared_leftover): the planner picks a main width per region
(be columns on every E grid column, bw on every W grid column) and cuts the X = NB - (Gc_E be + Gc_W bw) leftover
columns of the owner block (pooled at the end of the block) into row strips spread over ALL grid columns, at most one
strip per grid column; a strip's direction is its grid column's region (any partition of an owner block into an E set
and a W set is valid: a reduce-scatter chain is per tile and every chip uses the same partition). The split with the
smallest busiest core wins (tie: no strip on the busiest core, then the most even link load). A core's strip tiles sit
in its block right after its main columns (column wc of row r), so a row is still one contiguous packet (wc or wc + 1
tiles) and the arrival counter still counts one packet per row. Kimi (NB 56, 5 E + 6 W grid columns, m_c 8): 5 main
columns on every grid column (E block columns 0..24, W 25..54) + column 55 cut into 1-row strips, rows 0..4 on E grid
columns 0..4 and rows 5..7 on W grid columns 5..7: busiest core 8 x 5 + 1 = 41 tiles per step (Perf 1: E 26 / W 30
with 2-row strips of the E leftover, 42; Phase 0: padded 8 x 6 = 48).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
READER = str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp")
COMPUTE = str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp")
WRITER = str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp")

# Circular buffers. cb_send and cb_arrival come FIRST and span every op core, so they sit at the same L1 address on
# every core of every chip: the port reads a matmul core's cb_send and lands arrivals in a remote core's cb_arrival
# at its own get_write_ptr() of the same CB.
CB_SEND = 0  # a core's finished step block (bf16): the partial to forward, or the final block
CB_ARRIVAL = 1  # G-1 slots: the upstream chip's same-core block for steps 1 .. G-1 (bf16, landed by the fabric)
CB_ACT_KWIN = 2  # activation K-window (m_c x kb), multicast across the grid row
CB_W_KWIN = 3  # weight K-window (kb x n_c), multicast down the grid column
CB_INTERM = 4  # fp32 partial (packer L1 accumulation over the K-blocks)
CB_PORT_CHUNKS = 5  # port cores: the gathered rows of one source core, one fabric packet per row

# Program-local semaphores (defined on every op core, same address everywhere).
SEM_SRC_READY = 0  # on ports: +1 per (source core, step) whose cb_send holds the step block
SEM_CONSUMED = 1  # on matmul cores: +1 per step once the port has read cb_send
SEM_MCAST_FIRST = 2  # the two Mcast channels take ids from here

EAST, WEST = 0, 1
TILE = 32

# Knobs (single source of truth; op_design.md "Axes" / "Buffer-depth knobs").
# Measured on the perf case (fastest chip, staggered senders, Phase 0 helper compute): kb 8 1400 us, kb 12 1389
# (noise); depth 3/3 1399; fp32 full-sync DEST with 4x2 subblocks 1597 (worse). Perf 1 (raw row-MOP loop, S = 1 K-window
# per pack): kb 12 flat, DEST-resident super-blocks S 2 (depth 4) -3 us for +366 KB L1, S 3 at depth 4 +550 us (the
# feed starves: super-blocks need depth >= 2 S), full-sync 4x2 / 8x1 slower (perf_experiments/mm_compute_inner_loop).
KB_CAP = 8  # K-block tiles (largest divisor of Kt <= cap)
# Perf 2 (balanced split, raw loop, feed co-critical): depth 3 / 3 1127.0 us vs 2 / 2 1147.7 (fastest chip); 2 / 3 1147.4,
# 3 / 2 1130.5, 3 / 4 1126.8, 4 / 4 1126.3 (ties): the activation depth is the lever (a third A slot lets the row
# sender read and multicast K-block b+2 while the slowest row core still holds b). +180 KB L1 (1.14 MB of 1.46).
ACT_DEPTH = 3
W_DEPTH = 3
FULL_SYNC = False
# Multicast senders staggered across lines (row r's A sender at grid column r mod Gc, column c's W sender at grid row
# c mod Gr), so the DRAM reads of the 10 A lines (and 11 W lines) enter the grid through different NoC columns / rows
# instead of all through column 0 / row 0. Measured: 2040 -> 1400 us (fastest chip).
STAGGER = True
PORT_DEPTH = 2  # source-core blocks buffered on a port
NUM_HEADERS = 8
# Output tail (Perf 2, perf_experiments/output_tail + output_tail_v2): the last step's last TAIL_LAG K-windows run part
# by part (rows of the first half of the row groups first: their arrival add and output write overlap the second half's
# windows; no re-feed, the windows stay in the act / W CBs), each final row is written as soon as it is packed, and the
# write is split over both NoCs (the reader, NCRISC / NoC0, idle after the activation feed, takes the rows of
# `_nc_rows`). Measured on the perf case (fastest chip): 1085.7 -> 1071.4 us (output_tail_v2, two sessions, both
# orders); M 1920 (two parts of 3 rows) 824.0 -> 813.6; M 1280 (one row group: one part, streamed split write only)
# 556.0 -> 552.3. output_tail at 4ee93c5: lag 1 / 2 / 4, odd rows / {1, 3} on NoC0 and a rotated write order were worse
# or flat; output_tail_v2: odd rows on NoC0 1073.4 vs {1, 3, 7} 1071.4.
TAIL_LAG = 3


def _tail_lag(nkb, steps):
    """The largest D <= TAIL_LAG for which the last D K-windows of the call sit contiguously (no wrap) in the act and W
    CBs (window g of the call occupies slot g mod depth, nothing is pushed before the first), so part 2 can re-read them
    at offsets from the CB front, and none is a step's first window. 0: one part."""
    if steps < 2:
        return 0
    total = steps * nkb
    for d in range(min(TAIL_LAG, ACT_DEPTH, W_DEPTH, nkb - 1), 0, -1):
        if all((total - d) % dp + d <= dp for dp in (ACT_DEPTH, W_DEPTH)):
            return d
    return 0


def _nc_rows(m_c, th):
    """Rows (bit mask) of the final block the reader writes over NoC0: in a part the compute still overlaps (rows < th)
    the odd rows; in the final part (rows th .. m_c-1; the whole block when th >= m_c) the rows at positions 3 mod 4
    (one in four; the last row of a final part of 2..3 rows). Measured (8-row blocks, th 4): {1, 3, 7} 1071.4 us vs odd
    rows 1073.4 (output_tail_v2); at 4ee93c5 {1, 3, 7} 1117.3 vs odd rows 1120.1 vs {1, 3} 1121.4 (output_tail)."""
    th = th if th < m_c else 0
    mask = sum(1 << i for i in range(1, th, 2))
    last = [i for i in range(th, m_c) if (i - th) % 4 == 3] or ([m_c - 1] if m_c - th >= 2 else [])
    return mask | sum(1 << i for i in last)

_SEM_CACHE = {}


def _split(extent, parts):
    """(sizes, offsets) of `extent` cut into `parts` near-equal pieces, the larger ones first."""
    base, rem = divmod(extent, parts)
    sizes = [base + 1] * rem + [base] * (parts - rem)
    offs = [sum(sizes[:i]) for i in range(parts)]
    return sizes, offs


def _cut_strips(X, m, n_e, c_e, c_w, cap_w):
    """The X leftover columns (m rows each, column-major) cut into row strips: up to n_e E strips of <= c_e rows first,
    then W strips of <= c_w rows (a strip never crosses a column). (E strips, W strips) as (column, first row, rows), or
    None when more than cap_w W strips would be needed."""
    strips = ([], [])
    j = r = 0
    while j < X:
        side = 0 if len(strips[0]) < n_e else 1
        if side == 1 and len(strips[1]) == cap_w:
            return None
        h = min(c_e if side == 0 else c_w, m - r)
        strips[side].append((j, r, h))
        r += h
        if r == m:
            j, r = j + 1, 0
    return strips


@functools.lru_cache(maxsize=None)
def _shared_split(NB, Gc_e, Gc_w, m):
    """The busiest-core-minimizing split of an owner block (NB columns, m rows per grid row) over Gc_e E and Gc_w W grid
    columns: (key, be, bw, E strips, W strips) or None when some grid column would get no main column (NB < Gc_e + Gc_w).
    Every E grid column computes be main columns, every W one bw; the X leftover columns (block columns
    Gc_e be + Gc_w bw .. NB-1) are cut into row strips, one per grid column at most (E strips on the first E grid columns,
    W strips on the first W grid columns). Key: (busiest core's tiles, busiest core holds a strip, link imbalance)."""
    best = None
    for be in range(1, NB // Gc_e + 1):
        for bw in range(1, (NB - Gc_e * be) // Gc_w + 1):
            X = NB - Gc_e * be - Gc_w * bw
            # a strip lies in one column: X columns need >= X strips; the main columns alone bound the busiest core
            if X > Gc_e + Gc_w or (best is not None and m * max(be, bw) > best[0][0]):
                continue
            for n_e in range(0, Gc_e + 1) if X else (0,):
                for c_e in range(1, m + 1) if n_e else (m,):
                    for c_w in range(1, m + 1) if X else (m,):
                        cut = _cut_strips(X, m, n_e, c_e, c_w, Gc_w)
                        if cut is None:
                            continue
                        es, ws = cut
                        if len(es) < n_e or (not ws and c_w != m):  # duplicates of a smaller n_e / any c_w
                            continue
                        he = max((h for _, _, h in es), default=0)
                        hw = max((h for _, _, h in ws), default=0)
                        busy_e, busy_w = m * be + he, m * bw + hw
                        busiest = max(busy_e, busy_w)
                        strip_on_busiest = (busy_e == busiest and he > 0) or (busy_w == busiest and hw > 0)
                        load_e = m * Gc_e * be + sum(h for _, _, h in es)
                        load_w = m * Gc_w * bw + sum(h for _, _, h in ws)
                        key = (busiest, strip_on_busiest, abs(load_e - load_w))
                        if best is None or key < best[0]:
                            best = (key, be, bw, tuple(es), tuple(ws))
    return best


def _balanced_columns(NB, Gc_e, Gc_w, m, dest_tiles):
    """The shared-leftover split (`_shared_split`) as one geometry dict per grid column (E columns first): main
    columns [col, col + wc), strip (er0, erh) of block column ecol. None when inexpressible."""
    best = _shared_split(NB, Gc_e, Gc_w, m)
    if best is None:
        return None
    _, be, bw, es, ws = best
    main = Gc_e * be + Gc_w * bw
    geo = [dict(d=EAST, col=i * be, wc=be, er0=0, erh=0, ecol=0, wcomp=be) for i in range(Gc_e)]
    geo += [dict(d=WEST, col=Gc_e * be + i * bw, wc=bw, er0=0, erh=0, ecol=0, wcomp=bw) for i in range(Gc_w)]
    for i, (j, r0, h) in enumerate(es):
        geo[i].update(er0=r0, erh=h, ecol=main + j)
    for i, (j, r0, h) in enumerate(ws):
        geo[Gc_e + i].update(er0=r0, erh=h, ecol=main + j)
    return geo


def _legacy_columns(NB, Gc_e, Gc_w):
    """The Phase-0 split: halves (NB + 1) // 2 / NB // 2, ceil-split per grid column (padded to the widest)."""
    half = [(NB + 1) // 2, NB // 2]
    e_sizes, e_offs = _split(half[0], Gc_e)
    w_sizes, w_offs = _split(half[1], Gc_w)
    geo = [dict(d=EAST, col=o, wc=n, er0=0, erh=0, ecol=0) for n, o in zip(e_sizes, e_offs)]
    geo += [dict(d=WEST, col=half[0] + o, wc=n, er0=0, erh=0, ecol=0) for n, o in zip(w_sizes, w_offs)]
    return geo


def _strip_chunk(erh, dest_tiles):
    """Rows per strip subblock: the largest divisor of erh that fits DEST."""
    return max(h for h in range(1, min(erh, dest_tiles) + 1) if erh % h == 0)


def _divisor_at_most(n, cap):
    return max(d for d in range(1, min(n, cap) + 1) if n % d == 0)


def _subblock(m_c, n_c, dest_tiles):
    """Largest subblock that fits DEST; ties prefer a single reuse row (h == 1 or w == 1: the Blackhole row MOP then
    writes the DEST offset once per K-window and runs one MOP per inner step), then the taller one. Measured (8x6
    block, raw row-MOP loop, per ring step): 4x1 308.5 us vs 2x2 313.0 (perf_experiments/mm_compute_inner_loop)."""
    best = None
    for h in range(1, m_c + 1):
        for w in range(1, n_c + 1):
            if m_c % h or n_c % w or h * w > dest_tiles:
                continue
            key = (h * w, min(h, w) == 1, h)
            if best is None or key > best[0]:
                best = (key, (h, w))
    return best[1]


def _groups(mesh_shape, cluster_axis):
    rows, cols = mesh_shape
    if cluster_axis == 1:
        return [[(r, c) for c in range(cols)] for r in range(rows)]
    return [[(r, c) for r in range(rows)] for c in range(cols)]


def plan_call(mesh, a, w, *, cluster_axis, num_links):
    """Everything per call that depends on the shapes, the cluster and the grid (no tensors kept)."""
    mesh_shape = tuple(mesh.shape)
    G = mesh_shape[cluster_axis]
    groups = _groups(mesh_shape, cluster_axis)
    node = lambda coord: mesh.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    # links per hop, discovered: every chip to its ring neighbours
    links = {}
    for grp in groups:
        for s, coord in enumerate(grp):
            for d, peer in ((EAST, grp[(s + 1) % G]), (WEST, grp[(s - 1) % G])):
                links[(coord, d)] = list(ttnn.get_forwarding_link_indices(mesh, node(coord), node(peer)))
    usable = min(len(v) for v in links.values())
    L = usable if num_links is None else num_links
    if L < 1 or L > usable:
        raise ValueError(f"matmul_reduce_scatter: num_links={num_links} but each ring hop has {usable} usable link(s)")

    grid = mesh.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    if gx < 3 or 2 * L > gy:
        raise ValueError(f"matmul_reduce_scatter: worker grid {gx}x{gy} too small for {2 * L} port cores")
    Gc, Gr = gx - 1, gy
    Mt, Kt, Nt = a.shape[-2] // TILE, a.shape[-1] // TILE, w.shape[-1] // TILE
    NB = Nt // G  # tiles of one owner block (scatter_dim -1: a column stripe)
    Gc_e = Gc // 2
    Gc_w = Gc - Gc_e
    m_sizes, m_offs = _split(Mt, Gr)
    m_c = max(m_sizes)
    dest_tiles = 8 if FULL_SYNC else 4  # fp32 DEST: 4 tiles half sync, 8 full sync
    cols = _balanced_columns(NB, Gc_e, Gc_w, m_c, dest_tiles)
    if cols is not None:
        n_c = max(c["wc"] + (1 if c["erh"] else 0) for c in cols)
    else:  # inexpressible balance (an owner block narrower than the grid: a grid column would get no main column):
        # the Phase-0 ceil split of the halves, padded n_c-wide blocks
        cols = _legacy_columns(NB, Gc_e, Gc_w)
        n_c = max(c["wc"] for c in cols)
        for c in cols:
            c["wcomp"] = n_c
    col_dir = [c["d"] for c in cols]
    kb = _divisor_at_most(Kt, KB_CAP)
    tile_bytes = ttnn.tile_size(ttnn.bfloat16)
    pkt_tiles = max(1, ttnn.get_tt_fabric_max_payload_size_bytes() // tile_bytes)
    if n_c > pkt_tiles:
        raise ValueError(f"matmul_reduce_scatter: a core row of {n_c} tiles exceeds one fabric packet ({pkt_tiles})")
    bands_sizes, bands_offs = _split(Gr, L)  # link l serves grid rows [off, off + size)
    band_of = {}
    for l in range(L):
        for y in range(bands_offs[l], bands_offs[l] + bands_sizes[l]):
            band_of[y] = l
    ports = {(d, l): ttnn.CoreCoord(gx - 1, d * L + l) for d in (EAST, WEST) for l in range(L)}
    return dict(
        G=G, L=L, groups=groups, links=links, gx=gx, gy=gy, Gc=Gc, Gr=Gr, Mt=Mt, Kt=Kt, Nt=Nt, NB=NB,
        cols=cols, col_dir=col_dir, m_sizes=m_sizes, m_offs=m_offs, m_c=m_c, dest_tiles=dest_tiles,
        n_c=n_c, kb=kb, nkb=Kt // kb, band_of=band_of, ports=ports, cluster_axis=cluster_axis,
    )


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _rect(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _cb(index, num_pages, page_size, dtype, core_ranges):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def _global_sems(mesh, all_cores):
    """(arrival counter, ready counter): global semaphores, same address on every chip, created once per mesh and
    core set. The initial value is written by a blocking mesh write, so no chip can see a stale value."""
    key = (id(mesh), tuple(sorted((c.x, c.y) for c in all_cores)))
    if key not in _SEM_CACHE:
        crs = _crs(all_cores)
        _SEM_CACHE[key] = (mesh, ttnn.create_global_semaphore(mesh, crs, 0), ttnn.create_global_semaphore(mesh, crs, 0))
    _, arrival, ready = _SEM_CACHE[key]
    return arrival, ready


def _a_sender(x, y, Gc):
    """Whether matmul core (x, y) reads + multicasts its grid row's activation windows (group y, member x)."""
    return int(x == (y % Gc if STAGGER else 0))


def _w_sender(x, y, Gr):
    """Whether matmul core (x, y) reads + multicasts its grid column's weight windows (group x, member y)."""
    return int(y == (x % Gr if STAGGER else 0))


def _dm(processor, noc):
    return ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc)


def build_mesh_program(mesh, plan, a, w, out, compute_config):
    G, L, Gc, Gr = plan["G"], plan["L"], plan["Gc"], plan["Gr"]
    m_c, n_c, kb, nkb, NB = plan["m_c"], plan["n_c"], plan["kb"], plan["nkb"], plan["NB"]
    Kt, Nt = plan["Kt"], plan["Nt"]
    ports = plan["ports"]
    a_tile = int(a.buffer_aligned_page_size())
    w_tile = int(w.buffer_aligned_page_size())
    o_tile = int(out.buffer_aligned_page_size())
    block = m_c * n_c

    mm_cores = [ttnn.CoreCoord(x, y) for y in range(Gr) for x in range(Gc)]
    port_cores = [ports[(d, l)] for d in (EAST, WEST) for l in range(L)]
    all_cores = mm_cores + port_cores
    mm_crs = _rect(0, 0, Gc - 1, Gr - 1)
    port_crs = _crs(port_cores)
    all_crs = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(Gc - 1, Gr - 1))] + [ttnn.CoreRange(c, c) for c in port_cores]
    )
    arrival_sem, ready_sem = _global_sems(mesh, all_cores)
    arrival_addr = int(ttnn.get_global_semaphore_address(arrival_sem))
    ready_addr = int(ttnn.get_global_semaphore_address(ready_sem))
    virt = lambda c: mesh.worker_core_from_logical_core(c)
    node = lambda coord: mesh.get_fabric_node_id(ttnn.MeshCoordinate(*coord))

    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    a_addr, w_addr, o_addr = int(a.buffer_address()), int(w.buffer_address()), int(out.buffer_address())

    # per-core geometry (identical on every chip)
    geo = {}
    for y in range(Gr):
        for x in range(Gc):
            c = plan["cols"][x]
            mr = plan["m_sizes"][y]
            # the strip's real rows on this core (a ragged last grid row may cut it); pad rows are computed, never sent
            erh = max(0, min(c["er0"] + c["erh"], mr) - c["er0"]) if c["erh"] else 0
            geo[(x, y)] = dict(
                d=c["d"], l=plan["band_of"][y], m0=plan["m_offs"][y], mr=mr, col=c["col"], wc=c["wc"],
                er0=c["er0"], erh=erh, ecol=c["ecol"], pkts=mr if c["wc"] > 0 else erh,  # one packet per real row
            )
    port_src = {key: [] for key in ports}
    for y in range(Gr):
        for x in range(Gc):
            g = geo[(x, y)]
            if g["pkts"] > 0:
                port_src[(g["d"], g["l"])].append((x, y))

    # output tail: rows of the final block's first part per grid column (half its compute group's row groups; m_c:
    # one part, when the block has a single row group or the trailing windows do not sit contiguously in the CBs)
    lag = _tail_lag(nkb, G)
    tail_h, tail_lag = {}, {}
    for x in range(Gc):
        gh, _ = _subblock(m_c, plan["cols"][x]["wcomp"], plan["dest_tiles"])
        n_rg = m_c // gh
        two = lag > 0 and n_rg >= 2
        tail_h[x] = (n_rg // 2) * gh if two else m_c
        tail_lag[x] = lag if two else 0
    nc_rows = {x: _nc_rows(m_c, tail_h[x]) for x in range(Gc)}

    row_mop = mesh.arch() == ttnn.device.Arch.BLACKHOLE  # the matmul row MOP is Blackhole-only (bit-identical)
    fidelity = compute_config.math_fidelity
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False, dst_full_sync_en=FULL_SYNC
    )

    # stage zones (kernels' MaybeDeviceZoneScope) for per-stage breakdowns; off for the whole-op perf protocol
    zones = [("MRS_STAGE_ZONES", "1")] if os.environ.get("TT_MRS_ZONES") == "1" else []
    # perf-only ablation switches (stub a stage's payload, keep its synchronization; output is wrong by design):
    # TT_MRS_ABLATE = comma list of mm (matmul + add), read (DRAM reads), mcast (multicast payload), fabric (port
    # gather + fabric payload), out (output write). Never set outside a breakdown run.
    ablate = [a for a in os.environ.get("TT_MRS_ABLATE", "").split(",") if a]
    zones = zones + [(f"MRS_ABL_{a.upper()}", "1") for a in ablate]
    if "mm" in ablate:
        zones = zones + [("SKIP_COMPUTE", "1"), ("CKL_ELTWISE_CHAIN_SKIP_COMPUTE", "1")]

    mesh_desc = ttnn.MeshProgramDescriptor()
    for grp in plan["groups"]:
        for s, coord in enumerate(grp):
            program = ttnn.ProgramDescriptor()
            program.cbs = [
                _cb(CB_SEND, block, o_tile, ttnn.bfloat16, all_crs),
                _cb(CB_ARRIVAL, (G - 1) * block, o_tile, ttnn.bfloat16, all_crs),
                _cb(CB_ACT_KWIN, ACT_DEPTH * m_c * kb, a_tile, a.dtype, mm_crs),
                _cb(CB_W_KWIN, W_DEPTH * kb * n_c, w_tile, w.dtype, mm_crs),
                _cb(CB_INTERM, block, ttnn.tile_size(ttnn.float32), ttnn.float32, mm_crs),
                _cb(CB_PORT_CHUNKS, PORT_DEPTH * block, o_tile, ttnn.bfloat16, port_crs),
            ]
            program.semaphores = [
                ttnn.SemaphoreDescriptor(SEM_SRC_READY, ttnn.CoreType.WORKER, all_crs, 0),
                ttnn.SemaphoreDescriptor(SEM_CONSUMED, ttnn.CoreType.WORKER, all_crs, 0),
            ]

            # ---- matmul reader (NCRISC, NoC0): the activation feed, A across rows (staggered senders) ----
            owners = [((s - 1 - t) % G, (s + 1 + t) % G) for t in range(G)]
            reader_ct = [CB_ACT_KWIN, m_c, kb, nkb, G, Kt, a_tile]
            reader_tail_ct = [CB_SEND, n_c, o_tile, *o_ct]  # the output tail's rows on NoC0
            readers = []
            for a_sends in (1, 0):
                members = [(x, y) for y in range(Gr) for x in range(Gc) if _a_sender(x, y, Gc) == a_sends]
                if not members:
                    continue
                rt = ttnn.RuntimeArgs()
                for x, y in members:
                    g = geo[(x, y)]
                    rt[x][y] = [a_addr, g["m0"], g["mr"], g["wc"], g["col"], NB, g["er0"], g["erh"], g["ecol"],
                                nc_rows[x], o_addr]
                readers.append(
                    ttnn.KernelDescriptor(
                        kernel_source=READER,
                        core_ranges=_crs([ttnn.CoreCoord(x, y) for x, y in members]),
                        compile_time_args=[a_sends, *reader_ct, *a_ct, *reader_tail_ct],
                        defines=zones,
                        runtime_args=rt,
                        config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
                    )
                )
            place = ttnn.McastSenderPlacement.Staggered if STAGGER else ttnn.McastSenderPlacement.Uniform
            mc_a = ttnn.Mcast(
                mesh, ttnn.McastConfig(handshake=True), mm_crs, Gc, ttnn.McastFixedSenderConfig(sender_index=0, placement=place),
                ttnn.McastCoreOrder.RowMajor,
            )
            # the weight channel runs on the matmul writers (BRISC) on NoC1 (Perf 2, perf_experiments/w_feed_brisc)
            mc_w = ttnn.Mcast(
                mesh, ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=True), mm_crs, Gr,
                ttnn.McastFixedSenderConfig(sender_index=0, placement=place), ttnn.McastCoreOrder.ColumnMajor,
            )
            mc_a.attach(program, "a", readers, SEM_MCAST_FIRST)

            # ---- compute: one kernel per (main width, strip rows) — the main block m_c x wcomp + an optional strip ----
            groups = {}
            for x in range(Gc):
                c = plan["cols"][x]
                groups.setdefault((c["wcomp"], c["erh"], tail_lag[x], tail_h[x]), []).append(x)
            computes = []
            for (wcomp, serh, tlag, th), xs in sorted(groups.items()):
                gh, gw = _subblock(m_c, wcomp, plan["dest_tiles"])
                sh = _strip_chunk(serh, plan["dest_tiles"]) if serh else 1
                crt = ttnn.RuntimeArgs()
                for x in xs:
                    for y in range(Gr):
                        crt[x][y] = [plan["cols"][x]["er0"]]
                # whole grid columns: one rectangle per column (merged), not one range per core (dispatch cost)
                col_crs = ttnn.CoreRangeSet([])
                for x in xs:
                    col_crs = col_crs.merge(_rect(x, 0, x, Gr - 1))
                computes.append(
                    ttnn.KernelDescriptor(
                        kernel_source=COMPUTE,
                        core_ranges=col_crs,
                        compile_time_args=[
                            CB_ACT_KWIN, CB_W_KWIN, CB_INTERM, CB_SEND, CB_ARRIVAL, m_c, n_c, kb, nkb, gh, gw, G,
                            wcomp, serh, sh, int(row_mop), tlag, th,
                        ],
                        defines=zones,
                        runtime_args=crt,
                        config=cfg,
                    )
                )

            # ---- matmul writer (BRISC, NoC1): the weight feed (W down columns, staggered senders) + the step
            # bookkeeping (port handoff, arrival slots) polled between the W rounds + the output; one kernel per W role
            writers = []
            for w_sends in (1, 0):
                members = [(x, y) for y in range(Gr) for x in range(Gc) if _w_sender(x, y, Gr) == w_sends]
                if not members:
                    continue
                wr_rt = ttnn.RuntimeArgs()
                for x, y in members:
                    g = geo[(x, y)]
                    c = plan["cols"][x]
                    pv = virt(ports[(g["d"], g["l"])])
                    # W window: wc main columns, then this grid column's strip column (if any) at window column wc
                    sw = 1 if c["erh"] else 0
                    wr_rt[x][y] = [
                        o_addr, arrival_addr, pv.x, pv.y, g["m0"], g["mr"], g["wc"], g["col"], NB, g["pkts"],
                        g["er0"], g["erh"], g["ecol"], w_addr, sw, c["ecol"] - g["col"] if sw else 0,
                        *[owners[t][g["d"]] * NB + g["col"] for t in range(G)], nc_rows[x],
                    ]
                writers.append(
                    ttnn.KernelDescriptor(
                        kernel_source=WRITER,
                        core_ranges=_crs([ttnn.CoreCoord(x, y) for x, y in members]),
                        compile_time_args=[
                            CB_SEND, CB_ARRIVAL, m_c, n_c, G, o_tile, SEM_SRC_READY, SEM_CONSUMED, *o_ct,
                            w_sends, CB_W_KWIN, kb, nkb, Nt, w_tile, W_DEPTH, *w_ct,
                        ],
                        defines=zones,
                        runtime_args=wr_rt,
                        config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
                    )
                )
            mc_w.attach(program, "w", writers, mc_a.next_semaphore_id())

            # ---- ports ----
            pr_rt, ps_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for (d, l), core in ports.items():
                words = []
                for x, y in port_src[(d, l)]:
                    v = virt(ttnn.CoreCoord(x, y))
                    g = geo[(x, y)]
                    # two words per source core: (x, y, rows, main cols), (strip first row, strip rows)
                    words.append(v.x | (v.y << 8) | (g["mr"] << 16) | (g["wc"] << 24))
                    words.append(g["er0"] | (g["erh"] << 8))
                pr_rt[core.x][core.y] = [len(words) // 2, *words]
                peer = grp[(s + 1) % G] if d == EAST else grp[(s - 1) % G]
                pn = node(peer)
                rv = virt(ports[(1 - d, l)])  # the downstream port that writes into this chip
                conn = list(
                    ttnn.setup_fabric_connection(mesh, node(coord), pn, plan["links"][(coord, d)][l], program, core)
                )
                ps_rt[core.x][core.y] = [
                    arrival_addr, ready_addr, rv.x, rv.y, int(pn.mesh_id), int(pn.chip_id), len(words) // 2, *words,
                    *conn,
                ]
            port_reader = ttnn.KernelDescriptor(
                kernel_source=READER,
                core_ranges=port_crs,
                compile_time_args=[CB_SEND, CB_PORT_CHUNKS, m_c, n_c, G, o_tile, SEM_SRC_READY, SEM_CONSUMED],
                defines=[("MRS_PORT", "1"), *zones],
                runtime_args=pr_rt,
                config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
            )
            port_sender = ttnn.KernelDescriptor(
                kernel_source=WRITER,
                core_ranges=port_crs,
                compile_time_args=[CB_PORT_CHUNKS, CB_ARRIVAL, m_c, n_c, G, o_tile, NUM_HEADERS],
                defines=[("MRS_PORT", "1"), *zones],
                runtime_args=ps_rt,
                config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
            )
            program.kernels = [*readers, *computes, *writers, port_reader, port_sender]
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = program
    return mesh_desc
