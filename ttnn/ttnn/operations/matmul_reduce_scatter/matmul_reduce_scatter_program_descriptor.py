# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Program descriptor of matmul_reduce_scatter: one ProgramDescriptor per chip, collected in a MeshProgramDescriptor,
launched as ONE ttnn.generic_op.

Per chip (op_design.md): a grid_m x grid_n matmul rectangle (reader / compute / writer) and 2 L port cores on the
transport strip (port reader / port sender). Every slot index comes from kernels/matmul_reduce_scatter_args.hpp,
mirrored by the constants below (keep the two in sync).

Persistent per-mesh resources (created once, then one synchronize so every counter is zero before any chip's first
increment): 4 global semaphores (arrivals fwd / bwd, ready, credit) on the full grid and the mailbox (16 B per matmul
core, replicated height-sharded L1 on the full grid). Never per call.
"""

from __future__ import annotations

import torch
import ttnn

from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter_planner as planner
from ttnn.operations.matmul_reduce_scatter.matmul_reduce_scatter_planner import BWD, FIN, FWD, div_up

KERNEL_DIR = "ttnn/ttnn/operations/matmul_reduce_scatter/kernels"

# --- kernels/matmul_reduce_scatter_args.hpp mirror ----------------------------------------------------------------
CB_ACT_K_WINDOW, CB_WEIGHT_K_WINDOW, CB_PARTIAL_HOLD, CB_FINISHED = 0, 1, 2, 3
CB_ARRIVALS_FWD, CB_ARRIVALS_BWD, CB_PORT_CHUNKS, CB_ZERO = 4, 5, 6, 7
SEM_CONSUMED_FWD, SEM_CONSUMED_BWD, SEM_FREED = 0, 1, 2
SEM_READS_ROLE, SEM_READS_GO, SEM_READS_DONE = 3, 4, 5  # matmul cores only (the W-read handoff)
KIND_FWD, KIND_BWD, KIND_FIN = 0, 1, 2
ROLE_LAG_SHIFT = 8
READER_CT_COUNT = 37
COMPUTE_CT_COUNT = 18
WRITER_CT_COUNT = 16
PORT_CT_COUNT = 14
PORT_SENDER_RT_COUNT = 15
PORT_READER_RT_COUNT = 3

# W DRAM-read NoC override (None: the in-tree choice, NoC1 for the resident regime). The writer (BRISC) owns NoC1 too,
# so with W reads on NoC1 the watcher's end-of-kernel NoC-idle assert on BRISC (brisck.cc NKFW) trips under --dev: a
# debug-only false positive (its read counter includes the reader's reads). Set 0 for --dev runs and A/B measurements.
W_READ_NOC_OVERRIDE = None

TILE_BYTES = 2048  # bf16 staging tile
HOLD_TILE_BYTES = 4096  # fp32


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _rect(c0, c1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c0, c1)])


# --- persistent per-mesh resources -----------------------------------------------------------------------------------

_RESOURCES = {}


def mesh_resources(mesh_device):
    """{"sems": (arr_fwd, arr_bwd, ready, credit) handles, "mailbox": tensor}, created once per mesh. The caller keeps
    the handles alive for as long as the mesh (cached programs keep only their addresses)."""
    key = id(mesh_device)
    res = _RESOURCES.get(key)
    if res is not None and res["mesh"] is mesh_device:
        return res
    g = mesh_device.compute_with_storage_grid_size()
    grid = _rect(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))
    n = g.x * g.y
    sems = tuple(ttnn.create_global_semaphore(mesh_device, grid, 0, ttnn.BufferType.L1) for _ in range(4))
    words = n * planner.MAILBOX_STRIDE // 4
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (1, words), ttnn.ShardOrientation.ROW_MAJOR),
    )
    mailbox = ttnn.from_torch(
        torch.zeros((n, words), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=mem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    # One-time setup, not per call: every counter and mailbox slot is zero on every chip before any chip's first call
    # can increment a neighbour's.
    ttnn.synchronize_device(mesh_device)
    res = {"mesh": mesh_device, "sems": sems, "mailbox": mailbox}
    _RESOURCES[key] = res
    return res


# --- port placement and multicast senders ---------------------------------------------------------------------------


def spread_ports(strip, gx, num_links):
    """{(direction, link): logical core}: down the last column (column strip) or evenly along row 0 (row strip)."""
    cores = {}
    n = 2 * num_links
    for i in range(n):
        key = (i % 2, i // 2)
        if strip == planner.STRIP_COL:
            cores[key] = ttnn.CoreCoord(gx - 1, i)
        else:
            cores[key] = ttnn.CoreCoord(min(gx - 1, (2 * i + 1) * gx // (2 * n)), 0)
    return cores


def plan_mcast_senders(disjoint, grid_m, grid_n, a_two_parts, w_two_parts, a_per_row, w_per_row):
    """Families a, a2, b, b2: (prefix, per_row, start or None). Senders diagonal; the resident regime shifts each W
    family's start to overlap the senders already placed the least."""

    def cores(is_a, start):
        if is_a:
            return {(gm, (start + gm) % grid_n) for gm in range(grid_m)}
        return {((start + gn) % grid_m, gn) for gn in range(grid_n)}

    families = [
        ("a", True, False, a_per_row, True, grid_n),
        ("a2", True, True, a_per_row, a_two_parts, grid_n),
        ("b", False, False, w_per_row, True, grid_m),
        ("b2", False, True, w_per_row, w_two_parts, grid_m),
    ]
    taken = set()
    plan = []
    for prefix, is_a, second, per_row, active, line_len in families:
        if not active:
            plan.append((prefix, per_row, None))
            continue
        start = line_len // 2 if second else 0
        if disjoint and not is_a:
            nominal = start
            best = None
            for s0 in range(line_len):
                overlap = sum(1 for c in cores(False, s0) if c in taken)
                key = (overlap, (s0 + line_len - nominal) % line_len)
                if best is None or key < best:
                    best = key
                    start = s0
        taken |= cores(is_a, start)
        plan.append((prefix, per_row, start))
    return plan


def unit_walks(sc, d, link_halves):
    """Port (d, l)'s units on a chip: one per entry index where some half of the link holds a block whose role is d."""
    out = []
    for e in range(len(sc.entries[0])):
        blk = (sc.entries[0][e], sc.entries[1][e])
        mask = 0
        for h in range(2):
            rd = sc.roles[blk[h]][h].dir
            if link_halves[h] and rd != FIN and rd == d:
                mask |= 1 << h
        if mask == 0:
            continue
        h1_first = 1 if (mask == 3 and sc.roles[blk[1]][1].is_start and not sc.roles[blk[0]][0].is_start) else 0
        out.append((e, blk, mask, h1_first))
    return out


def _cb(index, pages, page_bytes, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=pages * page_bytes,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)],
    )


def _xy16(c):
    return int(c.x) | (int(c.y) << 16)


# --- link balance and valid-tile sends (Perf 1: transport_balance_links) ----------------------------------
# The link of a matmul core: balanced_links (every (half, link) the same send cost, +-1 core), not k % L (a 30/20 split
# per half when grid_n is even: the 30-core units of a port set the transport's critical path). The port kernels send
# only a core's valid tiles (kernels/matmul_reduce_scatter_trim.hpp; core_send_tiles mirrors it for the balance).
# Measured (kimi_k31_o_proj, Galaxy row): fastest chip 143.07 -> 136.69 us (balance alone -5.0), slowest not regressed.


def valid_ext(blk, chunk, ci, off):
    """the writer's valid_ext: my valid tiles past `off` in chunk ci of an axis"""
    c0 = ci * chunk
    ext = min(blk - c0, chunk)
    return 0 if ext <= off else ext - off


def core_valid(gm, gn, c, *, core_m, core_n, block_m, block_n, chunk_m, chunk_n, n_inner, m_outer):
    """(m_valid, n_valid) of core (gm, gn) in output chunk c (the writer's / port kernels' formula)"""
    im = c // n_inner if m_outer else c % n_inner
    in_ = c % n_inner if m_outer else c // n_inner
    mv = min(valid_ext(block_m, chunk_m, im, gm * core_m), core_m)
    nv = min(valid_ext(block_n, chunk_n, in_, gn * core_n), core_n)
    return mv, nv


def group_packets(mv, nv, rows, cols, hand_rows, chunk_tiles):
    """[[(tile offset, tiles)] per handoff group of hand_rows rows] of one core and chunk: mirrors
    kernels/matmul_reduce_scatter_trim.hpp send_list (hand_rows = rows: one group, the whole-slot trim)"""
    groups = div_up(rows, hand_rows)
    if mv == 0 or nv == 0:
        return [[(0, 1)]] + [[] for _ in range(groups - 1)]
    out = []
    for g in range(groups):
        r0 = g * hand_rows
        mg = max(0, min(mv - r0, hand_rows, rows - r0))
        if mg == 0:
            out.append([])
            continue
        first = r0 * cols
        span = (mg - 1) * cols + nv
        prefix = [(first + o, min(chunk_tiles, span - o)) for o in range(0, span, chunk_tiles)]
        per_row = [
            (first + i * cols + j, min(chunk_tiles, nv - j)) for i in range(mg) for j in range(0, nv, chunk_tiles)
        ]
        if len(prefix) < len(per_row) or (len(prefix) == len(per_row) and span == mg * nv):
            out.append(prefix)
        else:
            out.append(per_row)
    return out


def send_packets(mv, nv, rows, cols, hand_rows, chunk_tiles):
    """[(tile offset, tiles)] of one core and chunk, in group order"""
    return [pk for grp in group_packets(mv, nv, rows, cols, hand_rows, chunk_tiles) for pk in grp]


def choose_hand_rows(*, num_chunks, chunk_tiles, grid_m, grid_n, sb_h, **geo):
    """Rows per handoff group (Perf 2, early_handoff): the smallest multiple of the subblock height (the compute's
    fused finish pushes per subblock row group) whose groups need no more packets than the whole slot, on every core
    and chunk (a packet costs more than its bytes); core_m = the whole-slot handoff."""
    rows, cols = geo["core_m"], geo["core_n"]
    valid = [core_valid(gm, gn, c, **geo) for gm in range(grid_m) for gn in range(grid_n) for c in range(num_chunks)]
    whole = [len(send_packets(mv, nv, rows, cols, rows, chunk_tiles)) for mv, nv in valid]
    for hr in range(sb_h, rows, sb_h):
        if all(len(send_packets(mv, nv, rows, cols, hr, chunk_tiles)) <= w for (mv, nv), w in zip(valid, whole)):
            return hr
    return rows


def core_send_tiles(gm, gn, *, num_chunks, chunk_tiles, hand_rows, **geo):
    total = 0
    for c in range(num_chunks):
        mv, nv = core_valid(gm, gn, c, **geo)
        total += sum(n for _, n in send_packets(mv, nv, geo["core_m"], geo["core_n"], hand_rows, chunk_tiles))
    return total


def balanced_links(n_cores, half, L, cost):
    """[link of core k]: per half, cores by (-cost, k), each to the link with the least cost in this half so far (ties:
    least cost over both halves, then the lower link). Equal costs: a round-robin deal per half that continues where
    the other half stopped."""
    links = [0] * n_cores
    total = [0] * L
    for h in (0, 1):
        load = [0] * L
        for k in sorted((k for k in range(n_cores) if half(k) == h), key=lambda k: (-cost(k), k)):
            l = min(range(L), key=lambda j: (load[j], total[j], j))
            links[k] = l
            load[l] += cost(k)
            total[l] += cost(k)
    return links


# --- the descriptor -------------------------------------------------------------------------------------------------


def create_mesh_program_descriptor(
    mesh_device,
    a,
    w,
    out,
    *,
    plan,
    G,
    cluster_axis,
    ring,
    num_links,
    scatter_dim,
    math_fidelity,
    math_approx_mode,
    group_links,
):
    """group_links: {(coord, peer coord): [link index, ...]} as discovered (ttnn.get_forwarding_link_indices)."""
    res = mesh_resources(mesh_device)
    rows, cols = tuple(mesh_device.shape)
    L = num_links
    gd = plan.grid
    gsz = mesh_device.compute_with_storage_grid_size()
    gx, gy = gsz.x, gsz.y

    a_shape, w_shape = list(a.shape), list(w.shape)
    Mt, Kt, Nt = a_shape[-2] // 32, a_shape[-1] // 32, w_shape[-1] // 32
    block_m = Mt // G if scatter_dim == -2 else Mt
    block_n = Nt if scatter_dim == -2 else Nt // G
    num_waves = 1
    win_m, win_n = gd.core_m, gd.core_n
    num_entries = G * num_waves
    P = plan.P
    core_m, core_n = gd.core_m, gd.core_n
    kb = plan.kb
    assert kb > 0 and Kt % kb == 0, (kb, Kt)
    assert core_m < 256 and core_n < 256 and num_entries < 256, "schedule words pack 8-bit fields"

    sb = planner.choose_subblock(core_m, core_n)
    wave_words = [0 | (0 << 8) | (core_m << 16) | (core_n << 24)]
    wave_mm_words = [core_m | (core_n << 8) | (sb[0] << 16) | (sb[1] << 24)]
    wave_tiles = [core_m * core_n]

    # ---- matmul grid ----
    x0 = 0
    y0 = 1 if gd.strip == planner.STRIP_ROW else 0
    m_on_x = gd.orient == planner.M_ON_X

    def mm_core(gm, gn):
        return ttnn.CoreCoord(x0 + gm, y0 + gn) if m_on_x else ttnn.CoreCoord(x0 + gn, y0 + gm)

    mm_cores = [(gm, gn, mm_core(gm, gn)) for gm in range(gd.grid_m) for gn in range(gd.grid_n)]
    n_cores = len(mm_cores)

    def half(k):
        gm, gn, _ = mm_cores[k]
        if plan.half_split == planner.HALF_N:
            return 1 if gn >= div_up(gd.grid_n, 2) else 0
        if plan.half_split == planner.HALF_M:
            return 1 if gm >= div_up(gd.grid_m, 2) else 0
        return 0 if k < div_up(n_cores, 2) else 1

    # every (half, link) the same send cost (+-1 core): every unit of every port the same bytes
    _geo = dict(
        core_m=core_m,
        core_n=core_n,
        block_m=block_m,
        block_n=block_n,
        chunk_m=plan.chunk_m,
        chunk_n=plan.chunk_n,
        n_inner=plan.n_n if scatter_dim == -1 else plan.n_m,
        m_outer=scatter_dim == -1,
    )
    _nch = plan.n_m * plan.n_n
    _ct = max(1, min(int(ttnn.get_tt_fabric_max_payload_size_bytes()) // TILE_BYTES, P))  # = chunk_tiles below
    hand_rows = choose_hand_rows(
        num_chunks=_nch, chunk_tiles=_ct, grid_m=gd.grid_m, grid_n=gd.grid_n, sb_h=sb[0], **_geo
    )
    _links = balanced_links(
        n_cores,
        half,
        L,
        lambda k: core_send_tiles(
            mm_cores[k][0], mm_cores[k][1], num_chunks=_nch, chunk_tiles=_ct, hand_rows=hand_rows, **_geo
        ),
    )

    def link_of(k):
        return _links[k]

    mm_c0, mm_c1 = mm_core(0, 0), mm_core(gd.grid_m - 1, gd.grid_n - 1)
    mm_crs = _rect(mm_c0, mm_c1)

    ports = spread_ports(gd.strip, gx, L)
    vports = {k: mesh_device.worker_core_from_logical_core(c) for k, c in ports.items()}
    link_halves = [[False, False] for _ in range(L)]
    for k in range(n_cores):
        link_halves[link_of(k)][half(k)] = True
    a_per_row = not m_on_x  # m on x: A lines are columns
    w_per_row = m_on_x

    nkb = Kt // kb
    resident = plan.resident
    senders = 2 if resident else 1
    a_split = div_up(win_m, 2) if senders >= 2 and win_m >= 2 else win_m
    w_split = div_up(kb, 2) if senders >= 2 and kb >= 2 else kb
    rA = 1 if (resident and scatter_dim == -1) else 0
    rW = 1 if (resident and scatter_dim == -2) else 0
    a_pages = core_m * Kt if rA else plan.depths[0] * win_m * kb
    w_pages = Kt * core_n if rW else plan.depths[1] * kb * win_n
    tA = int(a.buffer_aligned_page_size())
    tW = int(w.buffer_aligned_page_size())
    a_row_per_block = block_m if scatter_dim == -2 else 0
    w_col_per_block = block_n if scatter_dim == -1 else 0

    num_chunks = plan.n_m * plan.n_n
    m_outer = 1 if scatter_dim == -1 else 0
    n_inner = plan.n_n if m_outer else plan.n_m
    zone_sets = plan.zone_sets
    credit_chunks = num_chunks - zone_sets if num_chunks > zone_sets else 0
    ring_slots = (zone_sets * plan.sched.slots[FWD], zone_sets * plan.sched.slots[BWD])

    sem_addr = [int(ttnn.get_global_semaphore_address(s)) for s in res["sems"]]
    arr_addr = (sem_addr[0], sem_addr[1])
    ready_addr, credit_addr = sem_addr[2], sem_addr[3]
    mailbox_addr = int(res["mailbox"].buffer_address())
    max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    chunk_tiles = max(1, min(max_payload // TILE_BYTES, P))
    assert planner.PORT_GROUP + 1 <= 8, "port sender headers: PORT_GROUP data headers + 1 credit header"

    a_acc = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_acc = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_acc = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    # ---- compile-time args (order = reader_ct / compute_ct / writer_ct / port_ct enums) ----
    w_noc0_thin_wide = resident and scatter_dim == -1 and not m_on_x and gd.grid_m <= 4 and gd.grid_n >= 10
    reader_ct = [
        CB_ACT_K_WINDOW,
        CB_WEIGHT_K_WINDOW,
        CB_ARRIVALS_FWD,
        CB_ARRIVALS_BWD,
        win_m,
        win_n,
        kb,
        nkb,
        Kt,
        Nt,
        a_row_per_block,
        w_col_per_block,
        rA,
        rW,
        P,
        num_entries,
        tA,
        tW,
        a_pages // (win_m * kb),
        w_pages // (kb * win_n),
        a_split,
        w_split,
        planner.PREFETCH_STEPS,
        1 if resident else 0,  # LOOKAHEAD_AFTER_BARRIER
        0,  # A_READ_NOC
        (1 if (resident and not w_noc0_thin_wide) else 0) if W_READ_NOC_OVERRIDE is None else W_READ_NOC_OVERRIDE,
        num_waves,
        num_chunks,
        n_inner,
        m_outer,
        plan.chunk_m,
        plan.chunk_n,
        block_m,
        block_n,
        CB_FINISHED,  # the reader stores its share of the call's last own block (kernels: own_tail_on_reader)
        planner.DEPTH_HANDOFF,
        TILE_BYTES,
    ]
    assert len(reader_ct) == READER_CT_COUNT
    reader_ct += a_acc + w_acc + o_acc

    compute_ct = [
        CB_ACT_K_WINDOW,
        CB_WEIGHT_K_WINDOW,
        CB_PARTIAL_HOLD,
        CB_FINISHED,
        CB_ARRIVALS_FWD,
        CB_ARRIVALS_BWD,
        win_n,
        kb,
        nkb,
        P,
        num_entries,
        num_waves,
        plan.super_block,
        CB_ZERO,
        num_chunks,
        n_inner,
        1 if resident else 0,
        1 if mesh_device.arch() == ttnn.device.Arch.BLACKHOLE else 0,  # ROW_MOP
    ]
    assert len(compute_ct) == COMPUTE_CT_COUNT

    writer_ct = [
        CB_FINISHED,
        P,
        num_waves,
        block_n,  # OUT_N_TILES
        planner.DEPTH_HANDOFF,
        TILE_BYTES,
        num_entries,
        CB_ZERO,
        num_chunks,
        n_inner,
        m_outer,
        plan.chunk_m,
        plan.chunk_n,
        block_m,
        block_n,
        hand_rows,
    ]
    assert len(writer_ct) == WRITER_CT_COUNT
    writer_ct += o_acc
    # the W-read agent on the writer RISC (kernels/matmul_reduce_scatter_reads.hpp) reads the reader's compile-time block
    writer_ct += reader_ct

    port_ct = [
        CB_PORT_CHUNKS,
        CB_FINISHED,
        P,
        chunk_tiles,
        planner.PORT_GROUP,
        TILE_BYTES,
        planner.DEPTH_HANDOFF,
        planner.MAILBOX_STRIDE,
        max(1, max(sum(1 for k in range(n_cores) if link_of(k) == l) for l in range(L))),  # MAX_CORES
        num_waves,
        1,  # INC_EVERY_WAVE
        num_chunks,
        num_entries,  # ENTRIES_PER_CHUNK
        zone_sets,
    ]
    assert len(port_ct) == PORT_CT_COUNT
    # mrs_trim::ct (kernels/matmul_reduce_scatter_trim.hpp): the port kernels send only each core's valid tiles
    port_ct += [core_m, core_n, gd.grid_n, block_m, block_n, plan.chunk_m, plan.chunk_n, n_inner, m_outer, hand_rows]

    column_major = gd.strip == planner.STRIP_COL
    port_list = [ports[(d, l)] for l in range(L) for d in (BWD, FWD)]
    port_crs = _crs(port_list)
    all_crs = mm_crs.merge(port_crs)
    staging_crs = all_crs

    def coord_at(coord, pos):
        r, c = coord
        return (pos, c) if cluster_axis == 0 else (r, pos)

    def node(coord):
        return mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))

    mesh_desc = ttnn.MeshProgramDescriptor()
    for r in range(rows):
        for c in range(cols):
            coord = (r, c)
            p = coord[cluster_axis]
            peers = [None, None]
            if ring or p + 1 < G:
                peers[FWD] = coord_at(coord, (p + 1) % G)
            if ring or p > 0:
                peers[BWD] = coord_at(coord, (p + G - 1) % G)
            sc = plan.sched.chips[p]
            program = ttnn.ProgramDescriptor()

            # ---- program semaphores, first (ids 0..2 on every core of the program) ----
            program.semaphores = [
                ttnn.SemaphoreDescriptor(
                    id=sid, core_type=ttnn.CoreType.WORKER, core_ranges=all_crs, initial_value=0
                )
                for sid in (SEM_CONSUMED_FWD, SEM_CONSUMED_BWD, SEM_FREED)
            ] + [
                ttnn.SemaphoreDescriptor(id=sid, core_type=ttnn.CoreType.WORKER, core_ranges=mm_crs, initial_value=0)
                for sid in (SEM_READS_ROLE, SEM_READS_GO, SEM_READS_DONE)
            ]

            receivers = [[0] * L, [0] * L]
            for k in range(n_cores):
                for d in (FWD, BWD):
                    receivers[d][link_of(k)] += 0 if not sc.arrivals[half(k)][d] else 1

            ent_words, roles_words, kind_words = [[], []], [[], []], [[], []]
            for h in range(2):
                finish = planner.entry_finish_plan(sc, h)
                assert len(finish) == len(sc.entries[h])
                for i, (mask, lag) in enumerate(finish):
                    b = sc.entries[h][i]

                    def threshold(d):
                        if not (mask >> d) & 1:
                            return 0
                        return sc.thresholds[h][d].get(b, 0)

                    ent_words[h] += [(b // num_waves) | (mask << 16) | (lag << 20), threshold(FWD) | (threshold(BWD) << 16)]
                    roles_words[h].append(mask | (lag << ROLE_LAG_SHIFT))
                    rd = sc.roles[b][h].dir
                    kind_words[h].append(KIND_FIN if rd == FIN else (KIND_FWD if rd == FWD else KIND_BWD))

            reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for k, (gm, gn, core) in enumerate(mm_cores):
                h = half(k)
                l = link_of(k)
                pf = vports[(FWD, l)] if peers[FWD] is not None else None
                pb = vports[(BWD, l)] if peers[BWD] is not None else None
                n_arr = (len(sc.arrivals[h][FWD]), len(sc.arrivals[h][BWD]))
                rep = (pb, pf)  # consumed d arrivals are reported to the port sending back upstream (opposite)
                for d in (FWD, BWD):
                    assert n_arr[d] == 0 or rep[d] is not None, ("arrivals with no port to report to", k)
                reader_rt[core.x][core.y] = [
                    gm * core_m,
                    gn * core_n,
                    n_arr[FWD],
                    n_arr[BWD],
                    n_arr[FWD],
                    n_arr[BWD],
                    _xy16(rep[FWD]) if n_arr[FWD] else 0,
                    _xy16(rep[BWD]) if n_arr[BWD] else 0,
                    h,
                    1 if kind_words[h][-1] == KIND_FIN else 0,  # LAST_FIN
                ]
                compute_rt[core.x][core.y] = [h]
                writer_rt[core.x][core.y] = [
                    gm * core_m,
                    gn * core_n,
                    _xy16(pf) if pf is not None else 0,
                    _xy16(pb) if pb is not None else 0,
                    k * planner.MAILBOX_STRIDE,
                    h,
                ]

            reader = ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/matmul_reduce_scatter_reader.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=mm_crs,
                compile_time_args=reader_ct,
                runtime_args=reader_rt,
                common_runtime_args=[
                    int(a.buffer_address()),
                    int(w.buffer_address()),
                    arr_addr[FWD],
                    arr_addr[BWD],
                    credit_chunks,
                    int(out.buffer_address()),
                ]
                + wave_words
                + ent_words[0]
                + ent_words[1],
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_0_default
                ),
            )
            compute = ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/matmul_reduce_scatter_compute.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=mm_crs,
                compile_time_args=compute_ct,
                runtime_args=compute_rt,
                common_runtime_args=wave_mm_words + roles_words[0] + roles_words[1],
                # the cross-device adds accumulate in fp32 DEST; full sync restores 8-tile fp32 subblocks
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=math_fidelity,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=True,
                    math_approx_mode=math_approx_mode,
                ),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/matmul_reduce_scatter_writer.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=mm_crs,
                compile_time_args=writer_ct,
                runtime_args=writer_rt,
                common_runtime_args=[int(out.buffer_address()), mailbox_addr]
                + wave_words
                + kind_words[0]
                + kind_words[1]
                + [int(w.buffer_address())]
                + ent_words[0]
                + ent_words[1],
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_1_default
                ),
            )

            # ---- multicast families (after the reader's own args) ----
            mc_cfg = ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=True)
            box_w = mm_c1.x - mm_c0.x + 1
            box_h = mm_c1.y - mm_c0.y + 1
            for prefix, per_row, start in plan_mcast_senders(
                resident, gd.grid_m, gd.grid_n, a_split < win_m, w_split < kb, a_per_row, w_per_row
            ):
                if start is None:
                    ttnn.attach_absent_mcast(reader, prefix)
                    continue
                line_len = box_w if per_row else box_h
                sender = ttnn.McastFixedSenderConfig(
                    sender_index=start, placement=ttnn.McastSenderPlacement.Staggered
                )
                order = ttnn.McastCoreOrder.RowMajor if per_row else ttnn.McastCoreOrder.ColumnMajor
                ttnn.Mcast(mesh_device, mc_cfg, mm_crs, line_len, sender, order).attach(
                    program, prefix, [reader], len(program.semaphores)
                )

            # ---- port cores ----
            pr_rt, ps_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            src_node = node(coord)
            for l in range(L):
                for d in (BWD, FWD):
                    if peers[d] is None:
                        continue
                    peer = peers[d]
                    pcore = ports[(d, l)]
                    q = (p + 1) % G if d == FWD else (p + G - 1) % G
                    down = plan.sched.chips[q]
                    opp = 1 - d
                    core_words = []
                    for k in range(n_cores):
                        if link_of(k) != l:
                            continue
                        vc = mesh_device.worker_core_from_logical_core(mm_cores[k][2])
                        core_words.append((int(vc.x) | (int(vc.y) << 8)) | (half(k) << 16) | (k << 20))
                    units = []
                    for e, blk, mask, h1_first in unit_walks(sc, d, link_halves[l]):
                        s0 = down.arrivals[0][d].index(blk[0]) if mask & 1 else 0
                        s1 = down.arrivals[1][d].index(blk[1]) if mask & 2 else 0
                        assert e < 256 and s0 < 256 and s1 < 256
                        units.append(e | (mask << 8) | (h1_first << 10) | (s0 << 16) | (s1 << 24))
                    pr_rt[pcore.x][pcore.y] = (
                        [SEM_CONSUMED_FWD if d == FWD else SEM_CONSUMED_BWD, len(core_words), len(units)]
                        + wave_tiles
                        + core_words
                        + units
                    )
                    send_ready = any(
                        link_halves[l][h] and down.roles[b][h].dir != FIN and down.roles[b][h].dir == opp
                        for b in range(num_entries)
                        for h in range(2)
                    )
                    rv = vports[(opp, l)]  # the peer chip's port that writes into this chip (same placement)
                    peer_node = node(peer)
                    expect = receivers[opp][l]
                    fwd_total = credit_chunks if expect > 0 else 0
                    links = group_links[(coord, peer)]
                    assert l < len(links), f"link {l} of chip {coord} is not usable"
                    args = [
                        CB_ARRIVALS_FWD if d == FWD else CB_ARRIVALS_BWD,
                        arr_addr[d],
                        1 if send_ready else 0,
                        int(rv.x),
                        int(rv.y),
                        int(peer_node.mesh_id),
                        int(peer_node.chip_id),
                        len(core_words),
                        len(units),
                        0 if not units else credit_chunks,
                        expect,
                        fwd_total,
                        ring_slots[d],
                        len(down.arrivals[0][d]),
                        len(down.arrivals[1][d]),
                    ]
                    assert len(args) == PORT_SENDER_RT_COUNT
                    args += wave_tiles + core_words + units
                    args += list(ttnn.setup_fabric_connection(mesh_device, src_node, peer_node, links[l], program, pcore))
                    ps_rt[pcore.x][pcore.y] = args

            port_reader = ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/matmul_reduce_scatter_port_reader.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=port_crs,
                compile_time_args=port_ct,
                runtime_args=pr_rt,
                common_runtime_args=[mailbox_addr],
                # column strip: every port in one column; NoC0 pulls would funnel through it, so pull on NoC1
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1,
                    noc=ttnn.NOC.NOC_1 if column_major else ttnn.NOC.NOC_0,
                ),
            )
            port_sender = ttnn.KernelDescriptor(
                kernel_source=f"{KERNEL_DIR}/matmul_reduce_scatter_port_sender.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=port_crs,
                compile_time_args=port_ct,
                runtime_args=ps_rt,
                common_runtime_args=[ready_addr, credit_addr],
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0,
                    noc=ttnn.NOC.NOC_0 if column_major else ttnn.NOC.NOC_1,
                ),
            )
            program.kernels = [reader, compute, writer, port_reader, port_sender]

            # ---- circular buffers: the staging first, so it sits at the same address on every core and chip ----
            program.cbs = [
                _cb(CB_FINISHED, planner.DEPTH_HANDOFF * P, TILE_BYTES, ttnn.bfloat16, staging_crs),
                _cb(CB_ARRIVALS_FWD, ring_slots[FWD] * P, TILE_BYTES, ttnn.bfloat16, staging_crs),
                _cb(CB_ARRIVALS_BWD, ring_slots[BWD] * P, TILE_BYTES, ttnn.bfloat16, staging_crs),
                _cb(CB_ACT_K_WINDOW, a_pages, tA, a.dtype, mm_crs),
                _cb(CB_WEIGHT_K_WINDOW, w_pages, tW, w.dtype, mm_crs),
                _cb(CB_PARTIAL_HOLD, plan.depth_hold * P, HOLD_TILE_BYTES, ttnn.float32, mm_crs),
                _cb(CB_PORT_CHUNKS, 2 * planner.PORT_GROUP * chunk_tiles, TILE_BYTES, ttnn.bfloat16, port_crs),
                _cb(CB_ZERO, 1, TILE_BYTES, ttnn.bfloat16, mm_crs),
            ]
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc
