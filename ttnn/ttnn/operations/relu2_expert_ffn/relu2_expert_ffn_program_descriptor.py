# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""relu2_expert_ffn program descriptor — I-split, weight-stationary, one dispatch for all 16 experts.

Core roles (row-major over the compute grid):
  * compute cores  = first G*S cores, grouped into G groups of S consecutive cores. Core (g, s) owns
    mm1 columns [g*I_I + s*N1, +N1) of I, the group owns mm2 K-range [g*I_I, +I_I), member s owns
    output columns [s*L_J, +L_J) of L.
  * prep cores     = next N_PREP cores: read row-major x, tilize, multicast each [M_BLK x KB] x block
    to every compute core (rotating sender per block).
See op_design.md for the blocking model and l1_ledger.md for the CB ledger.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

N_EXPERTS = 16
TILE = 32
DEFAULT_GRID = (12, 10)  # Blackhole Galaxy compute grid (used by the shape tagger)

# ---- block / depth knobs (single source of truth) ----
GROUP_SIZE = 8  # S: cores per gather group (= number of output-L slices)
N_PREP = 8  # x-prep cores (rotating multicast senders)
BLOCK_M_TILES = 4  # M_BLK: tile-rows per chunk
MAX_BLOCK_K_TILES = 16  # KB upper bound: x K-block width in tiles
W_DEPTH = 3  # expert weight buffers (prefetch one expert ahead without blocking on the previous one)
X_DEPTH = 2  # x K-block buffers
A_DEPTH = 2  # gathered-a chunk buffers
RED_DEPTH = 2  # reduce-scatter landing buffers
WEIGHT_ISSUE_SPREAD = 1  # 1: next expert's weight reads issued in pieces between x rounds; 0: all at once
MM2_LAG = 0  # 0: mm2 + owner sum right after mm1 of the same chunk; 1: one chunk behind (overlaps gather/reduce)
DEST_TILES = 8  # 16-bit DEST, half sync
L1_BUDGET_BYTES = 1_300_000

# ---- CB indices (semantic names; any distinct slots) ----
CB_META = 0
CB_X = 1
CB_W1 = 2
CB_W2 = 3
CB_H_ACC = 4
CB_A_LOCAL = 5
CB_A_GATHERED = 6
CB_PARTIAL = 7
CB_RED_IN = 8
CB_RED_ZERO = 9
CB_Y = 10
CB_X_RM = 11
CB_X_TILIZED = 12

BF16_TILE = 2048
BF8_TILE = 1088
META_PAGE = 128  # 16 offsets + 16 counts, uint32


def _ceil_div(a, b):
    return -(-a // b)


def derive_geometry(L, I, grid):
    """Pure-shape mapping of (L, I) onto the grid. Returns a dict of knobs, or None if unmappable."""
    if L % TILE or I % TILE:
        return None
    Lt, It = L // TILE, I // TILE
    S = GROUP_SIZE
    if Lt % S:
        return None
    LJ = Lt // S
    if LJ > DEST_TILES:
        return None
    ncores = grid[0] * grid[1]
    gmax = (ncores - N_PREP) // S
    if gmax < 1:
        return None
    N1 = None
    for n in range(1, DEST_TILES + 1):
        if It % (S * n) == 0 and It // (S * n) <= gmax and core_layout(It // (S * n), grid) is not None:
            N1 = n
            break
    if N1 is None:
        return None
    G = It // (S * N1)
    I_I = S * N1
    M = BLOCK_M_TILES
    KB = max(d for d in range(1, min(MAX_BLOCK_K_TILES, Lt) + 1) if Lt % d == 0)
    SB_H = max(d for d in range(1, M + 1) if M % d == 0 and d * N1 <= DEST_TILES)
    T_OWN = _ceil_div(M * LJ, G)
    footprint = (
        X_DEPTH * M * KB * BF16_TILE
        + W_DEPTH * (Lt * N1 + I_I * LJ) * BF8_TILE
        + M * N1 * BF16_TILE
        + 2 * M * N1 * BF8_TILE
        + A_DEPTH * S * M * N1 * BF8_TILE
        + M * LJ * BF16_TILE
        + RED_DEPTH * T_OWN * G * BF16_TILE
        + BF16_TILE
        + 2 * T_OWN * BF8_TILE
        + META_PAGE
    )
    if footprint > L1_BUDGET_BYTES:
        return None
    if core_layout(G, grid) is None:
        return None
    return dict(Lt=Lt, It=It, S=S, LJ=LJ, N1=N1, G=G, I_I=I_I, M=M, KB=KB, SB_H=SB_H, T_OWN=T_OWN, footprint=footprint)


def core_layout(G, grid):
    """Place G gather groups of GROUP_SIZE cores + one prep group of N_PREP cores so that

      * every gather group is a rectangle (the rotating-sender multicast needs it), formed as consecutive
        row-major runs of the a-gather Mcast receiver rectangles, and
      * compute + prep cores together form one rectangle (the x multicast's single receiver group).

    Returns dict(groups=[[(x, y)] * S] * G, prep=[(x, y)] * N_PREP, gather_rects=[((x0, y0), (x1, y1))],
    all_rect=((x0, y0), (x1, y1))) or None.
    """
    gx, gy = grid
    S = GROUP_SIZE
    if S != 8 or N_PREP != 8:
        return None

    def rect_cores(x0, y0, x1, y1):
        return [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]

    if gx >= 8 and G + 1 <= gy:
        # rows of 8: groups are rows 0..G-1 of columns 0-7, prep is row G
        groups = [rect_cores(0, y, 7, y) for y in range(G)]
        prep = rect_cores(0, G, 7, G)
        return dict(groups=groups, prep=prep, gather_rects=[((0, 0), (7, G - 1))], all_rect=((0, 0), (7, G)))
    if gx >= 12 and gy >= 10 and G == 14:
        # 12x10: rows 0-9 of columns 0-7 (10 groups) + four 4x2 blocks in columns 8-11, prep = the fifth block
        groups = [rect_cores(0, y, 7, y) for y in range(10)]
        groups += [rect_cores(8, 2 * i, 11, 2 * i + 1) for i in range(4)]
        prep = rect_cores(8, 8, 11, 9)
        return dict(
            groups=groups,
            prep=prep,
            gather_rects=[((0, 0), (7, 9)), ((8, 0), (11, 7))],
            all_rect=((0, 0), (11, 9)),
        )
    return None


def _rect_crs(rect):
    (x0, y0), (x1, y1) = rect
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _cores_to_crs(cores):
    """Row-major list of (x, y) -> CoreRangeSet of row segments (full consecutive rows merged)."""
    rows = {}
    for x, y in cores:
        rows.setdefault(y, []).append(x)
    segs = []  # (x0, x1, y)
    for y in sorted(rows):
        xs = sorted(rows[y])
        start = prev = xs[0]
        for x in xs[1:]:
            if x != prev + 1:
                segs.append((start, prev, y))
                start = x
            prev = x
        segs.append((start, prev, y))
    # merge vertically-adjacent identical segments
    merged = []
    for x0, x1, y in segs:
        if merged and merged[-1][0] == x0 and merged[-1][1] == x1 and merged[-1][3] == y - 1:
            merged[-1] = (x0, x1, merged[-1][2], y)
        else:
            merged.append((x0, x1, y, y))
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, c), ttnn.CoreCoord(b, d)) for a, b, c, d in merged])


def _cb(index, core_ranges, num_pages, page_size, dtype):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def create_program_descriptor(x, expert_offsets, expert_counts, w1s, w2s, output, compute_kernel_config):
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    L, I = int(x.shape[-1]), int(w1s[0].shape[-1])
    geo = derive_geometry(L, I, (gx, gy))
    assert geo is not None
    Lt, It, S, LJ, N1, G, I_I = geo["Lt"], geo["It"], geo["S"], geo["LJ"], geo["N1"], geo["G"], geo["I_I"]
    M, KB, SB_H, T_OWN = geo["M"], geo["KB"], geo["SB_H"], geo["T_OWN"]

    layout = core_layout(G, (gx, gy))
    compute_cores = [c for grp in layout["groups"] for c in grp]  # group-major, row-major inside a group
    prep_cores = layout["prep"]  # row-major = rotating x sender order
    compute_crs = _cores_to_crs(compute_cores)
    prep_crs = _cores_to_crs(prep_cores)
    both_crs = _rect_crs(layout["all_rect"])

    # ---------------- circular buffers ----------------
    cbs = [
        _cb(CB_META, both_crs, 1, META_PAGE, ttnn.uint32),
        _cb(CB_X, both_crs, X_DEPTH * M * KB, BF16_TILE, ttnn.bfloat16),  # same address on senders + receivers
        _cb(CB_W1, compute_crs, W_DEPTH * Lt * N1, BF8_TILE, ttnn.bfloat8_b),
        _cb(CB_W2, compute_crs, W_DEPTH * I_I * LJ, BF8_TILE, ttnn.bfloat8_b),
        _cb(CB_H_ACC, compute_crs, M * N1, BF16_TILE, ttnn.bfloat16),  # exactly one block (L1-acc)
        _cb(CB_A_LOCAL, compute_crs, 2 * M * N1, BF8_TILE, ttnn.bfloat8_b),
        _cb(CB_A_GATHERED, compute_crs, A_DEPTH * S * M * N1, BF8_TILE, ttnn.bfloat8_b),
        _cb(CB_PARTIAL, compute_crs, M * LJ, BF16_TILE, ttnn.bfloat16),
        _cb(CB_RED_IN, compute_crs, RED_DEPTH * T_OWN * G, BF16_TILE, ttnn.bfloat16),
        _cb(CB_RED_ZERO, compute_crs, 1, BF16_TILE, ttnn.bfloat16),
        _cb(CB_Y, compute_crs, 2 * T_OWN, BF8_TILE, ttnn.bfloat8_b),
        _cb(CB_X_RM, prep_crs, 2 * M * KB, BF16_TILE, ttnn.bfloat16),
        _cb(CB_X_TILIZED, prep_crs, 2 * M * KB, BF16_TILE, ttnn.bfloat16),
    ]

    # ---------------- args ----------------
    accessor_ct = []
    for t in (x, expert_offsets, expert_counts, w1s[0], w2s[0], output):
        accessor_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    def named(is_prep):
        return [
            ("is_prep", int(is_prep)),
            ("block_m_tiles", M),
            ("block_k_tiles", KB),
            ("lt", Lt),
            ("it", It),
            ("n1", N1),
            ("lj", LJ),
            ("group_size", S),
            ("n_groups", G),
            ("t_own", T_OWN),
            ("sb_h", SB_H),
            ("x_depth", X_DEPTH),
            ("red_depth", RED_DEPTH),
            ("mm2_lag", MM2_LAG),
            ("weight_issue_spread", WEIGHT_ISSUE_SPREAD),
            ("n_prep", N_PREP),
            ("row_bytes", L * 2),
            ("cb_meta", CB_META),
            ("cb_x", CB_X),
            ("cb_w1", CB_W1),
            ("cb_w2", CB_W2),
            ("cb_h_acc", CB_H_ACC),
            ("cb_a_local", CB_A_LOCAL),
            ("cb_a_gathered", CB_A_GATHERED),
            ("cb_partial", CB_PARTIAL),
            ("cb_red_in", CB_RED_IN),
            ("cb_red_zero", CB_RED_ZERO),
            ("cb_y", CB_Y),
            ("cb_x_rm", CB_X_RM),
            ("cb_x_tilized", CB_X_TILIZED),
        ]

    common_rt = [
        x.buffer_address(),
        expert_offsets.buffer_address(),
        expert_counts.buffer_address(),
        output.buffer_address(),
        *[w.buffer_address() for w in w1s],
        *[w.buffer_address() for w in w2s],
    ]

    # per-core runtime args: [group, member, prep_index, (owner_x, owner_y) * G]
    virt = {}
    for cx, cy in compute_cores + prep_cores:
        v = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
        virt[(cx, cy)] = (v.x, v.y)
    compute_rt = ttnn.RuntimeArgs()
    for idx, (cx, cy) in enumerate(compute_cores):
        g, s = divmod(idx, S)
        owners = []
        for g2 in range(G):
            owners.extend(virt[compute_cores[g2 * S + s]])
        compute_rt[cx][cy] = [g, s, 0, *owners]
    prep_rt = ttnn.RuntimeArgs()
    for q, (cx, cy) in enumerate(prep_cores):
        prep_rt[cx][cy] = [0, 0, q, *([0] * (2 * G))]

    def kernel(src, crs, rt, is_prep, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / src),
            core_ranges=crs,
            compile_time_args=list(accessor_ct),
            named_compile_time_args=named(is_prep),
            runtime_args=rt,
            common_runtime_args=list(common_rt),
            config=config,
        )

    def compute_cfg():
        return ttnn.ComputeConfigDescriptor(
            math_fidelity=compute_kernel_config.math_fidelity,
            fp32_dest_acc_en=compute_kernel_config.fp32_dest_acc_en,
            math_approx_mode=compute_kernel_config.math_approx_mode,
            dst_full_sync_en=compute_kernel_config.dst_full_sync_en,
        )

    def sub_rt(rt_all, cores):
        rt = ttnn.RuntimeArgs()
        for cx, cy in cores:
            rt[cx][cy] = list(rt_all[cx][cy])
        return rt

    reader_c = kernel("relu2_expert_ffn_reader.cpp", compute_crs, compute_rt, False, ttnn.ReaderConfigDescriptor())
    compute_c = kernel("relu2_expert_ffn_compute.cpp", compute_crs, compute_rt, False, compute_cfg())
    # one compute-core writer per a-gather receiver rectangle (one Mcast channel each)
    writers_c = []
    for rect in layout["gather_rects"]:
        (x0, y0), (x1, y1) = rect
        rect_cores = [(cx, cy) for cy in range(y0, y1 + 1) for cx in range(x0, x1 + 1)]
        writers_c.append(
            (
                rect,
                kernel(
                    "relu2_expert_ffn_writer.cpp",
                    _rect_crs(rect),
                    sub_rt(compute_rt, rect_cores),
                    False,
                    ttnn.WriterConfigDescriptor(),
                ),
            )
        )
    reader_p = kernel("relu2_expert_ffn_reader.cpp", prep_crs, prep_rt, True, ttnn.ReaderConfigDescriptor())
    compute_p = kernel("relu2_expert_ffn_compute.cpp", prep_crs, prep_rt, True, compute_cfg())
    writer_p = kernel("relu2_expert_ffn_writer.cpp", prep_crs, prep_rt, True, ttnn.WriterConfigDescriptor())

    descriptor = ttnn.ProgramDescriptor(cbs=cbs)

    # x multicast: one receiver group = compute + prep rectangle; the prep cores take turns sending
    # (round t -> prep core t % N_PREP) and receive the other rounds.
    x_mcast = ttnn.Mcast(
        device,
        ttnn.McastConfig(noc=ttnn.NOC.NOC_1),
        both_crs,
        len(compute_cores) + len(prep_cores),
        ttnn.McastRotatingSenderConfig(sender_cores=prep_crs),
    )
    x_mcast.attach(descriptor, "xmc", [reader_c, writer_p], 0)
    ttnn.attach_absent_mcast(reader_p, "xmc")
    for _, w in writers_c:
        ttnn.attach_absent_mcast(w, "xmc")

    # a gather: inside each group (S consecutive row-major cores of a gather rectangle), member r sends in
    # round r. Groups are disjoint, so every channel reuses the same semaphore ids.
    a_first_sem = x_mcast.next_semaphore_id()
    a_next_sem = a_first_sem
    for rect, w in writers_c:
        a_mcast = ttnn.Mcast(
            device,
            ttnn.McastConfig(noc=ttnn.NOC.NOC_1),
            _rect_crs(rect),
            S,
            ttnn.McastRotatingSenderConfig(),
        )
        a_mcast.attach(descriptor, "amc", [w], a_first_sem)
        a_next_sem = max(a_next_sem, a_mcast.next_semaphore_id())
    ttnn.attach_absent_mcast(writer_p, "amc")

    sem_red_ready = a_next_sem
    sem_red_arrived = sem_red_ready + 1
    all_kernels = [reader_c, compute_c, *[w for _, w in writers_c], reader_p, compute_p, writer_p]
    for k in all_kernels:
        k.named_compile_time_args = list(k.named_compile_time_args) + [
            ("sem_red_ready", sem_red_ready),
            ("sem_red_arrived", sem_red_arrived),
        ]
    descriptor.semaphores = list(descriptor.semaphores) + [
        ttnn.SemaphoreDescriptor(id=sem_red_ready, core_ranges=compute_crs, initial_value=0),
        ttnn.SemaphoreDescriptor(id=sem_red_arrived, core_ranges=compute_crs, initial_value=0),
    ]
    descriptor.kernels = all_kernels
    return descriptor
