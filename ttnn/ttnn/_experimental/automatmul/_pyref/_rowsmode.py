# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""ROWS path (large M, narrow N): every core computes whole output rows, so the activation is never multicast.

When N is narrow the activation is the big operand (qsa_kv M=4096: 21 MB of activation, 0.7 MB of weight). 2D
multicasts it along grid rows from one reader per row; ten readers in one column cap DRAM reads at ~170-230 GB/s
and that, not compute, bounds 2D there (~108 us). Here each core reads its own activation rows (all 110 cores read,
spread over the grid: ~365 GB/s on NoC0), and the small weight is distributed to every core once and kept resident. Priced by _cost_bands.rows_estimate.
  * rows: Mt row tiles over C cores, the first Mt % C cores take one more row (m_r = q + 1, the others q).
  * activation + output (astream_out.cpp, RISCV_0 on NoC0): a one-member band, so no multicast: the core reads its
    m_r rows K-block by K-block into a ring and writes its m_r x N output tiles.
  * weight (wdist.cpp, RISCV_1 on NoC1): one sender per grid rectangle reads every K-block of [KB][N] tiles into
    place and multicasts it to its rectangle, reading the next block while the last one is on its way. The weight is
    resident, so there is no handshake.
  * compute (compute.cpp): rows x all N per core, weight resident, fp32 partials in L1 when m_r x N > 8 tiles.
"""
import math
import os

import ttnn

from . import _debug
from ._hw import KDIR, FID, act_defines, p32_partials, dst_fp32, part_tile_bytes, divisors, dt_tile_bytes, fast_mm_defines, \
    odt_ttnn, out_scale, out_tile_bytes, probe_coords, rects_crs, Plan

ROWS_L1 = 1400 * 1024  # CB budget (as the 2D path)
W_SENDERS = 2  # weight senders: one per grid rectangle (count semaphores 8, 9)
SEM_AV0, SEM_AC, SEM_W0 = 3, 2, 8  # astream_out's valid / credit words (as BANDS), wdist's counts
S_MAX_AST = 4
# top NoC rows whose activation reads use NoC1: their NoC0 responses arrive last (qsa_kv M=4096: 0 -> 113.2 us,
# 2 -> 98.1, 4 -> 108.6, 6 -> 128.0; more rows on NoC1 crowd the weight multicast, which shares it)
ROWS_N1 = 2


def act_ra():
    """astream_out's own-chunk read-ahead in ROWS (ACT_RA; debug hook ROWS_RA 1..4 for A/B): 1 chunk. At kernel start
    every core's read-ahead burst shares the sources, so a two-row (spill) core's first window lands only when its burst
    does; one chunk ahead keeps the burst to one block per core (DESIGN.md 2.18 L1). [M] exabox 234508 (p01t01), RA 4 /
    2 / 1: qsa_kv M=4096 L1 83.7 / 69.0 / 60.6 us, DRAM 81.8 / 77.5 / 72.2, shared_fused M=4096 DRAM 97.9 / 93.4 / 90.8;
    the ROWS tests pass at each."""
    return min(4, max(1, int(_debug.get("ROWS_RA", "1"))))


def wdist_ra():
    """wdist read-ahead in blocks (debug hook WDIST_RA): block b + RA's weight reads are issued before block b's
    multicast, so the reads' latency overlaps the multicast instead of following it (wdist.cpp; DESIGN.md §2.6). 0 =
    reads and multicast in series (the measured ~8.5-9.7 k cycles per block of MEAS_dm s10.17)."""
    return min(14, max(0, int(_debug.get("WDIST_RA", "0"))))

def shape(w, M, th=32):
    """-> dict of the ROWS geometry for M, or None when it does not apply. Work in whole 32-row tile rows (th = 32; the
    16-row units, each the top or bottom half of a tile row, balanced the rows better but halved every DRAM request:
    DESIGN.md 3 "ROWS 16-row work units")."""
    Mt, Kt, Nt = math.ceil(M / 32), w.Kt, w.Nt
    C = w.g.x * w.g.y
    if Mt < C:
        return None
    U = Mt * (32 // th)
    q, r = divmod(U, C)
    mr = q + (1 if r else 0)
    act_tb = dt_tile_bytes(w.idt, th)  # the activation's dtype (NAT)
    kbs = [d for d in divisors(Kt) if d * Nt * w.tb <= 98304 and d * mr * act_tb <= 32768] or [1]
    kb = max(kbs)
    NB = Kt // kb
    spill = mr * Nt > 8
    w_b = Kt * Nt * w.tb
    out_b = int(mr * Nt * th * 64 * out_scale(w.act, w.odt))  # cb_out (SwiGLU: half the tiles; fp32: twice the bytes)
    part_b = (mr * Nt if spill else 1) * th * 128
    best = None
    for Da in [NB] + [d for d in (8, 6, 4, 3) if d < NB]:
        kcb = 1
        if spill:
            for c in divisors(NB):
                if c * kb <= 32 and (Da >= NB or (c + 1 <= Da and Da % c == 0)):
                    kcb = max(kcb, c)
        # every CB of program(): weight, activation, output, partials, wdist's count words (NB x 16 B); within the L1
        # the caller's L1 tensors leave (w.cb_room, from the allocator's memory view; ignoring it made shared_fused
        # M=4096 with L1 I/O clash: 1420448 B of CBs against 1241984 B free)
        need = w_b + Da * kb * mr * act_tb + out_b + part_b + NB * 16
        if need <= (ROWS_L1 if w.cb_room is None else min(ROWS_L1, w.cb_room)):
            best = (Da, kcb, need)
            break
    if best is None or best[0] < NB:
        return None  # resident activation only: one cb_in0 size serves both row counts (see program)
    Da, kcb, need = best
    return dict(Mt=Mt, th=th, q=q, r=r, mr=mr, C=C, kb=kb, NB=NB, Da=min(Da, NB), KCB=kcb, spill=spill, l1=need,
                S=min(W_SENDERS, NB))


def subs(Nt, mr, spill):
    sbw = max(d for d in divisors(Nt) if d <= 8)
    sbh = max(d for d in divisors(mr) if d * sbw <= 8 and d <= sbw) if spill else mr
    return sbh, (sbw if spill else Nt)


def estimate(w, M, io="dram"):
    """ROWS priced by the model (_cost_bands.rows_estimate: per-core activation reads against the links on their routes
    and the DRAM channels, the weight multicast per grid rectangle, compute, output). io: "dram" | "l1" | (in, out)."""
    from . import _cost_bands

    th = 32
    sh = shape(w, M, th)
    if sh is None:
        return None
    in_l1, out_l1 = (io == "l1", io == "l1") if isinstance(io, str) else (bool(io[0]), bool(io[1]))
    r = _cost_bands.rows_estimate(w, M, in_l1, out_l1, n1_rows=ROWS_N1)
    if r is None:
        return None
    t, det = r
    terms = dict(clk=round(det["clk"], 3), act_max=round(det["act_max"], 2), t_w=round(det["t_w"], 2),
                 comp_max=round(det["comp_max"], 2), **sh)
    return Plan("ROWS", t, terms, 32, sh["Mt"], sh["NB"], 0)


def _grid_rects(w, co):
    """The whole worker grid as NoC0 rectangles of consecutive NoC columns (split at the DRAM column; a multicast
    rectangle may cross it, MEAS_dm s7, but ROWS has not measured one crossing rectangle): -> [(noc0 x0, y0, x1, y1,
    logical cores)]."""
    gx, gy = w.g.x, w.g.y
    cols = sorted(range(gx), key=lambda x: co[(x, 0)][0])
    runs = []
    for x in cols:
        if runs and co[(x, 0)][0] == co[(runs[-1][-1], 0)][0] + 1:
            runs[-1].append(x)
        else:
            runs.append([x])
    out = []
    for run in runs:
        cores = [(x, y) for x in run for y in range(gy)]
        xs = [co[c][0] for c in cores]
        ys = [co[c][1] for c in cores]
        out.append((min(xs), min(ys), max(xs), max(ys), cores))
    return out


def _subset(rt, cores):
    """The runtime args of `cores` only (one kernel descriptor per core subset)."""
    out = ttnn.RuntimeArgs()
    for x, y in cores:
        out[x][y] = rt[(x, y)]
    return out


def program(w, M, a, out):
    th = 32
    sh = shape(w, M, th)
    if sh is None:
        raise ValueError(f"no ROWS shape for M={M}")
    Kt, Nt, kb, NB, Da, mr, KCB = w.Kt, w.Nt, sh["kb"], sh["NB"], sh["Da"], sh["mr"], sh["KCB"]
    co = probe_coords(w.device)
    gx, gy = w.g.x, w.g.y
    cores = [(x, y) for y in range(gy) for x in range(gx)]
    everyone = rects_crs(cores)
    act_tb = dt_tile_bytes(w.idt, th)
    td = ttnn.TileDescriptor(th, 32)
    cb_in0, cb_in1, cb_out, cb_part, cb_recv = 0, 1, 16, 24, 25
    # rows per core: the r extra rows go to the cores that read the activation fastest. Measured (qsa_kv M=4096, all
    # 110 cores reading on NoC0): a core's read time falls from ~55-87 us in the top NoC0 rows to ~3-16 us in the
    # bottom row, and the two east-most columns are fast in every row (~13-23 us). Row-major assignment had put all
    # 18 two-row cores in the top rows (105 us end to end; the median core was done at ~67).
    nx = sorted({co[c][0] for c in cores})
    east = set(nx[-2:])
    order = sorted(cores, key=lambda c: (co[c][0] not in east, -co[c][1], -co[c][0]))
    extra = set(order[: sh["r"]])
    rows, mt0 = {}, 0
    for c in cores:
        n = sh["q"] + (1 if c in extra else 0)
        rows[c] = (mt0, n)
        mt0 += n
    groups = {}
    for c, (_, n) in rows.items():
        groups.setdefault(n, []).append(c)
    # one cb_in0 for every core, sized for mr rows: two descriptors for one buffer index with different sizes made
    # the cores of the second one overrun the next CB (NaN). The activation is resident (shape), so a core with fewer
    # rows just uses part of it.
    d32 = dst_fp32(w, w.odt)  # ISR-7: the partials in the Dst's format (_hw.dst_fp32)
    cbs = [ttnn.CBDescriptor(total_size=NB * kb * mr * act_tb, core_ranges=everyone, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=cb_in0, data_format=odt_ttnn(w.idt), page_size=act_tb, tile=td)])]
    otb = out_tile_bytes(th, w.odt)
    cbs += [
        ttnn.CBDescriptor(total_size=mr * w.out_Nt() * otb, core_ranges=everyone,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_out, data_format=w.out_dtype(),
                                                                      page_size=otb, tile=td)]),
        ttnn.CBDescriptor(total_size=(mr * Nt if sh["spill"] else 1) * part_tile_bytes(th, d32), core_ranges=everyone,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_part,
                                                                      data_format=ttnn.float32 if d32 else ttnn.bfloat16,
                                                                      page_size=part_tile_bytes(th, d32), tile=td)]),
        ttnn.CBDescriptor(total_size=Kt * Nt * w.tb, core_ranges=everyone, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=cb_in1, data_format=w.wdtype, page_size=w.tb)]),
    ]
    xy = lambda c: (co[c][0] << 16) | co[c][1]
    # --- activation + output: a one-member band per core (astream_out.cpp, 34 runtime words)
    a_rt = {}
    slots = []
    from ._bands import chunk_blocks, mc_route_hops

    for c in cores:
        m0, n = rows[c]
        G = chunk_blocks(NB, Da, max(n, 1) * kb * act_tb, 32768)
        a_rt[c] = [1 if n else 0, a.buffer_address(), out.buffer_address(), NB, kb, n, m0, 1, 0,
                            xy(c), 0, 0, 0] + [0] * 10 + [0, 0, 0, Nt, 1, G, 0, xy(c), 0, 0, n]
        slots += [(1, c[0], c[1], 1, "a"), (1, c[0], c[1], 2, "o")]
    in_dram = int(a.memory_config().buffer_type == ttnn.BufferType.DRAM)
    a_ct = [cb_in0, cb_out, Kt, w.out_Nt(), Da, SEM_AV0, SEM_AC, 0, 0, in_dram, w.kt8, w.kr]
    a_ct += ttnn.TensorAccessorArgs(a).get_compile_time_args() + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    a_ct += [cb_part, cb_recv, SEM_AV0 + S_MAX_AST]
    # The top NoC rows wait longest for their activation on NoC0 (its responses reach them last); ROWS_N1 of them read
    # on NoC1 instead (the weight-distribution kernel, which only waits on semaphores there, takes NoC0 on those cores)
    ny = sorted({co[c][1] for c in cores})
    top = {c for c in cores if co[c][1] in set(ny[:ROWS_N1])}
    parts = [(set(cores) - top, ttnn.NOC.NOC_0, ttnn.NOC.NOC_1), (top, ttnn.NOC.NOC_1, ttnn.NOC.NOC_0)]
    parts = [p for p in parts if p[0]]
    aks = [ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, "astream_out.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=rects_crs(sorted(cs)),
        compile_time_args=a_ct,
        runtime_args=_subset(a_rt, cs),
        defines=w.perm_defines() + w.pair_defines() + [("ACT_RA", str(act_ra()))],  # always (astream_out's default is BANDS')
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=anoc),
    ) for cs, anoc, _ in parts]
    a_kidx = {c: len(parts) + i for i, (cs, _, _) in enumerate(parts) for c in cs}  # kernels: wdist parts, then these
    slots = [(a_kidx[(x, y)], x, y, i, t) for _, x, y, i, t in slots]
    # --- weight distribution (wdist.cpp, NoC1: rectangles given end -> start): one sender per grid rectangle
    rects = _grid_rects(w, co)
    strips = [st for st in w.G if st.w > 0]
    side_of = {c: i for i, r in enumerate(rects) for c in r[4]}
    senders = {}
    # the core with the shortest NoC1 route to the rectangle's start corner (SE, the corner itself: the bottom row is
    # never in `top`). A path-reserved multicast from inside the rectangle first wraps the torus to reach that corner
    # (MEAS_dm s3: ~710 cycles per 16 KB packet whatever the span). W1: -0.4 to -2.4 % against the rectangle's middle
    # (the old placement, DESIGN.md 3 far-corner row), never slower.
    for i, r in enumerate(rects):
        cand = [c for c in r[4] if c not in top]
        senders[i] = min(cand, key=lambda c: (mc_route_hops(co[c][:2], r[:4], True), c))
    w_rt = {}
    waddr = w.W.buffer_address()
    st_args = []
    for st in strips:
        st_args += [st.bank, waddr + st.off_tiles * w.tb, st.w, st.c0, st.row_stride or st.w * w.tb]
    for c in cores:
        i = side_of[c]
        x0, y0, x1, y1, rc = rects[i]
        snd = senders[i] == c
        w_rt[c] = [int(snd), i] + ([x1, y1, x0, y0, len(rc) - 1] if snd else [0] * 5) + st_args
    cb_cnt = 30
    cbs.append(ttnn.CBDescriptor(total_size=NB * 16, core_ranges=everyone, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=cb_cnt, data_format=ttnn.uint32, page_size=16)]))
    wks = [ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, "wdist.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=rects_crs(sorted(cs)),
        compile_time_args=[cb_in1, w.tb, Nt, kb, NB, SEM_W0, len(strips), cb_cnt, wdist_ra()],
        runtime_args=_subset(w_rt, cs),
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=wnoc),
    ) for cs, _, wnoc in parts]
    # --- compute: one binary per row count
    cc = ttnn.ComputeConfigDescriptor()
    cc.math_fidelity, cc.fp32_dest_acc_en, cc.dst_full_sync_en, cc.math_approx_mode = FID[w.fidelity], d32, True, False
    cc = p32_partials(cc, cb_part, cb_recv, odt=w.odt, d32=d32)  # fp32 output: lossless partials copy-out
    computes = []
    for n, cs in groups.items():
        if n == 0:
            continue
        spill = n * Nt > 8
        sbh, sbw = subs(Nt, n, spill)
        rt = ttnn.RuntimeArgs()
        for c in cs:
            rt[c[0]][c[1]] = [1, 0, 0, 0]
        computes.append(ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=rects_crs(cs),
            compile_time_args=[cb_in0, cb_in1, cb_out, cb_part, n, Nt, kb, NB, sbh, sbw, int(spill), KCB if spill else 1,
                               int(Da >= NB), 1, 0, Nt, sbh, sbw, cb_recv],
            defines=fast_mm_defines(th) + act_defines(w.act),
            runtime_args=rt,
            config=cc,
        ))
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=everyone, initial_value=0) for i in range(SEM_W0 + len(rects))]
    info = dict(mode="ROWS", activation=w.act, out_dtype=w.odt, rows=dict((n, len(cs)) for n, cs in groups.items()), kb=kb, NB=NB, Da=Da, KCB=KCB,
                S=len(rects), wdist_ra=wdist_ra(), cores=len(cores), l1_kb=round(sh["l1"] / 1024), addr_slots=slots)
    return ttnn.ProgramDescriptor(kernels=wks + aks + computes, semaphores=sems, cbs=cbs), info
