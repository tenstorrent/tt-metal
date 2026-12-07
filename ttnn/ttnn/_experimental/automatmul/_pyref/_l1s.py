# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""L1-sharded activations (and sharded outputs) for automatmul.

Decode models keep the activation width-sharded in L1 (tt-metal's DRAM-sharded matmul config: in0 width-sharded over
C cores along K) and want the output width-sharded in L1. The activation is already distributed, so the question is
only how it reaches the weight-streaming cores; the weight stream is the BANDS one (_bands.py) unchanged.

The program is BANDS(P, cs, ks) with its activation senders reading contiguous runs out of the shards instead of
interleaved pages (up to 4 senders); at decode the K split is chosen by the planner's cost model also at short K.
Where the interleaved planner prefers 2D (narrow N from M = 128, and M > 256) the input is converted to interleaved
L1, 2D runs and the output is converted back.
The writers write the output straight into the output's shards (one write per shard row segment) or an interleaved output.
"""
import itertools
import os

import ttnn

from ._hw import KDIR, FID, act_defines, act_half, p32_partials, dst_fp32, part_tile_bytes, bbox_cores, divisors, dt_tile_bytes, \
    fast_mm_defines, is_pair, odt_ttnn, out_tile_bytes, rects_crs
from ._bands import (BANDS_MAX_M, NSEM5, S_MAX, SEM_AC, SEM_AV0, SEM_WC, SEM_WV, WSTREAM_PARTNER_SLOTS, act_corner,
                     chunk_blocks, mc_rect_args, start_corner_order, wstream_readers)
from . import _guards

TM = ttnn.TensorMemoryLayout


# ----------------------------------------------------------------------------- shard geometry
def grid_cores(crs, row_major=True):
    """Cores of a CoreRangeSet in tt-metal's shard order (range by range; inside a range row-major or col-major)."""
    out = []
    for r in crs.ranges():
        xs = range(r.start.x, r.end.x + 1)
        ys = range(r.start.y, r.end.y + 1)
        out += [(x, y) for y in ys for x in xs] if row_major else [(x, y) for x in xs for y in ys]
    return out


def shard_geom(mc, rows_t, cols_t, th):
    """Sharded memory config of a [rows_t x cols_t]-tile tensor (tile height th) -> dict(mh, kw, ncol, nsh, cores):
    shard s = r * ncol + q holds tile rows [r mh, (r+1) mh) and tile columns [q kw, (q+1) kw), row-major [mh][kw]
    tiles on cores[s]."""
    ss = mc.shard_spec
    if ss is None:
        raise ValueError("sharded memory config without a shard spec")
    sh, sw = ss.shape[0], ss.shape[1]
    if sh % th or sw % 32:
        raise ValueError(f"shard shape {tuple(ss.shape)} is not a whole number of {th}x32 tiles")
    mh, kw = sh // th, sw // 32
    row_major = ss.orientation == ttnn.ShardOrientation.ROW_MAJOR
    lay = mc.memory_layout
    cores = grid_cores(ss.grid, row_major)
    if lay == TM.WIDTH_SHARDED:
        nrow, ncol = 1, -(-cols_t // kw)
        if mh < rows_t:
            raise ValueError(f"width-sharded shard height {mh} tiles < tensor height {rows_t}")
    elif lay == TM.HEIGHT_SHARDED:
        nrow, ncol = -(-rows_t // mh), 1
        if kw < cols_t:
            raise ValueError(f"height-sharded shard width {kw} tiles < tensor width {cols_t}")
    elif lay == TM.BLOCK_SHARDED:
        nrow, ncol = -(-rows_t // mh), -(-cols_t // kw)
        g = ss.grid.bounding_box()
        gx, gy = g.end.x - g.start.x + 1, g.end.y - g.start.y + 1
        # ROW_MAJOR: shard (r, q) sits on grid core (x0 + q, y0 + r); COL_MAJOR (tt-metal's transpose_mcast layout,
        # NAT 2026-12-04): the shard rows run along x, shard (r, q) on (x0 + r, y0 + q)
        if row_major:
            cores = [(g.start.x + q, g.start.y + r) for r in range(nrow) for q in range(ncol)]
            if ncol > gx or nrow > gy:
                raise ValueError("block-sharded grid smaller than the shard grid")
        else:
            cores = [(g.start.x + r, g.start.y + q) for r in range(nrow) for q in range(ncol)]
            if nrow > gx or ncol > gy:
                raise ValueError("block-sharded grid smaller than the shard grid")
    else:
        raise ValueError(f"unsupported memory layout {lay}")
    nsh = nrow * ncol
    if nsh > len(cores):
        raise ValueError(f"{nsh} shards need more cores than the shard grid has ({len(cores)})")
    return dict(mh=mh, kw=kw, ncol=ncol, nrow=nrow, nsh=nsh, cores=cores[:nsh], kind=str(lay))


def is_sharded(mc):
    return mc is not None and mc.memory_layout != TM.INTERLEAVED


def default_out_mc(a, w, mc, th, M):
    """A sharded output memory config without a shard spec (ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG) gets what tt-metal's
    DRAM-sharded matmul gives a model that sets per_core_N = ceil(Nt / C) for an input width-sharded over C cores:
    width-sharded over the first ceil(Nt / wN) cores of the grid (row-major), wN = ceil(Nt / C), shard [Mt th, wN 32].
    (An interleaved input counts as C = all cores.)"""
    if mc.shard_spec is not None:
        return mc
    if mc.memory_layout != TM.WIDTH_SHARDED:
        raise ValueError("a sharded output memory config needs a shard spec (only width-sharded is derived)")
    amc = a.memory_config()
    Mt = -(-M // th)
    g = w.g
    C = -(-w.Kt // (amc.shard_spec.shape[1] // 32)) if amc.memory_layout == TM.WIDTH_SHARDED else g.x * g.y
    Nto = w.out_Nt()  # the output's width (SwiGLU: half the weight's)
    wN = -(-Nto // C)
    n = -(-Nto // wN)
    crs = row_runs([(i % g.x, i // g.x) for i in range(n)])
    return ttnn.MemoryConfig(TM.WIDTH_SHARDED, mc.buffer_type,
                             ttnn.ShardSpec(crs, (Mt * th, wN * 32), ttnn.ShardOrientation.ROW_MAJOR))


def row_runs(cores):
    """Cores (in row-major order) -> CoreRangeSet of one x-run per row, in that order."""
    runs = []
    for x, y in cores:
        if runs and runs[-1][2] == y and runs[-1][1] == x - 1:
            runs[-1][1] = x
        else:
            runs.append([x, x, y])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, y), ttnn.CoreCoord(b, y)) for a, b, y in runs])


def output_spec(a, w, th, mc):
    shape = list(a.shape)
    shape[-1] = w.out_N()
    if not is_sharded(mc):
        return ttnn.TensorSpec(ttnn.Shape(shape), w.out_dtype(), ttnn.TILE_LAYOUT, buffer_type=mc.buffer_type,
                               tile=ttnn.Tile((th, 32)))
    return ttnn.TensorSpec(ttnn.Shape(shape), w.out_dtype(), ttnn.TILE_LAYOUT, mc.memory_layout, mc.shard_spec,
                           mc.buffer_type, ttnn.Tile((th, 32)))


_DUMMY = {}


def _acc_args(t, device):
    """TensorAccessor compile-time args: the tensor's own when interleaved, else a tiny interleaved stand-in (the
    sharded side is addressed through the shard tables and never uses the accessor)."""
    if not is_sharded(t.memory_config()):
        return ttnn.TensorAccessorArgs(t).get_compile_time_args()
    key = (id(device), t.memory_config().buffer_type)
    if key not in _DUMMY:
        import torch

        from ._hw import num_devices

        bt = t.memory_config().buffer_type
        mesh = {"mesh_mapper": ttnn.ReplicateTensorToMesh(device)} if num_devices(device) > 1 else {}
        _DUMMY[key] = ttnn.from_torch(
            torch.zeros(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG if bt == ttnn.BufferType.L1 else ttnn.DRAM_MEMORY_CONFIG, **mesh)
    return ttnn.TensorAccessorArgs(_DUMMY[key]).get_compile_time_args()


def _geom_args(w, g):
    """(geometry CT words, core table) of a shard geometry (or None: interleaved)."""
    if g is None:
        return [1, 1, 1, 0], []
    xy = lambda c: (w.co[c][0] << 16) | w.co[c][1]
    return [g["mh"], g["kw"], g["ncol"], g["nsh"]], [xy(c) for c in g["cores"]]


# ----------------------------------------------------------------------------- GATHER program (BANDS + shard reads)


def program_gather(w, M, P, a, out, th=None, cs=1, ks=1, ig=None, og=None, s_force=None):
    """BANDS(P, cs, ks) program (as _bands.program5) whose activation senders read the sharded input `a` (geometry
    ig) in contiguous shard runs, and whose writers write `out` (geometry og, or interleaved)."""
    # the interleaved program's priced best variant (L1 input) sets the NoC pair, layout and CB budget (its "l1b")
    pv = w.estimate5(M, P, th, cs, ks, io=(True, og is not None))
    var = pv.terms["variant"] if pv else dict(swap=False, act="onerect", compact=False)
    sh = w.shape5(M, P, th, cs, ks, l1b=var.get("l1b"))
    if sh is None or sh["th"] != th:
        raise ValueError(f"no BANDS shape for M={M} P={P} cs={cs} ks={ks} with {th}-row tiles")
    # NoC pair and layout of the interleaved BANDS program's priced best variant (L1 input; the model does not cover
    # the shard reads): NoC0 to the binding stream (AutoMatmulWeight.noc_pair)
    NOC_A, NOC_W = w.noc_pair(M, P, th, cs, ks, variant=var)
    lay = w.layout(ks if ks > 1 else P, cs, compact=var["compact"])
    th, m_r, kb, NB, D, Da, act_tb = sh["th"], sh["m_r"], sh["kb"], sh["NB"], sh["D"], sh["Da"], sh["act_tb"]
    wmax = sh["wmax"]
    everyone_l = sorted(
        {c for br in lay["rects"] for r in br["rects"] for c in r["cores"]} | {c for g in lay["groups"] for c in g["cores"]}
    )
    # run on the logical bounding box: dispatch costs ~1.25 us per core range (guide DSP-2/3) while extra cores cost
    # ~nothing (empty program 1.03 -> 1.08 us from 1 to 110 cores, B5); the members' union is not one rectangle on
    # every die's harvesting (qb2-120-p03t06: 2 ranges per kernel, decode qsa_kv M=32 9.6 vs 7.8 us). Extra cores
    # get role 0 and exit at once.
    everyone_l = bbox_cores(everyone_l)
    everyone = rects_crs(everyone_l)
    td = ttnn.TileDescriptor(th, 32)
    cb_in0, cb_in1, cb_out, cb_part, cb_recv = 0, 1, 16, 24, 25
    member_w = {c: g["strip"].w for g in lay["groups"] for c in g["cores"]}
    widths = sorted(set(member_w.values()))
    pair = is_pair(w.act)
    assert not pair or all(x % 2 == 0 for x in widths), widths
    otb = out_tile_bytes(th, w.odt)
    wr = w.width_rings(widths, D, NB, kb, sh["spill"], sh["KCB"], Da)
    if wr is None:
        raise ValueError(f"no common weight ring for widths {widths} (D={D}, NB={NB})")
    Dw, KCB = wr
    in1_tiles = kb * max(Dw[x] * x for x in widths)
    wslot = w.ring_slot(widths, Dw, kb, NB)  # slot-padded ring (_bands.width_rings): AMM_WSLOT in both kernels
    wslot_def = [("AMM_WSLOT", str(wslot))] if wslot else []
    d32 = dst_fp32(w, w.odt)  # ISR-7: the partials in the Dst's format (_hw.dst_fp32)
    ptb, pfmt = part_tile_bytes(th, d32), (ttnn.float32 if d32 else ttnn.bfloat16)
    cbs = [
        ttnn.CBDescriptor(total_size=Da * kb * m_r * act_tb, core_ranges=everyone, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=cb_in0, data_format=odt_ttnn(w.idt), page_size=act_tb, tile=td)]),
        ttnn.CBDescriptor(total_size=m_r * (wmax // 2 if pair else wmax) * otb, core_ranges=everyone,
                          format_descriptors=[ttnn.CBFormatDescriptor(
                              buffer_index=cb_out, data_format=w.out_dtype(), page_size=otb, tile=td)]),
        ttnn.CBDescriptor(total_size=(m_r * wmax if sh["spill"] else 1) * ptb, core_ranges=everyone,
                          format_descriptors=[ttnn.CBFormatDescriptor(
                              buffer_index=cb_part, data_format=pfmt, page_size=ptb, tile=td)]),
        ttnn.CBDescriptor(total_size=in1_tiles * w.tb, core_ranges=everyone, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=cb_in1, data_format=w.wdtype, page_size=w.tb)]),
    ]
    if ks > 1:
        cbs.append(ttnn.CBDescriptor(total_size=(ks - 1) * m_r * wmax * ptb, core_ranges=everyone,
                                     format_descriptors=[ttnn.CBFormatDescriptor(
                                         buffer_index=cb_recv, data_format=pfmt, page_size=ptb,
                                         tile=td)]))
    cb_bytes = sum(c.total_size for c in cbs)
    assert cb_bytes <= w.cb_budget5(), f"CBs {cb_bytes / 1024:.0f} KB > budget"
    xy = lambda c: (w.co[c][0] << 16) | w.co[c][1]
    w_rt, a_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for x, y in everyone_l:
        w_rt[x][y] = [0] * 21
        a_rt[x][y] = [0] * 34
    waddr = w.W.buffer_address()
    member_of = {}
    slots = []
    from . import _cost_bands  # ISR: per-program request VC map (_cost_bands.door_vcs, as program5)
    vcs = _cost_bands.door_vcs(w, [(rd, g["strip"].bank) for g in lay["groups"] for _bi, rd, _p in wstream_readers(g, ks)],
                               1 if NOC_W == ttnn.NOC.NOC_1 else 0)
    for g in lay["groups"]:
        st = g["strip"]
        rows = [st.w * w.tb, st.row_stride] if st.row_stride else [0, 0]
        wb = kb * st.w * w.tb
        Gw = chunk_blocks(NB, Dw[st.w], wb, 49152)
        vc = vcs[st.bank]
        for bi, rd, partners in wstream_readers(g, ks):
            assert len(partners) <= WSTREAM_PARTNER_SLOTS
            row_b = st.row_stride or st.w * w.tb
            addr = waddr + st.off_tiles * w.tb + (bi * sh["Kt"] * row_b if ks > 1 else 0)
            x, y = rd
            w_rt[x][y] = ([1, NB, kb * st.w, 0, st.bank, addr, len(partners)] + [xy(c) for c in partners]
                          + [0] * (WSTREAM_PARTNER_SLOTS - len(partners)) + [Gw, Dw[st.w], vc, 8, 1] + rows)
            for c in partners:
                w_rt[c[0]][c[1]] = [2, NB, kb * st.w, xy(rd)] + [0] * 10 + [Gw, Dw[st.w], 0, 0, 0, 0, 0]
        for bi, c in enumerate(g["cores"]):
            member_of[c] = (g, bi)
    strip_b = wmax * sh["Kt"] * w.tb
    ratio = strip_b / (NB * m_r * kb * act_tb)
    acap = (131072 if th < 32 else 65536) if ratio < 0.6 else (65536 if ratio <= 1.5 else 32768)
    par = ig is not None and P <= 2 and NB >= 8 and Da >= NB and w.kt8 > 0 and sh["Kt"] * m_r >= 64
    if par:
        # bank-major strips make the senders gather one tile per read (~70 cycles each): over a long K, four senders
        # each take a quarter of the chunks (qsa_kv M=32: 10.6 -> 9.1 us; with short K the extra handshakes lose:
        # 1024 x 1024 6.8 -> 8.9 us, so only from 64 reads per sender row)
        acap = min(acap, max(1, NB // 4) * m_r * kb * act_tb)
    Ga = chunk_blocks(NB, Da, m_r * kb * act_tb, acap)
    nchunk = -(-NB // Ga)
    # sharded input with 8/16-row tiles: four senders (router M=1 9.5 -> 8.7 us, ff1_70b_tp8 66.2 -> 64.3, lmh_odd
    # 73.7 -> 72.4, ff2_8b +2 %); with 32-row tiles they lose (ff1_70b_tp8 M=32 64.7 -> 66.6), one sender as BANDS
    s_max = s_force or (S_MAX if par or (ig is not None and th < 32) else ((2 if th < 32 else 1) if P <= 2 else S_MAX))
    groups_act = [(bi, br["members"], br["rects"]) for bi, br in enumerate(lay["rects"])]

    def pick_senders(members, rects, cap):
        S = min(s_max, nchunk, len(members), S_MAX, cap) if Da >= NB else 1
        sides = [[c for c in members if c in set(r["cores"])] for r in rects]
        order = [c for pair in itertools.zip_longest(*sides) for c in pair if c is not None] or members
        # AMM_ACT_CORNER=start: senders at the start corner of their rectangles' NoC
        order = start_corner_order(w.co, order, rects, NOC_A == ttnn.NOC.NOC_1)
        return order[:S]

    # GRD: when the bands' senders would break K6 (a sender away from its rectangle's start corner wraps its tree
    # through another band: the forced decode K split), every group keeps its start-corner sender only (S = 1);
    # s_force is left as asked (the launch check then refuses it). DESIGN.md §1.2 K6.
    cap = S_MAX
    if not s_force and _guards.k6_enabled():
        from ._cost_bands import geometry, rect_phys

        geo = geometry(w)
        mcs = []
        for bi, members, rects in groups_act:
            for s_ in pick_senders(sorted(members, key=lambda c: (c[1], c[0])), rects, S_MAX):
                for r in rects:
                    if len(r["cores"]) - (1 if s_ in r["cores"] else 0) == 0:
                        continue
                    mcs.append(_guards.Mcast(1 if NOC_A == ttnn.NOC.NOC_1 else 0, geo.phys[s_],
                                             rect_phys(geo, r["noc0"]), ("g", bi)))
        if _guards.mcast_violations(mcs, _guards.receivers(geo)):
            cap = 1
    for bi, members, rects in groups_act:
        members = sorted(members, key=lambda c: (c[1], c[0]))
        senders = pick_senders(members, rects, cap)
        S = len(senders)
        nrecv = len(members) - 1
        for c in members:
            g, _ = member_of[c]
            st = g["strip"]
            me = senders.index(c) if c in senders else 0xFF
            # rectangles of only this sender are left out (no destination: _bands.mc_rect_args)
            rect_args, nrect = mc_rect_args(rects, c, NOC_A == ttnn.NOC.NOC_1) if me != 0xFF else ([], len(rects))
            rect_args += [0] * (10 - len(rect_args))
            sxy = [xy(t) for t in senders] + [0] * (4 - len(senders))
            slots.append((1, c[0], c[1], 1, "a"))
            slots.append((1, c[0], c[1], 2, "o"))
            root = g["cores"][0]
            a_rt[c[0]][c[1]] = [1, a.buffer_address(), out.buffer_address(), NB, kb, m_r,
                                0 if ks > 1 else bi * m_r, S, me, *sxy, *rect_args, nrect, nrecv, st.c0, st.w,
                                1 if ks == 1 or bi == 0 else 2, Ga, bi * NB if ks > 1 else 0, xy(root),
                                max(bi - 1, 0), ks - 1 if ks > 1 and bi == 0 else 0,
                                m_r if ks > 1 else min(m_r, sh["Mt"] - bi * m_r)]
    # ISR-5: an L1-sharded output is written on NoC0 by the weight kernel (l1s_astream.cpp AMM_OUT_NOCW: the activation
    # kernel posts its writes into a mailbox at cb_part's base, wstream.cpp issues them after its stream; semaphores
    # NSEM5 and NSEM5 + 1). NoC1's north-then-west routes funnel every write into the shard row's westward links.
    outw = og is not None and NOC_W == ttnn.NOC.NOC_0
    ow_def = [("AMM_OUT_NOCW", str(cb_part)), ("AMM_OW_SEM", str(NSEM5))] if outw else []
    assert not outw or th * 32 * 4 >= 32 * 16  # cb_part holds AMM_OW_BATCH (32) mailbox entries
    wk = ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, "wstream.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=everyone,
        compile_time_args=[cb_in1, w.tb, 0, SEM_WV, SEM_WC, 0],
        runtime_args=w_rt,
        defines=wslot_def + ow_def,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=NOC_W),
    )
    amc = a.memory_config()
    in_mode = 2 if ig is not None else int(amc.buffer_type == ttnn.BufferType.DRAM)
    igw, itab = _geom_args(w, ig)
    ogw, otab = _geom_args(w, og)
    a_ct = [cb_in0, cb_out, w.Kt, w.out_Nt(), Da, SEM_AV0, SEM_AC, in_mode, w.kt8, w.kr, int(og is not None),
            cb_part, cb_recv, SEM_AV0 + S_MAX, *igw, *ogw]
    a_ct += _acc_args(a, w.device) + _acc_args(out, w.device) + itab + otab
    ak = ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, "l1s_astream.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=everyone,
        compile_time_args=a_ct,
        runtime_args=a_rt,
        defines=w.perm_defines() + w.pair_defines() + ow_def,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=NOC_A),
    )
    cc = _compute_config(w)

    def subs(x):
        sbw = max(d for d in divisors(x) if d <= 8)
        sbh = max(d for d in divisors(m_r) if d * sbw <= 8 and d <= sbw) if sh["spill"] else m_r
        return (sbh, sbw if sh["spill"] else x)

    wa, wb_ = widths[0], widths[-1]
    rt = ttnn.RuntimeArgs()
    for x, y in everyone_l:
        bi = member_of[(x, y)][1] if (x, y) in member_of else 0
        ks_role = 0 if ks == 1 or (x, y) not in member_of else (1 if bi == 0 else 2)
        rt[x][y] = [int((x, y) in member_of), int(member_w.get((x, y), wa) != wa), ks_role, ks - 1]
    ck = ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=everyone,
        compile_time_args=[cb_in0, cb_in1, cb_out, cb_part, m_r, wa, kb, NB, *subs(wa), int(sh["spill"]), KCB,
                           int(sh["a_res"]), int(sh["w_res"]), 0, wb_, *subs(wb_), cb_recv],
        defines=fast_mm_defines(th) + act_defines(w.act, half=act_half(w.act, M, th)) + wslot_def,
        runtime_args=rt,
        config=cc,
    )
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=everyone, initial_value=0)
            for i in range(SEM_AV0 + S_MAX + 1 + (2 if outw else 0))]
    info = dict(mode="L1S_GATHER", activation=w.act, out_dtype=w.odt, noc_a=0 if NOC_A == ttnn.NOC.NOC_0 else 1,
                act_groups=len(groups_act), P=P, cs=cs, ks=ks, th=th, m_r=m_r, kb=kb, NB=NB, D=D, wslot=wslot, Da=Da, Ga=Ga,
                spill=sh["spill"], S=min(s_max, nchunk), cb_kb=round(cb_bytes / 1024), cores=len(everyone_l),
                members=len(member_of), addr_slots=slots)
    return ttnn.ProgramDescriptor(kernels=[wk, ak, ck], semaphores=sems, cbs=cbs), info


def _compute_config(w):
    cc = ttnn.ComputeConfigDescriptor()
    d32 = dst_fp32(w, w.odt)  # ISR-7
    cc.math_fidelity, cc.fp32_dest_acc_en, cc.dst_full_sync_en, cc.math_approx_mode = FID[w.fidelity], d32, True, False
    return p32_partials(cc, odt=w.odt, d32=d32)  # fp32 output: lossless partials copy-out / K-split sum (cb 24 / 25)


# ----------------------------------------------------------------------------- entry
def _sig(mc):
    if not is_sharded(mc):
        return ("I", mc.buffer_type)
    ss = mc.shard_spec
    return (mc.memory_layout, mc.buffer_type, tuple(ss.shape), ss.orientation,
            tuple((r.start.x, r.start.y, r.end.x, r.end.y) for r in ss.grid.ranges()))


# Converting a sharded tensor to or from interleaved L1 (ttnn.to_memory_config): a fixed cost per conversion plus the
# bytes at the conversion's rate. Measured: both conversions of shared_fused M=128 (~0.75 MB) ~3-4 us.
CONV_FIXED_US, CONV_GBPS = 1.4, 400.0


def conversion_us(in_bytes, out_bytes):
    return sum(CONV_FIXED_US + b / (CONV_GBPS * 1e3) for b in (in_bytes, out_bytes) if b)


def matmul(a, w, M, th, *, memory_config=None, output_tensor=None, plan=None):
    """y = a @ W for a sharded L1 input and/or a sharded output (see module doc). Called by automatmul.matmul."""
    amc = a.memory_config()
    Mt = -(-M // th)
    ig = shard_geom(amc, Mt, w.Kt, th) if is_sharded(amc) else None
    if ig is not None and amc.buffer_type != ttnn.BufferType.L1:
        raise ValueError("sharded inputs must be in L1")
    # plan: None | "gather" | "gather:ks=2,S=4" (experiments) | anything automatmul.matmul accepts
    ov = {}
    gather = isinstance(plan, str) and plan.split(":")[0] == "gather"
    if gather:
        ov = {k: int(v) for k, v in (kv.split("=") for kv in plan.partition(":")[2].split(",") if kv)}
        plan = None
    mc = output_tensor.memory_config() if output_tensor is not None else (memory_config or ttnn.DRAM_MEMORY_CONFIG)
    if is_sharded(mc) and mc.buffer_type != ttnn.BufferType.L1:
        # FIX-3 (2026-11-27): refused on both routes, before either runs. GATHER's writers address output shards in
        # worker L1 (a preallocated DRAM-sharded output got its bytes written into L1); the conversion route accepted it.
        raise ValueError("sharded outputs must be in L1; for a DRAM-sharded result use an interleaved or L1-sharded "
                         "output and ttnn.to_memory_config")
    io = (amc.buffer_type == ttnn.BufferType.L1, mc.buffer_type == ttnn.BufferType.L1)
    # ISR-5: the planner prices an L1-sharded output's writes on their routes to its shard cores (_cost_bands
    # out_l1_links): the geometry the output will have (default_out_mc when the config has no shard spec)
    w.out_geo = None
    if is_sharded(mc):
        try:
            g_ = shard_geom(default_out_mc(a, w, mc, th, M) if output_tensor is None else mc, Mt, w.out_Nt(), th)
            w.out_geo = (g_["mh"], g_["kw"], g_["ncol"], tuple(tuple(c) for c in g_["cores"]))
        except ValueError:  # a geometry GATHER cannot write (the conversion route takes it)
            w.out_geo = None
    w._l1s_geo = w.out_geo  # what this call planned with (the conversion route's inner call resets w.out_geo)
    p = None
    native = False

    def native2d():
        """NAT: the 2D plan on the tensors as they are: an L1-sharded input through the tt in0 sender's TensorAccessor
        (w.plan2d_sharded prices its shard-source sharing), a sharded output through the writers'; 32-row tiles."""
        if th != 32:
            return None
        return w.plan2d_sharded(M, io[1], ig["mh"], ig["kw"]) if ig is not None else w.plan2d(M, io=io)

    if plan == "2D":
        pn = native2d()
        if pn is not None:
            p, native = pn, True
    else:
        # Two ways to run: GATHER (BANDS reading the shards, no conversion) or the interleaved planner's choice (2D at
        # large M or narrow N) on a converted input, with the output converted back. Each is estimated by its own model;
        # the second pays the conversions on top (conversion_us). The cheaper runs.
        if plan is None and not gather and M > BANDS_MAX_M:
            # FIX-2 (2026-11-27): as in the interleaved planner, BANDS is priced only up to BANDS_MAX_M unless asked
            # for (plan="BANDS" / P / "gather..."); above it the interleaved plan (never BANDS there: plan() prices no
            # BANDS candidate above BANDS_MAX_M when unforced) runs on a converted input
            p = None
        else:
            try:
                p, _ = w.plan(M, th=th, force=plan if plan is not None else "BANDS", io=io)
            except ValueError:
                p = None
        if plan is None and not ov and M > 32:
            # NAT: the native 2D plan against GATHER; the conversion route only where no 2D plan fits
            pn = native2d()
            if pn is not None:
                if p is None or pn.t_us < p.t_us:
                    p, native = pn, True
            elif (pi := w.plan(M, th=th, io=io)[0]).mode != "BANDS":
                # (bytes per element of the activation / output dtype: a tile's bytes / 1024)
                t_conv = conversion_us(M * w.K * (dt_tile_bytes(w.idt, 32) / 1024) if ig is not None else 0,
                                       M * w.out_N() * (dt_tile_bytes(w.odt, 32) / 1024) if is_sharded(mc) else 0)
                if p is None or pi.t_us + t_conv < p.t_us:
                    p = pi
    w.last_route = "native2d" if native else ("gather" if p is not None and p.mode == "BANDS" else "convert")
    if native:
        if output_tensor is None:
            omc_ = default_out_mc(a, w, mc, th, M) if is_sharded(mc) else mc
            output_tensor = ttnn.allocate_tensor_on_device(output_spec(a, w, th, omc_), w.device)
        return w.run(a, M, p, output_tensor)
    if p is None or p.mode != "BANDS":
        # no native plan fits: convert to interleaved L1, run the interleaved path (2D), convert the output
        from . import matmul as _mm

        ai = a
        if ig is not None:
            try:
                ai = ttnn.to_memory_config(a, ttnn.L1_MEMORY_CONFIG)
            except RuntimeError:  # the shards leave no room for an L1 copy (k16k M=256 on 8 cores: 1 MB each)
                ai = ttnn.to_memory_config(a, ttnn.DRAM_MEMORY_CONFIG)
        yi = _mm(ai, w, memory_config=ttnn.L1_MEMORY_CONFIG if is_sharded(mc) else mc,
                 plan=plan if plan == "2D" else None, activation=w.act, dtype=w.out_dtype())
        if ig is not None:
            ttnn.deallocate(ai)
        y = ttnn.to_memory_config(yi, default_out_mc(a, w, mc, th, M)) if is_sharded(mc) else yi
        if y is not yi:
            ttnn.deallocate(yi)
        if output_tensor is None:
            return y
        ttnn.copy(y, output_tensor)  # a preallocated output: one more copy
        ttnn.deallocate(y)
        return output_tensor
    if output_tensor is None:
        if is_sharded(mc):  # (L1: checked on entry)
            mc = default_out_mc(a, w, mc, th, M)
        output_tensor = ttnn.allocate_tensor_on_device(output_spec(a, w, th, mc), w.device)
    omc = output_tensor.memory_config()
    og = shard_geom(omc, Mt, w.out_Nt(), th) if is_sharded(omc) else None
    P, cs, ks = ov.get("P", p.s), ov.get("cs", p.cs), ov.get("ks", p.ks)
    if "ks" in ov and ks > 1:
        P, cs = 1, 1
    elif (not ov and plan is None and (P, cs, ks) == (1, 1, 1) and Mt == 1 and w.Kt % 2 == 0
          and max(st.w for st in w.G) <= 2):
        # decode with few or narrow strips: the planner's own K-split estimate, also below its K >= 8192 limit (each
        # band then needs half the activation and reads half of every strip; measured: mtp_fc M=32 12.0 -> 10.2 us,
        # router 12.1 -> 10.1, 1024 x 1024 6.8 -> 6.5; where the model says no, measured equal or slower). Only for
        # strips of <= 2 tiles: on wide strips the model is wrong (ff1_8b, 14-tile strips: 127 -> 134 us)
        e2 = w.estimate5(M, 1, th, 1, 2, io=io)
        if e2 is not None and e2.tile_h == th and e2.t_us < p.t_us:
            ks = 2
    cache = w.__dict__.setdefault("_l1s_progs", {})
    s_force = ov.get("S") or None
    if "pr" in ov:
        raise ValueError("the pull-relay path ('gather:pr=...') was removed (2026-11-18): it never measured faster than "
                         "the BANDS noswap variants (MEAS_dm s10.12-10.18); use plan='gather' or None")
    key = (M, P, cs, ks, th, _sig(amc), _sig(omc), s_force, w.cb_room, w.epi, act_corner())
    ent = cache.get(key)
    if ent is None:
        prog, info = program_gather(w, M, P, a, output_tensor, th, cs, ks, ig, og, s_force=s_force)
        ent = cache[key] = [prog, info, (a.buffer_address(), output_tensor.buffer_address())]
    elif "_launcher" not in ent[1]:  # (a _dispatch.Launcher patches its own addresses)
        prog, info, last = ent
        cur = (a.buffer_address(), output_tensor.buffer_address())
        if last != cur:
            addr = {"a": cur[0], "o": cur[1]}
            kk = prog.kernels
            for ki, x, y, i, t in info["addr_slots"]:
                kk[ki].runtime_args[x][y][i] = addr[t]
            ent[2] = cur
    w.last_info = ent[1]
    from . import _dispatch

    _dispatch.launch(w.device, ent, [a, w.W, output_tensor], weights=((1, w.w_extent()),))
    return output_tensor
