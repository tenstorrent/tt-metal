# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The expert stream: every chip computes every routed expert on its own tokens while the experts' weights travel
around the mesh.

Each chip holds 1 / N of the experts in DRAM (its "own" experts). The chip's routed-expert cores form G groups of 20
(two columns x ten rows); group g serves lane g: one Hamiltonian cycle of the mesh on one link (bidirectional lanes:
experts travel both ways round it; one-way lanes: two lanes a (cycle, link), one a direction). Core j of a group
holds slice j of whichever expert its group is computing, in one of K weight slots (the same L1 address on every core
and chip). A chip's own experts are read from DRAM into a slot by the group's BRISCs; every expert is forwarded on by
the group cores themselves, packet by packet, into the same core and slot of the next chip on the lane, through the
group's fabric mux of that direction. A static schedule (schedule.py) fixes, per chip and slot, the experts it holds in
turn and the compute order; a slot's next occupant is only sent once the slot has freed its previous one (a credit
back one hop), and every wait is on an earlier event of the schedule's model, so the lanes cannot deadlock.

Per expert, a group computes gate/up -> SwiGLU -> down on the expert's tokens (the head's token lists) as K-split
groups: core (c, r) holds the gate/up weights' K tiles [KSL r, KSL (r + 1)) of its column's 10 pairs and computes
partials, x rows go partner to partner, partials are reduce-scattered down the column to each pair's owner, which
folds them into its h tile; the h row is chained to every core of the group; each core computes its DCOLS down columns
and writes its part of every down row straight to the token's result row (row-major, posted writes, fenced at the
end).

Kernels a group core: stream_writer.cpp (BRISC, NOC0), stream_reader.cpp (NCRISC, NOC1), stream_compute.cpp; the
fabric mux (tt_fabric_mux.cpp) on the group's mux cores.

Core layout: group g in a pair of logical columns (contiguous in NoC x), its mux cores in a column west of it (rows
MUX_ROWS): the cores reach their muxes on NOC1 (north, then west) without entering another group's columns."""

import torch

import ttnn
from models.demos.weight_streaming.common import (
    FABRIC_DEFINES,
    TILE_BYTES,
    cb,
    crs,
    kernel,
    noc,
    noc_rects,
    node,
    sharded_l1,
    stamps_tensor,
)
from models.demos.weight_streaming.config import GroupConfig, StreamConfig
from models.demos.weight_streaming.schedule import lanes

LANE_PAIRS = [(1, 2), (4, 5), (7, 8), (10, 11)]
MUX_COL = [0, 3, 6, 9]
MUX_ROWS = (4, 5)  # direction 0, direction 1
fabric_mux = ttnn.experimental.fabric_mux

# G <= 2 (the tray): columns (4, 5) and (9, 10), muxes in 3 and 8. Measured on the tray (K split, M 586): 62.5% against
# 59.5% in (1, 2) / (4, 5); (1, 2) / (7, 8) 58.7-59.1%, (4, 5) / (7, 8) 58.7%, (3, 4) or (5, 6) with (9, 10) 61.2%. The
# group cores' compute is position dependent (gate/up MATH time a row ~10% longer in columns 1-2 / 7-8 than in 4-5).
LAYOUT_G2 = [(4, 5, 3), (9, 10, 8)]


def group_layout(G):
    """(column a, column b, mux column) of each group."""
    if G <= 2:
        return LAYOUT_G2
    return [(a, b, m) for (a, b), m in zip(LANE_PAIRS, MUX_COL)]


def lane_cores(g, G=4):
    a, b, _ = group_layout(G)[g]
    return [(a, y) for y in range(10)] + [(b, y) for y in range(10)]  # core j = c * 10 + y


def mux_core(g, d, G=4):
    return (group_layout(G)[g][2], MUX_ROWS[d])


def build_stream(
    mesh, cfg: GroupConfig, sc: StreamConfig, x_t, idx_t, counts_t, ws_t, out_t, tab_t, T, dest_t, fence_row
):
    """The stream's mesh program; returns (mesh program, io tensors, stamps). T: schedule.make_tables(); x_t the tokens
    row-major [TX, H]; idx_t / dest_t the experts' token lists and result-row lists [nexp, RMAX 32] uint32; counts_t the
    experts' row counts; ws_t the chip's own experts (weights.slice_layout); out_t the row-major result buffer
    [rows, H]; fence_row: the first of out_t's spare rows (one a DRAM bank) the posted row writes' fence rewrites."""
    R, Cn = tuple(mesh.shape)
    N, G, GC = R * Cn, cfg.G, cfg.GC
    assert GC == 20 and cfg.PAIRS == GC and cfg.DCOLS * GC == cfg.HT
    ln = lanes((R, Cn), sc)
    groups = [lane_cores(g, G) for g in range(G)]
    C = [c for gr in groups for c in gr]
    # (one-way lanes: group g's packets on its own mux (direction 0); its credits (direction 1) on header-only channels
    # of its partner g ^ 1's mux, whose direction 0 is g's direction 1 - one mux a group)
    oneway = sc.oneway and not sc.nofab
    muxes = [] if sc.nofab else [mux_core(g, d, G) for g in range(G) for d in range(1 if oneway else 2)]
    assert not set(muxes) & set(C)
    gx, gy = mesh.compute_with_storage_grid_size().x, mesh.compute_with_storage_grid_size().y
    assert all(x < gx and y < gy for x, y in C + muxes), f"core layout outside the {gx} x {gy} grid"
    cset = crs(C)
    KT, KTD, DC, NS = cfg.KT, cfg.PAIRS, cfg.DCOLS, cfg.NS
    DB = 3
    WGU, WDN = KT * 2, KTD * DC
    wtile, htile, xtile = TILE_BYTES[cfg.w_dt], TILE_BYTES[cfg.h_dt], TILE_BYTES[cfg.x_dt]
    E, TLW, K = T["E"], T["TLW"], T["K"]
    # L1 tensors (same address on every core and chip); the weight slots first, at the top of L1: the BRISC reads
    # whole chunks from DRAM straight into them (64 B aligned)
    wgu_ring = sharded_l1(mesh, C, [K * WGU * 32, 32], cfg.w_dt, ttnn.TILE_LAYOUT)
    wd_ring = sharded_l1(mesh, C, [K * WDN * 32, 32], cfg.w_dt, ttnn.TILE_LAYOUT)
    assert wgu_ring.buffer_address() % 64 == 0 and wd_ring.buffer_address() % 64 == 0, "weight slots 64 B aligned"
    w16 = lambda n: sharded_l1(mesh, C, [n, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    warr, cred, freew, arr_stage = w16(K), w16(2 * K), w16(K), w16(2)
    hring = sharded_l1(mesh, C, [NS * KTD * 32, 32], cfg.h_dt, ttnn.TILE_LAYOUT)
    hflags = w16(NS * 2)
    # h ring credits: consumed h rows of the column's cores, then the partner
    hcred = w16(GC // 2 + 1)
    KSL = KT // 10
    BK, NX = KSL, sc.ks_nxr  # (the x ring: NXR rows of KSL tiles; xflags 2 words a row: the two partners)
    xring = sharded_l1(mesh, C, [NX * BK * 32, 32], cfg.x_dt, ttnn.TILE_LAYOUT)
    xflags = w16(2 * NX)
    ptile = TILE_BYTES[ttnn.bfloat16]
    xcred, lflags, lcred, kscr = w16(2), w16(sc.ks_d * 10), w16(10), w16(8)
    land = sharded_l1(mesh, C, [sc.ks_d * 20 * 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)
    pring = sharded_l1(mesh, C, [sc.ks_pd * 20 * 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT)
    xprog = w16(GC)
    # DRAM -> L1 reads need the L1 address congruent to the DRAM one mod 64: 64-aligned landing spots inside these
    counts_l1 = sharded_l1(mesh, C, [1, 32 + max(4, cfg.nexp)], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    idx_l1 = sharded_l1(mesh, C, [12, 32], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    table_l1 = sharded_l1(mesh, C, [1, TLW + 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    a64 = lambda a: (a + 63) // 64 * 64
    cnt_base, idx_addr, tab_base = (
        a64(counts_l1.buffer_address()),
        a64(idx_l1.buffer_address()),
        a64(table_l1.buffer_address()),
    )
    st = stamps_tensor(mesh, C)
    # (the row writes need CB 17 64 B aligned)
    ysh = sharded_l1(mesh, C, [sc.ydep * cfg.DCOLS * 32, 32], cfg.out_dt, ttnn.TILE_LAYOUT)
    if sc.nofab:
        mcfg, ctype, client_ct, mesh_id = None, None, [0] * 5, 0  # (the reader's mux CT args are placeholders)
    else:
        mcfg = fabric_mux.Config(
            num_full_size_channels=GC,
            num_header_only_channels=GC if oneway else 0,
            num_buffers_per_full_size_channel=sc.nbuf,
            num_buffers_per_header_only_channel=sc.nbuf if oneway else 0,
            full_size_channel_buffer_size_bytes=fabric_mux.channel_buffer_size_bytes(mesh),
            base_l1_address=ttnn.get_allocator_base_address(mesh, ttnn.BufferType.L1),
        )
        ctype = fabric_mux.ChannelType.FULL_SIZE
        hotype = fabric_mux.ChannelType.HEADER_ONLY
        nclients = 2 * GC if oneway else GC  # (a mux's clients: its termination master waits for the rest)
        client_ct = list(fabric_mux.client_compile_time_args(num_clients=nclients, channel_type=ctype, config=mcfg))
        if oneway:
            ho_ct = list(fabric_mux.client_compile_time_args(num_clients=nclients, channel_type=hotype, config=mcfg))
            assert ho_ct[0] == client_ct[0] and ho_ct[2:] == client_ct[2:], (ho_ct, client_ct)
        mesh_id = int(node(mesh, (0, 0)).mesh_id)
    dm = lambda risc: ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0 if risc == 0 else ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.RISCV_0_default if risc == 0 else ttnn.NOC.RISCV_1_default,
    )
    utd = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode([ttnn.UnpackToDestMode.Default] * 64)
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True)
    ccfg.unpack_to_dest_mode = utd
    act_defs = [
        ("EXPERT_ACTIVATION_BETA", "1.0f"),
        ("EXPERT_ACTIVATION_LINEAR_BETA", "1.0f"),
        ("EXPERT_ACTIVATION_LIMIT", "7.0f"),
        ("EXPERT_ACTIVATION_ALPHA", "1.702f"),
    ]
    # (the down of row q runs once row q + DN_LAG is folded; the h ring must hold the rows in between - NS 2 with
    # DN_LAG 3 hung on the tray, NS 3 with DN_LAG 3 runs: folded h tiles can wait in CB 16 meanwhile)
    assert NS >= cfg.dn_lag, f"h ring NS {NS} below DN_LAG {cfg.dn_lag} (deadlock)"
    assert sc.ks_tl < sc.ks_nxr, "direct tilize: the look-ahead must stay inside the x ring"
    # the data-movement kernels' defines: constants and L1 addresses
    common_defs = [
        ("WL_K", str(K)),
        ("WL_XP", "1"),
        ("WL_HP", "1"),
        ("WL_HCRED", str(hcred.buffer_address())),
        ("WL_KS", str(KSL)),
        ("WL_KS_XCRED", str(xcred.buffer_address())),
        ("WL_KS_D", str(sc.ks_d)),
        ("WL_KS_LAND", str(land.buffer_address())),
        ("WL_KS_LFLAGS", str(lflags.buffer_address())),
        ("WL_KS_LCRED", str(lcred.buffer_address())),
        ("WL_KS_PTILE", str(ptile)),
        ("WL_KS_SCR", str(kscr.buffer_address())),
        ("WL_KS_BAL", str(sc.ks_bal)),
    ]
    writer_defs = common_defs + [("WL_KS_XRM", str(cfg.XRM))]
    reader_defs = common_defs + [
        ("WL_KS_PD", str(sc.ks_pd)),
        ("WL_KS_PRING", str(pring.buffer_address())),
        ("WL_Y_FENCE", str(fence_row)),
        ("WL_WPOLL", str(sc.wpoll)),
    ]
    reader_defs += [("WL_NO_FABRIC", "1")] if sc.nofab else FABRIC_DEFINES
    if oneway:
        reader_defs += [("WL_HO_BUFSZ", str(ho_ct[1]))]
    mpd = ttnn.MeshProgramDescriptor()
    for r in range(R):
        for c in range(Cn):
            me_rc = (r, c)
            kernels, rd_idx = [], []
            nxt = {}
            for g, gr in enumerate(groups):
                cyc, link = ln[g]
                if sc.nofab:
                    nxt[g] = (me_rc, me_rc)
                else:
                    i = cyc.index(me_rc)
                    nxt[g] = (cyc[(i + 1) % N], cyc[(i - 1) % N])
                nid = [0, 0] if sc.nofab else [int(node(mesh, nxt[g][d]).chip_id) for d in range(2)]
                rs = noc_rects(mesh, gr)
                assert len(rs) == 1, rs
                r0 = list(rs[0][:4])
                r_noc1 = [r0[2], r0[3], r0[0], r0[1]]
                cx0, ny0 = noc(mesh, *gr[0])
                cx1, _ = noc(mesh, *gr[10])
                cp_rt, rd_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for j, (x, y) in enumerate(gr):
                    assert noc(mesh, x, y) == ((cx0, cx1)[j // 10], ny0 + j % 10)
                    xy = noc(mesh, x, y)
                    cp_rt[x][y] = [st.buffer_address(), j, g, E]
                    wr_rt[x][y] = [j, g, E, cx0, cx1, ny0, out_t.buffer_address(), x_t.buffer_address()] + [
                        idx_t.buffer_address(),
                        counts_t.buffer_address(),
                        st.buffer_address(),
                        tab_t.buffer_address(),
                        ws_t.buffer_address(),
                    ]
                    rd_rt[x][y] = [j, g, E, cx0, cx1, ny0, st.buffer_address(), out_t.buffer_address(), mesh_id] + [
                        nid[0],
                        nid[1],
                        xy[0] | xy[1] << 8,
                        x_t.buffer_address(),
                        idx_t.buffer_address(),
                        counts_t.buffer_address(),
                        tab_t.buffer_address(),
                        ws_t.buffer_address(),
                        dest_t.buffer_address(),
                    ]
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=kernel("stream_writer.cpp"),
                        core_ranges=crs(gr),
                        compile_time_args=[KT, BK, KTD, DC, GC, G, NS, hring.buffer_address(), hflags.buffer_address()]
                        + r0
                        + [htile, cfg.HT, cfg.RMAX, cfg.H * 2, cnt_base, idx_addr, cfg.nexp]
                        + [NX, xring.buffer_address(), xflags.buffer_address(), xprog.buffer_address(), xtile]
                        + [tab_base, TLW * 4, wgu_ring.buffer_address(), wd_ring.buffer_address()]
                        + [warr.buffer_address(), freew.buffer_address(), sc.CHT, wtile, sc.D]
                        + list(ttnn.TensorAccessorArgs(out_t).get_compile_time_args())
                        + list(ttnn.TensorAccessorArgs(x_t).get_compile_time_args())
                        + list(ttnn.TensorAccessorArgs(idx_t).get_compile_time_args())
                        + list(ttnn.TensorAccessorArgs(counts_t).get_compile_time_args())
                        + list(ttnn.TensorAccessorArgs(tab_t).get_compile_time_args())
                        + list(ttnn.TensorAccessorArgs(ws_t).get_compile_time_args()),
                        runtime_args=wr_rt,
                        defines=writer_defs,
                        config=dm(0),
                    )
                )
                rd_idx.append(len(kernels))
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=kernel("stream_reader.cpp"),
                        core_ranges=crs(gr),
                        compile_time_args=[KT, BK, KTD, DC, GC, G, NS, NX, hflags.buffer_address()]
                        + [xring.buffer_address(), xflags.buffer_address(), xprog.buffer_address()]
                        + r_noc1
                        + [xtile, cnt_base, tab_base, hring.buffer_address(), htile, warr.buffer_address()]
                        + [0, cfg.HT, wgu_ring.buffer_address(), wd_ring.buffer_address()]
                        + [cred.buffer_address(), freew.buffer_address(), sc.CHT, wtile]
                        + client_ct
                        + list(ttnn.TensorAccessorArgs(out_t).get_compile_time_args())
                        + list(ttnn.TensorAccessorArgs(x_t).get_compile_time_args())
                        + list(ttnn.TensorAccessorArgs(idx_t).get_compile_time_args())
                        + list(ttnn.TensorAccessorArgs(counts_t).get_compile_time_args())
                        + list(ttnn.TensorAccessorArgs(tab_t).get_compile_time_args())
                        + list(ttnn.TensorAccessorArgs(ws_t).get_compile_time_args())
                        + list(ttnn.TensorAccessorArgs(dest_t).get_compile_time_args())
                        + [cfg.RMAX, cfg.H * 2, cfg.nexp, TLW * 4, idx_addr, sc.D],
                        runtime_args=rd_rt,
                        defines=reader_defs,
                        config=dm(1),
                    )
                )
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=kernel("stream_compute.cpp"),
                        core_ranges=crs(gr),
                        compile_time_args=[KSL, KTD, DC, DB, cnt_base, G, GC, sc.ks_fl, sc.ks_tl, tab_base + 64],
                        named_compile_time_args=[("expert_activation", 0)],
                        defines=act_defs + [("DN_LAG", str(cfg.dn_lag)), ("KS_XDIRECT", str(sc.ks_nxr))],
                        runtime_args=cp_rt,
                        config=ccfg,
                    )
                )
            mux_idx = len(kernels)
            mrt = ttnn.RuntimeArgs()
            for m in muxes:
                mrt[m[0]][m[1]] = []
            if not sc.nofab:
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source="tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp",
                        core_ranges=crs(muxes),
                        compile_time_args=list(mcfg.kernel_compile_time_args()),
                        runtime_args=mrt,
                        defines=FABRIC_DEFINES,
                        config=ttnn.DataMovementConfigDescriptor(
                            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
                        ),
                        opt_level=fabric_mux.KernelBuildOptLevel.O3,
                    )
                )
            cbs = [
                ttnn.cb_descriptor_from_sharded_tensor(0, xring),
                ttnn.cb_descriptor_from_sharded_tensor(1, wgu_ring),
                ttnn.cb_descriptor_from_sharded_tensor(2, hring),
                ttnn.cb_descriptor_from_sharded_tensor(3, wd_ring),
                cb(7, ttnn.bfloat16, cfg.XRM * BK, cset),
                cb(8, ttnn.uint32, sc.ks_nxr, cset, page=32),
                cb(16, cfg.h_dt, 2, cset),
                ttnn.cb_descriptor_from_sharded_tensor(17, ysh),
                ttnn.cb_descriptor_from_sharded_tensor(4, land),
                ttnn.cb_descriptor_from_sharded_tensor(18, pring),
            ]
            sems = [ttnn.SemaphoreDescriptor(id=s, core_ranges=cset, initial_value=0) for s in range(6)]
            p = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            if not sc.nofab:
                nmux = 1 if oneway else 2
                for g, gr in enumerate(groups):
                    cyc, link = ln[g]
                    for d in range(nmux):
                        m = mux_core(g, d, G)
                        p.kernels[mux_idx].runtime_args[m[0]][m[1]].extend(
                            mcfg.kernel_runtime_args(
                                source_node_id=node(mesh, me_rc),
                                destination_node_id=node(mesh, nxt[g][d]),
                                link_index=link,
                                program_descriptor=p,
                                mux_logical_core=ttnn.CoreCoord(*m),
                            )
                        )
                # (the clients: direction d's 17 words a core; full-size channel j of the group's own mux d, or with
                # one-way lanes direction 1 header-only channel j of the partner's mux)
                cl, term = {}, {}
                for g, gr in enumerate(groups):
                    for d in range(nmux):
                        m = mux_core(g, d, G)
                        mux_vc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*m))
                        master_vc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*gr[0]))
                        term_sem = None
                        for j, (x, y) in enumerate(gr):
                            args = fabric_mux.client_runtime_args(
                                connection_valid=True,
                                is_termination_master=j == 0,
                                channel_type=ctype,
                                mux_virtual_core=mux_vc,
                                client_index=j,
                                client_logical_core=ttnn.CoreCoord(x, y),
                                config=mcfg,
                                program_descriptor=p,
                                termination_master_virtual_core=master_vc,
                                termination_master_semaphore_id=term_sem,
                            )
                            if j == 0:
                                term_sem = args[10]
                            cl[(g, d, j)] = list(args)
                        term[(g, d)] = term_sem
                if oneway:
                    for g, gr in enumerate(groups):
                        pg = g ^ 1
                        assert ln[pg][1] == ln[g][1], "partner lanes on one link"
                        assert nxt[pg][0] == nxt[g][1], "the partner's direction 0 is this lane's direction 1"
                        m = mux_core(pg, 0, G)
                        mux_vc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*m))
                        master_vc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*groups[pg][0]))
                        for j, (x, y) in enumerate(gr):
                            cl[(g, 1, j)] = list(
                                fabric_mux.client_runtime_args(
                                    connection_valid=True,
                                    is_termination_master=False,
                                    channel_type=hotype,
                                    mux_virtual_core=mux_vc,
                                    client_index=j,
                                    client_logical_core=ttnn.CoreCoord(x, y),
                                    config=mcfg,
                                    program_descriptor=p,
                                    termination_master_virtual_core=master_vc,
                                    termination_master_semaphore_id=term[(pg, 0)],
                                )
                            )
                for g, gr in enumerate(groups):
                    for d in range(2):
                        for j, (x, y) in enumerate(gr):
                            p.kernels[rd_idx[g]].runtime_args[x][y].extend(cl[(g, d, j)])
            mc = ttnn.MeshCoordinate(r, c)
            mpd[ttnn.MeshCoordinateRange(mc, mc)] = p
    io = [x_t, idx_t, counts_t, ws_t, tab_t, wgu_ring, wd_ring, hring, hflags, xring, xflags, xprog, counts_l1]
    io += [hcred]
    io += [idx_l1, table_l1, warr, cred, freew, arr_stage]
    io += [xcred, lflags, lcred, kscr, land, pring]
    io += [ysh, dest_t] + [st, out_t]
    return mpd, io, st


def stream_span_us(st, ci, clk):
    """The stream's device time on chip ci: earliest compute start to latest compute end over the group cores."""
    s = ttnn.to_torch(ttnn.get_device_tensors(st)[ci]).to(torch.int64) & 0xFFFFFFFF
    s = s.reshape(-1, 8 * 64)
    rel = lambda v: ((v - int(s[0, 0]) + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
    return (int(rel(s[:, 63]).max()) - int(rel(s[:, 0]).min())) / clk
