# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — the plan (pure host arithmetic, cached per mesh and shape) and the per-chip programs.

Layout on every chip (identical on all chips; only runtime args differ):

    x = 0 .. CG-1          x = gx-1
    +--------------------+------+
    | half 0 (fwd chain) | port | y = 0 .. Bt-1        grid row i = tile row i of the step's block,
    |  Bt x CG cores      | port |                      grid column g = column group g of half 0's columns
    +--------------------+ port |
    | half 1 (bwd chain) | port | y = Bt .. 2 Bt - 1   same for half 1's columns
    |  Bt x CG cores      |      |
    +--------------------+------+

Ports: port (d, l) at (gx-1, 2 l + d), d = 0 forward (to position p+1), 1 backward (to p-1). Port (d, l) serves the
cores of half d whose column groups belong to link l, both ways: it sends their finished pieces to the next chip and
tells them when their arrivals from the previous chip have landed.

Schedule (op_design.md): at step t the cores of half 0 on the chip at ring position s work on block (s - 1 - t) mod G,
half 1 on block (s + 1 + t) mod G: step 0 starts the two chains this chip starts, step G-1 is the chip's own block.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# Circular buffers. cb_arrival must stay FIRST: it spans the matmul and the port cores, and a CB gets one address over
# its cores, assigned in list order, so the ports (and the ports of the other chips, whose programs are identical)
# know the landing address on every matmul core. cb_gather (port cores only) stays LAST.
CB_ARRIVAL = 0  # landed partial sums from the upstream chip, one slot per step 1 .. G-1
CB_ACT = 1  # activation K-blocks (multicast)
CB_WEIGHTS = 2  # resident weight columns
CB_INTERM = 3  # fp32 K-accumulation (packer L1 acc)
CB_ZERO = 4  # zero tile: second operand of the fp32 arrival add
CB_STAGE = 5  # finished bf16 pieces waiting for the port
CB_OUT = 6  # the owned block's bf16 tiles, to lo / hi
CB_GATHER = 7  # port: its cores' pieces (2 slots each) + flags

# Program-local semaphores on the matmul cores (ids below the multicast channels').
SEM_PORT_BASE = 0  # the port writes its gather-buffer base here (also: its flags are clear)
SEM_ARRIVAL = 1  # the port counts my landed arrivals here
SEM_CREDIT = 2  # the port hands back my gather slots here
SEM_MCAST_FIRST = 3

TILE_BF16 = 2048
TILE_FP32 = 4096
MAX_RUNTIME_ARGS = 341  # per kernel per core
DEST_TILES_FP32_HALF_SYNC = 4

# Phase-0 knobs (op_design.md, Blocking Model)
KB = 16  # A / compute K-block (tiles)
KBW = 8  # W multicast K-block (tiles of K per round)
A_AHEAD = 2  # rounds an A sender starts its DRAM reads early; cb_act holds A_AHEAD + 1 K-blocks
W_AHEAD = 1  # rounds a W sender starts its DRAM reads early (cb_w is resident: no slot limit)
INC_EVERY = 8  # fused write + increment on every this-many-th packet of a step (and on its last)
HDR_RING = 8  # packet headers in flight on a port sender (pool: 12 per RISC); flushed every HDR_RING packets
MAX_CHUNKS = 3  # cores one packet may land in (scatter write); a packet carrying the increment lands in <= 2
MAX_CHUNKS_INC = 2  # the fused scatter write + increment's limit
W_STAGGER_US = 2.0  # wave k of a port's column groups starts its W feed k x this late (Perf 1: 2 and 3 us equal)
AICLK_MHZ = 1350  # Blackhole AICLK: converts the stagger to the cycles riscv_wait counts


def _split_even(total, parts):
    """`parts` widths summing to `total`, the first `total % parts` one wider."""
    base, rem = divmod(total, parts)
    return [base + (1 if g < rem else 0) for g in range(parts)]


def _partition(widths, parts):
    """Assign column groups to `parts` links, largest first, to the lighter link (glm53_qkv_a_rows: 22 / 19 columns,
    groups interleaved between the links). The exact 21 / 20 split (groups 0-4 / 5-10) measured +0.8 us, within the
    noise band and not a win, so the interleaved largest-first split stays."""
    order = sorted(range(len(widths)), key=lambda g: (-widths[g], g))
    load, sets = [0] * parts, [[] for _ in range(parts)]
    for g in order:
        l = min(range(parts), key=lambda q: (load[q], q))
        sets[l].append(g)
        load[l] += widths[g]
    return [sorted(s) for s in sets]


@dataclasses.dataclass
class Plan:
    M: int
    K: int
    N: int
    G: int
    axis: int
    num_links: int
    gx: int
    gy: int
    Bt: int
    Kt: int
    Nt: int
    CG: int
    NW: int
    half_cols: list  # [Nh0, Nh1]
    widths: list  # [half][g] -> columns of group g
    col0: list  # [half][g] -> first global column of group g
    links: list  # [half][l] -> column groups of link l
    kb: int
    nkb: int
    kbw: int
    chips: dict  # coord -> {"pos", "fwd", "bwd", "fwd_links", "bwd_links"}
    gather_pages: int
    pkt_tiles: int  # bf16 tiles per fabric packet (the fabric's max payload)

    def matmul_core(self, h, i, g):
        return ttnn.CoreCoord(g, h * self.Bt + i)

    def port_core(self, d, l):
        return ttnn.CoreCoord(self.gx - 1, 2 * l + d)

    def matmul_cores(self):
        return [self.matmul_core(h, i, g) for h in range(2) for i in range(self.Bt) for g in range(self.CG)]

    def port_cores(self):
        return [self.port_core(d, l) for l in range(self.num_links) for d in range(2)]

    def port_list(self, d, l):
        """Port (d, l)'s cores in the order its stream carries them: [(i, g)], group-major (every row of its first
        column group, then the next). The groups' W feeds are staggered in this order (`wave`), so step-0 pieces
        finish in send order and a step's first packets need only the first groups' W (Perf 1)."""
        return [(i, g) for g in self.links[d][l] for i in range(self.Bt)]

    def wave(self, h, g):
        """Position of column group g in its port's group list: its W feed starts wave x W_STAGGER_US late."""
        for gs in self.links[h]:
            if g in gs:
                return gs.index(g)
        raise KeyError(g)

    def port_layout(self, d, l):
        """Slot-major gather buffer of port (d, l): [slot 0: every core's piece in stream order][slot 1][flags], so a
        packet is one contiguous run that may span several cores' pieces. Returns [(slot-0 offset, flag offset)] per
        core, the slot stride and the bytes the buffer needs."""
        cores = self.port_list(d, l)
        regions, off = [], 0
        for _, g in cores:
            regions.append(off)
            off += self.widths[d][g] * TILE_BF16
        stride = off
        flags0 = (2 * stride + 15) // 16 * 16
        return [(r, flags0 + 16 * j) for j, r in enumerate(regions)], stride, flags0 + 16 * len(cores)

    def port_packets(self, d, l):
        """Port (d, l)'s packets of one step (the same every step) and, per core, how many of the step's increments
        cover its last tile (see cut_packets)."""
        return cut_packets([self.widths[d][g] for _, g in self.port_list(d, l)], self.pkt_tiles)


def cut_packets(ns, pkt_tiles, max_chunks=MAX_CHUNKS, inc_every=INC_EVERY):
    """Cut a step's stream of pieces (ns[j] = tiles of the j-th core of the port's list) into full fabric packets of
    up to `pkt_tiles` tiles, each landing in up to `max_chunks` cores (scatter write; MAX_CHUNKS_INC on the packets
    that carry the arrival increment: every inc_every-th and the last). The router pays per packet (~0.2 us each on
    this ring, Perf 1), so packets are filled rather than one per core.

    Returns (packets, need, incs): packets = [(src tile in the stream, tiles, inc, [(core j, tile offset in its
    piece, tiles)])]; need[j] = increments of the step up to the first one at or after core j's last tile;
    incs = increments per step."""
    pre = [0]
    for n in ns:
        pre.append(pre[-1] + n)

    def take(j, off, maxc):
        chunks, left = [], pkt_tiles
        while left and j < len(ns) and len(chunks) < maxc:
            nt = min(left, ns[j] - off)
            chunks.append((j, off, nt))
            left -= nt
            off += nt
            if off == ns[j]:
                j, off = j + 1, 0
        return chunks, j, off

    pkts, j, off = [], 0, 0
    while j < len(ns):
        k = len(pkts)
        chunks, j2, off2 = take(j, off, MAX_CHUNKS_INC if (k + 1) % inc_every == 0 else max_chunks)
        if j2 == len(ns) and len(chunks) > MAX_CHUNKS_INC:  # the step's last packet carries an increment
            chunks, j2, off2 = take(j, off, MAX_CHUNKS_INC)
        pkts.append([pre[chunks[0][0]] + chunks[0][1], sum(c[2] for c in chunks), False, chunks])
        j, off = j2, off2
    last_pkt, incs_upto, c = {}, [], 0
    for k, p in enumerate(pkts):
        p[2] = (k + 1) % inc_every == 0 or k + 1 == len(pkts)
        c += p[2]
        incs_upto.append(c)
        for cj, coff, nt in p[3]:
            if coff + nt == ns[cj]:
                last_pkt[cj] = k
    need = []
    for cj in range(len(ns)):
        k = last_pkt[cj]
        while not pkts[k][2]:
            k += 1
        need.append(incs_upto[k])
    assert sum(p[1] for p in pkts) == pre[-1]
    return [tuple(p) for p in pkts], need, c


_PLAN_CACHE = {}


def _node(mesh_device, coord):
    return mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))


def plan_for(mesh_device, a_shape, w_shape, *, cluster_axis, num_links, split_width):
    key = (id(mesh_device), a_shape, w_shape, cluster_axis, num_links, split_width)
    if key in _PLAN_CACHE:
        return _PLAN_CACHE[key][1]
    rows, cols = tuple(mesh_device.shape)
    G = (rows, cols)[cluster_axis]
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    Mt, Kt, Nt = M // 32, K // 32, N // 32
    Bt = Mt // G
    grid = mesh_device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y

    # Ring neighbours and their links; every hop must be one direct link.
    chips, usable = {}, None
    for r in range(rows):
        for c in range(cols):
            coord = (r, c)
            pos = coord[cluster_axis]

            def at(p):
                return (r, p) if cluster_axis == 1 else (p, c)

            fwd, bwd = at((pos + 1) % G), at((pos - 1) % G)
            ch = {"pos": pos, "fwd": fwd, "bwd": bwd}
            for d, peer in (("fwd", fwd), ("bwd", bwd)):
                links = list(ttnn.get_forwarding_link_indices(mesh_device, _node(mesh_device, coord),
                                                              _node(mesh_device, peer)))
                if not links:
                    raise ValueError(f"matmul_reduce_scatter: no direct link {coord} -> {peer} (Ring needs a wrap link)")
                ch[f"{d}_links"] = links
                usable = len(links) if usable is None else min(usable, len(links))
            chips[coord] = ch
    L = usable if num_links is None else num_links
    if L > usable:
        raise ValueError(f"matmul_reduce_scatter: num_links={num_links} but only {usable} usable link(s) per hop")

    # Matmul layout: two Bt x CG halves stacked in rows, ports in the last column.
    if 2 * Bt > gy:
        raise ValueError(f"matmul_reduce_scatter: a block of {Bt} tile rows needs {2 * Bt} grid rows, grid has {gy}")
    if 2 * L > gy:
        raise ValueError(f"matmul_reduce_scatter: {2 * L} port cores do not fit the {gy}-row strip")
    half_cols = [(Nt + 1) // 2, Nt // 2]
    CG = min(gx - 1, half_cols[1])
    widths = [_split_even(half_cols[h], CG) for h in range(2)]
    NW = max(max(w) for w in widths)
    if NW > DEST_TILES_FP32_HALF_SYNC:
        raise ValueError(f"matmul_reduce_scatter: {NW} output tiles per core exceed the fp32 DEST subblock")
    col0 = []
    for h in range(2):
        acc, row = h * half_cols[0], []
        for wdt in widths[h]:
            row.append(acc)
            acc += wdt
        col0.append(row)
    links = [_partition(widths[h], L) for h in range(2)]
    kb = KB if Kt % KB == 0 else Kt
    kbw = KBW if Kt % KBW == 0 else Kt
    pkt_tiles = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // TILE_BF16
    if pkt_tiles < 1:
        raise ValueError("matmul_reduce_scatter: the fabric's max payload holds no bf16 tile")

    plan = Plan(M=M, K=K, N=N, G=G, axis=cluster_axis, num_links=L, gx=gx, gy=gy, Bt=Bt, Kt=Kt, Nt=Nt, CG=CG, NW=NW,
                half_cols=half_cols, widths=widths, col0=col0, links=links, kb=kb, nkb=Kt // kb, kbw=kbw,
                chips=chips, gather_pages=0, pkt_tiles=pkt_tiles)
    need = max(plan.port_layout(d, l)[2] for d in range(2) for l in range(L))
    plan.gather_pages = -(-need // TILE_BF16)
    _PLAN_CACHE[key] = (mesh_device, plan)
    return plan


_MCAST_CACHE = {}


def _mcasts(mesh_device, plan):
    key = (id(mesh_device), plan.Bt, plan.CG)
    if key not in _MCAST_CACHE:
        rect = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(plan.CG - 1, 2 * plan.Bt - 1))]
        )
        # A: one group per grid row (CG cores, row-major), the row's cores sending in turn (NCRISC, NoC0).
        mc_a = ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=ttnn.NOC.NOC_0), rect, plan.CG,
                          ttnn.McastRotatingSenderConfig())
        # W: one group per half-column (Bt cores, column-major), sending in turn (BRISC, NoC1).
        mc_w = ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=ttnn.NOC.NOC_1), rect, plan.Bt,
                          ttnn.McastRotatingSenderConfig(), ttnn.McastCoreOrder.ColumnMajor)
        _MCAST_CACHE[key] = (mesh_device, mc_a, mc_w)
    return _MCAST_CACHE[key][1], _MCAST_CACHE[key][2]


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _cb(index, pages, page_bytes, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=pages * page_bytes,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)],
    )


def create_mesh_program_descriptor(mesh_device, plan, a, w, lo, hi, *, ready_addr, arrive_addr, math_fidelity):
    G, Bt, CG, NW, L = plan.G, plan.Bt, plan.CG, plan.NW, plan.num_links
    a_page, w_page, o_page = int(a.buffer_page_size()), int(w.buffer_page_size()), int(lo.buffer_page_size())
    lo_w, hi_w = int(lo.padded_shape[-1]) // 32, int(hi.padded_shape[-1]) // 32
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    lo_ct = list(ttnn.TensorAccessorArgs(lo).get_compile_time_args())
    hi_ct = list(ttnn.TensorAccessorArgs(hi).get_compile_time_args())
    a_addr, w_addr, lo_addr, hi_addr = (int(t.buffer_address()) for t in (a, w, lo, hi))
    virt = mesh_device.worker_core_from_logical_core
    mm_cores, port_cores = plan.matmul_cores(), plan.port_cores()
    mm_crs, port_crs, all_crs = _crs(mm_cores), _crs(port_cores), _crs(mm_cores + port_cores)
    mc_a, mc_w = _mcasts(mesh_device, plan)
    src_file = ttnn.KernelDescriptor.SourceType.FILE_PATH
    includes = [str(KERNEL_DIR)]

    # which port serves a matmul core, and where its slots / flags sit in that port's gather buffer
    serve = {}
    for d in range(2):
        for l in range(L):
            layout, stride, _ = plan.port_layout(d, l)
            for (i, g), (roff, foff) in zip(plan.port_list(d, l), layout):
                serve[(d, i, g)] = (l, roff, foff, stride)

    cbs = [
        _cb(CB_ARRIVAL, (G - 1) * NW, TILE_BF16, ttnn.bfloat16, all_crs),  # FIRST (see above)
        _cb(CB_ACT, (A_AHEAD + 1) * plan.kb, a_page, ttnn.bfloat16, mm_crs),
        _cb(CB_WEIGHTS, plan.Kt * NW, w_page, w.dtype, mm_crs),
        _cb(CB_INTERM, NW, TILE_FP32, ttnn.float32, mm_crs),
        _cb(CB_ZERO, 1, TILE_BF16, ttnn.bfloat16, mm_crs),
        _cb(CB_STAGE, 2 * NW, TILE_BF16, ttnn.bfloat16, mm_crs),
        _cb(CB_OUT, NW, TILE_BF16, ttnn.bfloat16, mm_crs),
        _cb(CB_GATHER, plan.gather_pages, TILE_BF16, ttnn.bfloat16, port_crs),  # LAST
    ]

    mesh_desc = ttnn.MeshProgramDescriptor()
    for coord, ch in plan.chips.items():
        s = ch["pos"]
        program = ttnn.ProgramDescriptor()
        program.cbs = cbs
        program.semaphores = [
            ttnn.SemaphoreDescriptor(id=sid, core_type=ttnn.CoreType.WORKER, core_ranges=mm_crs, initial_value=0)
            for sid in (SEM_PORT_BASE, SEM_ARRIVAL, SEM_CREDIT)
        ]

        mm_reader_rt, mm_writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h in range(2):
            for i in range(Bt):
                rows = [Bt * ((s - 1 - t) % G if h == 0 else (s + 1 + t) % G) + i for t in range(G)]
                for g in range(CG):
                    core = plan.matmul_core(h, i, g)
                    l, roff, foff, stride = serve[(h, i, g)]
                    port = virt(plan.port_core(h, l))
                    w_delay = int(round(plan.wave(h, g) * W_STAGGER_US * AICLK_MHZ))
                    mm_reader_rt[core.x][core.y] = [a_addr] + rows
                    mm_writer_rt[core.x][core.y] = [
                        w_addr, lo_addr, hi_addr, plan.col0[h][g], plan.widths[h][g], port.x, port.y, roff, foff, i,
                        stride, w_delay,
                    ]
        mm_reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp"),
            source_type=src_file,
            core_ranges=mm_crs,
            compile_time_args=[CB_ACT, plan.kb, plan.nkb, plan.Kt, G, a_page, A_AHEAD] + a_ct,
            defines=[("MRS_MATMUL", "1")],
            runtime_args=mm_reader_rt,
            compiler_include_paths=includes,
            config=ttnn.ReaderConfigDescriptor(),
        )
        mm_writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
            source_type=src_file,
            core_ranges=mm_crs,
            compile_time_args=[
                CB_WEIGHTS, CB_ZERO, CB_ARRIVAL, CB_STAGE, CB_OUT, plan.Kt, plan.kbw, NW, G, w_page, o_page, plan.Nt,
                lo_w, hi_w, SEM_PORT_BASE, SEM_ARRIVAL, SEM_CREDIT, W_AHEAD,
            ]
            + w_ct
            + lo_ct
            + hi_ct,
            defines=[("MRS_MATMUL", "1")],
            runtime_args=mm_writer_rt,
            compiler_include_paths=includes,
            config=ttnn.WriterConfigDescriptor(),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp"),
            source_type=src_file,
            core_ranges=mm_crs,
            compile_time_args=[
                CB_ACT, CB_WEIGHTS, CB_INTERM, CB_ZERO, CB_ARRIVAL, CB_STAGE, CB_OUT, plan.kb, plan.nkb, NW, G,
            ],
            runtime_args=ttnn.RuntimeArgs(),
            compiler_include_paths=includes,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=math_fidelity, fp32_dest_acc_en=True),
        )
        mc_a.attach(program, "a", [mm_reader], SEM_MCAST_FIRST)
        mc_w.attach(program, "w", [mm_writer], mc_a.next_semaphore_id())

        port_reader_rt, port_writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        me = _node(mesh_device, coord)
        for d, dname in ((0, "fwd"), (1, "bwd")):
            peer = ch[dname]
            pn = _node(mesh_device, peer)
            for l in range(L):
                core = plan.port_core(d, l)
                cores = plan.port_list(d, l)
                layout, stride, _ = plan.port_layout(d, l)
                pkts, need, incs = plan.port_packets(d, l)
                xy = [virt(plan.matmul_core(d, i, g)) for i, g in cores]
                port_reader_rt[core.x][core.y] = [arrive_addr, len(cores), incs] + [
                    v for c, nd in zip(xy, need) for v in (c.x, c.y, nd)
                ]
                ready = virt(plan.port_core(1 - d, l))  # the peer's port that sends to my chip
                recv = virt(plan.port_core(d, l))  # the peer's port that counts my packets
                args = [ready_addr, arrive_addr, ready.x, ready.y, recv.x, recv.y, int(pn.mesh_id), int(pn.chip_id)]
                args += [len(cores), len(pkts), stride]
                for c, (i, g), (_, foff) in zip(xy, cores, layout):
                    args += [c.x, c.y, plan.widths[d][g], foff]
                for src, tiles, inc, chunks in pkts:  # head word, then one word per chunk
                    if len(cores) > 0xFF or tiles > 0xFF or src > 0xFFFF or NW > 0xFF:
                        raise ValueError("matmul_reduce_scatter: the port's packet table does not fit its encoding")
                    args.append(len(chunks) | (int(inc) << 4) | (tiles << 8) | (src << 16))
                    args += [cj | (coff << 8) | (nt << 16) for cj, coff, nt in chunks]
                args += list(ttnn.setup_fabric_connection(mesh_device, me, pn, ch[f"{dname}_links"][l], program, core))
                if len(args) > MAX_RUNTIME_ARGS:
                    raise ValueError(f"matmul_reduce_scatter: port ({d}, {l}) needs {len(args)} runtime args")
                port_writer_rt[core.x][core.y] = args
        port_reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp"),
            source_type=src_file,
            core_ranges=port_crs,
            compile_time_args=[G, SEM_ARRIVAL],
            defines=[("MRS_PORT", "1")],
            runtime_args=port_reader_rt,
            compiler_include_paths=includes,
            config=ttnn.ReaderConfigDescriptor(),
        )
        port_writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
            source_type=src_file,
            core_ranges=port_crs,
            compile_time_args=[G, NW, TILE_BF16, CB_GATHER, CB_ARRIVAL, HDR_RING, SEM_PORT_BASE, SEM_CREDIT],
            defines=[("MRS_PORT", "1")],
            runtime_args=port_writer_rt,
            compiler_include_paths=includes,
            config=ttnn.WriterConfigDescriptor(),
        )
        program.kernels = [mm_reader, mm_writer, compute, port_reader, port_writer]
        r, c = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc
