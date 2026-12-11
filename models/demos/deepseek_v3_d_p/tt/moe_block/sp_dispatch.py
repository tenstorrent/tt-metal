# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""SP dispatch (v0, a generic_op): the MoE block's dispatch on one mesh axis instead of two, for the [RING, RING]
carve with SP on mesh axis 1 (xy4-sp1: TP rings on axis 0, SP rings on axis 1, both of 4).

The head leaves each chip's own rows in its xbuf slots and a route word per own row (its chip mask). sparse_dispatch_2d
sends each row from its home chip to the chips of its experts over both axes. Here:

1. TP phase (spd_tp_send.cpp): every chip multicasts its own rows and route words around its TP ring, so every chip of
   an SP shard (a mesh column) holds the whole shard in xbuf, and the shard's route words (rw_all); a fin a segment
   (S / K rows), so the SP phase starts on a peer's rows as they land.
2. SP phase (spd_sp_send.cpp): chip (r, c) sends each token of its shard to the chips of its own SP ring (mesh row r)
   that hold one of the token's experts - 1 or 2 hops, a multicast when two need it. Every token's every expert chip
   is reached once: chip (r', c') is in exactly one SP ring, and that ring holds the token's shard on chip (r', c).
3. spd_recv.cpp: the op ends on a chip once every row written to it has landed.

Every sender core runs a reader (NCRISC, NoC 0: DRAM rows into a ring of slots) and a sender (BRISC, NoC 1: the fabric),
as sparse_dispatch_2d's ports do (spd_common.hpp). SPD_NSLOT (ring slots, 16), SPD_G (publish / free granularity, 4),
SPD_K (TP segments, 8).

The rows land in xbuf at their home slots as the 2D dispatch's do, so routed_experts_combine reads them unchanged. The
block numbers its chips (SP row, TP column): with SP on mesh axis 1, mesh (r, c) is the block's chip c x R + r - the
route words' chip-mask bit and the xbuf slot block.
Counter words: a persistent L1 tensor (made before the block's first head, so the head's L1 plan sees it); scratch
(row staging, route words) in the block's arena, which nothing holds between the head and the combine.
"""

from dataclasses import dataclass

import os

import torch
from loguru import logger

import ttnn

KDIR = "models/demos/deepseek_v3_d_p/tt/moe_block/sp_dispatch_kernels"
FAB_DEFS = [("FABRIC_2D", "1")]
# The 8 sender cores of a chip (TP: (+, link 0), (+, link 1), (-, link 0), (-, link 1), then the same on the SP ring)
# sit in logical row 0, each under its connection's Ethernet core (spd_probe.cpp: per chip, as sparse_dispatch_2d's
# port placement). HUB: the receiver and the TP fins' counter words, the same core on every chip (fins are multicast to
# one address). LAB SPD_PLACE=0: a fixed column (logical x 1, rows 0 .. 7) instead.
HUB = (0, 1)
# Blackhole: an Ethernet core's translated x is 20 + its channel; the channel's physical NoC x (row y 1, above worker row
# y 2 = logical row 0). Workers' translated x stands for their physical x (harvested columns aside).
BH_ETH_TRANSLATED_X0 = 20
BH_ETH_PHYS_X = (1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10)


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


@dataclass
class _Shape:
    R: int
    C: int
    S: int
    ROWB: int
    PB: int
    NPK: int


class SPDispatch:
    """One per MoEBlock. __init__ before the block's first head (the counter words' L1); __call__ in place of
    sparse_dispatch_2d."""

    def __init__(self, mesh_device, sp_axis: int):
        R, C = tuple(mesh_device.shape)
        grid = mesh_device.compute_with_storage_grid_size()
        self.row0 = [(x, 0) for x in range(grid.x)]
        cores = self.row0 + [HUB]
        assert sp_axis == 1 and R == 4 and C == 4, f"SP dispatch v0: a 4 x 4 mesh with SP on axis 1 (got {R}x{C}, {sp_axis})"
        self.mesh = mesh_device
        mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_crs(cores), [1, 32], ttnn.ShardOrientation.ROW_MAJOR),
        )
        # (32 words a core, used on the hub: word 0 the receiver's, 1 + p x 4 + j per TP source p and TP core j, 20 .. 27
        # the probe's, 31 the fins' 16 B write target)
        self.ncores = len(cores)
        self.cnt = ttnn.from_torch(
            torch.zeros(len(cores), 32, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device, memory_config=mem, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )  # fmt: skip
        self.rw_all = None
        self.programs = {}
        self.place = None  # (r, c) -> (TP cores, SP cores)  # (tensor addresses, arena) -> MeshProgramDescriptor

    def _node(self, rc):
        return self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(*rc))

    def _xy(self, core):
        v = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(*core))
        return v.x | v.y << 8

    def _conns(self, r, c):
        """the chip's 8 connections in sender order: (neighbour, link) - TP (+0, +1, -0, -1), then SP"""
        R, C = tuple(self.mesh.shape)
        tp = [(((r + s) % R, c), l) for s in (1, -1) for l in (0, 1)]
        sp = [((r, (c + s) % C), l) for s in (1, -1) for l in (0, 1)]
        return tp + sp

    def _placement(self):
        """per chip, its 8 sender cores: each the free row-0 core nearest (NoC x) its connection's Ethernet core"""
        R, C = tuple(self.mesh.shape)
        if os.environ.get("SPD_PLACE", "1") == "0":
            fixed = [(1, y) for y in range(8)]  # (column 1: the hub is (0, 1))
            return {(r, c): (fixed[:4], fixed[4:]) for r in range(R) for c in range(C)}
        cnt = int(self.cnt.buffer_address())
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(R):
            for c in range(C):
                chans = []
                for nb, l in self._conns(r, c):
                    args = ttnn.setup_fabric_connection(
                        mesh_device=self.mesh, src_fabric_node_id=self._node((r, c)), dst_fabric_node_id=self._node(nb),
                        link_idx=l, program_descriptor=ttnn.ProgramDescriptor(), worker_core=ttnn.CoreCoord(0, 0),
                    )  # fmt: skip
                    chans.append(int(list(args)[0]))
                rt = ttnn.RuntimeArgs()
                rt[HUB[0]][HUB[1]] = chans
                k = ttnn.KernelDescriptor(
                    kernel_source=f"{KDIR}/spd_probe.cpp",
                    core_ranges=_crs([HUB]),
                    compile_time_args=[len(chans), cnt + 80],
                    runtime_args=rt,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                    ),
                )
                mc = ttnn.MeshCoordinate(r, c)
                mpd[ttnn.MeshCoordinateRange(mc, mc)] = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
        ttnn.generic_op([self.rw_all, self.cnt], mpd)  # (generic_op takes an input and an output)
        words = ttnn.to_torch(self.cnt, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).to(torch.int64)
        vx = {core: self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(*core)).x for core in self.row0}
        place = {}
        for r in range(R):
            for c in range(C):
                row = words[(r * C + c) * self.ncores + self.ncores - 1]
                eth = [(int(row[20 + i]) & 0xFFFF, int(row[20 + i]) >> 16) for i in range(8)]
                phys = [BH_ETH_PHYS_X[ex - BH_ETH_TRANSLATED_X0] for ex, _ in eth]
                free, picked = list(self.row0), []
                for px in phys:
                    core = min(free, key=lambda k: (abs(vx[k] - px), k[0]))
                    free.remove(core)
                    picked.append(core)
                place[(r, c)] = (picked[:4], picked[4:])
                if (r, c) == (0, 0):
                    logger.info(
                        f"SP dispatch placement chip (0,0): eth {eth} (physical x {phys}) -> senders {picked} "
                        f"(x {[vx[k] for k in picked]}); row-0 x {sorted(vx.values())}"
                    )
        return place

    def __call__(self, xbuf, route_words, arena):
        R, C = tuple(self.mesh.shape)
        rows, ROWB = int(xbuf.shape[-2]), int(xbuf.shape[-1]) * 2
        S = rows // (R * C)
        assert S * R * C == rows and int(route_words.shape[-1]) == S, (
            f"SP dispatch: xbuf {list(xbuf.shape)} / route words {list(route_words.shape)} (one word a row expected)"
        )
        payload = ttnn._ttnn.fabric.get_tt_fabric_max_payload_size_bytes()
        PB = min(payload, ROWB) // 16 * 16
        sh = _Shape(R, C, S, ROWB, PB, -(-ROWB // PB))
        assert S * 4 <= PB, f"SP dispatch v0: the route words ({S * 4} B) in one packet of {PB} B"
        if self.rw_all is None or int(self.rw_all.shape[-1]) != R * S:
            self.rw_all = ttnn.from_torch(
                torch.zeros(1, 1, 1, R * S, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )  # fmt: skip
        key = (xbuf.buffer_address(), route_words.buffer_address(), self.rw_all.buffer_address(),
               arena.buffer_address(), S, ROWB)  # fmt: skip
        if self.place is None:
            self.place = self._placement()
        if key not in self.programs:
            arena_core_bytes = int(arena.memory_config().shard_spec.shape[0]) * 64
            self.programs[key] = self._build(sh, xbuf, route_words, int(arena.buffer_address()), arena_core_bytes)
        ttnn.generic_op([xbuf, route_words, self.rw_all, self.cnt, arena], self.programs[key])
        return xbuf

    def _build(self, sh: _Shape, xbuf, route_words, scratch, arena_core_bytes):
        R, C, S, ROWB, PB, NPK = sh.R, sh.C, sh.S, sh.ROWB, sh.PB, sh.NPK
        # NSLOT row slots in a sender core's ring, published / freed G at a time; K segments of S a TP core signals
        NSLOT = int(os.environ.get("SPD_NSLOT", "16"))
        G = int(os.environ.get("SPD_G", "4"))
        K = next(k for k in (int(os.environ.get("SPD_K", "8")), 8, 4, 2, 1) if S % k == 0)
        assert NSLOT % G == 0 and NSLOT >= 2 * G, (NSLOT, G)
        # LAB SPD_MODE: both (default) | tp (the SP senders only wait: the TP phase alone) | sp (the TP senders only send
        # their fins: the SP phase alone, on stale rows - timing only)
        mode = os.environ.get("SPD_MODE", "both")
        assert mode in ("both", "tp", "sp"), mode
        tp_rows, sp_rows = int(mode != "sp"), int(mode != "tp")
        hdr = 160  # (>= sizeof the packet header, 16 B aligned)
        need = NSLOT * (ROWB + 16 + (NPK * 2 + 4) * hdr) + 16 + 64 + max(R * S * 4, hdr + S * 4)
        assert need <= arena_core_bytes, f"SP dispatch: {need} B of scratch a core, the arena has {arena_core_bytes}"
        assert scratch % 64 == 0, f"SP dispatch: the arena at {scratch:#x} (DRAM reads into L1: 64 B aligned)"
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        accs = acc(xbuf) + acc(route_words) + acc(self.rw_all)
        LONG, SHORT = R // 2, R - 1 - R // 2
        # TP senders: (sign, link, RA, QA, RB, QB); every quarter reaches every peer once
        tp_roles = [(+1, 0, LONG, 0, SHORT, 2), (+1, 1, LONG, 1, SHORT, 3), (-1, 0, SHORT, 0, LONG, 2), (-1, 1, SHORT, 1, LONG, 3)]
        sp_roles = [(+1, 0), (+1, 1), (-1, 0), (-1, 1)]
        # the TP cores j of source p whose fins reach this chip (their range covers it): a mask a source
        tp_mask = lambda d: sum(1 << j for j, (s, _, ra, _, rb, _) in enumerate(tp_roles) if (s * d) % R in range(1, max(ra, rb) + 1))
        masks = lambda r: [tp_mask((r - p) % R) if p != r else 0 for p in range(R)]
        # the receiver: the SP fins (2 hops) that cover it, + its own SP cores
        want = sum(1 for d in range(1, C) for s, _ in sp_roles if (s * d) % C in (1, 2)) + len(sp_roles)
        cnt = int(self.cnt.buffer_address())
        # LAB SPD_RNOC / SPD_SNOC: the readers' / senders' NoC (default 0 / 1, as sparse_dispatch_2d's ports)
        noc = lambda v: ttnn.NOC.NOC_1 if v == "1" else ttnn.NOC.NOC_0
        reader_cfg = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1, noc=noc(os.environ.get("SPD_RNOC", "0"))
        )
        sender_cfg = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=noc(os.environ.get("SPD_SNOC", "1"))
        )
        mpd = ttnn.MeshProgramDescriptor()
        for r in range(R):
            for c in range(C):
                rc, me = (r, c), int(self._node((r, c)).chip_id)
                mesh_id = int(self._node((r, c)).mesh_id)
                kernels, conns = [], []  # (conns: (kernel index, core, neighbour, link) - the sender kernels)
                tp_cores, sp_cores = self.place[(r, c)]
                senders = tp_cores + sp_cores

                def pair(src, core, cts, rt_list, nb, link):
                    for role, cfg in ((0, reader_cfg), (1, sender_cfg)):
                        rt = ttnn.RuntimeArgs()
                        rt[core[0]][core[1]] = list(rt_list)
                        if role == 1:
                            conns.append((len(kernels), core, nb, link))
                        kernels.append(
                            ttnn.KernelDescriptor(
                                kernel_source=f"{KDIR}/{src}",
                                core_ranges=_crs([core]),
                                compile_time_args=cts(role) + accs,
                                runtime_args=rt,
                                defines=FAB_DEFS,
                                config=cfg,
                            )
                        )

                for j, (core, (s, link, ra, qa, rb, qb)) in enumerate(zip(tp_cores, tp_roles)):
                    rt_list = [
                        mesh_id, me, c * R + r, r, xbuf.buffer_address(), route_words.buffer_address(),
                        self.rw_all.buffer_address(), scratch, cnt,
                        self._xy(HUB),
                    ]  # fmt: skip
                    cts = lambda role, ra=ra, qa=qa, rb=rb, qb=qb, link=link, j=j: [
                        PB, NPK, ROWB, S, ra, qa, rb, qb, int(link == 0), 1, R * S * 4, NSLOT, K, j,
                        tp_rows, role, G,
                    ]  # fmt: skip
                    pair("spd_tp_send.cpp", core, cts, rt_list, ((r + s) % R, c), link)
                for core, (s, link) in zip(sp_cores, sp_roles):
                    rt_list = [
                        mesh_id, me, r, c, xbuf.buffer_address(), route_words.buffer_address(),
                        self.rw_all.buffer_address(), scratch, cnt, self._xy(HUB),
                    ] + masks(r)  # fmt: skip
                    cts = lambda role, s=s, link=link: [
                        PB, NPK, ROWB, S, R, C, link, int(s > 0), R * S * 4, NSLOT, K, sp_rows, role, G,
                    ]  # fmt: skip
                    pair("spd_sp_send.cpp", core, cts, rt_list, (r, (c + s) % C), link)
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=f"{KDIR}/spd_recv.cpp",
                        core_ranges=_crs([HUB]),
                        compile_time_args=[want, cnt],
                        config=reader_cfg,
                    )
                )
                sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=_crs(senders), initial_value=0) for i in range(2)]
                p = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=[])
                for ki, core, nb, link in conns:
                    p.kernels[ki].runtime_args[core[0]][core[1]].extend(
                        ttnn.setup_fabric_connection(
                            mesh_device=self.mesh,
                            src_fabric_node_id=self._node(rc),
                            dst_fabric_node_id=self._node(nb),
                            link_idx=link,
                            program_descriptor=p,
                            worker_core=ttnn.CoreCoord(*core),
                        )
                    )
                mc = ttnn.MeshCoordinate(*rc)
                mpd[ttnn.MeshCoordinateRange(mc, mc)] = p
        return mpd
