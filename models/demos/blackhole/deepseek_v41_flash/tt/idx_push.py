# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Push-gather of the column-sharded indexer candidates (``DSV41_IDX_CS_PUSH=1``, default OFF), ported from Hy4 B29/B35 (VPUSH).

Replaces the two all_gathers of ``indexer_colshard.cs_merge_fast`` (candidate values, candidate global ids) by ONE fabric push program (each chip writes its packed candidate row
[K bf16 vals][K u32 gids] into the landing tensor of the 7 peers of its mesh row with a fused flag increment; the program returns at once) and one small wait-and-assemble program
(``cs_wait``) that builds exactly the two all_gather(dim=3) outputs for the stock merge top-k. Flags are monotonic (never reset); each wait core keeps a launch counter.
Hazard (same as Hy4): the landing of a Push instance is overwritten by the next use; instances rotate (DSV41_IDX_CS_PUSH_N, default 2) and the layers in between synchronise the row.
"""
import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.fabric_compat import routing_plane_connection

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "idx_push_kernels")
RING, NC = 8, 8


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _cores(lst):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for (x, y) in lst])


class Push:
    """push-gather of ``nr`` pages of ``pb`` bytes per source column over the 8-chip ring axis (see module doc); ``rp`` pages per fabric packet (rp * pb <= 4352)"""

    def __init__(self, md, nr, pb, rp, links=2, lanes=None, sems=None):
        assert tuple(md.shape)[1] == RING and rp * pb <= 4352
        self.md, self.nr, self.pb, self.links = md, nr, pb, links
        self.lanes = lanes or int(os.environ.get("DSV41_IDX_CS_LANES", str(links)))
        self.rp = rp
        self.np = -(-nr // self.rp)  # packets (landing pages) per source
        self.nh = min(8, int(os.environ.get("DSV41_IDX_CS_NH", "8")))
        grid = md.compute_with_storage_grid_size()
        self.grid = grid
        self.comm = {(d, l): (self.lanes * d + l, grid.y - 1) for d in (0, 1) for l in range(self.lanes)}
        self.fcore = (grid.x - 1, grid.y - 1)
        assert self.lanes * 2 <= grid.x - 1
        all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        if sems is not None:  # (tt/ag_push.py: one flag set + counter per instance slot, shared by every gather shape)
            self.flags, self.cnt = sems
        else:
            self.flags = [ttnn.create_global_semaphore(md, all_cores, 0) for _ in range(NC)]
            self.cnt = ttnn.create_global_semaphore(md, all_cores, 0)  # per split core launch counter (local use only)
        self.flag_addrs = [ttnn.get_global_semaphore_address(g) for g in self.flags]
        self.cnt_addr = ttnn.get_global_semaphore_address(self.cnt)
        # landing tensor [NC * 4S pages of 2304 B]: page c*4S + p holds source column c's q rows 2p, 2p+1 (row r = h*S + s)
        self.land = ttnn.from_torch(
            torch.zeros(1, 1, NC * self.np, self.rp * self.pb // 2, dtype=torch.bfloat16),
            device=md,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        ttnn.synchronize_device(md)

    def _phys(self, x, y):
        c = self.md.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        return c.x, c.y

    def split_args(self):
        """runtime args of the split reader cores (after tok, g): flag core phys x y, 8 flag addresses, counter address"""
        fx, fy = self._phys(*self.fcore)
        return (
            [fx, fy] + list(self.flag_addrs) + [self.cnt_addr]
        )  # (packets per source / rows per packet go in as compile-time args: see sparse_sdpa_split)

    def __call__(self, q_rm):
        md = self.md
        PKT = self.rp * self.pb
        NP = self.np
        gper = max(len(range(ln, NP, self.lanes)) for ln in range(self.lanes))
        fx, fy = self._phys(*self.fcore)
        mpd = ttnn.MeshProgramDescriptor()
        rows, cols = tuple(md.shape)
        for r in range(rows):
            for col in range(cols):
                coord = ttnn.MeshCoordinate(r, col)
                src = md.get_fabric_node_id(coord)
                fwd_n = md.get_fabric_node_id(ttnn.MeshCoordinate(r, (col + 1) % RING))
                bwd_n = md.get_fabric_node_id(ttnn.MeshCoordinate(r, (col - 1) % RING))
                comm_set = _cores(list(self.comm.values()))
                cbs = [
                    ttnn.CBDescriptor(
                        total_size=PKT * gper,
                        core_ranges=comm_set,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PKT)
                        ],
                    )
                ]
                kernels, kidx = [], {}
                for name, ndist, dr in (("fwd", 4, 0), ("bwd", 3, 1)):
                    for lk in range(self.lanes):
                        cx, cy = self.comm[(dr, lk)]
                        rt = ttnn.RuntimeArgs()
                        rt[cx][cy] = [col, fx, fy] + list(self.flag_addrs)
                        kernels.append(
                            ttnn.KernelDescriptor(
                                kernel_source=f"{KDIR}/qp_comm.cpp",
                                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                core_ranges=_cores([(cx, cy)]),
                                compile_time_args=[
                                    dr,
                                    ndist,
                                    self.nr,
                                    lk,
                                    self.lanes,
                                    0,
                                    3 + NC,
                                    self.nh,
                                    self.rp,
                                    self.pb,
                                ]
                                + _acc(q_rm)
                                + _acc(self.land),
                                runtime_args=rt,
                                common_runtime_args=[q_rm.buffer_address(), self.land.buffer_address()],
                                config=ttnn.WriterConfigDescriptor(),
                            )
                        )
                        kidx[(name, lk)] = len(kernels) - 1
                prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
                for (name, lk), ki in kidx.items():
                    dst = fwd_n if name == "fwd" else bwd_n
                    cx, cy = self.comm[(0 if name == "fwd" else 1, lk)]
                    fargs = routing_plane_connection(
                        self.md, src, [dst], [lk % self.links], prog, ki, ttnn.CoreCoord(cx, cy)
                    )
                    prog.kernels[ki].runtime_args[cx][cy].extend(fargs)
                prog.custom_program_hash = (0x7C9 << 40) | (
                    hash(
                        (
                            self.nr,
                            self.pb,
                            self.links,
                            self.lanes,
                            self.nh,
                            self.rp,
                            col,
                            tuple(_acc(q_rm)),
                            tuple(_acc(self.land)),
                        )
                    )
                    & ((1 << 40) - 1)
                )
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([q_rm, self.land], mpd)
        return self.land


_POOL = {}


def get_push(md, R, K):
    n = int(os.environ.get("DSV41_IDX_CS_PUSH_N", "2"))
    key = (id(md), R, K)
    ent = _POOL.setdefault(key, {"p": [], "i": 0})
    if not ent["p"]:
        ent["p"] = [Push(md, R, 6 * K, 1, links=2) for _ in range(n)]
    p = ent["p"][ent["i"] % len(ent["p"])]
    ent["i"] += 1
    return p


def cs_wait(push, K):
    """consumer half: -> (cv bf16 RM [R,1,1,8K], ci uint32 RM [R,1,1,8K]) = the two all_gather(dim=3) results."""
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _cb, _hash

    md, R = push.md, push.nr
    cv = ttnn.allocate_tensor_on_device(
        ttnn.Shape([R, 1, 1, 8 * K]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
    )
    ci = ttnn.allocate_tensor_on_device(
        ttnn.Shape([R, 1, 1, 8 * K]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
    )
    grid = md.compute_with_storage_grid_size()
    cores = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)][:R]
    assert len(cores) == R
    cs = _cores(cores)
    fx, fy = push._phys(*push.fcore)
    extra = [fx, fy] + list(push.flag_addrs) + [push.cnt_addr]
    rt = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(cores):
        rt[x][y] = [i] + extra
    ct = [0, K, push.np] + _acc(push.land) + _acc(cv) + _acc(ci)
    kern = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/cs_wait.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cs,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[push.land.buffer_address(), cv.buffer_address(), ci.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=[_cb(cs, 0, 1, 8 * 6 * K + 128, ttnn.uint32)])
    prog.custom_program_hash = _hash(0x9C7, R, K, tuple(ct))
    ttnn.generic_op([push.land, cv, ci], prog)
    return cv, ci


def cs_sel3(push, K, max_id):
    """DSV41_IDX_SEL3: consumer half + merge top-K + final id stage in ONE program -> ids uint32 RM [R,1,1,K] ascending (sentinel 0xFFFFFFFF last) = cs_final(topk_large_indices(cv), ci). K must be 512 (the tie-stamp model)."""
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _cb, _hash

    assert K == 512
    md, R = push.md, push.nr
    nw = (max_id + 32) // 32
    sw = (nw + 31) // 32
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([R, 1, 1, K]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
    )
    grid = md.compute_with_storage_grid_size()
    cores = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)][:R]
    assert len(cores) == R
    cs = _cores(cores)
    fx, fy = push._phys(*push.fcore)
    extra = [fx, fy] + list(push.flag_addrs) + [push.cnt_addr]
    rt = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(cores):
        rt[x][y] = [i] + extra
    ct = [0, K, push.np, nw] + _acc(push.land) + _acc(out) + [int(os.environ.get("DSV41_SEL3_STAGE", "3"))]
    kern = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/cs_sel3.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cs,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[push.land.buffer_address(), out.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    cb_bytes = 8 * 6 * K + 128 + K * 4 + 512 * 4 + 64 + (nw + sw) * 4
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=[_cb(cs, 0, 1, cb_bytes, ttnn.uint32)])
    prog.custom_program_hash = _hash(0x9C8, R, K, tuple(ct))
    ttnn.generic_op([push.land, out], prog)
    return out
