# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused decode collective tail: ONE program for the all-reduce of the wo_b partial over the 8 chips of a mesh row (replaces lean reduce_scatter + all_gather), optionally with the
mHC post (mhc_expand3 math) consuming the gathered rows in the same program (``call_post``).

The partial is the [1,1,32,5120] bf16 TILE tensor of wo_b with only rows 0..VR-1 (VR = 8) valid. One-shot algorithm (see fuse_tail_kernels/ar_comm.cpp): every chip sends the valid pieces of its 7 foreign
640-column slices straight to the owner chips (fabric packets of NT/NP compact tiles, fused with a global-semaphore increment), the owner's NP reducer cores sum the 8 contributions on the Tensix and the
reduced chunks are multicast to the 7 other chips and land in the NM = 8 NP landing cores (Q = NT/NP tile columns each, 'compact' format: rows 0..7 of face 0 and face 1 = an 8x32 tiny tile, 512 B).
With the mHC post the landing cores are the first NM cores of the mHC expand grid (4 tile columns per core: NP = 5, Q = 4) and the expand reader waits for the landing semaphore instead of reading y from DRAM.

All cross-chip buffers are persistent (L1 tensors) and all cross-chip semaphores are global semaphores: there is no barrier, the all-to-all dependency of consecutive calls orders the buffer reuse.
Default off: DSV41_FUSE_TAIL=1 (model integration); this module is also driven by tests/test_fuse_tail_ar.py.
"""

import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.fabric_compat import routing_plane_connection

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fuse_tail_kernels")
MHC_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mhc_kernels")

RING = 8
NT = 20  # 32-column tiles of a 640-column slice
NP = 5  # reducer cores per chip
Q = NT // NP  # tiles per reducer chunk (= tile columns per mHC expand core)
NPL = 5  # landing cores per source chip (the mHC expand grid: NM = 8 NPL = 40 columns slices of 4 tile columns; T <= 12 uses 2 groups of 6 tokens)
QL = NT // NPL  # tile columns per landing core
NM = RING * NPL  # landing cores (one per chunk of the whole row)
NRECV = (
    RING - 1
)  # receive slots per reducer: one per REMOTE chip (the own chunk lives in its own circular buffer): 14 KiB instead of 16
TILE_B = 512  # compact tile bytes (8 x 32 bf16, two faces)
CHUNK = Q * TILE_B
GRID_W = 13
NP_MAX = 10
KSEM = 12  # DSV41_KF_TAIL_TAILAR: local semaphore of the comm / reducer cores counting the expand cores whose tail tiles are written
GATE_SEM, REL_SEM = (
    15,
    13,
)  # DSV41_FZTAIL_PFGATE: x-landed count on the gate core / prefetch release on the prefetching cores
T2SEM = (
    14  # DSV41_FZTAIL_TAR2: local semaphore of the comm / reducer cores counting the tail tiles written into their L1
)
TA_RM, TA_A, TA_S, TA_TMP, TA_O, TA_FOLD, TA_MID = (
    16,
    17,
    18,
    19,
    20,
    21,
    22,
)  # the tail's CBs on the expand cores (expand: 0..4)


def variant(T):
    """Geometry of the fused all-reduce for T token rows: T <= 8 uses the 8-row compact tile (512 B), 5 reducers x 4 tiles, mHC token groups of 4; T <= 12 uses the 16-row compact tile (the
    first 1024 B of the tile), 10 reducers x 2 tiles (two reducers fill one landing core: the receive buffer stays 14 KiB per core in both), token groups of 6 (24 x rows + 6 y rows <= 32).
    """
    if T <= 8:
        return dict(NP=5, Q=4, TILEB=512, TG=4, RT=512, RQ=4)
    if T > 16 and cp24one():
        # 17..24 rows in ONE program: a column tile travels as three 8-row tiny tiles (1536 B: rows 0..7, 8..15, 16..23, each
        # [left 16 columns | right 16 columns]); the reducers add them as 6 tiny tiles per chunk (RT / RQ: reducer CB tile bytes / tiles)
        return dict(NP=10, Q=2, TILEB=1536, TG=6, RT=512, RQ=6)
    assert (
        T <= 16
    ), T  # the 16-row compact tile (faces 0 and 1 of the 32 x 32 tile) holds up to 16 token rows; T in 13..16 needs the 2-pass mHC post (DSV41_FUSE_TAIL_T16=1)
    return dict(NP=10, Q=2, TILEB=1024, TG=6, RT=1024, RQ=2)


def cp24one(build=False):
    """DSV41_RFL_CP24ONE=1 (default off; read at FuseTailAR construction for the buffer sizes and per call): T 17..24 runs call_post as one
    program (24-row variant of variant()) instead of a 16-row and an 8-row program. Needs DSV41_FT_RED_FAST=2 and the fp32 reducer adds.
    """
    return (
        os.environ.get("DSV41_RFL_CP24ONE", "0") == "1"
        # DSV41_RFL_CP24ONE_OFF=1 (call time, A/B only): the two programs again on an AR built with the flag (its buffers)
        and (build or os.environ.get("DSV41_RFL_CP24ONE_OFF", "0") != "1")
        and os.environ.get("DSV41_FT_RED_FAST", "0") == "2"
        and os.environ.get("DSV41_FUSE_TAIL_FP32ACC", "1") == "1"
    )


def _rebase(t, base_tok, pages_per_tok):
    """Buffer address of DRAM interleaved tile tensor t moved by base_tok tokens (pages_per_tok tiles of 4096 B each): valid when the page shift is a multiple of the 8 banks (a page p + s lives in bank p % 8
    at slot (p + s) // 8: shifting the base address by s / 8 slots of 4096 B)."""
    s = base_tok * pages_per_tok
    assert s % 8 == 0, (base_tok, pages_per_tok)
    return t.buffer_address() + s // 8 * 4096


def supported_T():
    """Verify row counts the fused tail runs at: 8 (k=3, B=8), 12 (k=5, B=8) and, with DSV41_FUSE_TAIL_T16=1, 16 (k=3 at B=16: the mHC post covers its 3 token groups of 6 in two passes of the 80 expand cores)."""
    ts = (
        ((4, 6) if os.environ.get("DSV41_FUSE_TAIL_SMALL", "0") == "1" else ())  # B=4: T = 4 (k=3) and 6 (k=5)
        + (8, 12)
        + ((16,) if os.environ.get("DSV41_FUSE_TAIL_T16", "0") == "1" else ())
        + ((24,) if os.environ.get("DSV41_FUSE_TAIL_T24", "0") == "1" else ())
        # the MTP drafter's T_d = 5 U rows at B = 4 / 8; T_d = 20 (B = 16) runs as two programs and is no faster than RS + AG + post
        # (60.0 vs 60.6 us per call on the 4x8 mesh)
        + ((5, 10) if os.environ.get("DSV41_FUSE_TAIL_DRAFT_T", "0") == "1" else ())
    )
    return ts


def _cores(lst):
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set

    return _merged_set(list(lst))


def _rect(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _rowmajor_set(cores):
    """CoreRangeSet of a row-major list of cores (full rows of the grid + the partial last row)."""
    n = len(cores)
    full = n // GRID_W
    ranges = []
    if full:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GRID_W - 1, full - 1)))
    if n % GRID_W:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(n % GRID_W - 1, full)))
    return ttnn.CoreRangeSet(ranges)


class FuseTailAR:
    def __init__(self, md, stop=0, red_cores=None, comm_cores=None, in_l1=False, links=2):
        self.md = md
        rows, cols = tuple(md.shape)
        assert cols == RING
        self.rows = rows
        self.stop = stop
        self.red_all = red_cores or [
            (p, 7) for p in range(NP_MAX)
        ]  # a variant with NP reducers uses the first NP of them
        self.in_l1 = in_l1
        self.links = links
        self.comm = comm_cores or {
            (d, l): (2 * (0 if d == "fwd" else 1) + l, 8) for d in ("fwd", "bwd") for l in range(links)
        }
        # landing cores = the first NM cores of the mHC expand grid (row-major, 13 wide): slice m = 8-chip-row chunk (c * NP + p)
        global GRID_W
        GRID_W = int(md.compute_with_storage_grid_size().x)
        self.land = [(m % GRID_W, m // GRID_W) for m in range(NM)]
        grid = md.compute_with_storage_grid_size()
        self.all_cores = _rect(0, 0, grid.x - 1, grid.y - 1)
        self.gsem = ttnn.create_global_semaphore(md, self.all_cores, 0)
        rep = ttnn.ReplicateTensorToMesh(md)

        def l1_sharded(core_set, n, w, btype=None):
            mc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                btype or ttnn.BufferType.L1,
                ttnn.ShardSpec(core_set, [1, w], ttnn.ShardOrientation.ROW_MAJOR),
            )
            return ttnn.from_torch(
                torch.zeros(n, w, dtype=torch.bfloat16),
                device=md,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                dtype=ttnn.bfloat16,
                memory_config=mc,
                mesh_mapper=rep,
            )

        # L1 placement. Persistent L1 buffers are allocated TOP-DOWN (the first one sits at the top of L1) and a program's static circular buffers must end below the lowest
        # one ('Statically allocated circular buffers ... clash with L1 buffers ... static circular buffer region ends at 685968', rc5c server boot: the unified-MoE prefill
        # programs on the whole 12 x 10 compute grid; the 18 KiB of fuse-tail buffers were the lowest persistent buffers, at 682880). The 16 KiB receive buffer is exactly one
        # L1_SMALL bank (the device is opened with l1_small_size=16384, which nothing else uses in this model): it lives there when it fits
        # (DSV41_FUSE_TAIL_RECV_SMALL=0 or an allocation failure: the main L1 as before), leaving 2 KiB of main L1 (the landing buffer, which must be an ordinary L1 tensor).
        # DSV41_FUSE_TAIL_FILL=<bytes> (debug): a filler L1 buffer on every core allocated first, to emulate the persistent-L1 pressure of the server boot.
        _fill = int(os.environ.get("DSV41_FUSE_TAIL_FILL", "0"))
        self._fill = l1_sharded(self.all_cores, grid.x * grid.y, _fill // 2) if _fill > 0 else None
        # landing buffer: QL compact tiles per landing core (512 B tiles: 2 KiB; 1024 B tiles: 4 KiB: one 4 KiB buffer serves both variants)
        # (DSV41_RFL_CP24ONE: QL 1536 B tiles of the 24-row variant, 6 KiB)
        # (the buffer decision ignores DSV41_RFL_CP24ONE_OFF: an A/B harness compiles with every arm's flags on, the AR included)
        self.cp24 = cp24one(build=True)
        self.out = l1_sharded(_rowmajor_set(self.land), NM, QL * (1536 if self.cp24 else 1024) // 2)
        # receive buffer of the reducers: 7 slots x Q compact tiles (14336 B per core for both variants: 5 x 4 x 512 or 10 x 2 x 1024 B tiles)
        _rcores = _rect(self.red_all[0][0], self.red_all[0][1], self.red_all[-1][0], self.red_all[-1][1])
        _recv_w = NRECV * (2 * 1536 if self.cp24 else 4 * 512) // 2  # (DSV41_RFL_CP24ONE: 7 x 2 x 1536 B = 21 KiB)
        self.recv = None
        self.recv_small = False
        # (DSV41_RFL_CP24ONE: the 21 KiB buffer stays in the main L1: in the served 24 KiB L1_SMALL bank it left no room for the
        # 16 B semaphores allocated after it (srv16a boot: L1_SMALL out of memory in the pone prefill build))
        if os.environ.get("DSV41_FUSE_TAIL_RECV_SMALL", "1") == "1" and not self.cp24:
            try:
                self.recv = l1_sharded(_rcores, NP_MAX, _recv_w, btype=ttnn.BufferType.L1_SMALL)
                self.recv_small = True
            except Exception as e:  # noqa: BLE001 (no L1_SMALL bank / not free / sharded L1_SMALL unsupported)
                print(
                    f"FUSETAIL recv buffer not placed in L1_SMALL ({type(e).__name__}); using the main L1", flush=True
                )
                self.recv = None
        if self.recv is None:
            self.recv = l1_sharded(_rcores, NP_MAX, _recv_w)
        ttnn.synchronize_device(md)
        if os.environ.get("DSV41_FUSE_TAIL_DEBUG") == "1":
            print(
                f"FUSETAIL L1 fill {self._fill.buffer_address() if self._fill is not None else None} out {self.out.buffer_address()} recv {self.recv.buffer_address()} (L1_SMALL {self.recv_small})",
                flush=True,
            )

    # ------------------------------------------------------------------------------------------------
    def _phys(self, x, y):
        c = self.md.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        return c.x, c.y

    def _build(self, part, post_args=None, T=8):
        """Mesh program descriptor of the all-reduce (+ the mHC post when post_args = dict(x, comb, post, out, T)) for T token rows (variant(T): 8-row or 16-row compact tiles)."""
        md = self.md
        if post_args is not None:
            T = post_args["T"]
        V = variant(T)
        # the geometry of this variant shadows the module constants of the T <= 8 design inside this method
        NP, Q, TILE_B, TG = V["NP"], V["Q"], V["TILEB"], V["TG"]
        RT, RQ = V["RT"], V["RQ"]  # the reducers' CB tiles: RQ tiles of RT bytes per chunk (= Q x TILE_B bytes)
        CHUNK = Q * TILE_B
        assert RT * RQ == CHUNK
        red = self.red_all[:NP]
        # reducer chunks served by each link (contiguous): 5 reducers over 2 links -> [0,1,2], [3,4]; 10 -> [0..4], [5..9]
        per = [NP // self.links + (1 if l < NP % self.links else 0) for l in range(self.links)]
        link_p = [list(range(sum(per[:l]), sum(per[: l + 1]))) for l in range(self.links)]
        link_of = {p: l for l, ps in enumerate(link_p) for p in ps}
        dev_recv = ttnn.get_device_tensors(self.recv)
        gsem_addr = ttnn.get_global_semaphore_address(self.gsem)
        recv_addr = self.recv.buffer_address()
        land_addr = self.out.buffer_address()
        in_addr = part.buffer_address() + (post_args.get("part_off", 0) if post_args is not None else 0)
        red_xy = [self._phys(*c) for c in red]
        land_xy = [self._phys(*c) for c in self.land]
        comm_xy = {k: self._phys(*v) for k, v in self.comm.items()}
        in_arr = []
        if self.in_l1:
            gcores = ttnn.corerange_to_cores(part.memory_config().shard_spec.grid, row_wise=True)
            assert len(gcores) == RING
            in_arr = [v for c_ in gcores for v in self._phys(c_.x, c_.y)]
        red_set = _cores(red)
        comm_set = _cores(list(self.comm.values()))
        stg_set = _cores(red + list(self.comm.values()))
        CB_RECV, CB_OUT, CB_STG, CB_PKT, CB_OWN = 8, 9, 10, 11, 12  # (the mHC expand uses 0..4 on its own cores)
        SEM0, SEM_PARTNER = 0, NP
        tail = (
            post_args.get("tail") if post_args is not None else None
        )  # DSV41_KF_TAIL_TAILAR: the MoE tail in this program
        tar_def = []
        tar2 = tail is not None and bool(tail.get("tar2"))
        if tar2:
            tail = dict(tail)
        if tail is not None and not tar2:
            n_prod = (2 if (post_args["T"] + V["TG"] - 1) // V["TG"] > 1 else 1) * NM
            tar_def = [("KFT_TAR_N", str(n_prod)), ("KFT_TAR_SEM", str(KSEM))]
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        fused = post_args is not None
        if fused:
            px = post_args
            T = px["T"]
            assert 1 <= T <= (24 if TILE_B == 1536 else 16), (
                "fused post: T in 5..16 (token groups of 4 (T <= 8) or 6 (T <= 16), two groups of cores, G > 2 groups in passes);"
                " 17..24 with the 24-row variant (DSV41_RFL_CP24ONE)"
            )
            nt_total = RING * NT
            G = (T + TG - 1) // TG
            GC = min(
                G, 2
            )  # core groups (40 landing / partner cores each); group g + 2 p of tokens is pass p of core group g
            csl = NM  # the landing layout fixes NM cores per core group (GC = 1 at T <= 4 would give 80)
            assert csl == NM and nt_total // csl == QL, (csl, NM, QL)
            mcores = [(k % GRID_W, k // GRID_W) for k in range(GC * csl)]
            assert mcores[:NM] == self.land
            mset = _cores(mcores)
            gpc = QL
            assert max(c[1] for c in mcores) < min(c[1] for c in red)
        t2 = None
        if tar2:
            t2 = self._tar2_plan(red, mcores if fused else [], post_args.get("pf") or [], T)
            t2_set = _cores(t2["cores"])
        mpd = ttnn.MeshProgramDescriptor()
        rows = self.rows
        for r in range(rows):
            for col in range(RING):
                coord = ttnn.MeshCoordinate(r, col)
                src = md.get_fabric_node_id(coord)
                fwd_n = md.get_fabric_node_id(ttnn.MeshCoordinate(r, (col + 1) % RING))
                bwd_n = md.get_fabric_node_id(ttnn.MeshCoordinate(r, (col - 1) % RING))
                idx = r * RING + col

                cb_recv = ttnn.cb_descriptor_from_sharded_tensor(CB_RECV, dev_recv[idx])
                cb_recv.core_ranges = red_set
                cb_recv.total_size = NRECV * RQ * RT
                cb_recv.format_descriptors = [
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_RECV,
                        data_format=ttnn.bfloat16,
                        page_size=RT,
                        tile=ttnn.TileDescriptor(RT // 64, 32),
                    )
                ]
                cb_out = ttnn.CBDescriptor(
                    total_size=RQ * RT,
                    core_ranges=red_set,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(
                            buffer_index=CB_OUT,
                            data_format=ttnn.bfloat16,
                            page_size=RT,
                            tile=ttnn.TileDescriptor(RT // 64, 32),
                        )
                    ],
                )
                cb_own = ttnn.CBDescriptor(
                    total_size=RQ * RT,
                    core_ranges=_cores(red + t2["cores"]) if tar2 else red_set,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(
                            buffer_index=CB_OWN,
                            data_format=ttnn.bfloat16,
                            page_size=RT,
                            tile=ttnn.TileDescriptor(RT // 64, 32),
                        )
                    ],
                )
                cb_stg = ttnn.CBDescriptor(
                    total_size=NP * CHUNK,
                    core_ranges=stg_set,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=CB_STG, data_format=ttnn.bfloat16, page_size=CHUNK)
                    ],
                )
                maxpn = max(len(ps) for ps in link_p)
                cb_pkt = ttnn.CBDescriptor(
                    total_size=4 * maxpn * CHUNK,
                    core_ranges=_cores(list(self.comm.values()) + t2["cores"]) if tar2 else comm_set,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=CB_PKT, data_format=ttnn.bfloat16, page_size=CHUNK)
                    ],
                )
                cbs = [cb_recv, cb_out, cb_stg, cb_pkt, cb_own]
                sems = [ttnn.SemaphoreDescriptor(SEM0 + p, ttnn.CoreType.WORKER, comm_set, 0) for p in range(NP)]
                t2_def = []
                if tar2:
                    sems.append(
                        ttnn.SemaphoreDescriptor(
                            T2SEM, ttnn.CoreType.WORKER, _cores(red + list(self.comm.values()) + t2["cores"]), 0
                        )
                    )
                    t2_def = [("FZT_TAR2_N", str(Q)), ("FZT_TAR2_SEM", str(T2SEM))]

                kernels = []
                rt_rd, rt_cp, rt_wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for p, (x, y) in enumerate(red):
                    rt_rd[x][y] = [col, p] + in_arr
                    rt_cp[x][y] = []
                    fx, fy = comm_xy[("fwd", link_of[p])]
                    bx, by = comm_xy[("bwd", link_of[p])]
                    rt_wr[x][y] = [col, p, fx, fy, bx, by] + [v for xy in land_xy for v in xy]
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=f"{KDIR}/ar_red_reader.cpp",
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=red_set,
                        compile_time_args=[CB_RECV, Q, NT, RING, int(self.in_l1), CB_OWN, TILE_B] + acc(part),
                        runtime_args=rt_rd,
                        common_runtime_args=[in_addr, gsem_addr],
                        defines=tar_def + t2_def,
                        config=ttnn.ReaderConfigDescriptor(),
                    )
                )
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=f"{KDIR}/ar_red_compute.cpp",
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=red_set,
                        compile_time_args=[
                            CB_RECV,
                            CB_OUT,
                            RQ,
                            RING,
                            1 if os.environ.get("DSV41_FUSE_TAIL_FP32ACC", "1") == "1" else 0,
                            CB_OWN,
                        ],
                        runtime_args=rt_cp,
                        # DSV41_FT_RED_FAST=1 (default off): the fp32 SFPU adds over the compact tile's rows only (same adds, same order)
                        # (=2: one SFPU call per slot over its Q tiles)
                        defines=(
                            [("FT_RED_FAST", os.environ["DSV41_FT_RED_FAST"]), ("FT_RED_ITER", str(RT // 128))]
                            if os.environ.get("DSV41_FT_RED_FAST", "0") in ("1", "2")
                            else []
                        )
                        + (
                            [("FT_RED_BATCH", "2")] if RQ > 4 else []
                        ),  # (24 rows: 6 tiny tiles, three batches of 2: 4 fp32 DEST tiles, one half of the half-sync DEST)
                        config=ttnn.ComputeConfigDescriptor(
                            math_fidelity=ttnn.MathFidelity.HiFi4,
                            fp32_dest_acc_en=os.environ.get("DSV41_FUSE_TAIL_FP32ACC", "1") == "1",
                        ),
                    )
                )
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=f"{KDIR}/ar_red_writer.cpp",
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=red_set,
                        compile_time_args=[CB_OUT, CB_STG, RQ, NP, SEM0, NPL, RT],
                        runtime_args=rt_wr,
                        common_runtime_args=[gsem_addr, land_addr],
                        config=ttnn.WriterConfigDescriptor(),
                    )
                )
                if not fused:
                    kernels.append(
                        ttnn.KernelDescriptor(
                            kernel_source=f"{KDIR}/ar_land.cpp",
                            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                            core_ranges=_rowmajor_set(self.land),
                            compile_time_args=[NP // NPL],
                            runtime_args=ttnn.RuntimeArgs(),
                            common_runtime_args=[gsem_addr],
                            config=ttnn.ReaderConfigDescriptor(),
                        )
                    )
                comm_kidx = {}
                for name, ndist, dr in (("fwd", 4, 0), ("bwd", 3, 1)):
                    for lk in range(self.links):
                        x, y = self.comm[(name, lk)]
                        ps = link_p[lk]
                        rt = ttnn.RuntimeArgs()
                        rt[x][y] = [col] + [v for xy in red_xy for v in xy] + [v for xy in land_xy for v in xy] + in_arr
                        fab_base = 1 + 2 * NP + 2 * NM + len(in_arr)
                        kernels.append(
                            ttnn.KernelDescriptor(
                                kernel_source=f"{KDIR}/ar_comm.cpp",
                                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                core_ranges=_cores([(x, y)]),
                                compile_time_args=[
                                    dr,
                                    ndist,
                                    len(ps),
                                    ps[0],
                                    Q,
                                    NT,
                                    CB_PKT,
                                    CB_STG,
                                    SEM0,
                                    NP,
                                    fab_base,
                                    self.stop,
                                    int(self.in_l1),
                                    TILE_B,
                                    NPL,
                                ]
                                + acc(part),
                                runtime_args=rt,
                                common_runtime_args=[in_addr, recv_addr, gsem_addr, land_addr],
                                defines=tar_def
                                + (
                                    [("FZT_TAR2_N", str(ndist * len(ps) * Q)), ("FZT_TAR2_SEM", str(T2SEM))]
                                    if tar2
                                    else []
                                ),
                                config=ttnn.WriterConfigDescriptor(),
                            )
                        )
                        comm_kidx[(name, lk)] = len(kernels) - 1
                if fused:
                    sems.append(ttnn.SemaphoreDescriptor(SEM_PARTNER, ttnn.CoreType.WORKER, mset, 0))
                    sig = None
                    if tail is not None and not tar2:
                        sems.append(
                            ttnn.SemaphoreDescriptor(
                                KSEM, ttnn.CoreType.WORKER, _cores(red + list(self.comm.values()) + mcores), 0
                            )
                        )
                        sig = [v for xy in list(comm_xy.values()) + red_xy for v in xy]
                    kernels += self._mhc_kernels(
                        dict(px, tail=None, no_gate=True) if tar2 else px,
                        mcores,
                        mset,
                        gsem_addr,
                        land_addr,
                        SEM_PARTNER,
                        cbs,
                        acc,
                        V,
                        sig=sig,
                    )
                    sems += self._xsems
                if tar2:
                    kernels += self._tar2_kernels(
                        t2, tail, col, red, link_p, link_of, Q, NP, TILE_B, CHUNK, cbs, CB_PKT, CB_OWN, T
                    )
                prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
                for (name, lk), ki in comm_kidx.items():
                    dst = fwd_n if name == "fwd" else bwd_n
                    x, y = self.comm[(name, lk)]
                    fargs = routing_plane_connection(self.md, src, [dst], [lk], prog, ki, ttnn.CoreCoord(x, y))
                    prog.kernels[ki].runtime_args[x][y].extend(fargs)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return mpd

    def _pf_gate_core(self, mcores, rest, V):
        """DSV41_FZTAIL_PFGATE: a core no kernel of this call_post uses (the last free one of the grid), or None"""
        g = self.md.compute_with_storage_grid_size()
        used = set(mcores) | set(rest) | set(self.red_all[: V["NP"]]) | set(self.comm.values())
        free = [(x, y) for y in range(int(g.y)) for x in range(int(g.x)) if (x, y) not in used]
        return free[-1] if free else None

    def _tar2_plan(self, red, mcores, pf, T):
        """DSV41_FZTAIL_TAR2: the MoE tail's cores = the grid cores no kernel of this call_post uses (not expand, reducer, comm or prefetch
        job cores), up to DSV41_FZTAIL_TAR2_CORES (40); the 160 column tiles split as evenly as possible (first cores one tile more).
        """
        g = self.md.compute_with_storage_grid_size()
        used = set(mcores) | set(red) | set(self.comm.values()) | {c for job in pf for c in job["bases"]}
        free = [(x, y) for y in range(int(g.y)) for x in range(int(g.x)) if (x, y) not in used]
        n = min(len(free), int(os.environ.get("DSV41_FZTAIL_TAR2_CORES", "40")))
        assert n > 0, "DSV41_FZTAIL_TAR2: no free core"
        nt = RING * NT
        q, r = divmod(nt, n)
        plan, j0 = [], 0
        for i, c in enumerate(free[:n]):
            tpc = q + (1 if i < r else 0)
            plan.append((c, j0, tpc))
            j0 += tpc
        return dict(cores=free[:n], plan=plan)

    def _tar2_kernels(self, t2, tail, col, red, link_p, link_of, Q, NP, TILE_B, CHUNK, cbs, CB_PKT, CB_OWN, T):
        """DSV41_FZTAIL_TAR2: the moe_tail kernels (moe_tail2_reader / moe_tail2_compute unchanged, same per-tile maths as tt/moe_tail.py)
        on the tail cores, with fzt_tail_writer.cpp handing every output tile to the all-reduce core that reads it (L1, no DRAM).
        """
        cmb, sc, ix, mp, cl, fold = (tail[k] for k in ("combine", "scores", "indices", "mapping", "col", "fold"))
        K, H = int(cmb.shape[0]), int(cmb.shape[-1])
        mesh_cols = int(tuple(self.md.shape)[1])
        map_page = int(mp.shape[-1]) * 2
        tmp_bytes = (2 * T * 64 + 256 + map_page + 63) // 64 * 64
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        bf = ttnn.bfloat16
        comm_phys = {k: self._phys(*v) for k, v in self.comm.items()}
        red_phys = [self._phys(*c) for c in red]

        def dest(gt):
            who, cb, off = tar2_dest(gt, col, Q, link_p, link_of, TILE_B)
            x, y = red_phys[who] if cb else comm_phys[who]
            return x, y, cb, off

        groups = {}
        for c, j0, tpc in t2["plan"]:
            groups.setdefault(tpc, []).append((c, j0))
        kernels = []
        for tpc, members in sorted(groups.items()):
            cs = _cores([c for c, _ in members])

            def cb(i, pages, page):
                return ttnn.CBDescriptor(
                    total_size=pages * page,
                    core_ranges=cs,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=bf, page_size=page)],
                )

            cbs += [
                cb(TA_RM, 32 * K, tpc * 64),
                cb(TA_A, K * tpc, 2048),
                cb(TA_S, K, 2048),
                cb(TA_TMP, 1, tmp_bytes),
                cb(TA_O, tpc, 2048),
                cb(TA_FOLD, tpc, 2048),
                cb(TA_MID, tpc, 2048),
            ]
            rt_r, rt_w, rt_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for (cx, cy), j0 in members:
                rt_r[cx][cy] = [j0]
                rt_c[cx][cy] = []
                ds = [dest(j0 + j) for j in range(tpc)]
                cnt = {}
                for x, y, _, _ in ds:
                    cnt[(x, y)] = cnt.get((x, y), 0) + 1
                rt_w[cx][cy] = (
                    [v for d in ds for v in d] + [len(cnt)] + [v for (x, y), n in cnt.items() for v in (x, y, n)]
                )
            kernels += [
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(os.path.dirname(KDIR), "moe_tail_kernels", "moe_tail2_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=cs,
                    compile_time_args=[TA_RM, TA_S, TA_TMP, T, K, tpc, mesh_cols, K * 2, K * 2, map_page, H * 2]
                    + acc(cmb)
                    + acc(sc)
                    + acc(ix)
                    + acc(mp)
                    + acc(cl)
                    + acc(fold),
                    runtime_args=rt_r,
                    common_runtime_args=[t.buffer_address() for t in (cmb, sc, ix, mp, cl, fold)],
                    defines=[("TAIL_FOLD", "1"), ("CB_FOLD", str(TA_FOLD))],
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=f"{KDIR}/fzt_tail_writer.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=cs,
                    compile_time_args=[TA_O, tpc, TILE_B, T2SEM, CB_PKT, CB_OWN],
                    runtime_args=rt_w,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=os.path.join(os.path.dirname(KDIR), "moe_tail_kernels", "moe_tail2_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=cs,
                    compile_time_args=[tpc, K, TA_A, TA_S, TA_O, TA_RM],
                    runtime_args=rt_c,
                    defines=[("TAIL_FOLD", "1"), ("CB_FOLD", str(TA_FOLD)), ("CB_MID", str(TA_MID))],
                    config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
                ),
            ]
        return kernels

    def _mhc_kernels(self, px, mcores, mset, gsem_addr, land_addr, sem_partner, cbs, acc, V, sig=None):
        """The mHC expand (mhc_expand3 fast + token-group layout) reader / writer / compute on the 80 expand cores; the reader takes y from the landing buffers."""
        self._xsems = []  # semaphores of these kernels beyond the caller's (DSV41_FZTAIL_PFGATE)
        x, comb, post, out, T = px["x"], px["comb"], px["post"], px["out"], px["T"]
        nt = RING * NT
        TG = V["TG"]
        G = (T + TG - 1) // TG
        mix24 = V["TILEB"] == 1536 and T > 16
        if (
            mix24
        ):  # DSV41_RFL_CP24ONE: the token groups of the two-program path, 3 of 6 rows + 2 of 4 (ft_expand_reader FT_MIX24)
            G = 5
        GC = min(G, 2)  # core groups
        P = (G + GC - 1) // GC  # passes per core (token group g + GC p in pass p)
        gpc = QL
        csl = NM
        CB_A, CB_B, CB_S, CB_O, CB_SA = 0, 1, 2, 3, 4

        def cb(i, pages, page, dt):
            return ttnn.CBDescriptor(
                total_size=pages * page,
                core_ranges=mset,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)],
            )

        cbs += [
            cb(CB_A, P, 4096, ttnn.float32),
            cb(CB_B, gpc * P, 4096, ttnn.float32),
            cb(CB_S, max(1, gpc * V["TILEB"] // 4096 + (1 if gpc * V["TILEB"] % 4096 else 0)), 4096, ttnn.float32),
            cb(CB_O, min(gpc, 8) * P, 4096, ttnn.float32),
            cb(CB_SA, max(1, (4 * 512 + 4095) // 4096), 4096, ttnn.float32),
        ]
        tail = px.get("tail")
        if tail is not None:
            # DSV41_KF_TAIL_TAILAR: core k also computes the MoE tail for TPC column tiles (the 160 tiles over the GC * 40 cores)
            TPC = nt // len(mcores)
            K = int(tail["combine"].shape[0])
            map_page = int(tail["mapping"].shape[-1]) * 2
            tmp_bytes = 2 * T * 64 + 256 + map_page
            bf = ttnn.bfloat16
            cbs += [
                cb(TA_RM, 32 * K, TPC * 64, bf),
                cb(TA_A, K * TPC, 2048, bf),
                cb(TA_S, K, 2048, bf),
                cb(TA_TMP, 1, (tmp_bytes + 63) // 64 * 64, bf),
                cb(TA_O, TPC, 2048, bf),
                cb(TA_FOLD, TPC, 2048, bf),
                cb(TA_MID, TPC, 2048, bf),
            ]
        pf = (
            px.get("pf") or []
        )  # DSV41_KF_TAIL_FPF / _RPF: prefetch jobs of the next programs (tt/kft_fpf.py), each with its L1 buffer
        rt_rd, rt_wr, rt_cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for k, (cx, cy) in enumerate(mcores):
            g = k // csl
            if GC > 1 and g == 1:
                px_, py_ = self._phys(*mcores[k - csl])  # partner = the landing core of the same column slice
                role = 1
            else:
                px_, py_ = self._phys(*mcores[k + csl]) if GC > 1 else (0, 0)
                role = 0
            rt_rd[cx][cy] = [(k % csl) * gpc, g, role, px_, py_]
            rt_wr[cx][cy] = [(k % csl) * gpc, g]
            rt_cp[cx][cy] = []
            for job in pf:
                rt_rd[cx][cy].append(job["bases"].get((cx, cy), 0xFFFFFFFF))
            if tail is not None:
                tj0 = (k % csl) * gpc + (k // csl) * TPC
                rt_rd[cx][cy].append(tj0)
                rt_wr[cx][cy].append(tj0)
        r_src, w_src, c_src = (
            f"{KDIR}/ft_expand_reader.cpp",
            f"{KDIR}/ft_expand_writer.cpp",
            f"{MHC_KDIR}/mhc_expand4_compute.cpp",
        )
        r_ct = [CB_B, CB_S, T, nt, GC, gpc, sem_partner, TG, V["TILEB"], V["NP"] // NPL, P] + acc(x)
        xpack = bool(px.get("xpack"))  # DSV41_KF_TAIL_XPACK: x / out are the packed stream (kf_attn/P1B_LAYOUT.md)
        xb = (
            (px.get("base", 0) // 8, nt) if xpack else (px.get("base", 0), nt)
        )  # (packed: 8 tokens per tile row of 160 pages)
        r_cm = [_rebase(x, *xb), gsem_addr, land_addr]
        w_ct = [CB_O, CB_A, CB_SA, T, nt, gpc, 0, TG, GC, P] + acc(out) + acc(comb) + acc(post)
        w_cm = [
            _rebase(out, *xb),
            _rebase(comb, px.get("base", 0), 1),
            _rebase(post, px.get("base", 0), 1),
        ]
        c_ct = [CB_A, CB_B, CB_O, T, P, gpc]
        r_def = [("FT_ER_FAST", "1")] if os.environ.get("DSV41_FT_ER_FAST", "0") == "1" else []
        w_def = []
        if mix24:
            r_def += [("FT_MIX24", "1")]
            w_def += [("FT_MIX24", "1")]
        if xpack:
            assert tail is None, "DSV41_KF_TAIL_XPACK: not with the TAR writer"
            r_def += [("KFT_XPACK", "1")]
            w_def += [("KFT_XPACK", "1")]
        extra = []
        if pf:
            from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf

            jct, jcm = [], []
            for job in pf:
                jct += [job["count"], job["page"], job["stride"]] + acc(job["src"])
                jcm += [job["src"].buffer_address(), job["buf"].buffer_address()]
            r_ct += jct
            r_cm += jcm
            r_def += [("KFT_PF", str(len(pf))), ("KFT_PF_TRID", str(kft_fpf.TRID))]
            if (
                os.environ.get("DSV41_KF_TAIL_PF_FIRST", "0") == "1"
            ):  # call time: prefetch before the expand's own x reads
                r_def += [("KFT_PF_FIRST", "1")]
            mc_set = set(mcores)
            rest = sorted({c for job in pf for c in job["bases"] if c not in mc_set}, key=lambda c: (c[1], c[0]))
            gate = (
                self._pf_gate_core(mcores, rest, V)
                if pfgate_enabled() and tail is None and not px.get("no_gate")
                else None
            )
            if gate is not None and os.environ.get("DSV41_KF_TAIL_PF_FIRST", "0") != "1":
                # DSV41_FZTAIL_PFGATE: the prefetch starts once every expand reader has its x rows (kft_pf_gate.cpp)
                gx, gy = self._phys(*gate)
                r_def += [
                    ("KFT_PF_GATE", "1"),
                    ("KFT_PF_GATE_X", str(gx)),
                    ("KFT_PF_GATE_Y", str(gy)),
                    ("KFT_PF_GATE_SEM", str(GATE_SEM)),
                    ("KFT_PF_REL_SEM", str(REL_SEM)),
                ]
                rel = list(mcores) + list(rest)
                rt_g = ttnn.RuntimeArgs()
                rt_g[gate[0]][gate[1]] = [v for c in rel for v in self._phys(*c)]
                extra.append(
                    ttnn.KernelDescriptor(
                        kernel_source=f"{KDIR}/kft_pf_gate.cpp",
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=_cores([gate]),
                        compile_time_args=[len(mcores), GATE_SEM, REL_SEM, len(rel)],
                        runtime_args=rt_g,
                        config=ttnn.WriterConfigDescriptor(),
                    )
                )
                self._xsems += [
                    ttnn.SemaphoreDescriptor(REL_SEM, ttnn.CoreType.WORKER, _cores(rel), 0),
                    ttnn.SemaphoreDescriptor(GATE_SEM, ttnn.CoreType.WORKER, _cores([gate]), 0),
                ]
            else:
                gate = None
            if rest:  # job cores with no expand kernel (T <= 4: 40 expand cores; router cores outside the expand grid)
                rt_f = ttnn.RuntimeArgs()
                for cx, cy in rest:
                    rt_f[cx][cy] = [job["bases"].get((cx, cy), 0xFFFFFFFF) for job in pf]
                extra.append(
                    ttnn.KernelDescriptor(
                        kernel_source=f"{KDIR}/kft_pf_only.cpp",
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=_cores(rest),
                        compile_time_args=jct,
                        runtime_args=rt_f,
                        common_runtime_args=jcm,
                        defines=[("KFT_PF", str(len(pf)))] + ([("KFT_PF_REL_SEM", str(REL_SEM))] if gate else []),
                        config=ttnn.ReaderConfigDescriptor(),
                    )
                )
        if tail is not None:
            # DSV41_KF_TAIL_TAILAR: the same expand kernels behind a MoE-tail prologue (kft_tar_*.cpp include them unchanged); the
            # compute config is the one both programs use (HiFi4, fp32 DEST)
            cmb, sc, ix, mp, col, fold, part = (
                tail[k] for k in ("combine", "scores", "indices", "mapping", "col", "fold", "part")
            )
            mesh_cols = int(tuple(self.md.shape)[1])
            r_src, w_src, c_src = (
                f"{KDIR}/kft_tar_reader.cpp",
                f"{KDIR}/kft_tar_writer.cpp",
                f"{KDIR}/kft_tar_compute.cpp",
            )
            r_def += [("KFT_TAR", "1")]
            r_ct += [TA_RM, TA_S, TA_TMP, TA_FOLD, T, K, TPC, mesh_cols, K * 2, K * 2, map_page, int(cmb.shape[-1]) * 2]
            r_ct += acc(cmb) + acc(sc) + acc(ix) + acc(mp) + acc(col) + acc(fold)
            r_cm += [t.buffer_address() for t in (cmb, sc, ix, mp, col, fold)]
            w_ct += [TA_O, TPC, len(sig) // 2, KSEM] + acc(part)
            w_cm += [part.buffer_address()] + list(sig)
            c_ct += [TPC, K, TA_A, TA_S, TA_O, TA_RM, TA_MID, TA_FOLD]
        reader = ttnn.KernelDescriptor(
            kernel_source=r_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=mset,
            compile_time_args=r_ct,
            runtime_args=rt_rd,
            common_runtime_args=r_cm,
            # DSV41_FT_ER_FAST=1 (default off): the y row copy with plain pointers (pure data movement, bit-exact)
            defines=r_def,
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=w_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=mset,
            compile_time_args=w_ct,
            runtime_args=rt_wr,
            common_runtime_args=w_cm,
            defines=w_def,
            config=ttnn.WriterConfigDescriptor(),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=c_src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=mset,
            compile_time_args=c_ct,
            runtime_args=rt_cp,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
        )
        return [reader, writer, compute] + extra

    # ------------------------------------------------------------------------------------------------
    def __call__(self, part, T=8):
        """All-reduce only: returns the landing tensor (compact format, see decode)."""
        ttnn.generic_op([part, self.recv, self.out], self._build(part, T=T))
        return self.out

    def call_post(self, part, x, comb, post, out, tail=None, pf=None, T=None):
        """All-reduce + mHC post: out = post * allreduce(part) + comb^T x (the mhc_expand3 result, valid rows), x / comb / post / out as for mhc_expand3 (fp32 TILE, T in 5..16; T in 17..24 (24: k=5 at B=16) as two programs:
        tokens 0..15 (16-row compact tile) and tokens 16..T-1 (the 8-row variant reading the tile rows 16..23 = faces 2 / 3 of the partial: base address + 1024 B; x / out / comb / post
        base addresses moved by 16 tokens, see _rebase))."""
        xpack = xpack_stream(x)
        assert not xpack or T is not None, "a packed stream needs T"
        T = int(T) if T is not None else int(x.shape[0])
        parts = [(0, T, 0)] if T <= 16 or (cp24one() and self.cp24) else [(0, 16, 0), (16, T - 16, 1024)]
        assert T <= 24, T
        # (T > 16: two programs, no prefetch; a job with a core that holds a reducer / comm kernel is dropped, e.g. the router at
        # DSV41_ROUTER_LAYOUT=wide_lo: DSV41_KF_TAIL_RPF wants the rows 0..6 layout 'wide')
        # DSV41_RFL_CP24PF (default off): at T > 16 the prefetch jobs ride on one of the two programs (that program's reducer / comm cores
        # are the ones checked), so the next front still finds its weights in L1; the all-reduce / post values do not depend on them.
        # 1: the first program (the stream hides under its all-reduce wait), 2: the second
        cp24 = os.environ.get("DSV41_RFL_CP24PF", "0")
        pf_part = (0 if cp24 == "1" else len(parts) - 1 if cp24 == "2" else None) if len(parts) > 1 else 0
        pf_T = parts[pf_part][1] if pf_part is not None else None
        pf = [j for j in (pf or []) if j is not None and self._pf_cores_ok(j, pf_T)] if pf_T is not None else []
        if pf:
            from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf

            # (a job that already has a buffer was partly read by an earlier host program, tt/ovl_pf.py: this call_post reads the rest)
            pf = [j if j.get("buf") is not None else dict(j, buf=kft_fpf.new_buffer(self.md, j)) for j in pf]
        fio = [t for j in pf for t in (j["src"], j["buf"])]
        if tail is not None and tail.get("tar2"):
            # DSV41_FZTAIL_TAR2: the MoE tail runs on this program's free cores and hands its tiles to the all-reduce in L1; there is no
            # partial tensor (the fold tensor stands in for its accessor, never read through it)
            assert len(parts) == 1, T
            part = tail["fold"]
            mpd = self._build(
                part, dict(x=x, comb=comb, post=post, out=out, T=T, base=0, part_off=0, tail=tail, pf=pf, xpack=xpack)
            )
            io = [tail[k] for k in ("combine", "scores", "indices", "mapping", "col")]
            ttnn.generic_op([part, x, comb, post, out, self.recv, self.out] + io + fio, mpd)
            self._armed(pf)
            return out
        if tail is not None:
            # DSV41_KF_TAIL_TAILAR: ``part`` is written by the MoE tail inside this program (tail = the moe_tail inputs, see FusedTail)
            assert len(parts) == 1, T
            t = dict(tail, part=part)
            mpd = self._build(
                part, dict(x=x, comb=comb, post=post, out=out, T=T, base=0, part_off=0, tail=t, pf=pf, xpack=xpack)
            )
            io = [t[k] for k in ("combine", "scores", "indices", "mapping", "col", "fold")]
            ttnn.generic_op([part, x, comb, post, out, self.recv, self.out] + io + fio, mpd)
            self._armed(pf)
            return out
        if pf and len(parts) == 1:
            mpd = self._build(
                part, dict(x=x, comb=comb, post=post, out=out, T=T, base=0, part_off=0, pf=pf, xpack=xpack)
            )
            ttnn.generic_op([part, x, comb, post, out, self.recv, self.out] + fio, mpd)
            self._armed(pf)
            return out
        for i, (base, n, off) in enumerate(parts):
            pfi = pf if i == pf_part else []
            mpd = self._build(
                part, dict(x=x, comb=comb, post=post, out=out, T=n, base=base, part_off=off, xpack=xpack, pf=pfi)
            )
            ttnn.generic_op([part, x, comb, post, out, self.recv, self.out] + (fio if pfi else []), mpd)
        self._armed(pf)
        return out

    def _armed(self, pf):
        from models.demos.blackhole.deepseek_v41_flash.tt import kft_fpf

        for j in pf:
            kft_fpf.arm(self.md, j, j["buf"])

    def _pf_cores_ok(self, job, T):
        """no prefetch job core may hold a reducer or comm kernel (they have no prefetch path)"""
        busy = set(self.red_all[: variant(T)["NP"]]) | set(self.comm.values())
        return not any(c in busy for c in job["bases"])

    # ------------------------------------------------------------------------------------------------
    @staticmethod
    def decode(land_host, vr=8, tileb=512):
        """land_host [NM, >= QL * tileb / 2] bf16 (torch, one chip; tileb 512: rows 0..7, 1024: rows 0..15 of the compact tile) -> [vr, 5120] fp32 (the reduced rows)."""
        rws = tileb // 64
        t = land_host.reshape(NM, -1)[:, : QL * tileb // 2].reshape(NM, QL, 2, rws, 16)[
            :, :, :, :vr
        ]  # core, tile, face, row, col
        t = t.permute(3, 0, 1, 2, 4).reshape(vr, NM * QL * 32)
        return t.float()


def delay_op(md, dummy, us_per_chip):
    """Test helper: every chip (row-major index) spins for us_per_chip[idx] microseconds on core (10, 9)."""
    cs = _cores([(10, 9)])
    mpd = ttnn.MeshProgramDescriptor()
    rows, cols = tuple(md.shape)
    for r in range(rows):
        for c in range(cols):
            rt = ttnn.RuntimeArgs()
            rt[10][9] = [int(us_per_chip[r * cols + c])]
            k = ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/ft_delay.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cs,
                compile_time_args=[],
                runtime_args=rt,
                config=ttnn.WriterConfigDescriptor(),
            )
            mpd[
                ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))
            ] = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
    ttnn.generic_op([dummy, dummy], mpd)
    return dummy


class FusedPartial:
    """Returned by the attention ``_finish`` instead of the all-reduced output when the layer asked for the fused tail (``attention._ft_defer``): the un-reduced wo_b partial."""

    tail = None

    def __init__(self, part):
        self.part = part


class FusedTail(FusedPartial):
    """DSV41_KF_TAIL_TAILAR: the MoE partial is not computed yet: ``part`` (allocated, unwritten) is filled by the MoE tail inside the
    call_post program; ``tail`` holds the moe_tail inputs (combine, scores, indices, mapping, col, fold), alive until that program is enqueued.
    """

    def __init__(self, part, tail):
        self.part = part
        self.tail = tail


def xpack_stream(x):
    """DSV41_KF_TAIL_XPACK (call time): ``x`` is the packed mHC stream [1, 1, 32 ceil(T / 8), D] of kf_attn's pool (kf_attn/P1B_LAYOUT.md)"""
    return os.environ.get("DSV41_KF_TAIL_XPACK", "0") == "1" and int(x.shape[0]) == 1 and int(x.shape[2]) % 32 == 0


def pfgate_enabled():
    """DSV41_FZTAIL_PFGATE=1 (call time, default off): the call_post's weight prefetch (DSV41_KF_TAIL_FPF / _RPF) starts only once every
    expand reader has read its own x rows; timing only, bit-identical"""
    return os.environ.get("DSV41_FZTAIL_PFGATE", "0") == "1"


def tar2_dest(gt, col, Q, link_p, link_of, tileb):
    """DSV41_FZTAIL_TAR2: where column tile ``gt`` of chip ``col``'s MoE partial is read by the all-reduce: (reducer index, 1, byte offset in
    its CB_OWN) for the own slice, ((direction, link) of the comm core, 0, byte offset in its CB_PKT) for a foreign slice -- the place
    ar_comm.cpp's C_READ / ar_red_reader.cpp would copy it to (farthest owner first, reducer chunks of the link in order).
    """
    j, t = gt // NT, gt % NT
    p, i = t // Q, t % Q
    if j == col:
        return p, 1, i * tileb
    df = (j - col) % RING
    name, d, nd = ("fwd", df, 4) if df <= 4 else ("bwd", RING - df, 3)
    ps = link_p[link_of[p]]
    return (name, link_of[p]), 0, ((nd - d) * len(ps) + (p - ps[0])) * Q * tileb + i * tileb


def tar2_applies(md, T):
    """DSV41_FZTAIL_TAR2 (call time, default off): the MoE tail inside the MoE call_post program on its free cores, tiles handed to the
    all-reduce in L1; T <= 16 (one call_post program), the tilize tail with the shared-expert fold"""
    return (
        os.environ.get("DSV41_FZTAIL_TAR2", "0") == "1"
        and T <= 16
        and applies(md, T)
        and os.environ.get("DSV41_TAIL_TILIZE", "0") == "1"
        and os.environ.get("DSV41_TAIL_FOLD", "0") == "1"
    )


def tar_enabled():
    return os.environ.get("DSV41_KF_TAIL_TAILAR", "0") == "1"


def tar_applies(md, T):
    """the fused tail + MoE tail program exists for T <= 16 (one call_post program) with the tilize tail and the shared-expert fold"""
    return (
        tar_enabled()
        and T <= 16
        and applies(md, T)
        and os.environ.get("DSV41_TAIL_TILIZE", "0") == "1"
        and os.environ.get("DSV41_TAIL_FOLD", "0") == "1"
    )


_SHARED = {}


def enabled():
    return os.environ.get("DSV41_FUSE_TAIL", "0") == "1"


def shared(md):
    """The per-mesh FuseTailAR (buffers and semaphores are shared by all layers: the all-to-all dependency of consecutive calls makes the reuse safe)."""
    key = id(md)
    if key not in _SHARED:
        _SHARED[key] = FuseTailAR(md, in_l1=False, links=int(os.environ.get("DSV41_FUSE_TAIL_LINKS", "2")))
    return _SHARED[key]


def applies(md, T, part=None):
    """True when the decode layer can use the fused all-reduce + mHC post: T = 8 token rows, 4x8 mesh, ring fabric, DRAM interleaved bf16 TILE partial."""
    if not enabled() or T not in supported_T() or tuple(md.shape) != (4, 8):
        return False
    if part is not None:
        mc = part.memory_config()
        from models.demos.blackhole.deepseek_v41_flash.tt import l1act

        ok_bt = (
            (ttnn.BufferType.DRAM, ttnn.BufferType.L1) if l1act.on() else (ttnn.BufferType.DRAM,)
        )  # (DSV41_L1_ACT: L1 interleaved partials, read through TensorAccessor)
        if part.dtype != ttnn.bfloat16 or part.layout != ttnn.TILE_LAYOUT or mc.buffer_type not in ok_bt:
            return False
        if mc.is_sharded():
            return False
    return True
