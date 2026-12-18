# SPDX-License-Identifier: Apache-2.0
"""Prefill matmul with bank-local weight reads: Y[M, N] = X[M, K] @ W[K, N] (+ fused activation).

W is the model's interleaved bfp8 weight (N/32 % 8 == 0): tile (k, n) sits in DRAM bank n % 8, so a core that owns
columns n = bank + 8 * (j0 + j) reads one contiguous run per k row from one bank (kernels/pmm_in1.cpp) instead of
single tiles from all banks. X blocks are multicast from one core to the grid (kernels/pmm_in0.cpp, which also writes
the output). Compute is the stock ttnn matmul kernel (bmm_large_block_zm_fused_bias_activation.cpp) with the same
K blocking (in0_block_w), fp32 dest, packer L1 accumulation and fp32 partials as tt/prefill.py's ttnn matmuls, so a
row's result is bit-identical to theirs and does not depend on M (resumed prefill equals one pass).
"""
from __future__ import annotations

import os

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.cores import m_cores

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels")
COMPUTE = "ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp"
TILE = 32
ATB, WTB, FTB = 2048, 1088, 4096
ACT_GELU = 1  # ttnn::operations::matmul::KernelActivation::GELU


def _sub(n, cap):
    return max(d for d in range(1, cap + 1) if n % d == 0)


def _cb(crs, idx, ntiles, dt, page):
    return ttnn.CBDescriptor(
        total_size=ntiles * page,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
    )


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


class PrefillMatmul:
    def __init__(self, dev, fidelity=ttnn.MathFidelity.HiFi2, bw=8, max_mb=8, in1_blocks=3):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.gx, self.gy = g.x, g.y
        self.fidelity = fidelity
        self.bw = bw
        self.max_mb = max_mb
        self.in1_blocks = int(os.environ.get("GEMMA4_PMM_IN1_BLOCKS", in1_blocks))
        self.in0_slots = int(os.environ.get("GEMMA4_PMM_IN0_SLOTS", 2))
        # probe only: PMM_ABLATE_W (no weight reads) / PMM_ABLATE_X (no activation multicast); results are garbage
        self.dm_defines = [(d, "1") for d in os.environ.get("GEMMA4_PMM_ABLATE", "").split(",") if d]
        self.cores = [ttnn.CoreCoord(x, y) for y in range(self.gy) for x in range(self.gx)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))])
        self.virt = {(c.x, c.y): dev.worker_core_from_logical_core(c) for c in self.cores}
        v0 = self.virt[(0, 0)]
        v1 = self.virt[(self.gx - 1, self.gy - 1)]
        self.rect = (v0.x, v0.y, v1.x, v1.y)
        self.sender = (0, 0)
        # weight reads on NOC0 (measured 352 GB/s with 110 NOC0 readers vs 233 on NOC1, logs/probe_dram2.log);
        # activation multicast and output writes on the other NOC
        self.in1_noc1 = os.environ.get("GEMMA4_PMM_IN1_NOC", "0") == "1"
        # fwd: 16 bank-adjacent reader cores (tt/cores.py m_cores) read the weight and forward it to the compute cores
        # (500 GB/s measured with 16 such readers, logs/probe_dram3.log); direct: every core reads its own columns
        self.mode = os.environ.get("GEMMA4_PMM_MODE", "fwd")
        self.stage_bytes = int(os.environ.get("GEMMA4_PMM_STAGE_BYTES", 400_000))
        self.f_env = int(os.environ.get("GEMMA4_PMM_F", 0))
        self.null_compute = os.environ.get("GEMMA4_PMM_NULL_COMPUTE") == "1"  # probe only
        self.h1_noc1 = os.environ.get("GEMMA4_PMM_H1_NOC", "1") == "1"
        self.readers = m_cores(dev)
        rset = {(c.x, c.y) for c in self.readers}
        self.workers = [c for c in self.cores if (c.x, c.y) not in rset]
        self._progs = {}

    def supports(self, K, N):
        Kt, Nt = K // TILE, N // TILE
        return K % TILE == 0 and N % TILE == 0 and Nt % 8 == 0 and Kt % self.bw == 0

    def _assign(self, Nt):
        """Per core (bank, j0, nvalid): cores split over the 8 banks, each core a contiguous run of a bank's columns."""
        per_bank = Nt // 8
        n = len(self.cores)
        cpb = [n // 8 + (1 if b < n % 8 else 0) for b in range(8)]
        pn = max(-(-per_bank // c) for c in cpb)
        out = []
        idx = {b: 0 for b in range(8)}
        for i, c in enumerate(self.cores):
            b = i % 8
            j0 = idx[b] * pn
            nv = max(0, min(pn, per_bank - j0))
            idx[b] += 1
            out.append((b, min(j0, per_bank), nv))
        return pn, out

    def _assign_fwd(self, Nt):
        """Reader o = 2 * bank + half owns half of the bank's columns; its columns are split into units of pn over the
        nearest compute cores. Returns pn, per reader (bank, j0, [(core, ncols)]), compute cores in assignment order."""
        per_bank = Nt // 8
        cols = []
        for o in range(16):
            h0 = -(-per_bank // 2)
            cols.append((0, h0) if o % 2 == 0 else (h0, per_bank - h0))
        nw = len(self.workers)
        quota = [nw // 16 + (1 if o < nw % 16 else 0) for o in range(16)]
        pn = max(-(-c[1] // q) for c, q in zip(cols, quota) if c[1])
        need = [-(-c[1] // pn) for c in cols]
        free = list(self.workers)
        got = [[] for _ in range(16)]
        while any(len(got[o]) < need[o] for o in range(16)):
            for o in range(16):
                if len(got[o]) < need[o]:
                    r = self.readers[o]
                    best = min(free, key=lambda c: abs(c.x - r.x) + abs(c.y - r.y))
                    free.remove(best)
                    got[o].append(best)
        plan = []
        for o in range(16):
            j0, n = cols[o]
            units = [(c, min(pn, n - i * pn)) for i, c in enumerate(got[o])]
            plan.append((o // 2, j0, units))
        return pn, plan

    def _compute(self, crs, mb, nmb, nkb, pn, sh, sw, act):
        bw = self.bw
        in1_num_subblocks = pn // sw
        compute_args = [
            bw,  # in0_block_w
            mb // sh,  # in0_num_subblocks
            mb * bw,  # in0_block_num_tiles
            sh * bw,  # in0_subblock_num_tiles
            in1_num_subblocks,
            sw * bw * in1_num_subblocks,  # in1_block_num_tiles
            pn,  # in1_per_core_w
            nkb,  # num_blocks (inner dim)
            1,  # out_num_blocks_x
            nmb,  # out_num_blocks_y
            sh,
            sw,
            sh * sw,
            1,  # batch
            mb * pn,  # out_block_num_tiles
            0,  # untilize_out
            0,  # get_batch_from_reader
            0,  # in0_transpose_tile
        ]
        named_c = dict(cb_in0=0, cb_in1=1, cb_bias=3, cb_out=4, cb_intermed0=5, cb_in0_transposed=10, bias_ntiles=pn)
        defines = [("PACKER_L1_ACC", "1"), ("FP32_DEST_ACC_EN", "1")]
        if act is not None:
            defines.append(("SFPU_ACTIVATION", "1"))
            named_c.update(activation_type=act, activation_param0=0, activation_param1=0, activation_param2=0)
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=self.fidelity, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[5] = ttnn.UnpackToDestMode.UnpackToDestFp32  # fp32 partials reload exactly (as ttnn's matmul)
        vec = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
            ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
        )
        cc.unpack_to_dest_mode = vec(modes) if vec else modes
        kc = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "pmm_null_compute.cpp") if self.null_compute else COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=compute_args,
            named_compile_time_args=list(named_c.items()),
            defines=defines,
            runtime_args=ttnn.RuntimeArgs(),
            config=cc,
        )

        return kc

    def _program(self, M, K, N, act):
        if self.mode == "fwd":
            return self._program_fwd(M, K, N, act)
        key = (M, K, N, act)
        if key in self._progs:
            return self._progs[key]
        Mt, Kt, Nt = M // TILE, K // TILE, N // TILE
        bw = self.bw
        mb = max(d for d in range(1, min(Mt, self.max_mb) + 1) if Mt % d == 0)
        nmb = Mt // mb
        nkb = Kt // bw
        pn, assign = self._assign(Nt)
        sw = _sub(pn, 4)
        sh = _sub(mb, max(1, 4 // sw))
        ncores = len(self.cores)
        crs = self.crs
        sx, sy = self.virt[self.sender].x, self.virt[self.sender].y
        x0, y0, x1, y1 = self.rect

        rt0, rt1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (b, j0, nv) in zip(self.cores, assign):
            is_sender = 1 if (c.x, c.y) == self.sender else 0
            rt0[c.x][c.y] = [is_sender, sx, sy, x0, y0, x1, y1, b, j0, nv]
            rt1[c.x][c.y] = [b, j0, nv, is_sender]
        named0 = dict(
            mb=mb, bw=bw, nkb=nkb, nmb=nmb, kt=Kt, nt=Nt, pn=pn, sh=sh, sw=sw, n_dests=ncores - 1, n_ready=ncores - 1
        )
        named1 = dict(bw=bw, nkb=nkb, nmb=nmb, pn=pn, per_bank=Nt // 8, w_tile_bytes=WTB, mb=mb, kt=Kt)
        k0 = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "pmm_in0.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            named_compile_time_args=list(named0.items()),
            runtime_args=rt0,
            defines=self.dm_defines,
            common_runtime_args=[0, 0],
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0 if self.in1_noc1 else ttnn.NOC.NOC_1
            ),
        )
        k1 = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "pmm_in1.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            named_compile_time_args=list(named1.items()),
            runtime_args=rt1,
            defines=self.dm_defines,
            common_runtime_args=[0, 0],
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1 if self.in1_noc1 else ttnn.NOC.NOC_0
            ),
        )
        kc = self._compute(crs, mb, nmb, nkb, pn, sh, sw, act)

        def cb(idx, ntiles, dt, page):
            return _cb(crs, idx, ntiles, dt, page)

        cbs = [
            cb(0, self.in0_slots * mb * bw, ttnn.bfloat16, ATB),
            cb(1, self.in1_blocks * bw * pn, ttnn.bfloat8_b, WTB),
            cb(2, self.in0_slots * mb * bw, ttnn.bfloat16, ATB),
            cb(4, mb * pn, ttnn.bfloat16, ATB),
            cb(5, mb * pn, ttnn.float32, FTB),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
        ]
        self._progs[key] = ([k0, k1, kc], cbs, sems)
        return self._progs[key]

    def _program_fwd(self, M, K, N, act):
        key = ("fwd", M, K, N, act)
        if key in self._progs:
            return self._progs[key]
        Mt, Kt, Nt = M // TILE, K // TILE, N // TILE
        bw = self.bw
        mb = max(d for d in range(1, min(Mt, self.max_mb) + 1) if Mt % d == 0)
        nmb = Mt // mb
        nkb = Kt // bw
        pn, plan = self._assign_fwd(Nt)
        sw = _sub(pn, 4)
        sh = _sub(mb, max(1, 4 // sw))
        comp = [c for _, _, units in plan for c, _ in units]
        sender = comp[0]
        sx, sy = self.virt[(sender.x, sender.y)].x, self.virt[(sender.x, sender.y)].y
        x0, y0, x1, y1 = self.rect
        rt0, rt1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        rtr = [ttnn.RuntimeArgs(), ttnn.RuntimeArgs()]  # per reader half
        maxr = max(len(u) for _, _, u in plan)
        for o, (b, j0, units) in enumerate(plan):
            r = self.readers[o]
            rv = self.virt[(r.x, r.y)]
            args = [b, j0, len(units)]
            for i, (c, n) in enumerate(units):
                v = self.virt[(c.x, c.y)]
                args += [v.x, v.y, n]
                is_sender = 1 if (c.x, c.y) == (sender.x, sender.y) else 0
                rt0[c.x][c.y] = [is_sender, sx, sy, x0, y0, x1, y1, b, j0 + i * pn, n]
                rt1[c.x][c.y] = [is_sender, rv.x, rv.y]
            rtr[o % 2][r.x][r.y] = args
        ccrs, rcrs = _crs(comp), _crs(self.readers)
        rcrs_h = [_crs(self.readers[0::2]), _crs(self.readers[1::2])]
        dm = ttnn.DataMovementConfigDescriptor
        named0 = dict(
            mb=mb,
            bw=bw,
            nkb=nkb,
            nmb=nmb,
            kt=Kt,
            nt=Nt,
            pn=pn,
            sh=sh,
            sw=sw,
            n_dests=len(self.cores) - 1,
            n_ready=len(comp) - 1,
        )
        # K blocks per forwarded unit: units of >= 32 KB keep the per-unit handshakes cheap
        f = self.f_env or next(
            (d for d in (1, 2, 3, 4) if nkb % d == 0 and d * bw * pn * WTB >= 32768), 4 if nkb % 4 == 0 else 1
        )
        ub = f * bw * pn * WTB
        nstu = max(2, min(12, self.stage_bytes // ub))
        max_if = min(nstu, 15 // f)
        named1 = dict(mb=mb, kt=Kt, bw=bw, nkb=nkb, nmb=nmb, pn=pn, f=f)
        namedr = dict(
            bw=bw,
            f=f,
            nkb=nkb,
            nmb=nmb,
            pn=pn,
            per_bank=Nt // 8,
            w_tile_bytes=WTB,
            stage_units=nstu,
            max_recv=maxr,
            max_inflight=max_if,
        )
        namedf = dict(bw=bw, f=f, nkb=nkb, nmb=nmb, pn=pn, w_tile_bytes=WTB, in1_slots=self.in1_blocks, max_recv=maxr)

        def kd(src, crs, named, rt, ncommon, proc, noc):
            return ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, src),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                named_compile_time_args=list(named.items()),
                runtime_args=rt,
                defines=self.dm_defines,
                common_runtime_args=[0] * ncommon,
                config=dm(processor=proc, noc=noc),
            )

        R0, R1 = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
        k0 = kd("pmm_in0.cpp", ccrs, named0, rt0, 2, R0, ttnn.NOC.NOC_1)
        k1 = kd("pmm_wrecv.cpp", ccrs, named1, rt1, 2, R1, ttnn.NOC.NOC_0)
        # half 0 (the bank's NOC0-optimal worker) reads on NOC0, its partner on NOC1 (459 vs 357 GB/s with both
        # on NOC0, scripts/probe/dram_mixnoc_probe.py); each forwards on the other NOC
        nocs = [ttnn.NOC.NOC_0, ttnn.NOC.NOC_1]
        h1 = 1 if self.h1_noc1 else 0
        kr = [
            kd("pmm_wread.cpp", rcrs_h[0], namedr, rtr[0], 1, R1, nocs[0]),
            kd("pmm_wread.cpp", rcrs_h[1], namedr, rtr[1], 1, R1, nocs[h1]),
        ]
        kf = [
            kd("pmm_wfwd.cpp", rcrs_h[0], namedf, rtr[0], 0, R0, nocs[1]),
            kd("pmm_wfwd.cpp", rcrs_h[1], namedf, rtr[1], 0, R0, nocs[1 - h1]),
        ]
        kc = self._compute(ccrs, mb, nmb, nkb, pn, sh, sw, act)
        cbs = [
            # on every core, first, so their addresses agree everywhere (readers write into CB_IN1 by address,
            # the activation multicast covers the reader cores' CB_IN0)
            _cb(self.crs, 0, self.in0_slots * mb * bw, ttnn.bfloat16, ATB),
            _cb(self.crs, 1, self.in1_blocks * f * bw * pn, ttnn.bfloat8_b, WTB),
            _cb(_crs([sender]), 2, self.in0_slots * mb * bw, ttnn.bfloat16, ATB),
            _cb(ccrs, 4, mb * pn, ttnn.bfloat16, ATB),
            _cb(ccrs, 5, mb * pn, ttnn.float32, FTB),
            _cb(rcrs, 6, nstu * f * bw * pn, ttnn.bfloat8_b, WTB),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(4)]
        self._progs[key] = ([k0, k1, kr[0], kr[1], kf[0], kf[1], kc], cbs, sems)
        return self._progs[key]

    def __call__(self, x, w, act=None, out=None):
        M, K = x.shape[-2], x.shape[-1]
        N = w.shape[-1]
        kernels, cbs, sems = self._program(M, K, N, act)
        if out is None:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, M, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
            )
        kernels[0].common_runtime_args = [x.buffer_address(), out.buffer_address()]
        kernels[1].common_runtime_args = [w.buffer_address(), x.buffer_address()]
        if len(kernels) == 7:
            kernels[2].common_runtime_args = [w.buffer_address()]
            kernels[3].common_runtime_args = [w.buffer_address()]
        pd = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        return ttnn.generic_op([x, w, out], pd)
