# SPDX-License-Identifier: Apache-2.0
"""Prefill matmul for small and medium M: Y[M, N] = X[M, K] @ W[K, N] (+ fused activation), weight-read bound.

W is the model's interleaved bfp8 weight with N/32 % 8 == 0: tile (k, n) sits in DRAM bank n % 8, so the columns
n = bank + 8 * j of one bank are one contiguous run per k row. 16 reader cores next to the banks (tt/cores.py m_cores,
two per bank, the second reading on NOC1: kernels/pmm_wread.cpp) stream those runs and forward them
(kernels/pmm_wfwd.cpp) to the compute cores, each of which owns pn columns of one reader (kernels/pmm_wrecv.cpp).
Activation blocks are multicast to all compute cores by rotating sender cores (kernels/pmm_in0.cpp, which also writes
the output). Compute is the stock ttnn matmul kernel (bmm_large_block_zm_fused_bias_activation.cpp) with the same K
blocking (in0_block_w = 8), fp32 dest, packer L1 accumulation and fp32 partials as tt/prefill.py's ttnn matmuls, so a
row's result is bit-identical to theirs and does not depend on M (a resumed prefill equals one pass).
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
    def __init__(self, dev, fidelity=ttnn.MathFidelity.HiFi2, bw=8, max_mb=8, in1_slots=3):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        self.gx, self.gy = g.x, g.y
        self.fidelity = fidelity
        self.bw = bw
        self.max_mb = int(os.environ.get("GEMMA4_PMM_MAX_MB", max_mb))
        self.in1_slots = int(os.environ.get("GEMMA4_PMM_IN1_SLOTS", in1_slots))
        self.in0_slots = int(os.environ.get("GEMMA4_PMM_IN0_SLOTS", 3))  # 3 or 4: credit-ahead A = slots - 2
        assert self.in1_slots >= 3, "pmm_wrecv.cpp credits one group ahead"
        self.n_senders = int(os.environ.get("GEMMA4_PMM_SENDERS", 8))
        self.stage_bytes = int(os.environ.get("GEMMA4_PMM_STAGE_BYTES", 400_000))
        self.f_env = int(os.environ.get("GEMMA4_PMM_F", 0))
        # half 0 (the bank's NOC0-optimal worker) reads on NOC0, its partner on NOC1 (459 vs 357 GB/s with both on
        # NOC0, scripts/probe/dram_mixnoc_probe.py); each forwards on the other NOC
        self.h1_noc1 = os.environ.get("GEMMA4_PMM_H1_NOC", "1") == "1"
        # probe only: PMM_ABLATE_W (no weight reads), PMM_ABLATE_FWD (no forwarding writes), PMM_ABLATE_X (no
        # activation multicast), null compute (no math); results are garbage
        self.dm_defines = [(d, "1") for d in os.environ.get("GEMMA4_PMM_ABLATE", "").split(",") if d]
        self.null_compute = os.environ.get("GEMMA4_PMM_NULL_COMPUTE") == "1"
        self.cores = [ttnn.CoreCoord(x, y) for y in range(self.gy) for x in range(self.gx)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))])
        self.virt = {(c.x, c.y): dev.worker_core_from_logical_core(c) for c in self.cores}
        v0 = self.virt[(0, 0)]
        v1 = self.virt[(self.gx - 1, self.gy - 1)]
        self.rect = (v0.x, v0.y, v1.x, v1.y)
        self.readers = m_cores(dev)
        rset = {(c.x, c.y) for c in self.readers}
        self.workers = [c for c in self.cores if (c.x, c.y) not in rset]
        self._progs = {}

    def supports(self, K, N):
        Kt, Nt = K // TILE, N // TILE
        return K % TILE == 0 and N % TILE == 0 and Nt % 8 == 0 and Kt % self.bw == 0

    def _assign(self, Nt):
        """Reader o = 2 * bank + half owns half of the bank's columns, split into units of pn columns over the nearest
        compute cores. Returns pn and per reader (bank, j0, [(core, ncols)])."""
        per_bank = Nt // 8
        h0 = -(-per_bank // 2)
        cols = [(0, h0) if o % 2 == 0 else (h0, per_bank - h0) for o in range(16)]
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
            plan.append((o // 2, j0, [(c, min(pn, n - i * pn)) for i, c in enumerate(got[o])]))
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
        return ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "pmm_null_compute.cpp") if self.null_compute else COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=compute_args,
            named_compile_time_args=list(named_c.items()),
            defines=defines,
            runtime_args=ttnn.RuntimeArgs(),
            config=cc,
        )

    def _program(self, M, K, N, act):
        key = (M, K, N, act)
        if key in self._progs:
            return self._progs[key]
        Mt, Kt, Nt = M // TILE, K // TILE, N // TILE
        bw = self.bw
        mb = max(d for d in range(1, min(Mt, self.max_mb) + 1) if Mt % d == 0)
        nmb = Mt // mb
        nkb = Kt // bw
        pn, plan = self._assign(Nt)
        sw = _sub(pn, 4)
        sh = _sub(mb, max(1, 4 // sw))
        comp = [c for _, _, units in plan for c, _ in units]
        ns = min(self.n_senders, nkb * nmb, len(comp))
        assert ns > self.in0_slots - 2, "count-based ready needs more senders than the credit-ahead distance"
        senders = [comp[(i * len(comp)) // ns] for i in range(ns)]
        sidx = {(c.x, c.y): i for i, c in enumerate(senders)}
        sxy = []
        for c in senders:
            v = self.virt[(c.x, c.y)]
            sxy += [v.x, v.y]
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
                my_s = sidx.get((c.x, c.y), ns)
                rt0[c.x][c.y] = [my_s, x0, y0, x1, y1, b, j0 + i * pn, n] + sxy
                rt1[c.x][c.y] = [my_s, rv.x, rv.y]
            rtr[o % 2][r.x][r.y] = args
        ccrs = _crs(comp)
        rcrs_h = [_crs(self.readers[0::2]), _crs(self.readers[1::2])]

        # K blocks per forwarded unit: units of >= 32 KB keep the per-unit handshakes cheap
        f = self.f_env or next(
            (d for d in (1, 2, 3, 4) if nkb % d == 0 and d * bw * pn * WTB >= 32768), 4 if nkb % 4 == 0 else 1
        )
        ub = f * bw * pn * WTB
        nstu = max(2, min(12, self.stage_bytes // ub))
        # the forwarder holds one pushed unit while it writes the next (pmm_wfwd.cpp), and the reader reserves its
        # in-flight units plus one before it pushes any: in flight <= stage units - 1 or the two deadlock
        max_if = max(1, min(nstu - 1, 15 // f))
        named0 = dict(
            mb=mb,
            bw=bw,
            nkb=nkb,
            nmb=nmb,
            nt=Nt,
            pn=pn,
            sh=sh,
            sw=sw,
            n_dests=len(self.cores) - 1,
            n_ready=len(comp) - 1,
            n_senders=ns,
            in0_slots=self.in0_slots,
        )
        named1 = dict(mb=mb, kt=Kt, bw=bw, nkb=nkb, nmb=nmb, pn=pn, f=f, n_senders=ns)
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
        namedf = dict(
            bw=bw,
            f=f,
            nkb=nkb,
            nmb=nmb,
            pn=pn,
            w_tile_bytes=WTB,
            in1_slots=self.in1_slots,
            max_recv=maxr,
            stage_units=nstu,
        )

        def kd(src, crs, named, rt, ncommon, proc, noc):
            return ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, src),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                named_compile_time_args=list(named.items()),
                runtime_args=rt,
                defines=self.dm_defines,
                common_runtime_args=[0] * ncommon,
                config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc),
            )

        R0, R1 = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
        N0, N1 = ttnn.NOC.NOC_0, ttnn.NOC.NOC_1
        h1r, h1f = (N1, N0) if self.h1_noc1 else (N0, N1)
        kernels = [
            kd("pmm_in0.cpp", ccrs, named0, rt0, 2, R0, N1),
            kd("pmm_wrecv.cpp", ccrs, named1, rt1, 2, R1, N0),
            kd("pmm_wread.cpp", rcrs_h[0], namedr, rtr[0], 1, R1, N0),
            kd("pmm_wread.cpp", rcrs_h[1], namedr, rtr[1], 1, R1, h1r),
            kd("pmm_wfwd.cpp", rcrs_h[0], namedf, rtr[0], 0, R0, N1),
            kd("pmm_wfwd.cpp", rcrs_h[1], namedf, rtr[1], 0, R0, h1f),
            self._compute(ccrs, mb, nmb, nkb, pn, sh, sw, act),
        ]
        cbs = [
            # on every core, first, so their addresses agree everywhere (the forwarders write into CB_IN1 by
            # address, the activation multicast covers the reader cores' CB_IN0)
            _cb(self.crs, 0, self.in0_slots * mb * bw, ttnn.bfloat16, ATB),
            _cb(self.crs, 1, self.in1_slots * f * bw * pn, ttnn.bfloat8_b, WTB),
            _cb(_crs(senders), 2, 2 * mb * bw, ttnn.bfloat16, ATB),
            _cb(ccrs, 4, mb * pn, ttnn.bfloat16, ATB),
            _cb(ccrs, 5, mb * pn, ttnn.float32, FTB),
            _cb(_crs(self.readers), 6, nstu * f * bw * pn, ttnn.bfloat8_b, WTB),
        ]
        # 0 ready, 2 credit, 3 weight valid, 4 valid source word, 5.. per in0 slot valid (1 unused)
        sems = [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=self.crs, initial_value=0) for i in range(5 + self.in0_slots)
        ]
        self._progs[key] = (kernels, cbs, sems)
        return self._progs[key]

    def __call__(self, x, w, act=None, out=None):
        """x: bf16 [.., M, K] tile layout in DRAM; w: bfp8 [K, N] interleaved in DRAM; act: None or ACT_GELU."""
        M, K = x.shape[-2], x.shape[-1]
        N = w.shape[-1]
        kernels, cbs, sems = self._program(M, K, N, act)
        if out is None:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape(list(x.shape)[:-1] + [N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
            )
        kernels[0].common_runtime_args = [x.buffer_address(), out.buffer_address()]
        kernels[1].common_runtime_args = [w.buffer_address(), x.buffer_address()]
        kernels[2].common_runtime_args = [w.buffer_address()]
        kernels[3].common_runtime_args = [w.buffer_address()]
        pd = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        return ttnn.generic_op([x, w, out], pd)
