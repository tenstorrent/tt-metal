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

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels")
COMPUTE = "ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp"
TILE = 32
ATB, WTB, FTB = 2048, 1088, 4096
ACT_GELU = 1  # ttnn::operations::matmul::KernelActivation::GELU


def _sub(n, cap):
    return max(d for d in range(1, cap + 1) if n % d == 0)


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

    def _program(self, M, K, N, act):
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
        named0 = dict(mb=mb, bw=bw, nkb=nkb, nmb=nmb, kt=Kt, nt=Nt, pn=pn, sh=sh, sw=sw, n_dests=ncores - 1)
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
            kernel_source=COMPUTE,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=compute_args,
            named_compile_time_args=list(named_c.items()),
            defines=defines,
            runtime_args=ttnn.RuntimeArgs(),
            config=cc,
        )

        def cb(idx, ntiles, dt, page):
            return ttnn.CBDescriptor(
                total_size=ntiles * page,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
            )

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
        self._progs[key] = (k0, k1, kc, cbs, sems)
        return self._progs[key]

    def __call__(self, x, w, act=None, out=None):
        M, K = x.shape[-2], x.shape[-1]
        N = w.shape[-1]
        k0, k1, kc, cbs, sems = self._program(M, K, N, act)
        if out is None:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, M, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
            )
        k0.common_runtime_args = [x.buffer_address(), out.buffer_address()]
        k1.common_runtime_args = [w.buffer_address(), x.buffer_address()]
        pd = ttnn.ProgramDescriptor(kernels=[k0, k1, kc], cbs=cbs, semaphores=sems)
        return ttnn.generic_op([x, w, out], pd)
