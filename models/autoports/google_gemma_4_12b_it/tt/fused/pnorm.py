"""Prefill norm + residual block (PN): one generic_op program per call that replaces the stock op chains

  post-attention (mode "attn"):  x2 = x + rms(o) * g_pa ;  h = rms(x2)            (rms_norm, add, rms_norm)
  post-feedforward (mode "ff"):  out = (x2 + rms(y) * g_pf) * layer_scalar         (rms_norm, add, multiply)

The stock rms_norm on an interleaved [S, 3840] tensor runs one core per 32-row tile (8 cores at S=256: 35-64 us).
Here row group rg (NG consecutive cores of the grid in row-major order; layout() picks RG and NG) owns row tiles
rg, rg + RG, ..., and its core cg the hidden column tiles [cg * CW, (cg + 1) * CW) (CW = 120 / NG): each core squares and row-sums its tiles (matmul with a ones tile), the NG
cores of a row group exchange the partials over the NoC and each computes rinv itself, then normalizes its tiles.
Arithmetic in fp32 (dest), outputs rounded once to bf16 (the stock chain rounds after each op).
"""
import os
import struct

import torch

import ttnn

KDIR = "models/autoports/google_gemma_4_12b_it/tt/kernels"
TB = {ttnn.bfloat16: 2048, ttnn.float32: 4096}


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def gamma_tiles(g):
    """[H] gamma -> [1, 1, 32, H] (every row the same: the kernel multiplies tiles elementwise)."""
    return g.reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous()


class PNorm:
    """Builds PN programs for a mesh; cheap to call per layer (the program is cached by generic_op, only the runtime
    args - buffer addresses - change)."""

    def __init__(self, mesh, hidden, eps):
        self.mesh = mesh
        self.H = hidden
        self.HT = hidden // 32
        g = mesh.compute_with_storage_grid_size()
        self.gx, self.gy = g.x, g.y
        self.cores = [(x, y) for y in range(g.y) for x in range(g.x)]  # row-major; a row group = NG consecutive
        self.eps = eps
        self.full = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
        self.noc = {}
        for x in range(g.x):
            for y in range(g.y):
                c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                self.noc[(x, y)] = (c.x, c.y)

    def layout(self, RT):
        """(row groups, cores per row group): fewest tiles per core (rows per core x CW), then most row groups.
        NG is fixed (GEMMA4_PN_NG, default 12) for every chunk length: it sets the order in which a row's sum of
        squares is added up, so a row's result would otherwise depend on the chunk it is prefilled in (12 is the best
        NG at 256 rows and within 4% of the best at 512-4096 rows by this cost). 0 = free choice per length."""
        best = None
        force = int(os.environ.get("GEMMA4_PN_NG", "12"))
        for ng in range(1, self.HT + 1):
            if self.HT % ng or (force and ng != force):
                continue
            rg = min(RT, len(self.cores) // ng)
            if rg == 0:
                continue
            key = (-(-RT // rg) * (self.HT // ng), -rg)
            if best is None or key < best[0]:
                best = (key, rg, ng)
        return best[1], best[2]

    def __call__(self, mode, a, x, gam, out1, out2=None, scalar=1.0):
        """a, x: [1, 1, S, H] bf16 interleaved (DRAM); gam: gamma_tiles() tensor; out1 (and out2 for mode "attn")
        preallocated like a. Returns out1 (mode "ff") or (out1, out2)."""
        S = a.shape[-2]
        RT = S // 32
        RG, NG = self.layout(RT)
        HT = self.HT
        CW = HT // NG
        MODE = 0 if mode == "attn" else 1
        assert a.dtype == x.dtype == gam.dtype == ttnn.bfloat16  # the compute kernel copies them with one setup
        if MODE == 0:
            assert out2 is not None
        bf, f32 = ttnn.bfloat16, ttnn.float32
        ids, cbs = {}, []

        def cb(name, ntiles, df):
            i = len(ids)
            ids[name] = i
            fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=df, page_size=TB[df])
            cbs.append(ttnn.CBDescriptor(total_size=TB[df] * ntiles, core_ranges=self.full, format_descriptors=[fmt]))

        cb("a", 2 * CW, a.dtype)
        cb("x", 2 * CW, x.dtype)
        cb("g", CW, gam.dtype)
        cb("ones", 1, bf)
        cb("sq", CW, f32)
        cb("psum", 1, f32)
        cb("parts", 2 * NG, f32)
        cb("rinv", 1, f32)
        cb("x2w", CW, out1.dtype)
        cb("x2c", CW if MODE == 0 else 1, bf)
        cb("h", CW if MODE == 0 else 1, bf)
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=self.full, initial_value=0)]

        ta = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
        o2 = out2 if out2 is not None else out1
        rd_ct = [ids[n] for n in ("a", "x", "g", "ones")] + [CW, HT] + ta(a) + ta(x) + ta(gam)
        wr_ct = [ids[n] for n in ("psum", "parts", "x2w", "h")] + [CW, NG, MODE, HT] + ta(out1) + ta(o2)
        cp_ct = [ids[n] for n in ("a", "x", "g", "ones", "sq", "psum", "parts", "rinv", "x2w", "x2c", "h")]
        cp_ct += [CW, NG, MODE, f32_bits(1.0 / self.H), f32_bits(self.eps), f32_bits(scalar)]

        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        # every core gets the same argument count (the program is cached by a hash that does not see which cores are
        # idle: a later call with more active cores would overflow the cached argument buffers)
        for xx, yy in self.cores[RG * NG :]:
            rd_rt[xx][yy] = [0] * 7
            wr_rt[xx][yy] = [0] * (7 + 2 * NG)
            cp_rt[xx][yy] = [0]
        for rg in range(RG):
            grp = self.cores[rg * NG : (rg + 1) * NG]
            n = len(range(rg, RT, RG))
            peers = [v for c in grp for v in self.noc[c]]
            for cg, (xx, yy) in enumerate(grp):
                c0 = cg * CW
                rd_rt[xx][yy] = [n, rg, RG, c0, a.buffer_address(), x.buffer_address(), gam.buffer_address()]
                wr_rt[xx][yy] = [n, rg, RG, c0, cg, out1.buffer_address(), o2.buffer_address()] + peers
                cp_rt[xx][yy] = [n]
        cp_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64  # one per circular buffer id of the runtime
        for n in ("parts", "rinv"):
            modes[ids[n]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cp_cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/pn_reader.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.full,
                compile_time_args=rd_ct,
                runtime_args=rd_rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default
                ),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/pn_writer.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.full,
                compile_time_args=wr_ct,
                runtime_args=wr_rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
                ),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/pn_compute.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.full,
                compile_time_args=cp_ct,
                runtime_args=cp_rt,
                config=cp_cfg,
            ),
        ]
        prog = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        io = [a, x, gam, out1] + ([out2] if out2 is not None else [])
        ttnn.generic_op(io, prog)
        return out1 if MODE == 1 else (out1, out2)


def reference(mode, a, x, g, eps, scalar=1.0):
    """fp32 torch reference (inputs as the device sees them)."""
    a, x, g = a.float(), x.float(), g.float()

    def rms(t):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)

    if mode == "attn":
        x2 = (x + rms(a) * g).bfloat16().float()
        return x2, rms(x2)
    return (x + rms(a) * g) * scalar
