# SPDX-License-Identifier: Apache-2.0
"""Prefill GDN prologue as one program (kernels/prefill_gdnpro.cpp), QWEN4_PF_GDNPRO=1: from the GDN projection y
[1, 1, Tp, 32 WT] fp32 TILE
  q, k, v = bf16(silu(causal 4-tap conv(y[:, :C])))      (the exact conv of prefill_convx.cpp, then silu)
  beta = sigmoid(b) * rowmask, g = softplus(a + dt_bias) * neg_A * rowmask    fp32 [1, 1, Tp, 16]
Replaces tt/prefill.py gdn's b/a slices and layouts, the gate chain, the conv chain, silu and the q/k/v
slices + casts (~19 ttnn ops per GDN layer). Programs are cached per (Tp, WT); addresses are common runtime args."""

from __future__ import annotations

import struct

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import PerCoreRuntimeArgsDescriptor, UnifiedKernelDescriptor

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill_gdnpro.cpp"
GX, GY = 11, 10
NCORES = GX * GY
MAXU = 9
BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE = ttnn.TILE_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _f32(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _core(i):
    return ttnn.CoreCoord(i % GX, i // GX)


class PrefillGdnPro:
    def __init__(self, mesh, nq, nv, nheads, ba_tile):
        """nq, nv: column tiles of q (== k) and v per chip; nheads: v heads per chip (16); ba_tile: column tile of
        b | a in y."""
        assert nheads == 16
        self.mesh, self.nq, self.nv, self.ba = mesh, nq, nv, ba_tile
        self.ct = 2 * nq + nv
        self._progs = {}

    def _plan(self, rt):
        ct = self.ct
        nseg = max(1, min(rt, -(-NCORES * 4 // ct)))
        segs, a = [], 0
        for i in range(nseg):
            b = a + rt // nseg + (1 if i < rt % nseg else 0)
            segs.append((a, b))
            a = b
        units = [(c, a, b) for (a, b) in segs for c in range(ct)]
        per = [units[i::NCORES] for i in range(NCORES)]
        # gate units: row segments of at most 4 row tiles, on the least-loaded cores
        gsegs = [(r, min(rt, r + 4)) for r in range(0, rt, 4)]
        for g in gsegs:
            i = min(range(NCORES), key=lambda j: (len(per[j]), j))
            per[i].append((ct, *g))
        assert max(len(p) for p in per) <= MAXU, f"gdnpro plan: {max(len(p) for p in per)} units per core"
        return per

    def _prog(self, Tp, wt):
        key = (Tp, wt)
        if key in self._progs:
            return self._progs[key]
        per = self._plan(Tp // 32)
        cores = [_core(i) for i in range(NCORES)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, GY - 1))])
        spec = [
            ("x", FP32, 2),
            ("xp", FP32, 2),
            ("tap", FP32, 4),
            ("sh", FP32, 6),
            ("o", BF16, 2),
            ("b", FP32, 1),
            ("a", FP32, 1),
            ("m", FP32, 1),
            ("dt", FP32, 1),
            ("na", FP32, 1),
            ("og", FP32, 2),
        ]
        cbs, ids = [], {}
        for i, (n, dt, nt) in enumerate(spec):
            ids[n] = i
            page = 4096 if dt == FP32 else 2048
            f = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)
            cbs.append(ttnn.CBDescriptor(total_size=page * nt, core_ranges=crs, format_descriptors=[f]))
        named = [(f"cb_{n}", i) for n, i in ids.items()] + [
            ("wt", wt),
            ("ct", self.ct),
            ("nq", self.nq),
            ("nv", self.nv),
            ("ba", self.ba),
        ]
        rta = []
        for i, p in enumerate(per):
            a = [len(p)]
            for u in p:
                a += list(u)
            a += [0] * (1 + 3 * MAXU - len(a))
            rta.append((cores[i], a))
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for n, dt, _ in spec:
            if dt == FP32:
                modes[ids[n]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
        ccfg.dst_full_sync_en = True  # gate units use 5 fp32 DEST tiles (half sync holds 4)
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=crs,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=[0] * 6,
            brisc_common_runtime_args=[0] * 5,
            trisc_common_runtime_args=[_f32(1.0), _f32(20.0)],
            trisc_compute_config=ccfg,
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rta, brisc_args=rta, trisc_args=rta
            ),
        )
        kr = ukd.get_kernel_descriptors()
        g = kr.groups[0]
        self._progs[key] = (list(kr.kernels), cbs, g.ncrisc_kernel_index, g.brisc_kernel_index)
        return self._progs[key]

    def run(self, y, prev, taps, rowmask, dt_bias, neg_a):
        """y [1, 1, Tp, 32 WT] fp32 TILE; prev [1, 1, 32, C] fp32 TILE (PrefillConvX.prev_tile); taps
        (PrefillConvX.taps_full); rowmask [1, 1, Tp, 1] fp32 TILE; dt_bias, neg_a [32, 16] fp32 TILE (row 0).
        Returns q, k [1, 1, Tp, 32 nq], v [1, 1, Tp, 32 nv] bf16 TILE and beta, g [1, 1, Tp, 16] fp32 TILE."""
        Tp, wt = y.shape[-2], y.shape[-1] // 32
        kernels, cbs, ki_nc, ki_br = self._prog(Tp, wt)

        def mk(w, dt):
            return ttnn.empty([1, 1, Tp, w], dtype=dt, layout=TILE, device=self.mesh, memory_config=DRAM)

        q, k, v = mk(32 * self.nq, BF16), mk(32 * self.nq, BF16), mk(32 * self.nv, BF16)
        beta, g = mk(16, FP32), mk(16, FP32)
        kernels[ki_nc].common_runtime_args = [
            y.buffer_address(),
            prev.buffer_address(),
            taps.buffer_address(),
            rowmask.buffer_address(),
            dt_bias.buffer_address(),
            neg_a.buffer_address(),
        ]
        kernels[ki_br].common_runtime_args = [
            q.buffer_address(),
            k.buffer_address(),
            v.buffer_address(),
            beta.buffer_address(),
            g.buffer_address(),
        ]
        ttnn.generic_op(
            [y, prev, taps, rowmask, dt_bias, neg_a, q, k, v, beta, g],
            ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]),
        )
        return q, k, v, beta, g
