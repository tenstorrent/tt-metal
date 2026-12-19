# SPDX-License-Identifier: Apache-2.0
"""Prefill q/k/v epilogue as one op (kernels/pf_qkv_*.cpp): from the q, k, v projection outputs (token rows) to the
attention inputs in head layout, q = rope(norm(q) * q_norm), k = rope(norm(k) * k_norm), v = norm(v), RMSNorm over
each head and HF RoPE in fp32, rounded once to bf16. Replaces nlp_create_qkv_heads (and the k/v concat), three
rms_norms, two rotary_embedding_hf and the casts. Row-local, so resumed prefill stays bit-exact.
"""
from __future__ import annotations

import os
import struct

import torch

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels")
TILE = 32
FTB, BTB = 4096, 2048


def _bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _cb(crs, idx, ntiles, dt, page):
    return ttnn.CBDescriptor(
        total_size=ntiles * page,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
    )


class PrefillQKV:
    def __init__(self, dev, eps):
        self.dev = dev
        self.eps = float(eps)
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        self._progs = {}

    def gamma_tile(self, w: torch.Tensor):
        """[hd] weight -> bf16 tile tensor [1, 1, 32, hd] (every row = w)."""
        w = w.float().reshape(1, 1, 1, -1).expand(1, 1, TILE, -1).contiguous()
        return ttnn.from_torch(
            w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def _program(self, Mt, hdt, nq, nkv, x_fp32, cs_fp32):
        key = (Mt, hdt, nq, nkv, x_fp32, cs_fp32)
        if key in self._progs:
            return self._progs[key]
        units = Mt * (nq + 2 * nkv)
        nc = min(len(self.cores), units)
        cores = self.cores[:nc]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rt[c.x][c.y] = [units * i // nc, units * (i + 1) // nc]
        x_tb = FTB if x_fp32 else BTB
        cs_tb = FTB if cs_fp32 else BTB
        named = dict(
            hdt=hdt,
            nq=nq,
            nkv=nkv,
            x_tb=x_tb,
            cs_tb=cs_tb,
            qo_tb=BTB,
            ko_tb=BTB,
            inv_hd_bits=_bits(1.0 / (hdt * TILE)),
            eps_bits=_bits(self.eps),
        )

        def kd(src, ncommon, config):
            return ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, src),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                named_compile_time_args=list(named.items()),
                runtime_args=rt,
                common_runtime_args=[0] * ncommon,
                config=config,
            )

        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        fp32_cbs = [3, 4, 5] + ([0] if x_fp32 else []) + ([8, 9] if cs_fp32 else [])
        for i in fp32_cbs:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        vec = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
            ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
        )
        cc.unpack_to_dest_mode = vec(modes) if vec else modes
        kernels = [
            kd(
                "pf_qkv_reader.cpp",
                7,
                ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            kd(
                "pf_qkv_writer.cpp",
                4,
                ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            kd("pf_qkv_compute.cpp", 0, cc),
        ]
        f32, b16 = ttnn.float32, ttnn.bfloat16
        cbs = [
            _cb(crs, 0, 2 * hdt, f32 if x_fp32 else b16, x_tb),
            _cb(crs, 1, hdt, f32, FTB),
            _cb(crs, 2, 1, b16, BTB),
            _cb(crs, 3, 1, f32, FTB),
            _cb(crs, 4, 1, f32, FTB),
            _cb(crs, 5, hdt, f32, FTB),
            _cb(crs, 6, hdt, b16, BTB),
            _cb(crs, 7, hdt, b16, BTB),
            _cb(crs, 8, hdt, f32 if cs_fp32 else b16, cs_tb),
            _cb(crs, 9, hdt, f32 if cs_fp32 else b16, cs_tb),
            _cb(crs, 10, 2 * hdt, b16, BTB),
        ]
        self._progs[key] = (kernels, cbs)
        return self._progs[key]

    def _alloc(self, shape):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, ttnn.DRAM_MEMORY_CONFIG
        )

    def __call__(self, q, k, v, gq, gk, cos, sin, nq, nkv, hd):
        """q [1,1,M,nq*hd], k and v [1,1,M,nkv*hd] (v may be k: tied), gq/gk gamma_tile()s, cos/sin [1,1,M,hd]
        -> (q [1,nq,M,hd], k [1,nkv,M,hd], v [1,nkv,M,hd]), all bf16."""
        M = q.shape[-2]
        assert M % TILE == 0 and hd % (4 * TILE) == 0
        assert q.dtype == k.dtype == v.dtype and q.dtype in (ttnn.bfloat16, ttnn.float32)
        assert cos.dtype == sin.dtype and tuple(cos.shape)[-2:] == (M, hd)
        kernels, cbs = self._program(M // TILE, hd // TILE, nq, nkv, q.dtype == ttnn.float32, cos.dtype == ttnn.float32)
        qo = self._alloc((1, nq, M, hd))
        ko = self._alloc((1, nkv, M, hd))
        vo = self._alloc((1, nkv, M, hd))
        kernels[0].common_runtime_args = [
            q.buffer_address(),
            k.buffer_address(),
            v.buffer_address(),
            gq.buffer_address(),
            gk.buffer_address(),
            cos.buffer_address(),
            sin.buffer_address(),
        ]
        kernels[1].common_runtime_args = [qo.buffer_address(), ko.buffer_address(), vo.buffer_address(), M // TILE]
        pd = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
        io = [q, k] + ([] if v is k else [v]) + [gq, gk, cos, sin, qo, ko, vo]
        ttnn.generic_op(io, pd)
        return qo, ko, vo
