# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Wide-residual read + RMSNorm (attn_norm, ffn_norm, shortcut_norm, final_norm).

    x   = sum_s sigmoid(read_logit_s) stream_s      fp32 on the chip's [blk, H/TP] stream slices, then bf16
    x   = all_gather(x, cluster_axis=1)             [blk, H], the full row on every TP chip
    out = rms_norm(x) * w                           exact full-row norm, bf16 out

In: the residual [1, 1, blk, S x H/TP] bf16 (tt/layout.py). Out: [1, 1, blk, H] bf16, identical on the TP chips of an
SP row, so every column-parallel consumer reads it without another gather.
"""

from __future__ import annotations

import torch

import ttnn

from .settings import settings


def compute_config(mesh, fidelity: str, fp32_acc: bool):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=getattr(ttnn.MathFidelity, fidelity),
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_acc,
        packer_l1_acc=False,
    )


class TtWideRead:
    def __init__(self, mesh, read_logit: torch.Tensor, norm_w: torch.Tensor, eps: float, tp_axis: int = 1):
        self.mesh, self.eps, self.tp_axis = mesh, eps, tp_axis
        self.streams = read_logit.numel()
        self.H = norm_w.numel()
        self.slice = self.H // tuple(mesh.shape)[tp_axis]
        # load-time scalars: the read factors in fp32, as the reference applies them to its fp32 streams
        self.f = [float(v) for v in torch.sigmoid(read_logit.float())]
        # TILE gamma: a ROW_MAJOR one keeps rms_norm on its whole-row kernel, whose buffers overflow L1 at H = 5632
        # (layernorm_op_multi_core.cpp: large_tensor_kernel_allowed); TILE lets it stream the row in blocks
        self.w = ttnn.from_torch(
            norm_w.to(torch.bfloat16).reshape(1, 1, 1, self.H),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.cfg = compute_config(mesh, settings.get("NORM_FIDELITY"), settings.get("NORM_FP32_ACC"))

    def __call__(self, h: ttnn.Tensor) -> ttnn.Tensor:
        mc = ttnn.DRAM_MEMORY_CONFIG
        hf = ttnn.typecast(h, ttnn.float32, memory_config=mc)
        rows = hf.shape[2]
        x = None
        for s, f in enumerate(self.f):
            part = ttnn.slice(hf, [0, 0, 0, s * self.slice], [1, 1, rows, (s + 1) * self.slice], memory_config=mc)
            term = ttnn.multiply(part, f, memory_config=mc)
            ttnn.deallocate(part)
            if x is None:
                x = term
            else:
                nx = ttnn.add(x, term, memory_config=mc)
                ttnn.deallocate(x)
                ttnn.deallocate(term)
                x = nx
        ttnn.deallocate(hf)
        xb = ttnn.typecast(x, ttnn.bfloat16, memory_config=mc)
        ttnn.deallocate(x)
        full = ttnn.all_gather(xb, dim=3, cluster_axis=self.tp_axis, memory_config=mc)
        ttnn.deallocate(xb)
        out = ttnn.rms_norm(full, weight=self.w, epsilon=self.eps, memory_config=mc, compute_kernel_config=self.cfg)
        ttnn.deallocate(full)
        return out
