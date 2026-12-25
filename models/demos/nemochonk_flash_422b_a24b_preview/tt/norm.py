# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Wide-residual read + RMSNorm (attn_norm, ffn_norm, shortcut_norm, final_norm).

Each device mixes three residual slices in FP32 and emits BF16. With
sharded=True all block inputs stay TP-sharded, exchanging RMS statistics
on the ring. Full-row consumers use an all-gather and local RMSNorm.
"""

from __future__ import annotations

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.utils import l1_if_fits
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm

from .stage import CHUNK
from .wide import WideMix


def compute_config(mesh):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def mix_memory_config(rows, local_width):
    # Each BF16 mixture uses a 640x1408 slice in L1 until its distributed
    # RMS kernel consumes it. Paired reads need two. Packed F4 stays in DRAM.
    return l1_if_fits((rows, local_width), 2, 2 << 20)


class TtWideRead:
    def __init__(
        self, mesh, read_logit: torch.Tensor, norm_w: torch.Tensor, eps: float, tp_axis: int = 1, *, sharded=False
    ):
        self.mesh, self.eps, self.tp_axis = mesh, eps, tp_axis
        self.H = norm_w.numel()
        # load-time scalars: round factors to the input stream dtype before the FP32 mixture
        coefficients = torch.sigmoid(read_logit.float())
        self.mix = WideMix(mesh, coefficients.bfloat16().tolist())
        self.fp32_mix = WideMix(mesh, coefficients.tolist())
        self.distributed = None
        if sharded:
            # All four decoder block families consume TP slices. Keep the local
            # mixture and exchange only the RMS statistics on the ring.
            self.distributed = TtDistributedRmsNorm(
                mesh,
                emb_dim=self.H,
                epsilon=eps,
                torch_weight=norm_w,
                cluster_axis=tp_axis,
                num_links=2,
                topology=ttnn.Topology.Ring,
                use_fused=True,
            )
            # As in Kimi / GLM MLA, reserve the persistent semaphore pair
            # before temporary L1 tensors can fragment space for the GDP relay.
            norm = self.distributed
            norm.tt_ccl.preallocate_fused_rmsnorm_resources(
                [1, 1, CHUNK // mesh.shape[1 - tp_axis], self.H // mesh.shape[tp_axis]],
                ttnn.bfloat16,
                norm.fused_weight,
                tp_axis,
                norm.num_links,
            )
            return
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
        self.cfg = compute_config(mesh)

    def _normalize_shard(self, xb):
        out = self.distributed(xb)
        ttnn.deallocate(xb)
        return out

    def read_with_shortcut(self, h: ttnn.Tensor, shortcut):
        """Read a single TP shard once, then apply each reader's own distributed RMSNorm."""
        if (
            self.distributed is None
            or shortcut.distributed is None
            or self.H != shortcut.H
            or self.tp_axis != shortcut.tp_axis
        ):
            raise ValueError("Expected matching TP-sharded attention and MoE shortcut readers")
        read = self.fp32_mix if h.dtype == ttnn.float32 else self.mix
        second = shortcut.fp32_mix if h.dtype == ttnn.float32 else shortcut.mix
        xb, sc = read(h, read_memory_config=mix_memory_config(h.shape[2], h.shape[3] // 3), shortcut=second)
        return self._normalize_shard(xb), shortcut._normalize_shard(sc)

    def __call__(self, h: ttnn.Tensor) -> ttnn.Tensor:
        mc = ttnn.DRAM_MEMORY_CONFIG
        mix = self.fp32_mix if h.dtype == ttnn.float32 else self.mix
        if self.distributed is not None:
            xb = mix(h, read_memory_config=mix_memory_config(h.shape[2], h.shape[3] // 3))
            return self._normalize_shard(xb)
        xb = mix(h)
        full = ttnn.all_gather(xb, dim=3, cluster_axis=self.tp_axis, memory_config=mc)
        ttnn.deallocate(xb)
        out = ttnn.rms_norm(full, weight=self.w, epsilon=self.eps, memory_config=mc, compute_kernel_config=self.cfg)
        ttnn.deallocate(full)
        return out
