# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Mix the three TP-local streams and exchange only RMS statistics on the ring."""

import torch

import ttnn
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


def reader_mix(mesh, read_logit):
    # Round the factors once before accumulating each mixture in FP32.
    return WideMix(mesh, torch.sigmoid(read_logit.float()).bfloat16().tolist())


class TtWideRead:
    def __init__(self, mesh, read_logit, norm_w, eps, *, row_capacity=None):
        self.mix = reader_mix(mesh, read_logit)
        width = norm_w.numel()
        self.distributed = TtDistributedRmsNorm(
            mesh,
            emb_dim=width,
            epsilon=eps,
            torch_weight=norm_w,
            cluster_axis=1,
            num_links=2,
            topology=ttnn.Topology.Ring,
            use_fused=True,
            row_capacity=row_capacity,
        )
        # As in Kimi / GLM MLA, reserve the persistent semaphore pair
        # before temporary L1 tensors can fragment space for the GDP relay.
        norm = self.distributed
        norm.tt_ccl.preallocate_fused_rmsnorm_resources(
            [1, 1, row_capacity or CHUNK // mesh.shape[0], width // mesh.shape[1]],
            ttnn.bfloat16,
            norm.fused_weight,
            1,
            norm.num_links,
            row_capacity=row_capacity,
        )

    def _normalize_shard(self, xb):
        out = self.distributed(xb)
        ttnn.deallocate(xb)
        return out

    def read_with_shortcut(self, h: ttnn.Tensor, shortcut):
        """Read a single TP shard once, then apply each reader's own distributed RMSNorm."""
        xb, sc = self.mix(h, shortcut=shortcut.mix)
        return self._normalize_shard(xb), shortcut._normalize_shard(sc)

    def __call__(self, h: ttnn.Tensor) -> ttnn.Tensor:
        xb = self.mix(h)
        return self._normalize_shard(xb)
