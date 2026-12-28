# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash three-stream residuals. Each invocation makes one pass over the local TP slice."""

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm

from .stage import CHUNK


class WideMix:
    """Mix the BF16 streams with FP32 accumulation and round once to BF16."""

    def __init__(self, mesh, factors, update_factors=None):
        self.mesh = mesh
        self.write = update_factors is not None
        if len(factors) != 3 or (self.write and len(update_factors) != 3):
            raise ValueError("Flash requires three residual streams")
        self.coefficients = factors
        self.update_factors = update_factors

    @classmethod
    def writer(cls, mesh, write_logit, retention_logit, max_forget):
        write = 2.0 * torch.sigmoid(write_logit.float())
        retention = 1.0 - max_forget * torch.sigmoid(-retention_logit.float())
        return cls(mesh, retention.tolist(), write.tolist())

    def __call__(self, h, u=None, *, shortcut=None, keep_in_l1=False, read_after=None):
        if shortcut is not None and (self.write or shortcut.write or shortcut.mesh is not self.mesh):
            raise ValueError("A shared stream read needs two readers on the same mesh")
        if (u is not None) != self.write:
            raise ValueError("The residual writer requires one update")
        outputs = ttnn.experimental.residual_mix(
            h,
            self.coefficients,
            second_coefficients=shortcut.coefficients if shortcut else self.update_factors,
            update=u,
            read_coefficients=read_after.coefficients if read_after else None,
            memory_config=ttnn.L1_MEMORY_CONFIG if keep_in_l1 or not self.write else ttnn.DRAM_MEMORY_CONFIG,
        )
        return outputs[0] if len(outputs) == 1 else tuple(outputs)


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

    def update_and_read(self, writer, h, update):
        """Read the rounded streams in the writer, before the residual goes back to DRAM."""
        streams, mixture = writer(h, update, read_after=self.mix)
        return streams, self._normalize_shard(mixture)

    def read_with_shortcut(self, h: ttnn.Tensor, shortcut):
        """Read a single TP shard once, then apply each reader's own distributed RMSNorm."""
        xb, sc = self.mix(h, shortcut=shortcut.mix)
        return self._normalize_shard(xb), shortcut._normalize_shard(sc)

    def __call__(self, h: ttnn.Tensor) -> ttnn.Tensor:
        return self._normalize_shard(self.mix(h))
