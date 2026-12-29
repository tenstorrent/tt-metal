# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 damp gate on device (A1): x_k = x_{k-1} + beta * (h_k - x_{k-1}),
beta = sigmoid(RMSNorm(x_{k-1}; gain, eps) @ W^T + b), one beta per token (W [1, hidden]).

Reference: ``reference.glm_5_4.ops.damp_gate_reference``. The gate reads the pass input x_{k-1} (A1c) and has a bias
(A1d). Activations are [1, 1, S_local, H/TP], SP-sharded rows and TP-sharded hidden, as between blocks.

Each TP chip multiplies its own channels by its own rows of W^T, and only those partial sums, one value per token, are
gathered and added. They stay fp32, because the chips' sums can cancel.
"""

import torch

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm

GATE_COMPUTE_CONFIG = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)


class TtDampGate(LightweightModule):
    """One loop pass's damp gate. ``weights``: ``{"norm_weight" [H], "proj_weight" [1, H], "proj_bias" [1]}``
    (``synthetic_gates`` form)."""

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        weights: dict,
        *,
        eps: float,
        tp_axis: int,
        num_links: int,
        topology,
    ):
        super().__init__()
        norm_weight, proj_weight, proj_bias = (weights[k] for k in ("norm_weight", "proj_weight", "proj_bias"))
        hidden = norm_weight.shape[0]
        if norm_weight.dim() != 1 or proj_weight.shape != (1, hidden) or proj_bias.shape != (1,):
            raise ValueError(
                f"gate weights must be norm [{hidden}], proj [1, {hidden}] and bias [1], got "
                f"{tuple(norm_weight.shape)}, {tuple(proj_weight.shape)} and {tuple(proj_bias.shape)}"
            )
        self.tp_axis = tp_axis
        self.tp = mesh_device.shape[tp_axis]
        self.tt_ccl = get_tt_ccl(mesh_device)
        # The norm runs on the TP-sharded input, as the blocks' norms do (a full-width rms_norm does not fit L1).
        self.norm = TtDistributedRmsNorm(
            mesh_device=mesh_device,
            emb_dim=hidden,
            epsilon=eps,
            torch_weight=norm_weight.to(torch.bfloat16),
            cluster_axis=tp_axis,
            num_links=num_links,
            topology=topology,
            use_fused=True,
        )
        # Chip t owns rows [t*H/TP, (t+1)*H/TP). Zeros fill the tile, so the gather of partial sums is tile-aligned.
        self.proj_weight_t = ttnn.from_torch(
            torch.nn.functional.pad(proj_weight.to(torch.bfloat16).reshape(1, 1, hidden, 1), (0, ttnn.TILE_SIZE - 1)),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mesh_shard_dims(-2, tp_axis)
            ),
        )
        self.proj_bias = ttnn.from_torch(
            proj_bias.float().reshape(1, 1, 1, 1),
            device=mesh_device,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    def forward(self, x_prev: ttnn.Tensor, h: ttnn.Tensor) -> ttnn.Tensor:
        """x_k [1, 1, S_local, H/TP] bf16 from the pass input ``x_prev`` and the pass output ``h`` (same shape)."""
        partial = ttnn.matmul(
            self.norm(x_prev),
            self.proj_weight_t,
            dtype=ttnn.float32,
            compute_kernel_config=GATE_COMPUTE_CONFIG,
            core_grid=ttnn.CoreGrid(y=10, x=2),  # one core per tile row of a 640-token chunk
        )
        if self.tp > 1:
            partial = self.tt_ccl.high_bw_all_gather_borrowed(
                partial, name="damp_gate", dim=3, cluster_axis=self.tp_axis
            )
        logits = ttnn.sum(partial, dim=-1, keepdim=True, compute_kernel_config=GATE_COMPUTE_CONFIG)
        beta = ttnn.add(logits, self.proj_bias, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)])
        return ttnn.lerp(x_prev, h, beta, memory_config=ttnn.DRAM_MEMORY_CONFIG)
