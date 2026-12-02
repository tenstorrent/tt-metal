# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo decoder layer: sandwich norms around both branches and a learned residual gate after each.

HF computes ``s * (post_norm(branch) ) + c * residual`` with ``s = sigmoid(w)`` and
``c = sqrt(1 + s) * exp(-softplus(w) / 2)`` (so ``s^2 + c^2 = 1``) per hidden channel. Here ``s`` is folded
into the post-norm gamma once at load, so each gate is one RMSNorm, one channel multiply and one add. The
residual stream stays bf16 on device (HF keeps it fp32).
"""

import torch
import torch.nn.functional as F

import ttnn
from models.demos.gpt_oss_d_p.utils.general_utils import get_cache_file_name

from .attention import ErgoAttention
from .mlp import ReluSquaredMLP
from .moe import ErgoMoE


def residual_gate(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Branch gate ``s`` and residual gate ``c`` of one residual gate weight, in fp64."""
    w = weight.double()
    branch = torch.sigmoid(w)
    return branch, torch.sqrt(1.0 + branch) * torch.exp(-0.5 * F.softplus(w))


class ErgoDecoderLayer:
    def __init__(
        self,
        mesh_device,
        config,
        state_dict,
        layer_idx,
        ccl_manager,
        mesh_config,
        seq_len_per_chip,
        cache_path,
        expert_dtype=ttnn.bfloat4_b,
    ):
        self.config = config
        self.layer_idx = layer_idx
        replicate = ttnn.ReplicateTensorToMesh(mesh_device)

        norms = {}
        if state_dict:
            branch_attn, residual_attn = residual_gate(state_dict["post_attention_residual.scale"])
            branch_ffn, residual_ffn = residual_gate(state_dict["post_ffn_residual.scale"])
            norms = {
                "attention_norm": state_dict["attention_norm.weight"].double(),
                "post_attention_norm": state_dict["post_attention_norm.weight"].double() * branch_attn,
                "ffn_norm": state_dict["ffn_norm.weight"].double(),
                "post_ffn_norm": state_dict["post_ffn_norm.weight"].double() * branch_ffn,
            }
            norms = {k: v.float().reshape(1, 1, -1, ttnn.TILE_SIZE) for k, v in norms.items()}
            norms["attention_residual"] = residual_attn.float().reshape(1, 1, 1, -1)
            norms["ffn_residual"] = residual_ffn.float().reshape(1, 1, 1, -1)

        def load(name, layout):
            return ttnn.as_tensor(
                norms.get(name),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=layout,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate,
                cache_file_name=get_cache_file_name(cache_path, name),
            )

        self.attention_norm = load("attention_norm", ttnn.ROW_MAJOR_LAYOUT)
        self.post_attention_norm = load("post_attention_norm", ttnn.ROW_MAJOR_LAYOUT)
        self.ffn_norm = load("ffn_norm", ttnn.ROW_MAJOR_LAYOUT)
        self.post_ffn_norm = load("post_ffn_norm", ttnn.ROW_MAJOR_LAYOUT)
        self.attention_residual = load("attention_residual", ttnn.TILE_LAYOUT)
        self.ffn_residual = load("ffn_residual", ttnn.TILE_LAYOUT)

        self.attention = ErgoAttention(
            mesh_device,
            config,
            state_dict,
            layer_idx,
            ccl_manager,
            mesh_config,
            get_cache_file_name(cache_path, "attn"),
        )
        if config.is_dense(layer_idx):
            up = down = None
            if state_dict:
                up = state_dict["feed_forward.up.weight"].T.contiguous()
                down = state_dict["feed_forward.down.weight"].T.contiguous()
            self.ffn = ReluSquaredMLP(
                mesh_device, up, down, ccl_manager, mesh_config, get_cache_file_name(cache_path, "dense")
            )
        else:
            self.ffn = ErgoMoE(
                mesh_device,
                config,
                state_dict,
                ccl_manager,
                mesh_config,
                seq_len_per_chip,
                get_cache_file_name(cache_path, "moe"),
                expert_dtype=expert_dtype,
            )
        self.norm_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
        )

    def _norm(self, x, weight):
        return ttnn.rms_norm(
            x, weight=weight, epsilon=self.config.rms_norm_eps, compute_kernel_config=self.norm_compute
        )

    def _gate(self, branch, post_norm, residual_scale, residual):
        """``post_norm(branch) + c * residual``; ``post_norm`` carries the branch gate in its gamma."""
        normed = self._norm(branch, post_norm)
        branch.deallocate(True)
        scaled = ttnn.multiply(residual, residual_scale)
        out = ttnn.add(normed, scaled)
        normed.deallocate(True)
        scaled.deallocate(True)
        return out

    def __call__(self, x, rope_mats, transformation_mat, kv_cache, slot, cache_layer, actual_start, actual_end):
        """One SP chunk of the residual stream [1, 1, chunk/SP, hidden] -> the layer output."""
        h = self._norm(x, self.attention_norm)
        attn = self.attention(h, rope_mats, transformation_mat, kv_cache, slot, cache_layer, actual_start)
        h.deallocate(True)
        x_attn = self._gate(attn, self.post_attention_norm, self.attention_residual, x)
        h = self._norm(x_attn, self.ffn_norm)
        if self.config.is_dense(self.layer_idx):
            ffn = self.ffn(h)
        else:
            ffn = self.ffn(h, actual_start, actual_end - actual_start)
        h.deallocate(True)
        out = self._gate(ffn, self.post_ffn_norm, self.ffn_residual, x_attn)
        x_attn.deallocate(True)
        return out
