# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo decoder layer: sandwich norms around both branches and a learned residual gate after each.

HF computes ``s * (post_norm(branch) ) + c * residual`` with ``s = sigmoid(w)`` and
``c = sqrt(1 + s) * exp(-softplus(w) / 2)`` (so ``s^2 + c^2 = 1``) per hidden channel. Here ``s`` is folded
into the post-norm gamma once at load and ``c * residual`` is the norm's epilogue, so each gate is one launch.
The residual stream stays bf16 on device (HF keeps it fp32) and TP-sharded on hidden: the norms and gates run on each
chip's hidden slice, and only the normed inputs of attention and the FFN are all-gathered to the full hidden
(attention's inside its QKV matmul).
"""

import torch
import torch.nn.functional as F

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.rope import ChunkMetadata
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController
from models.demos.gpt_oss_d_p.utils.general_utils import get_cache_file_name

from .attention import ErgoAttention
from .mlp import ReluSquaredMLP
from .moe import ErgoMoE
from .norm import load_tp_row, tp_rms_norm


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
        trace_controller: SubDeviceTraceController,
        expert_dtype=ttnn.bfloat4_b,
        expert_labels=None,
        labels_row=0,
        label_slices=1,
        spare_slots=0,
    ):
        self.config = config
        self.layer_idx = layer_idx
        self.ccl = ccl_manager
        self.mesh_config = mesh_config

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
            norms["attention_residual"] = residual_attn
            norms["ffn_residual"] = residual_ffn
            norms = {k: v.float().reshape(1, 1, 1, -1) for k, v in norms.items()}

        def load(name):
            return load_tp_row(norms.get(name), mesh_device, mesh_config, get_cache_file_name(cache_path, name))

        self.attention_norm = load("attention_norm")
        self.post_attention_norm = load("post_attention_norm")
        self.ffn_norm = load("ffn_norm")
        self.post_ffn_norm = load("post_ffn_norm")
        self.attention_residual = load("attention_residual")
        self.ffn_residual = load("ffn_residual")

        self.attention = ErgoAttention(
            mesh_device,
            config,
            state_dict,
            layer_idx,
            ccl_manager,
            mesh_config,
            seq_len_per_chip,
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
                trace_controller,
                expert_dtype=expert_dtype,
                expert_labels=expert_labels,
                labels_row=labels_row,
                label_slices=label_slices,
                spare_slots=spare_slots,
            )
        self.norm_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )

    def _norm(self, x, weight, gate):
        return tp_rms_norm(
            x, weight, self.mesh_config, self.ccl, self.config.rms_norm_eps, self.norm_compute, gate=gate
        )

    def _gathered_norm(self, x, weight):
        """The norm of ``x`` with its full hidden on every chip: the input of the FFN."""
        normed = self._norm(x, weight, gate=False)
        full = self.mesh_config.allgather(normed, self.ccl, axis=self.mesh_config.tp_axis, dim=3)
        normed.deallocate(True)
        return full

    def _gate(self, branch, post_norm, residual_scale, residual):
        """``post_norm(branch) + c * residual``, one norm launch; ``post_norm`` carries the branch gate in its gamma."""
        out = tp_rms_norm(
            branch,
            post_norm,
            self.mesh_config,
            self.ccl,
            self.config.rms_norm_eps,
            self.norm_compute,
            gate=True,
            residual=residual,
            residual_scale=residual_scale,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        branch.deallocate(True)
        return out

    def attend(
        self,
        x,
        rope_mats,
        transformation_mat,
        kv_cache,
        metadata: ChunkMetadata,
        cache_layer: int,
        slot_start: tuple[int, int],
    ) -> ttnn.Tensor:
        """The attention half of one chunk [1, 1, chunk/SP, hidden/TP]: writes its K/V, returns the gated residual."""
        h = self._norm(x, self.attention_norm, gate=False)
        attn = self.attention(h, rope_mats, transformation_mat, kv_cache, metadata, cache_layer, slot_start)
        h.deallocate(True)
        return self._gate(attn, self.post_attention_norm, self.attention_residual, x)

    def feed_forward(self, x_attn, metadata: ChunkMetadata | None, ffn=None) -> ttnn.Tensor:
        """The FFN half on ``x_attn``'s rows, through ``ffn`` (a MoE of ``ErgoMoE.with_rows``) or this layer's FFN."""
        h = self._gathered_norm(x_attn, self.ffn_norm)
        if self.config.is_dense(self.layer_idx):
            out = self.ffn(h)
        else:
            out = (ffn or self.ffn)(h, metadata)
        h.deallocate(True)
        return self._gate(out, self.post_ffn_norm, self.ffn_residual, x_attn)

    def __call__(
        self,
        x,
        rope_mats,
        transformation_mat,
        kv_cache,
        metadata: ChunkMetadata,
        cache_layer: int,
        slot_start: tuple[int, int],
    ) -> ttnn.Tensor:
        """One SP chunk of the TP-sharded residual stream [1, 1, chunk/SP, hidden/TP] -> the layer output."""
        x_attn = self.attend(x, rope_mats, transformation_mat, kv_cache, metadata, cache_layer, slot_start)
        out = self.feed_forward(x_attn, metadata)
        x_attn.deallocate(True)
        return out
