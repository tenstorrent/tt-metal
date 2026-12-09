# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill decoder layer on an SP8 x TP1 ring: M4 attention + M3's FFN modules (EP8 MoE / dense)."""

from __future__ import annotations

import ttnn
from m4ref import M4Config, SyntheticM4Weights
from models.demos.minimax_m3.config import MeshConfig
from models.demos.minimax_m3.tt.ccl import CCLManager
from models.demos.minimax_m3.tt.dense_mlp import DenseMLP
from models.demos.minimax_m3.tt.mlp import MLP

from .attention import M4PrefillAttention
from .weights import dense_state_dict, m3_hf_config, moe_state_dict


class M4PrefillLayer:
    def __init__(
        self,
        mesh_device,
        cfg: M4Config,
        weights: SyntheticM4Weights,
        layer: int,
        *,
        seq_len_per_chip: int,
        num_links: int = 1,
        topology=ttnn.Topology.Ring,
        attn_weight_dtype=ttnn.bfloat8_b,
        expert_weight_dtype=ttnn.bfloat4_b,
        dense_weight_dtype=ttnn.bfloat8_b,
        cache_path=None,
    ):
        self.mesh, self.cfg, self.layer = mesh_device, cfg, layer
        self.attn = M4PrefillAttention(
            mesh_device, cfg, weights, layer, weight_dtype=attn_weight_dtype, topology=topology, num_links=num_links
        )
        gamma = weights.ffn_gamma(layer)
        self.ffn_gain = ttnn.from_torch(
            gamma.reshape(1, 1, -1, 32), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        hf = m3_hf_config(cfg)
        mesh_config = MeshConfig(tuple(mesh_device.shape), tp=1, tp_axis=1)
        ccl = CCLManager(mesh_device, num_links=num_links, topology=topology)
        if cfg.is_moe(layer):
            self.ffn = MLP(
                mesh_device, hf, moe_state_dict(weights, layer, cfg), ccl,
                mesh_config=mesh_config, expert_weight_dtype=expert_weight_dtype, use_ep_moe=True,
                ep_seq_len_per_chip=seq_len_per_chip, overlap_shared_expert=False,
                tensor_cache_path=None if cache_path is None else f"{cache_path}/layer{layer}",
            )
        else:
            self.ffn = DenseMLP(
                mesh_device, hf, dense_state_dict(weights, layer), mesh_config, ccl_manager=ccl,
                weight_dtype=dense_weight_dtype, scatter_output=False,
            )

    def __call__(self, x, src, total_tokens: int):
        a = self.attn(x, src, total_tokens)
        h = a["pre_ffn"]
        n = ttnn.rms_norm(h, weight=self.ffn_gain, epsilon=self.cfg.eps)
        out = ttnn.add(self.ffn(n), h)
        a["out"] = out
        return a
