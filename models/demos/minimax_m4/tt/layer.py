# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill decoder layer on an SP8 x TP1 ring: M4 attention + M3's FFN modules (EP8 MoE / dense)."""

from __future__ import annotations

import os
from contextlib import contextmanager

import ttnn
from models.demos.minimax_m3.config import MeshConfig
from models.demos.minimax_m3.tt.ccl import CCLManager
from models.demos.minimax_m3.tt.dense_mlp import DenseMLP
from models.demos.minimax_m3.tt.mlp import MLP
from models.demos.minimax_m4.reference.m4ref import M4Config, SyntheticM4Weights

from .attention import M4PrefillAttention
from .weights import dense_state_dict, m3_hf_config, moe_state_dict


@contextmanager
def _no_moe_hybrid():
    """Keep every routed expert on unified_routed_expert_moe.

    M3's default hybrid sends experts with <= 128 tokens to moe_fused_swiglu, whose CBs need 2.10 MB of L1 at
    M4's emb 7168 x hidden 5120 (budget 1.46 MB on the 11x8 grid): TT_FATAL l1_need <= l1_budget. An explicit
    M3_MOE_HYBRID_THRESHOLD from the caller still wins.
    """
    prev = os.environ.get("M3_MOE_HYBRID_THRESHOLD")
    if prev is None:
        os.environ["M3_MOE_HYBRID_THRESHOLD"] = "0"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("M3_MOE_HYBRID_THRESHOLD", None)


def build_moe_ffn(
    mesh_device,
    cfg: M4Config,
    weights,
    layer: int,
    *,
    hf,
    ccl,
    mesh_config,
    seq_len_per_chip: int,
    expert_weight_dtype=ttnn.bfloat4_b,
    cache_path=None,
):
    """The MoE FFN of `layer` (M3's MLP). The ONE constructor of the tilized FFN weights: the layer and the device-free
    cache builder (tt/wcache_builder.py) both call it, so their cache files are the same."""
    layer_cache = None if cache_path is None else f"{cache_path}/layer{layer}"
    cache_only = False
    if os.environ.get("M4_WCACHE_CACHE_ONLY", "0") == "1" and layer_cache is not None:
        from .expert_bank import wcache_layer_complete

        cache_only = wcache_layer_complete(layer_cache)
    # Cache-only: M3's empty-state_dict load, every tilized FFN weight from the wcache (no router / shared /
    # routed-expert draws, no bank). Otherwise the full state_dict (as_tensor still hits the cache if present).
    sd = {} if cache_only else moe_state_dict(weights, layer, cfg)
    with _no_moe_hybrid():
        return MLP(
            mesh_device,
            hf,
            sd,
            ccl,
            mesh_config=mesh_config,
            expert_weight_dtype=expert_weight_dtype,
            use_ep_moe=True,
            ep_seq_len_per_chip=seq_len_per_chip,
            overlap_shared_expert=False,
            # bfp8 like decode (the checkpoint stores it FP8): deliberate change from the 12-13 bf16 runs
            shared_weight_dtype=ttnn.bfloat8_b,
            tensor_cache_path=layer_cache,
        )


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
            # Broadcast multiply after an unweighted rms_norm: a weighted rms_norm over H=7168 overflows L1 at 256 rows/chip.
            gamma.reshape(1, 1, 1, -1),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        hf = m3_hf_config(cfg)
        mesh_config = MeshConfig(tuple(mesh_device.shape), tp=1, tp_axis=1)
        ccl = CCLManager(mesh_device, num_links=num_links, topology=topology)
        if cfg.is_moe(layer):
            self.ffn = build_moe_ffn(
                mesh_device,
                cfg,
                weights,
                layer,
                hf=hf,
                ccl=ccl,
                mesh_config=mesh_config,
                seq_len_per_chip=seq_len_per_chip,
                expert_weight_dtype=expert_weight_dtype,
                cache_path=cache_path,
            )
        else:
            self.ffn = DenseMLP(
                mesh_device,
                hf,
                dense_state_dict(weights, layer),
                mesh_config,
                ccl_manager=ccl,
                weight_dtype=dense_weight_dtype,
                scatter_output=False,
            )

    def __call__(self, x, src, total_tokens: int):
        a = self.attn(x, src, total_tokens)
        h = a["pre_ffn"]
        n = ttnn.multiply(ttnn.rms_norm(h, epsilon=self.cfg.eps), self.ffn_gain)
        out = ttnn.add(self.ffn(n), h)
        a["out"] = out
        return a
