# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Adapt K3.1's full-mesh indexer to Flash's direct queries and eight heads."""

from types import SimpleNamespace

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl

from .model_config import FlashConfig
from .norm import compute_config
from .stage import CHUNK

# Use the same score and transfer policy as full K3.1 layers. The
# Flash crossover is measured with scaled FP8 KV on a 4x4 line × ring.
TWO_LEVEL_FROM = FlashConfig.TWO_LEVEL_FROM
# Top-k switches on the populated length. The dispatch capture switches
# on the chunk start, one full chunk earlier on that same forward.
SPARSE_DISPATCH_FROM = TWO_LEVEL_FROM - CHUNK
FABRIC_LINKS = 2


class FlashIndexer(TtIndexer):
    _sequence_sharded_keys = True
    WEIGHT_DTYPES = {**TtIndexer.WEIGHT_DTYPES, "indexer.wq_b": ttnn.bfloat16, "indexer.wk": ttnn.bfloat16}

    def _chain_stem(self, *args, **kwargs):
        # The TP gate matmul produces a full tile. Keep the eight logical
        # columns so ring_indexer_score_dsa scores only the learned heads.
        q, gates = super()._chain_stem(*args, **kwargs)
        return q, gates[..., : self.index_args.index_n_heads]

    def score(self, *args, two_level_from=TWO_LEVEL_FROM, **kwargs):
        # The regular top-k and the two-level search return identical scores.
        # Equal-score keys at the cutoff can be exchanged, as in ttMLA.
        return super().score(*args, two_level_from=two_level_from, **kwargs)

    @classmethod
    def from_layer(cls, mesh, cfg, w, *, layer_idx, first_layer_idx, layer_num, seq_len, slots=1):
        if (cfg["index_n_heads"], cfg["index_head_dim"]) != (8, 128):
            raise ValueError("Expected eight Flash index heads of width 128")
        data = {k.removeprefix("attention."): v for k, v in w.items() if k.startswith("attention.indexer.")}
        data["indexer.k_norm_bias.weight"] = data.pop("indexer.k_norm.bias")
        host = cls.extract_host_weights(data)
        host["indexer.weights_proj"] = torch.nn.functional.pad(host["indexer.weights_proj"], (0, 0, 0, 24))
        config = SimpleNamespace(
            **{
                **cfg,
                "index_fused_query_norm": True,
                "index_rope_interleave": False,
                "index_rope_dim": 0,
                "index_hadamard": False,
                "index_k_norm_eps": cfg["indexer_norm_eps"],
                "q_lora_rank": None,
            }
        )
        hi = compute_config(mesh)
        return cls(
            host,
            config=config,
            mesh_device=mesh,
            sp_axis=0,
            tp_axis=1,
            default_compute_kernel_config=hi,
            hifi4_fp32_compute_kernel_config=hi,
            weight_cache_path=None,
            layer_idx=layer_idx,
            tt_ccl=get_tt_ccl(mesh),
            ccl_num_links=FABRIC_LINKS,
            sp_ccl_topology=ttnn.Topology.Linear,
            tp_ccl_topology=ttnn.Topology.Ring,
            seq_len=seq_len,
            active_seq_len=2560,
            slot_num=slots,
            layer_num=layer_num,
            first_layer_idx=first_layer_idx,
            output_tp_sequence_sharded=True,
        )
