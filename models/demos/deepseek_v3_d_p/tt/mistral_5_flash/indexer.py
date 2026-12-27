# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Adapt K3.1's full-mesh indexer to Flash's direct queries and eight heads."""

from types import SimpleNamespace

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl

from .model_config import FlashConfig
from .projections import compute_config
from .stage import CHUNK

TWO_LEVEL_FROM = FlashConfig.TWO_LEVEL_FROM
# Top-k switches on the populated length. The dispatch capture switches
# on the chunk start, one full chunk earlier on that same forward.
SPARSE_DISPATCH_FROM = TWO_LEVEL_FROM - CHUNK
FABRIC_LINKS = 2


class FlashIndexer(TtIndexer):
    _sequence_sharded_keys = True
    WEIGHT_DTYPES = {**TtIndexer.WEIGHT_DTYPES, "indexer.wq_b": ttnn.bfloat16, "indexer.wk": ttnn.bfloat16}

    @classmethod
    def from_layer(cls, mesh, cfg, w, layer_idx, stage):
        data = {k.removeprefix("attention."): v for k, v in w.items() if k.startswith("attention.indexer.")}
        data["indexer.k_norm_bias.weight"] = data.pop("indexer.k_norm.bias")
        config = SimpleNamespace(**cfg)
        config.index_fused_query_norm = True
        config.index_rope_interleave = config.index_hadamard = False
        config.index_rope_dim = 0
        config.index_k_norm_eps = cfg["indexer_norm_eps"]
        config.q_lora_rank = None
        hi = compute_config(mesh)
        return cls(
            cls.extract_host_weights(data),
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
            seq_len=stage.layout.padded_extent,
            active_seq_len=CHUNK,
            slot_num=stage.token_slots(),
            layer_num=len(stage.layout.layers),
            first_layer_idx=stage.layout.layers[0],
            output_tp_sequence_sharded=True,
        )
