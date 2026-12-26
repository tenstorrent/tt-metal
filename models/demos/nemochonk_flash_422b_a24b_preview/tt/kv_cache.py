# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""F1/F4 allocation on one Galaxy half. Owner and page rules live in KvLayout."""

from dataclasses import dataclass, field
from functools import cached_property
from types import SimpleNamespace

import ttnn
from models.demos.common.prefill.adapter import KvCaches
from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KdaStates
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    MlaKvCache,
    MlaKvCacheFormat,
    MlaKvCacheGeometry,
    init_kvpe_cache,
    init_mla_kv_cache,
)

from .stage import CHUNK, FlashStage

KV_FORMAT = MlaKvCacheFormat.SCALED_FP8
KV_GEOMETRY = MlaKvCacheGeometry(latent_dim=512, rope_dim=64)


@dataclass
class AttentionCache:
    kvpe: MlaKvCache
    index_key: ttnn.Tensor

    @classmethod
    def allocate(cls, mesh, *, extent, layers, slots):
        if tuple(mesh.shape) != (4, 4) or extent % CHUNK or min(layers, slots, extent) <= 0:
            raise ValueError("Expected whole 4x4 Flash cache stripes")
        split = dict(
            mesh_device=mesh,
            seq_len=extent,
            mesh_shape=list(mesh.shape),
            sp_axis=0,
            tp_axis=1,
            num_kvpe_cache_layers=layers,
            num_users=slots,
            bank_aligned=extent % (8 * CHUNK) == 0,
        )
        geometry = SimpleNamespace(kv_lora_rank=KV_GEOMETRY.latent_dim, qk_rope_head_dim=KV_GEOMETRY.rope_dim)
        return cls(
            init_mla_kv_cache(cache_format=KV_FORMAT, hf_config=geometry, **split),
            init_kvpe_cache(kvpe_cache_head_dim=128, dtype=ttnn.bfloat8_b, **split),
        )


@dataclass
class StageState(KvCaches):
    dsa: AttentionCache
    kda: KdaStates
    # Share the runtime's logical ends with the post-drain migration check.
    live_prefixes: dict[int, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def allocate(cls, mesh, stage: FlashStage):
        layout = stage.layout
        dsa = AttentionCache.allocate(
            mesh, extent=layout.padded_extent, layers=len(layout.dsa), slots=stage.token_slots()
        )
        kda = KdaStates.allocate(mesh, layout.geo, layer_ids=tuple(layout.gdp), num_slots=layout.slots)
        return cls(dsa, kda)

    @cached_property
    def gdp(self):
        from .gdp_state import GdpSlabs

        return GdpSlabs(self.kda)
