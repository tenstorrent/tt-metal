# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import ttnn
from models.demos.common.prefill.adapter import KvCaches

if TYPE_CHECKING:
    from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KdaStates
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache


@dataclass
class MlaKvCaches(KvCaches):
    """DeepSeek-family prefill caches owned by the common prefill engine.

    ``kvpe`` is the primary MLA cache with explicit physical encoding. ``index`` is the optional DSA
    indexer cache used by GLM variants.
    """

    kvpe: MlaKvCache
    index: Optional[ttnn.Tensor] = None

    @classmethod
    def allocate(
        cls, *, cache_format, hf_config, num_kvpe_cache_layers, num_index_layers=0, index_dtype=ttnn.bfloat8_b, **split
    ):
        """Allocate both token caches with one physical split. Only full indexer layers own index rows."""
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache, init_mla_kv_cache

        kvpe = index = None
        if num_kvpe_cache_layers:
            kvpe = init_mla_kv_cache(
                cache_format=cache_format, hf_config=hf_config, num_kvpe_cache_layers=num_kvpe_cache_layers, **split
            )
        if num_index_layers:
            index = init_kvpe_cache(
                kvpe_cache_head_dim=hf_config.index_head_dim,
                dtype=index_dtype,
                num_kvpe_cache_layers=num_index_layers,
                **split,
            )
        return cls(kvpe=kvpe, index=index)


def kv_cache_slots(num_users: int, *, forward_chunks: int = 1, use_trace: bool = False) -> int:
    """KV-cache user slots a runtime addresses: ``num_users``, plus one scratch slot (index ``num_users``, the last)
    for a TRACED packed forward, whose warm passes and captures (and MTP layer) run chunk positions with empty
    metadata, into the scratch slot; a model whose packed forward cannot skip empty positions also replays them
    there. The scratch slot is
    past every real one, so the engine and migration keep addressing slots [0, num_users) unchanged
    and never see it: it is never acked or published in the KV chunk table. TtPrefillRuntimeConfig.cache_num_users
    and the adapters' allocate_kv_cache both size the caches with this."""
    return num_users + (1 if forward_chunks > 1 and use_trace else 0)


@dataclass
class HybridKvCaches(MlaKvCaches):
    """Token caches for the attention layers and one set of recurrent slabs for the linear layers.

    ``kda_states`` is migration stage 1 (recurrent) and 2 (convolution) next to kvpe at 0, or 2 and 3 after
    K3.1's index cache at 1. It is None
    only on a rank that holds no KDA layer. The runtime hands it to the model at ``compile()``; the
    engine owns it like every other cache here.
    """

    kda_states: Optional[KdaStates] = None

    # Track only real users' logical extents for post-drain validation.
    live_prefixes: dict[int, int] = field(default_factory=dict, init=False, repr=False, compare=False)


# Existing Kimi callers construct the same object directly.
KimiK3KvCaches = HybridKvCaches
