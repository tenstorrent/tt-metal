# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""GLM-5.3 prefill on Wormhole Galaxies: GLM53Adapter with TtMoe instead of the (Blackhole-only) MoE block, a bf16
KVPE cache instead of scaled fp8, and eager one-chunk forwards. The checkpoint is the Hugging Face cache's unless
PREFILL_HF_MODEL or GLM53_HF_MODEL names another."""

from __future__ import annotations

import os
from pathlib import Path

from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53WormholeConfig
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter


class GLM53WormholeAdapter(GLM53Adapter):
    name = "glm_5_3_wh"
    model_config = GLM53WormholeConfig
    ttnn_cache_default = str(Path.home() / ".cache/glm53_prefill_ttnn")
    moe_impl = "ttmoe"
    d2d_relay_default = False
    supports_packed_forward = False
    supports_packed_forward_trace = False
    supports_packed_forward_d2h_acks = False
    supports_packed_forward_indexer_indices = False
    supports_packed_forward_mtp = False

    @property
    def hf_model_path(self) -> str:
        from models.experimental.glm53.reference.checkpoint import default_snapshot_dir

        named = os.environ.get("PREFILL_HF_MODEL") or os.environ.get(self.env_var)
        return named or str(default_snapshot_dir())

    @property
    def default_sparse_kv_cache_format(self):
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

        return MlaKvCacheFormat.BF16_RM
