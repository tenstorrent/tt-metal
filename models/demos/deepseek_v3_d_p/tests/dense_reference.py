# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Reference-only inputs for dense MLA and MoE component tests. No serving entry point."""

from __future__ import annotations

from pathlib import Path

from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config


class DenseReference:
    """Fixture for legacy single-layer checks that consume a reference checkpoint."""

    name = "dense_reference"
    default_gate_mode = "DEVICE_FP32"
    model_config = DeepSeekV3Config
    config_builder = None
    config_builder_overrides_checkpoint = False
    pretrained_mla_layer = 0
    supports_pretrained = True
    reference_rotary_cls = None
    test_prefill_trace_default = None
    mla_trace_defaults = (
        "/mnt/models/deepseek-prefill-cache/golden/mla_sdpa_traces/deepseek_math_56320_sdpa_mla",
        "/mnt/models/deepseek-prefill-cache/golden/mla_sdpa_traces/deepseek_metal_56320_sdpa_mla",
    )

    # --- test metadata (HF download coordinates + PCC thresholds) ---
    hf_repo_id = "deepseek-ai/DeepSeek-R1-0528"
    env_var = "DEEPSEEK_V3_HF_MODEL"
    default_local_path = Path("models/demos/deepseek_v3/reference")
    shared_path = Path("/proj_sw/user_dev/deepseek-ai/DeepSeek-R1-0528")
    num_layers_to_download = 24
    ref_cache_env = "TT_DS_PREFILL_HOST_REF_CACHE"
    mla_ref_cache_env = "DEEPSEEK_V3_MLA_REF_CACHE"
    ttnn_cache_env = "TT_DS_PREFILL_TTNN_CACHE"
    mla_pcc_threshold = 0.996
    moe_pcc_threshold = 0.982
    prefill_trace_layout = "single_file"
    # Stock fast tokenizer — no custom tokenizer code to import, so skip trust_remote_code (Kimi keeps it).
    tokenizer_trust_remote_code = False
    # No trust_remote_code, so config/tokenizer load fine from the HF snapshot dir — skip the flat copy
    # (which is wasteful and fails on a read-only HF cache mount). Kimi keeps it (inherits True).
    needs_flat_config_dir = False

    @property
    def reference_model_cls(self):
        from models.demos.deepseek_v3.reference.modeling_deepseek import DeepseekV3Model

        return DeepseekV3Model

    @property
    def reference_attention_cls(self):
        from models.demos.deepseek_v3.reference.modeling_deepseek import DeepseekV3Attention

        return DeepseekV3Attention

    @property
    def reference_moe_cls(self):
        from models.demos.deepseek_v3.reference.modeling_deepseek import DeepseekV3MoE

        return DeepseekV3MoE
