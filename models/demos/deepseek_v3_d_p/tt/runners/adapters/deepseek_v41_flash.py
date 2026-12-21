# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Select the dedicated Flash SC1 path with PREFILL_MODEL=deepseek_v41_flash_d_p."""

import os
from pathlib import Path

from models.demos.common.prefill.adapter import PrefillModelAdapter

from ...deepseek_v41.identity import EXPERTS, HIDDEN, INNER, FlashCheckpoint


class FlashMoEDims:
    EMB_SIZE = HIDDEN
    MOE_BLOCK_SPLIT_ROWS = 1
    # Five packed BFP8 tiles cannot split evenly. Use the GLM-5.3 payload.
    FABRIC_PAYLOAD_SIZE = 6208
    NUM_ROUTED_EXPERTS = EXPERTS
    NUM_EXPERTS_PER_TOKEN = 6
    NUM_SHARED_EXPERTS = 1
    MOE_INTERMEDIATE_SIZE = INNER
    SWIGLU_LIMIT = 10.0
    SCORE_FUNC = "sqrtsoftplus"
    ROUTE_SCALE = 1.5
    ROUTED_EXPERT_ACTIVATION = "clamped_silu"


class FlashConfig(FlashMoEDims):
    NUM_LAYERS = 40
    HEAD_DIM = 512
    INDEX_HEAD_DIM = 128
    HC_MULT = 4
    VOCAB_SIZE = 129280
    HF_ID = "deepseek-ai/DeepSeek-V4.1-Flash"


class FlashAdapter(PrefillModelAdapter):
    moe_impl = "block"
    name = "deepseek_v41_flash_d_p"
    model_config = FlashConfig
    hf_model_default = ""
    ttnn_cache_default = ""
    prefill_trace_default = ""
    hf_repo_id = FlashConfig.HF_ID
    l1_small_size = 24576
    pipeline_activation_emb_tp_sharded = False
    supports_packed_forward = True
    supports_packed_forward_trace = True

    def load_hf_config(self):
        if not self.hf_model_path:
            raise ValueError("Set PREFILL_HF_MODEL to a verified Flash 1017 checkpoint")
        return FlashCheckpoint(Path(self.hf_model_path))

    def weight_cache_path(self, mesh_shape, sp_axis=0):
        if tuple(mesh_shape) != (8, 4) or sp_axis != 0:
            raise ValueError("Flash SC1 expects an 8 x 4 mesh with eight input groups")
        path = os.getenv("SC1_CACHE") or os.getenv("PREFILL_TTNN_CACHE")
        if not path:
            raise ValueError("Set SC1_CACHE to the prepared Flash weight directory")
        return Path(path)

    @staticmethod
    def _validate(params):
        if (
            tuple(params.mesh_shape) != (8, 4)
            or params.sp_axis != 0
            or params.tp_axis != 1
            or not params.is_first_rank
            or not params.is_last_rank
            or params.first_layer_idx != 0
            or params.num_layers != 40
            or params.chunk_size != 5120
            or params.forward_chunks not in (1, 2)
            or params.media_max_refs
            or params.mtp_levels
            or params.dflash_enabled
            or params.loop_passes
        ):
            raise ValueError(
                "Flash SC1 requires one or two 5120-token text chunks and all 40 logical layers on one Galaxy"
            )

    def cache_kind(self, config_id):
        from ...deepseek_v41.schedule import RECORDS

        return RECORDS[config_id].name

    def num_kv_cache_layers(self, num_layers):
        return num_layers

    def allocate_kv_cache(self, *, mesh_device, hf_config, params):
        from ...deepseek_v41.serving import ServedCache

        self._validate(params)
        return ServedCache(mesh_device, params.num_users, params.max_seq_len)

    def build_runtime(self, *, mesh_device, hf_config, params):
        from ...deepseek_v41.runtime import FlashRuntime

        self._validate(params)
        if not isinstance(hf_config, FlashCheckpoint):
            raise ValueError("Expected a validated Flash checkpoint")
        return FlashRuntime(mesh_device, hf_config, params)
