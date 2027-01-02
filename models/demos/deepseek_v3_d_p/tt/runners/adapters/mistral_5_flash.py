# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Blaze selection and migration metadata for a two-stage Flash Galaxy."""

import os
from pathlib import Path
from types import SimpleNamespace

import ttnn
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import CONFIGS, KINDS, KV_DIM, KvLayout
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, DEPTH, LAYERS_PER_STAGE, FlashStage
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.validation import FlashStateChecks, check_slot
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.weight_cache import SHARED_ROOT
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mla import MLAPrefillAdapter


class FlashAdapter(MLAPrefillAdapter):
    builds_missing_weight_cache = False
    name = "mistral_5_flash"
    model_config = FlashConfig
    hf_model_default = (
        "/mnt/models/huggingface/hub/models--mistralai--NemoChonk-Flash-422B-A24B-Preview"
        "/snapshots/9f04c09b0444936bcae65aff4709310582a5650a"
    )
    ttnn_cache_default = str(SHARED_ROOT / "prefill")
    prefill_trace_default = str(SHARED_ROOT / "golden_traces/book_model_card_7680")
    moe_impl = FlashConfig.MOE_IMPL
    l1_small_size = FlashConfig.L1_SMALL_SIZE
    supports_tp_shard_kv = True
    tp_shard_kv_default = True
    supports_packed_forward = True
    supports_packed_forward_trace = True
    supports_packed_forward_d2h_acks = True
    verify_layer_completions = True
    # Match the common K3.1 / GLM 5.3 relay on the two 4x4 stages.
    d2d_relay_default = True
    logical_context_tokens = DEPTH
    requires_exact_prefix = True
    kv_check_type = FlashStateChecks
    read_slot_kv_and_check_pcc = staticmethod(check_slot)

    def load_hf_config(self):
        return SimpleNamespace(**load_config(Path(self.hf_model_path)))

    def layer_split_boundaries(self, num_layers):
        if num_layers != FlashConfig.NUM_LAYERS:
            raise ValueError("Expected 52 Flash layers")
        return {0, LAYERS_PER_STAGE, num_layers}

    def pipeline_activation_planes(self, boundary_layer_idx):
        return 3

    def weight_cache_path(self, mesh_shape, sp_axis=0):
        root = os.environ.get("PREFILL_TTNN_CACHE", self.ttnn_cache_default)
        if not root:
            return None
        rows, cols = mesh_shape
        return Path(root) / "mistral_5_flash" / f"{rows}x{cols}_sp{sp_axis}"

    @property
    def default_sparse_kv_cache_format(self):
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

        return MlaKvCacheFormat.SCALED_FP8

    def cache_kind(self, config_id):
        if not 0 <= config_id < len(CONFIGS):
            raise ValueError("Unknown Flash migration config")
        return KINDS[config_id]

    def cache_layer_rows(self, config_id, num_layers):
        token = self.cache_kind(config_id) in ("kvpe", "index")
        return {i: i for i in range(num_layers) if (i in FlashConfig.DSA_LAYERS) == token}

    def cache_head_dim(self, config_id):
        return {"kvpe": KV_DIM, "index": 128}.get(self.cache_kind(config_id))

    def layer_position_range(self, layer_idx, real_len):
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import kda_window

        return (0, real_len if layer_idx in FlashConfig.DSA_LAYERS else kda_window(KvLayout.geo))

    @staticmethod
    def stage_for(hf_config, params):
        p = params
        geometry = (tuple(p.mesh_shape), p.sp_axis, p.tp_axis, p.chunk_size, p.num_layers)
        if geometry != ((4, 4), 0, 1, CHUNK, LAYERS_PER_STAGE):
            raise ValueError("Expected a 26-layer Flash stage on a 4x4 line x ring mesh with 2560 tokens")
        position = (p.first_layer_idx, p.is_first_rank, p.is_last_rank)
        if position not in ((0, True, False), (LAYERS_PER_STAGE, False, True)):
            raise ValueError("Flash uses two stages with a boundary at layer 26")
        if p.kv_only_last_layer and not p.is_last_rank:
            raise ValueError("Only the final Flash stage can omit the last layer output")
        if p.num_links != 2:
            raise ValueError("The Flash 4x4 stage uses two fabric links")
        if p.mtp_levels or p.mtp_decode_levels or p.dflash_enabled or p.media_max_refs or p.loop_passes:
            raise ValueError("Flash currently supports text prefill only")
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

        if (
            not p.tp_shard_kv
            or p.sparse_kv_cache_format not in (None, MlaKvCacheFormat.SCALED_FP8)
            or p.indexer_cache_dtype not in (None, ttnn.bfloat8_b)
        ):
            raise ValueError("Flash requires TP-sharded scaled FP8 KV and BFP8_B index records")
        stage = FlashStage.build(
            vars(hf_config), p.first_layer_idx // p.num_layers, forward_chunks=p.forward_chunks, users=p.num_users
        )
        if p.max_seq_len != stage.layout.padded_extent:
            raise ValueError("Flash requires the 1064960-position padded allocation")
        return stage

    def allocate_kv_cache(self, *, mesh_device, hf_config, params):
        return self.stage_for(hf_config, params).allocate_caches(mesh_device)

    def check_output_finite(
        self, rank, kv_caches, mesh_device, *, cache_num_users, slot_extents, chunk_size, sp_axis, tp_axis
    ):
        from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.validation import check_worker_output

        if (rank, chunk_size, sp_axis, tp_axis) != (1, CHUNK, 0, 1):
            raise ValueError("Expected the last 4x4 Flash stage")
        check_worker_output(rank, kv_caches, mesh_device, slot_extents)

    def _new_runtime(self, *, mesh_device, hf_config, params, runtime_config):
        from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.runtime import FlashRuntime

        self.stage_for(hf_config, params)
        if runtime_config.topology != (ttnn.Topology.Linear, ttnn.Topology.Ring):
            raise ValueError("Flash requires Y line and X ring on the opened mesh")
        runtime_config.moe_impl = self.moe_impl
        return FlashRuntime(mesh_device, hf_config, {}, runtime_config)
