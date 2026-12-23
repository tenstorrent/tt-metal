# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Select the dedicated Flash SC1 path with PREFILL_MODEL=deepseek_v41_flash_d_p."""

import os
from pathlib import Path

from models.demos.common.prefill.adapter import PrefillModelAdapter
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint
from models.demos.deepseek_v3_d_p.reference.deepseek_v41_config import FlashConfig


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

    def moe_block_nonrouted_weights(self, layer_idx: int, hf_config=None) -> dict:
        """The shared block permutes both router tensors to match its routed tensorbins."""
        checkpoint = hf_config if hf_config is not None else self.load_hf_config()
        prefix = f"layers.{layer_idx}.ffn."
        names = ["gate.weight", "gate.bias", *(f"shared_experts.w{i}.weight" for i in (1, 2, 3))]
        values = checkpoint.load(*(prefix + name for name in names))
        return {
            key: values[prefix + name].float()
            for key, name in zip(("router_weight", "router_bias", "gate", "down", "up"), names, strict=True)
        }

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
            or params.num_layers != FlashConfig.NUM_LAYERS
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
        from ...deepseek_v41.records import RECORDS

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
        return FlashRuntime(mesh_device, hf_config, params, dispatch_from=FlashConfig.sparse_kv_full_layers_from)
