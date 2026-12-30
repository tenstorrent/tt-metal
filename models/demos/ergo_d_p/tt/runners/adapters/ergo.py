# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""``ErgoPrefillAdapter``: the common prefill engine <-> Ergo boundary.

Ergo is GQA, so its KV cache is GPT-OSS prefill's (one kv head per TP column, block-cyclic over the SP rows) and the
runtime subclasses GPT-OSS's. The checkpoint directory is PREFILL_HF_MODEL and the tensor cache root PREFILL_TTNN_CACHE.
With PREFILL_DSPARK_MODEL (an Ergo-dspark checkpoint directory) prefill also computes the drafter's window K/V and
migrates them as layers past the target's. Heavy imports stay inside the methods so the H2D producers can import this
module cheaply. A forward of several chunks (PREFILL_FORWARD_TOKENS_BUDGET) runs through the runtime's
``prefill_forward``, which groups each slot's chunks for the grouped MoE forward on the absolute chunk grid.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from models.demos.common.prefill.adapter import KvCaches, PrefillModelAdapter, PrefillRunParams

if TYPE_CHECKING:
    from models.demos.ergo_d_p.tt.kv_migration import WindowRings
    from models.demos.gpt_oss_d_p.tt.attention.kv_cache import GptOssKVCache


class ErgoModelConfig:
    """Ergo dimensions the prefill engine reads."""

    EMB_SIZE = 8192
    NUM_LAYERS = 64
    NUM_KEY_VALUE_HEADS = 8
    HEAD_DIM = 128
    # HF Ergo already rotates interleaved pairs, as the device does.
    GOLDEN_K_HALF_SPLIT = False
    # Half a bf16 token row; a whole number of bfp8 tiles.
    FABRIC_PAYLOAD_SIZE = 8704


@dataclass
class ErgoKvCaches(KvCaches):
    caches: list
    rings: WindowRings
    drafter_slabs: Optional[GptOssKVCache] = None
    drafter_rings: Optional[WindowRings] = None

    def __getitem__(self, idx):
        return self.caches[idx]


class ErgoPrefillAdapter(PrefillModelAdapter):
    name = "ergo_d_p"
    model_config = ErgoModelConfig
    hf_model_default = "/mnt/weka/model-cache/scratch/amazon-fmr/Ergo-bf16"
    ttnn_cache_default = "/mnt/weka/model-cache/scratch/ergo-prefill"
    prefill_trace_default = "/mnt/weka/model-cache/scratch/ergo-prefill-ref/trace-218/producer"
    verify_layer_completions = True
    supports_packed_forward = True

    def load_hf_config(self):
        from dataclasses import replace

        from models.demos.ergo_d_p.tt.config import DsparkConfig, ErgoConfig

        config = ErgoConfig.from_model_dir(self.hf_model_path)
        drafter = os.environ.get("PREFILL_DSPARK_MODEL")
        return replace(config, drafter=DsparkConfig.from_model_dir(drafter)) if drafter else config

    def weight_cache_path(self, mesh_shape: tuple, sp_axis: int = 0) -> Optional[Path]:
        """The cache root; the model keys its own subdirectory on checkpoint, mesh and expert dtype."""
        if sp_axis != 0:
            raise ValueError("Ergo prefill runs SP on mesh axis 0 only")
        return Path(os.environ.get("PREFILL_TTNN_CACHE", self.ttnn_cache_default))

    def allocate_kv_cache(self, *, mesh_device, hf_config, params: PrefillRunParams) -> KvCaches:
        """Global layers at full depth, local layers in two-chunk circular slabs, plus their decode-format rings;
        with a drafter, its slabs and window rings too."""
        from models.demos.ergo_d_p.tt.drafter import allocate_drafter_slabs
        from models.demos.ergo_d_p.tt.kv_migration import allocate_window_rings
        from models.demos.gpt_oss_d_p.tt.attention import allocate_kv_cache

        first = params.first_layer_idx
        kv = allocate_kv_cache(
            mesh_device,
            num_layers=params.num_layers,
            max_seq_len=params.max_seq_len,
            sp_axis=params.sp_axis,
            num_users=params.num_users,
            head_dim=hf_config.head_dim,
            layer_types=hf_config.layer_types[first : first + params.num_layers],
            bounded_sliding_kv_cache=True,
            chunk_sizes=[params.chunk_size],
            sliding_window=hf_config.sliding_window,
            bank_aligned=True,
        )
        caches = ErgoKvCaches([kv], allocate_window_rings(mesh_device, kv, hf_config.sliding_window))
        if hf_config.drafter is not None:
            caches.drafter_slabs = allocate_drafter_slabs(
                mesh_device,
                hf_config.drafter,
                num_users=params.num_users,
                chunk_size=params.chunk_size,
                sp_axis=params.sp_axis,
            )
            caches.drafter_rings = allocate_window_rings(
                mesh_device, caches.drafter_slabs, hf_config.drafter.sliding_window
            )
        return caches

    def build_runtime(self, *, mesh_device, hf_config, params: PrefillRunParams):
        import ttnn
        from models.demos.ergo_d_p.tt.tt_prefill_runtime import ErgoPrefillRuntime
        from models.demos.gpt_oss_d_p.tt.tt_prefill_runtime import TtPrefillRuntimeConfig

        config = TtPrefillRuntimeConfig(
            num_layers=params.num_layers,
            max_seq_len=params.max_seq_len,
            mesh_shape=params.mesh_shape,
            default_chunk_size=params.chunk_size,
            num_users=params.num_users,
            sp_axis=params.sp_axis,
            tp_axis=params.tp_axis,
            weight_cache_path=params.weight_cache_path,
            expert_weight_dtype=ttnn.bfloat4_b,
            owns_kv_cache=False,
            topology=ttnn.Topology.Ring,
            is_first_rank=params.is_first_rank,
            is_last_rank=params.is_last_rank,
            first_layer_idx=params.first_layer_idx,
        )
        return ErgoPrefillRuntime(
            mesh_device=mesh_device,
            hf_config=hf_config,
            state_dict={},
            config=config,
            moe_chunks=params.forward_chunks,
        )
