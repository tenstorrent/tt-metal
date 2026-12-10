# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Mistral Large 4 prefill adapter.

A DSA (sparse-attention) MLA + MoE model on the GLM-5.3 path, so it subclasses ``MLAPrefillAdapter``.
Its config is hand-built by ``mistral_large_4_hf_config`` (see ``reference/mistral_large_4_config.py``),
which also carries the per-layer schedules (``indexer_types``, ``no_rope_layers``, ``kv_source_layers``)
the device code reads at construction.

It does not subclass ``GLM53Adapter``: that class's defaults name GLM's checkpoint, weight cache, golden
trace, PCC bars and checkpoint key layout, and every one of them would apply here without an error.

``check_binding`` accepts the 4x4 tray-half stage with SP on axis 0 only, and only the layers of one of the two stages
of one Galaxy (``is_galaxy_stage``): [0, c) or [c, 72) for a cut 0 < c < 72. The manifest's ``PREFILL_PP_LAYER_COUNTS``
sets the cut, 35 (layer 35, the KV source, on stage 1 with all its consumers); an exported value overrides it. It
validates the stage's chunk and KV window, the KV-sharing schedule, and its DRAM footprint against the chips' banks.
``allocate_kv_cache`` is the shared DSA one (one KVPE slot per layer, KV-sharing consumers included).

Select it with ``PREFILL_MODEL=mistral_large_4``.
"""

from __future__ import annotations

import os
from typing import Callable

from loguru import logger

from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.common.prefill.runners.kv_bank_alignment import (
    NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK,
    check_kv_bank_aligned,
)
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mla import MLAPrefillAdapter
from models.demos.deepseek_v3_d_p.tt.runners.mistral_large_4_capacity import DramBanks, stage_dram

# The stage mesh this model runs on (manifests/mistral_large_4_4x4.json): a 4x4 Galaxy tray half, [LINE, RING], SP on
# the line (axis 0) and TP on the ring (axis 1); two stages on one Galaxy, one a tray half (is_galaxy_stage).
STAGE_MESH_SHAPE = (4, 4)
STAGE_SP_AXIS = 0


def is_galaxy_stage(first_layer: int, num_layers: int, model_layers: int) -> bool:
    """Whether layers [first_layer, first_layer + num_layers) are one of the two stages of one Galaxy: the first,
    [0, c), or the second, [c, model_layers), for a cut 0 < c < model_layers. Any cut: every boundary tail it needs (the
    top-k before a shared-indexer layer, layer 35's KV record before a consumer) crosses by the model's schedules, and
    the DRAM guard refuses a stage too large to fit."""
    return 0 < num_layers < model_layers and (first_layer == 0 or first_layer + num_layers == model_layers)


class MistralLarge4Adapter(MLAPrefillAdapter):
    # --- identity & runner defaults ---
    name = "mistral_large_4"
    model_config = MistralLarge4Config
    hf_model_default = "/mnt/models/mistralai/Mistral-Large-4-1T-A52B"
    # No default: set PREFILL_TTNN_CACHE (serving; run_multirank_pcc.sh sets the prepared Weka cache) or
    # TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE (tests).
    ttnn_cache_default = ""
    # Start-up is cache-only: an incomplete cache is an error, never a build. The start-up builder
    # (weight_categories) reads the DeepSeek-V3 HF layout (model.safetensors, TtMoe gate and shared-expert
    # categories), not this checkpoint's consolidated-*.safetensors; the cache is built host-only by
    # scripts/prepare_mistral_large_4_cache.py (tt/runners/mistral_large_4_weights.py), which the start-up check
    # (TtPrefillBlock.check_cache_complete) agrees with.
    builds_missing_weight_cache = False
    # The serving golden (the producer's prompt pool + the KV PCC gate's reference): the trace below with token_ids =
    # its 60 prompt ids + the first 8132 completion ids, the 8192 tokens its KV rows hold (the trace's own token_ids are
    # the prompt only). Streams are links into the trace; its derive.py and metadata `derived_from` hold the
    # provenance. KV-sharing consumers are scored against their source's KV (prefill_kv_validation.golden_kvpe_layer).
    prefill_trace_default = (
        "/mnt/weka/model-cache/scratch/mistralai/Mistral-Large-4-Cache/golden_traces/vllm-97854ebb-8192tok-serving"
    )
    # The tests' golden: the vLLM debug trace (bit_sculpt, 8xH200 TP8, bf16 streams, 8193 rows, the coherent prompt of
    # the two), read with its own ChunkedTraceReader (tests/test_mistral_large_4_trace.py); PREFILL_TRACE_DIR overrides.
    test_prefill_trace_default = (
        "/mnt/weka/model-weights/llm/ref-data/debug_traces/mistral_large_4/vllm-97854ebb-8193tok"
    )
    prefill_trace_layout = "chunked_group_a_v1"

    # The model's MoE is the MoE block, as GLM-5.3's. The TtMoe fallback gate mode is the softmax
    # family (softmax over the top-k logits equals softmax, top-k, renormalise); the sigmoid default
    # would route to the wrong experts without an error.
    moe_impl = "block"
    default_gate_mode = "GPT_DEVICE"
    l1_small_size = MistralLarge4Config.L1_SMALL_SIZE
    # Single expert group with a device gate: the routing all-gather's semaphores go to L1_SMALL.
    routing_use_l1_small_for_semaphores = True

    # Sparse (DSA) MLA always TP-dedups its KVPE and index caches.
    supports_tp_shard_kv = True
    tp_shard_kv_default = True

    def load_hf_config(self):
        """Return the hand-built HF-attribute config. The runner overwrites ``max_seq_len`` after; seed
        the builder with it so the rope tables are consistent."""
        max_seq = int(os.environ.get("PREFILL_MAX_SEQ_LEN", 8192))
        return mistral_large_4_hf_config(max_seq=max_seq)

    @property
    def config_builder(self) -> Callable:
        """Tests resolve the config through this; serving goes through ``load_hf_config``. Both hand
        off to ``mistral_large_4_hf_config``."""
        return mistral_large_4_hf_config

    @property
    def default_sparse_kv_cache_format(self):
        """Scaled-FP8 KVPE cache unless the caller asks for another format, as GLM-5.3."""
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

        return MlaKvCacheFormat.SCALED_FP8

    def kv_export_format(self, cache_format):
        """Decode (tt-blaze's Mistral Large 4 migration spec) imports bf16 ROW_MAJOR 576-wide rows
        (``scaled_fp8_kv_cache=False``), so a scaled-FP8 prefill carries a bf16 export copy (user decision,
        tt_metal_tracker-5nmd.2.14: convert on the prefill export side, decode imports as-is)."""
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

        return MlaKvCacheFormat.BF16_RM if cache_format == MlaKvCacheFormat.SCALED_FP8 else None

    # ------------------------------------------------------------------
    # Binding a stage
    # ------------------------------------------------------------------
    def check_binding(self, params: PrefillRunParams, dram: DramBanks, hf_config=None) -> None:
        """Reject a stage this model does not run: any mesh but the 4x4 tray-half stage with SP on axis 0 and TP on the
        ring (``STAGE_MESH_SHAPE``, ``STAGE_SP_AXIS``: the layout its weight cache is built for and its DRAM measured
        on); any layers but one of the two stages of one Galaxy at some cut (``is_galaxy_stage``); a chunk or KV window
        the cache layout cannot stripe; a KV-sharing schedule (``hf_config``'s, default the model's) prefill cannot
        relay (one source layer, so the stage boundary carries at most one KV record); and a stage whose weights, KV
        slots and forward buffers do not fit ``dram`` (mistral_large_4_capacity.py)."""
        from models.demos.deepseek_v3_d_p.tt.mla import kv_sharing
        from models.demos.deepseek_v3_d_p.tt.moe_impl import BLOCK, moe_impl_of

        what = f"{self.name}: mesh {tuple(params.mesh_shape)} sp_axis={params.sp_axis} tp_axis={params.tp_axis}"

        if tuple(params.mesh_shape) != STAGE_MESH_SHAPE or (params.sp_axis, params.tp_axis) != (
            STAGE_SP_AXIS,
            1 - STAGE_SP_AXIS,
        ):
            raise ValueError(
                f"{what}: this model runs on {STAGE_MESH_SHAPE[0]}x{STAGE_MESH_SHAPE[1]} tray-half stages "
                f"([LINE, RING]) with SP on mesh axis {STAGE_SP_AXIS} and TP on the ring (axis {1 - STAGE_SP_AXIS}) "
                "only: the layout its weight cache is built for and its DRAM is measured on"
            )
        if not params.tp_shard_kv:
            raise ValueError(f"{what}: sparse MLA always TP-dedups its KV cache; tp_shard_kv=False is not available")
        if moe_impl_of(self) != BLOCK:
            raise ValueError(f"{what}: this model runs on the MoE block only (MOE_IMPL={moe_impl_of(self)!r})")

        hf_config = hf_config if hf_config is not None else mistral_large_4_hf_config()
        model_layers = hf_config.num_hidden_layers
        last_layer = params.first_layer_idx + params.num_layers
        if not is_galaxy_stage(params.first_layer_idx, params.num_layers, model_layers):
            raise ValueError(
                f"{what}: layers [{params.first_layer_idx}, {last_layer}) are not a stage this model runs: it runs as "
                f"two {STAGE_MESH_SHAPE[0]}x{STAGE_MESH_SHAPE[1]} stages on one Galaxy, one a tray half, layers [0, c) "
                f"and [c, {model_layers}) for a cut 0 < c < {model_layers} (PREFILL_PP_LAYER_COUNTS; the manifest "
                "sets the default)"
            )

        # A chip's KV rows of one chunk are whole DRAM-bank runs: chunk / sp / tp tokens, in 32-token blocks.
        stripes = params.sp_factor * params.tp_factor
        if params.chunk_size % (stripes * NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK):
            raise ValueError(
                f"{what}: chunk_size {params.chunk_size} is not a multiple of sp * tp * "
                f"{NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK} = {stripes * NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK}"
            )
        if params.max_seq_len % params.chunk_size:
            raise ValueError(
                f"{what}: max_seq_len {params.max_seq_len} is not a multiple of chunk_size {params.chunk_size}"
            )
        check_kv_bank_aligned(params.max_seq_len, params.max_seq_len // stripes, dram.count)

        kv_sharing.check_kv_schedule(hf_config)

        cache_format = self.resolve_sparse_kv_cache_format(params.sparse_kv_cache_format)
        need = stage_dram(hf_config, params, cache_format, dram.count, self.kv_export_format(cache_format))
        users = self.kv_cache_slots(params)
        mib = lambda n: f"{n / 2**20:.0f} MiB"  # noqa: E731
        summary = (
            f"layers [{params.first_layer_idx}, {last_layer}) at a {params.max_seq_len}-token window need "
            f"{mib(need.need(users))} of {mib(dram.bytes_per_bank)} per DRAM bank for {users} user slot(s) (weights "
            f"{mib(need.weights)}, KV {mib(need.kv_per_user)} a user, runtime buffers {mib(need.runtime)}, forward "
            f"headroom {mib(need.transient)}); predicted to fit {need.max_users(dram.bytes_per_bank)} user slot(s)"
        )
        if need.need(users) > dram.bytes_per_bank:
            raise ValueError(f"{what}: {summary}")
        logger.info(f"{what}: {summary}")

    def moe_block_nonrouted_weights(self, layer_idx: int, hf_config=None) -> dict:
        """The layer's router and shared expert for the MoE block, from the checkpoint at ``hf_model_path``
        (fp8 dequantized), as float32. The router has no score correction bias, so ``router_bias`` is left out."""
        from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import ML4Checkpoint

        moe = ML4Checkpoint(self.hf_model_path).moe(layer_idx)
        shared = moe["shared_expert_weights"]
        return {
            "router_weight": moe["gate_weights"]["weight"].float(),
            "gate": shared["gate_proj"].float(),
            "up": shared["up_proj"].float(),
            "down": shared["down_proj"].float(),
        }

    def allocate_kv_cache(self, *, mesh_device, hf_config, params: PrefillRunParams):
        """The DSA caches (MLAPrefillAdapter.allocate_dsa_kv_caches), not the base class's dense one: one KVPE slot
        per layer (a layer reading layer 35's KV writes that record into its own slot) and the indexer-key cache
        sized to the stage's full-indexer layers."""
        return self.allocate_dsa_kv_caches(mesh_device=mesh_device, hf_config=hf_config, params=params)

    def build_runtime(self, *, mesh_device, hf_config, params: PrefillRunParams):
        self.check_binding(params, DramBanks.of(mesh_device), hf_config)
        self.set_lerope_alpha(hf_config)
        return super().build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)

    def set_lerope_alpha(self, hf_config) -> None:
        """Give ``hf_config`` the checkpoint's LeRoPE alpha (``lerope.alpha``, a model-level weight the rope tables
        are built from) when it has none; a value the caller already set is kept."""
        if not getattr(hf_config, "lerope", False) or getattr(hf_config, "lerope_alpha", None) is not None:
            return
        from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import ML4Checkpoint

        hf_config.lerope_alpha = ML4Checkpoint(self.hf_model_path).lerope_alpha().float().tolist()

    # --- test metadata ---
    hf_repo_id = "mistralai/Mistral-Large-4-1T-A52B"
    env_var = "MISTRAL_LARGE_4_HF_MODEL"
    ref_cache_env = "TT_MISTRAL_LARGE_4_PREFILL_HOST_REF_CACHE"
    mla_ref_cache_env = "MISTRAL_LARGE_4_MLA_REF_CACHE"
    ttnn_cache_env = "TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE"
    # Real-weight tests are not wired: the shared loaders do not read this checkpoint's key layout, and
    # conftest's pretrained fixtures would otherwise try to download the whole checkpoint.
    supports_pretrained = False
    pretrained_mla_layer = None
    # Stock tokenizer files and a hand-built config: neither trust_remote_code nor the flat-config copy.
    tokenizer_trust_remote_code = False
    needs_flat_config_dir = False
    # AutoConfig in the pinned transformers cannot load this checkpoint's model type.
    config_builder_overrides_checkpoint = True
