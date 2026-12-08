# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Mistral Large 4 prefill adapter.

A DSA (sparse-attention) MLA + MoE model on the GLM-5.3 path, so it subclasses ``MLAPrefillAdapter``.
Its config is hand-built by ``mistral_large_4_hf_config`` (see ``reference/mistral_large_4_config.py``),
which also carries the per-layer schedules (``indexer_types``, ``no_rope_layers``, ``kv_source_layers``)
the device code reads at construction.

It does not subclass ``GLM53Adapter``: that class's defaults name GLM's checkpoint, weight cache, golden
trace, PCC bars and checkpoint key layout, and every one of them would apply here without an error.

``check_binding`` accepts the 4x4 tray-half stage with SP on axis 0 only and validates its chunk and KV window, its
layer range against the KV-sharing schedule, and its DRAM footprint against the chips' banks; after it,
``build_runtime`` refuses to build while a feature in ``PENDING_FEATURES`` is missing from the shared device path (none
is). ``allocate_kv_cache`` is the shared DSA one (one KVPE slot per layer, KV-sharing consumers included).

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

# What the shared device path lacks for this model, each with the work item that adds it. The item that
# lands a feature removes its entry; build_runtime builds once the tuple is empty.
PENDING_FEATURES = ()

# The one stage layout this model runs (manifests/mistral_large_4_4x4.json): a 4x4 Galaxy tray half, [LINE, RING], SP
# on the line (axis 0) and TP on the ring (axis 1); two stages a Galaxy. Eight stages of nine layers on SC4, or two of
# 36 on one Galaxy, by the run's stage count (compute_layer_split).
STAGE_MESH_SHAPE = (4, 4)
STAGE_SP_AXIS = 0


class MistralLarge4Adapter(MLAPrefillAdapter):
    # --- identity & runner defaults ---
    name = "mistral_large_4"
    model_config = MistralLarge4Config
    hf_model_default = "/mnt/models/mistralai/Mistral-Large-4-1T-A52B"
    # No TTNN weight cache exists for this model yet; set PREFILL_TTNN_CACHE (serving) or
    # TT_MISTRAL_LARGE_4_PREFILL_TTNN_CACHE (tests) to a writable dir.
    ttnn_cache_default = ""
    # Start-up is cache-only: an incomplete cache is an error, never a build. The start-up builder
    # (weight_categories) reads the DeepSeek-V3 HF layout (model.safetensors, TtMoe gate and shared-expert
    # categories), not this checkpoint's consolidated-*.safetensors; the cache is built host-only by
    # scripts/prepare_mistral_large_4_cache.py (tt/runners/mistral_large_4_weights.py), which the start-up check
    # (TtPrefillBlock.check_cache_complete) agrees with.
    builds_missing_weight_cache = False
    # No serving golden: the vLLM debug trace below holds 60 prompt token_ids but KV for prompt + 8133 decode rows, so
    # the producer's repeated-prompt pool would not match its KV. Serving takes an explicit PREFILL_TRACE_DIR.
    prefill_trace_default = None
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

    # A stage that starts on a "shared" indexer layer takes the top-k indices from the stage before it
    # (the default 9-layer stages start on shared layers 18, 45 and 54).
    passes_indexer_indices = True
    # Its runtime's packed forward carries the KV-sharing record across a boundary (layers 39, 43, ..., 71 attend to
    # layer 35's KV); that serves F > 1 once the adapter declares supports_packed_forward.
    supports_packed_forward_kv_record = True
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

    # ------------------------------------------------------------------
    # Binding a stage
    # ------------------------------------------------------------------
    def check_binding(self, params: PrefillRunParams, dram: DramBanks, hf_config=None) -> None:
        """Reject a stage this model does not run: any mesh but the 4x4 tray-half stage with SP on axis 0 and TP on the
        ring (``STAGE_MESH_SHAPE``, ``STAGE_SP_AXIS``: the layout its weight cache is built for and its DRAM measured
        on); a chunk or KV window the cache layout cannot stripe; a KV-sharing schedule (``hf_config``'s, default the
        model's) prefill cannot relay (one source layer, so every stage boundary carries at most one KV record); and a
        stage whose weights, KV slots and forward buffers do not fit ``dram`` (mistral_large_4_capacity.py). The layer
        split is otherwise free: a consumer on a later stage than its source takes the source's record across every
        boundary in between (tt/mla/kv_sharing.py), and a stage starting on a shared-indexer layer takes the top-k
        indices of the stage before it."""
        from models.demos.deepseek_v3_d_p.tt.mla import kv_sharing
        from models.demos.deepseek_v3_d_p.tt.moe_impl import BLOCK, moe_impl_of

        cfg = self.model_config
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

        last_layer = params.first_layer_idx + params.num_layers
        if params.first_layer_idx < 0 or params.num_layers < 1 or last_layer > cfg.NUM_LAYERS:
            raise ValueError(
                f"{what}: layers [{params.first_layer_idx}, {last_layer}) are not inside the model's "
                f"{cfg.NUM_LAYERS} layers"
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

        hf_config = hf_config if hf_config is not None else mistral_large_4_hf_config()
        kv_sharing.check_kv_schedule(hf_config)

        cache_format = self.resolve_sparse_kv_cache_format(params.sparse_kv_cache_format)
        need = stage_dram(hf_config, params, cache_format, dram.count)
        users = self.kv_cache_slots(params)
        if need.need(users) > dram.bytes_per_bank:
            mib = lambda n: f"{n / 2**20:.0f} MiB"  # noqa: E731
            raise ValueError(
                f"{what}: layers [{params.first_layer_idx}, {last_layer}) at a {params.max_seq_len}-token window with "
                f"{users} user slot(s) need {mib(need.need(users))} per DRAM bank (weights {mib(need.weights)}, KV "
                f"{mib(need.kv_per_user)} a user, runtime buffers {mib(need.runtime)}, forward headroom "
                f"{mib(need.transient)}); a bank holds {mib(dram.bytes_per_bank)}, so at most "
                f"{need.max_users(dram.bytes_per_bank)} user slot(s) fit"
            )
        logger.info(
            f"{what}: layers [{params.first_layer_idx}, {last_layer}) need {need.need(users) / 2**20:.0f} of "
            f"{dram.bytes_per_bank / 2**20:.0f} MiB per DRAM bank for {users} user slot(s) (weights "
            f"{need.weights / 2**20:.0f}, KV {need.kv_per_user / 2**20:.0f} a user, runtime buffers "
            f"{need.runtime / 2**20:.0f}, forward headroom {need.transient / 2**20:.0f}); "
            f"{need.max_users(dram.bytes_per_bank)} user slot(s) fit"
        )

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
        if PENDING_FEATURES:
            missing = "; ".join(f"{feature} ({item})" for item, feature in PENDING_FEATURES)
            raise NotImplementedError(f"{self.name}: the device path does not support this model yet: {missing}")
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
