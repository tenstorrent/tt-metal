# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""GLM-5.3 prefill adapter.

A DSA (sparse-attention) MLA + MoE model, so
it subclasses ``MLAPrefillAdapter``, allocates the scaled-FP8 (or bf16) MLA KVPE cache plus the
block-cyclic lightning-indexer KEY cache, and inherits ``build_runtime`` / ``weight_cache_path``. GLM
diverges from the dense family two ways — a DSA indexer (resolved from the
config's ``index_*`` attrs at model-build time) and a hand-built config (``glm_moe_dsa`` isn't
AutoConfig-loadable).

GLM-5.3 uses **cross-layer DSA indexer reuse**: only ``full`` layers run the indexer; the
following ``shared`` layers reuse the most recent full layer's top-k selection. That is entirely
CONFIG-DRIVEN — ``glm_5_3_hf_config`` carries the ``indexer_types`` full/shared map, and the transformer
/ ttMLA read it to bind ``TtIndexer`` (full) vs ``ReuseIndexer`` (shared) and to inject the reused
indices — so no reuse-specific wiring lives in the adapter.

Like Kimi it has a single expert group with a device gate, so the MoE routing all-gather's
semaphores go to L1_SMALL (needs the L1_SMALL carve-out at mesh-open).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Callable

from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config, glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mla import MLAPrefillAdapter
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches

if TYPE_CHECKING:
    import ttnn


class GLM53Adapter(MLAPrefillAdapter):
    # --- identity & runner defaults ---
    name = "glm_5_3"
    model_config = GLM53Config
    hf_model_default = "/mnt/weka/model-weights/llm/zai-org/GLM-5.3-fp8-aca966e4"
    ttnn_cache_default = "/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/GLM-5.3-Cache-prefill"
    default_gate_mode = "DEVICE_FP32"
    passes_indexer_indices = True
    # Packed forwards (PREFILL_FORWARD_TOKENS_BUDGET > PREFILL_CHUNK_SIZE): TtPrefillRuntime.prefill_forward, traced
    # or eager, with D2H layer acks, on any pipeline rank, carrying every chunk's indexer indices across a boundary.
    supports_packed_forward = True
    supports_packed_forward_trace = True
    supports_packed_forward_d2h_acks = True
    supports_packed_forward_indexer_indices = True
    # MTP over a packed forward, eager or traced: one lookahead block and one provided-levels count per chunk.
    supports_packed_forward_mtp = True
    prefill_trace_default = (
        "/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/golden_traces/vllm-glm53-indexer-kcache-55k"
    )

    # GLM53Config.L1_SMALL_SIZE: the model's own use - routing 512 B, sparse-MLA gather semaphores, the snake-ring
    # fallback gathers, #58681's done semaphores, the dense FFN's fused TP collectives (#66628: seven 16 B/bank
    # semaphores) - plus the MoE block's persistent words.
    l1_small_size = GLM53Config.L1_SMALL_SIZE
    # GLM-5.3's MoE layers run on the MoE block (moe_impl.py).
    moe_impl = "block"
    routing_use_l1_small_for_semaphores = True

    supports_mtp = True
    supports_index_key_folds = True
    # The deployed mode: on SC4 it cuts TTFT by about 3% against VC1 with one fabric route per chip.
    d2d_relay_default = True
    # Sparse (DSA) MLA always TP-dedups its KVPE and index caches (allocate_kv_cache), so
    # PREFILL_TP_SHARD_KV=1, which the 4x4 bindings pin, states what it does anyway. 0 cannot roll it back.
    supports_tp_shard_kv = True
    tp_shard_kv_default = True

    def load_hf_config(self):
        """GLM's ``glm_moe_dsa`` isn't AutoConfig-loadable, so return the hand-built HF-attribute config
        (dims + the DSA ``index_*`` attrs + the ``indexer_types`` full/shared reuse map the sparse path
        resolves against). The runner overwrites ``max_seq_len`` after; seed the builder with it so rope
        config is consistent."""
        max_seq = int(os.environ.get("PREFILL_MAX_SEQ_LEN", 8192))
        return glm_5_3_hf_config(max_seq=max_seq)

    def moe_block_nonrouted_weights(self, layer_idx: int, hf_config=None) -> dict:
        """The layer's gate and shared expert for the MoE block, from $GLM53_HF_MODEL (else the prefill runner's
        $PREFILL_HF_MODEL, else hf_model_default), fp8 dequantized to float32."""
        import json
        import types
        from pathlib import Path

        import torch

        from models.demos.deepseek_v3_d_p.utils.checkpoint import checkpoint_keys, load_tensors
        from models.demos.deepseek_v3_d_p.utils.test_utils import dequantize_state_dict

        ckpt = Path(os.environ.get(self.env_var) or os.environ.get("PREFILL_HF_MODEL") or self.hf_model_default)
        p = f"model.layers.{layer_idx}.mlp."
        names = [k for k in checkpoint_keys(ckpt) if k.startswith((p + "gate.", p + "shared_experts."))]
        assert names, f"MoE block: no {p}gate / shared_experts keys in {ckpt}"
        t = load_tensors(ckpt, {k: k for k in names})
        if hf_config is None or getattr(hf_config, "quantization_config", None) is None:
            with (ckpt / "config.json").open(encoding="utf-8") as f:  # (only its quantization_config is read)
                hf_config = types.SimpleNamespace(quantization_config=json.load(f).get("quantization_config"))
        t = dequantize_state_dict(t, hf_config, dtype=torch.float32)
        sp = p + "shared_experts."
        return {
            "router_weight": t[p + "gate.weight"].float(),
            "router_bias": t[p + "gate.e_score_correction_bias"].float(),
            "gate": t[sp + "gate_proj.weight"].float(),
            "up": t[sp + "up_proj.weight"].float(),
            "down": t[sp + "down_proj.weight"].float(),
        }

    @property
    def indexer_cache_dtypes(self) -> dict[str, ttnn.DataType]:
        import ttnn

        # GLM-5.2 and GLM-5.4 inherit the allocator but retain their fixed cache format.
        if self.name != GLM53Adapter.name:
            return {}
        return {"bfloat8_b": ttnn.bfloat8_b, "bfloat4_b": ttnn.bfloat4_b}

    def allocate_kv_cache(self, *, mesh_device, hf_config, params) -> MlaKvCaches:
        """The DSA caches (MLAPrefillAdapter.allocate_dsa_kv_caches): the scaled-FP8 (or bf16) KVPE cache and the
        indexer-key cache sized to the stage's full-indexer layers (GLM-5.3 cross-layer reuse)."""
        return self.allocate_dsa_kv_caches(mesh_device=mesh_device, hf_config=hf_config, params=params)

    def build_runtime(self, *, mesh_device, hf_config, params):
        """The runtime; a folds file (utils/kv_folds.py) folds the weights around its BFP4 index keys. It must hold a
        fold for every indexer this rank builds."""
        import ttnn
        from models.demos.deepseek_v3_d_p.tt.mla.indexer import indexer_layer_is_reused
        from models.demos.deepseek_v3_d_p.tt.mtp_prefill.mtp_config import MTPConfig
        from models.demos.deepseek_v3_d_p.utils.kv_folds import folded_layers

        if params.kv_folds_path:
            if params.indexer_cache_dtype != ttnn.bfloat4_b:
                raise ValueError(f"{self.name}: kv_folds_path folds only a bfloat4_b index cache")
            layers = list(range(params.first_layer_idx, params.first_layer_idx + params.num_layers))
            if params.mtp_levels and params.is_last_rank:
                layers.append(MTPConfig.from_hf_config(hf_config).mtp_layer_idx)
            indexers = {layer for layer in layers if not indexer_layer_is_reused(hf_config, layer)}
            if missing := sorted(indexers - folded_layers(params.kv_folds_path)):
                raise ValueError(f"{self.name}: {params.kv_folds_path} lacks the index key folds of layers {missing}")
            hf_config.index_key_folds = params.kv_folds_path
        return super().build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)

    @property
    def default_sparse_kv_cache_format(self):
        """Scaled-FP8 KVPE cache unless the caller asks for another format."""
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

        return MlaKvCacheFormat.SCALED_FP8

    # --- test metadata (HF download coordinates + PCC thresholds + golden trace) ---
    # FP8 repo (a bf16 checkout would diverge from an FP8-derived trace). The bare
    # `zai-org/GLM-5.3` repo IS the FP8 one; hf_model_default above is a local copy of it.
    hf_repo_id = "zai-org/GLM-5.3"
    env_var = "GLM53_HF_MODEL"
    mla_ref_cache_env = "GLM53_MLA_REF_CACHE"
    ref_cache_env = "TT_GLM53_PREFILL_HOST_REF_CACHE"
    ttnn_cache_env = "TT_GLM53_PREFILL_TTNN_CACHE"
    supports_pretrained = True
    mla_pcc_threshold = 0.995
    moe_pcc_threshold = 0.971
    prefill_trace_layout = "chunked_group_a_v1"
    # Default trace must carry the DSA indexer-K cache (dsa/indexer_k_layer_*), or the indexer-K PCC
    # checks silently skip. Same trace as prefill_trace_default, so serving and the tests agree.
    test_prefill_trace_default = (
        "/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/golden_traces/vllm-glm53-indexer-kcache-55k"
    )

    @property
    def config_builder(self) -> Callable:
        """The sparse-MLA reference tests resolve GLM's config through this (conftest
        _resolve_config_only); serving goes through load_hf_config. Both hand off to glm_5_3_hf_config."""
        return glm_5_3_hf_config
