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

        from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import load_tensors
        from models.demos.deepseek_v3_d_p.utils.test_utils import dequantize_state_dict

        ckpt = Path(os.environ.get(self.env_var) or os.environ.get("PREFILL_HF_MODEL") or self.hf_model_default)
        p = f"model.layers.{layer_idx}.mlp."
        with (ckpt / "model.safetensors.index.json").open(encoding="utf-8") as f:
            names = [k for k in json.load(f)["weight_map"] if k.startswith((p + "gate.", p + "shared_experts."))]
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
        """GLM is sparse (DSA), so it owns TWO device caches, returned as a KvCaches tuple (the runner
        hands the whole tuple to every runtime call; the runtime pulls index 0 as the primary KV cache
        and index 1 as the secondary index cache):

          * index 0 — the MLA KVPE cache sparse_sdpa reads natively: scaled FP8 by default, or bf16
            ROW_MAJOR on request; never the dense bf8/TILE cache. All layers.
          * index 1 — the lightning-indexer's per-user block-cyclic KEY cache (bfp8 or bfp4 TILE, ``index_head_dim``
            wide). GLM-5.3 cross-layer reuse: only ``full`` layers own an indexer and write this cache
            (``shared`` layers reuse a prior full layer's top-k and never write), so it is sized to the
            FULL-layer count, not all layers — each full layer writes its compacted rank slot (see
            ``TtIndexer``). Like the KVPE cache it holds THIS pipeline stage only, so its slots are
            numbered from this stage's first full layer and the migration table needs no extra stride.
            ``full_indexer_rank`` degenerates to the layer count without an ``indexer_types`` map
            (every layer is full).

        The engine owns both, exactly like the dense KVPE cache."""
        import ttnn
        from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank
        from models.demos.deepseek_v3_d_p.tt.mtp_prefill.utils import enable_mtp_indexer_slot
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache, init_mla_kv_cache

        index_dtype = params.indexer_cache_dtype
        if index_dtype is None:
            index_dtype = ttnn.bfloat8_b
        elif index_dtype not in self.indexer_cache_dtypes.values():
            raise ValueError(f"{self.name} does not support indexer_cache_dtype={index_dtype}")

        # KV dedup: seq_len/(sp*tp) rows per device instead of seq_len/sp. Both caches must use the same
        # tp_axis as the write op and the migration table.
        kv_tp_axis = params.tp_axis
        mtp_levels = params.mtp_levels if params.is_last_rank else 0
        if params.mtp_levels:
            enable_mtp_indexer_slot(hf_config)

        seq_len, bank_aligned = self.kv_cache_slot_rows(hf_config, params)
        kvpe_cache = init_mla_kv_cache(
            cache_format=self.resolve_sparse_kv_cache_format(params.sparse_kv_cache_format),
            hf_config=hf_config,
            mesh_device=mesh_device,
            seq_len=seq_len,
            mesh_shape=list(params.mesh_shape),
            sp_axis=params.sp_axis,
            num_kvpe_cache_layers=params.num_layers + mtp_levels,
            num_users=self.kv_cache_slots(params),
            tp_axis=kv_tp_axis,
            bank_aligned=bank_aligned,
        )
        first_full = full_indexer_rank(hf_config, params.first_layer_idx)
        num_index_layers = (
            full_indexer_rank(hf_config, params.first_layer_idx + params.num_layers + mtp_levels) - first_full
        )
        # A stage of only shared layers (GLM-5.4's loop pass-2 stage) runs no indexer and owns no index cache.
        index_cache = (
            None
            if num_index_layers == 0
            else init_kvpe_cache(
                kvpe_cache_head_dim=hf_config.index_head_dim,
                mesh_device=mesh_device,
                seq_len=seq_len,
                mesh_shape=list(params.mesh_shape),
                sp_axis=params.sp_axis,
                num_kvpe_cache_layers=num_index_layers,
                num_users=self.kv_cache_slots(params),
                dtype=index_dtype,
                tp_axis=kv_tp_axis,
                bank_aligned=bank_aligned,
            )
        )
        return MlaKvCaches(kvpe=kvpe_cache, index=index_cache)

    def kv_cache_slot_rows(self, hf_config, params) -> tuple[int, bool]:
        """(positions per cache slot, whether each slot must start on DRAM bank 0): ``max_seq_len`` slots, aligned
        for the paged KV migration that reads them."""
        return params.max_seq_len, True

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
