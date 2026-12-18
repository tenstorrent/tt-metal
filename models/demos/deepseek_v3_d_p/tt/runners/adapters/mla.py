# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""``MLAPrefillAdapter`` — shared adapter base for the DeepSeek-V3 model family.

DeepSeek-V3 and Kimi-K2.7 share one architecture (MLA attention + MoE) and one TT
implementation (``TtPrefillTransformer`` driven by ``TtPrefillRuntime``); they
differ only in static dimensions, default paths, HF-config quirks, and a couple of
device knobs. The adapter is pure glue: it tells the engine where this model's
config / weights / trace live and how to build its runtime. All operational behavior
(running a chunk, the KV layout, the migration table, PCC) lives on the runtime
(``TtPrefillRuntime``) the build returns; the engine drives those + owns all comms.

Concrete models (``deepseek_v3.py``, ``kimi_k2_7.py``) subclass this and set the
identity / default-path attributes, overriding a method only where they genuinely
diverge (e.g. Kimi's L1-small routing semaphores). A non-MLA architecture subclasses
``PrefillModelAdapter`` directly and builds its own runtime.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.adapter import PrefillModelAdapter, PrefillRunParams
from models.demos.common.prefill.runners.stage_layout import has_multi_host_stage
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import mesh_cache_key

# NOTE: the heavy model stack (TtPrefillRuntime / TtPrefillTransformer, the MoE gate, transformers'
# AutoConfig) is imported lazily inside the methods that need it. This keeps `import ...adapters` cheap
# enough for the H2D producers, which only read an adapter's path/trace attributes and must NOT pull in
# the device/model modules.


def unwrap_multimodal_config(cfg):
    """Unwrap a multimodal wrapper config (Kimi K2.7-Code) to its inner text_config.

    The LM fields the rest of the code reads (hidden_size, n_routed_experts, ...)
    live under ``text_config``. Also stubs ``quantization_config.weight_block_size``
    when missing so the dequant helper's eager read doesn't fail on a pre-dequantized
    checkpoint. A no-op for a plain (non-wrapped) config such as DeepSeek's.
    """
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        logger.info(f"Unwrapping multimodal wrapper config (inner model_type={cfg.text_config.model_type})")
        cfg = cfg.text_config
    qc = getattr(cfg, "quantization_config", None)
    if isinstance(qc, dict) and not qc.get("weight_block_size"):
        qc["weight_block_size"] = [128, 128]
        logger.info("Stubbed quantization_config.weight_block_size for pre-dequantized checkpoint")
    return cfg


class MLAPrefillAdapter(PrefillModelAdapter):
    """DeepSeek-V3-family prefill adapter (MLA + MoE over TtPrefillRuntime)."""

    # Missing TTNN cache pieces are converted from the HF checkpoint (PREFILL_HF_MODEL) at start-up, which needs the
    # DeepSeek-V3 HF key layout (see tt/runners/weight_categories.py). A model whose checkpoint differs sets False.
    builds_missing_weight_cache = True
    # Model name the TTNN weight-cache directory is named after; None = ``name``. A variant that reads another
    # model's cache unchanged (GLM-5.4 reads GLM-5.3's) names that model, so no directory of its own is created.
    weight_cache_model: Optional[str] = None

    def fabric_payload_size(self) -> int:
        from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import moe_fabric_payload_size

        return moe_fabric_payload_size(self.model_config)

    # ------------------------------------------------------------------
    # HF config
    # ------------------------------------------------------------------
    def load_hf_config(self):
        from transformers import AutoConfig

        model_path = os.environ.get("PREFILL_HF_MODEL") or self.hf_model_default
        logger.info(f"Loading HF config for model={self.name!r} from {model_path}")
        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        return unwrap_multimodal_config(cfg)

    @property
    def hf_model_path(self) -> str:
        """The checkpoint missing weight-cache pieces are built from: PREFILL_HF_MODEL > ``env_var`` > the default."""
        return os.environ.get("PREFILL_HF_MODEL") or os.environ.get(self.env_var, "") or self.hf_model_default

    # ------------------------------------------------------------------
    # Weight cache
    # ------------------------------------------------------------------
    def weight_cache_path(self, mesh_shape: tuple, sp_axis: int = 0) -> Optional[Path]:
        """Mirror the pytest weight_cache_path layout so the runner reads the same
        files the cache-populate run wrote:
          $PREFILL_TTNN_CACHE / {name}_{arch}_{N}dev / weight_cache_key(mesh_shape, sp_axis)
        Defaults to ``ttnn_cache_default``; None only if explicitly empty."""
        env_cache = os.environ.get("PREFILL_TTNN_CACHE", self.ttnn_cache_default)
        if not env_cache:
            return None
        arch = "bh" if is_blackhole() else "wh"
        num_devices = ttnn.get_num_devices()
        if has_multi_host_stage():
            # A [RING,RING] seam stage's mesh spans two hosts, so this process sees only its own half of the
            # chips; the cache is keyed by the stage mesh, which every stage of the run shares.
            num_devices = int(mesh_shape[0]) * int(mesh_shape[1])
        model = self.weight_cache_model or self.name
        path = Path(env_cache) / f"{model}_{arch}_{num_devices}dev" / self.weight_cache_key(mesh_shape, sp_axis)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def weight_cache_key(self, mesh_shape: tuple, sp_axis: int) -> Path:
        """The cache's path below the model directory: ``{rows}x{cols}[_sp1]`` (``mesh_cache_key``; ``mesh_shape``
        is (axis 0, axis 1)). A model whose cache producer keys it otherwise overrides this."""
        return Path(mesh_cache_key(mesh_shape, sp_axis))

    # ------------------------------------------------------------------
    # KV cache + runtime build
    # ------------------------------------------------------------------
    def allocate_kv_cache(self, *, mesh_device, hf_config, params: PrefillRunParams) -> MlaKvCaches:
        """Allocate the MLA kvpe KV cache (qk_rope_head_dim + kv_lora_rank per token; one shared cache of
        num_users * num_layers user-major slots). Dense MLA has no indexer cache, so ``index`` stays None.
        ``params.tp_shard_kv`` stripes it over SP*TP instead of TP-replicating it. The engine owns the
        returned cache and passes it into every runtime call."""
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import allocate_mla_kvpe_cache

        return MlaKvCaches(
            kvpe=allocate_mla_kvpe_cache(
                mesh_device=mesh_device,
                hf_config=hf_config,
                max_seq_len=params.max_seq_len,
                mesh_shape=params.mesh_shape,
                sp_axis=params.sp_axis,
                num_layers=params.num_layers,
                num_users=self.kv_cache_slots(params),
                tp_axis=params.tp_axis if self._dense_tp_shard_kv(params) else None,
                bank_aligned=True,
            )
        )

    def kv_cache_slot_rows(self, hf_config, params) -> tuple[int, bool]:
        """(positions per cache slot, whether each slot must start on DRAM bank 0) of the DSA caches
        (allocate_dsa_kv_caches): ``max_seq_len`` slots, aligned for the paged KV migration that reads them."""
        return params.max_seq_len, True

    def allocate_dsa_kv_caches(self, *, mesh_device, hf_config, params: PrefillRunParams) -> MlaKvCaches:
        """The caches of a sparse (DSA) MLA stage (GLM-5.3, Mistral Large 4), for their allocate_kv_cache. Two device
        caches, returned as a KvCaches tuple (the runner hands the whole tuple to every runtime call; the runtime
        pulls index 0 as the primary KV cache and index 1 as the secondary index cache):

          * index 0 — the MLA KVPE cache sparse_sdpa reads natively, in the adapter's sparse format
            (resolve_sparse_kv_cache_format); never the dense bf8/TILE cache. One slot per layer, a layer that
            attends to another layer's KV (kv_source_layers, utils/kv_sharing.py) included: it writes the
            source's record into its own slot.
          * index 1 — the lightning-indexer's per-user block-cyclic KEY cache (bfp8 or bfp4 TILE, ``index_head_dim``
            wide). Cross-layer indexer reuse (``indexer_types``): only ``full`` layers own an indexer and write
            this cache (``shared`` layers reuse a prior full layer's top-k and never write), so it is sized to the
            FULL-layer count, not all layers — each full layer writes its compacted rank slot (see
            ``TtIndexer``). Like the KVPE cache it holds THIS pipeline stage only, so its slots are
            numbered from this stage's first full layer and the migration table needs no extra stride.
            ``full_indexer_rank`` degenerates to the layer count without an ``indexer_types`` map
            (every layer is full). None on a stage of only shared layers (GLM-5.4's loop pass-2 stage): it runs no
            indexer.

        Each slot holds kv_cache_slot_rows' positions. The engine owns both, exactly like the dense KVPE cache."""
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

    def packed_forward_chunks(self, params: PrefillRunParams) -> int:
        """Chunks per forward the runtime packs: params.forward_chunks when this adapter's runtime serves
        prefill_forward, else 1 (the runner runs a forward of several chunks one chunk at a time)."""
        return params.forward_chunks if self.supports_packed_forward else 1

    def kv_cache_slots(self, params: PrefillRunParams) -> int:
        """User slots to allocate in every KV cache: the runtime's cache_num_users (num_users, plus the traced
        packed forward's scratch slot past them). The engine still addresses and migrates num_users slots."""
        from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import kv_cache_slots

        return kv_cache_slots(
            params.num_users, forward_chunks=self.packed_forward_chunks(params), use_trace=params.use_trace
        )

    def _dense_tp_shard_kv(self, params: PrefillRunParams) -> bool:
        """The one predicate both the cache allocation and the model's reader key on."""
        assert (
            not params.tp_shard_kv or self.supports_tp_shard_kv
        ), f"tp_shard_kv requested but model {self.name!r} does not support it (supports_tp_shard_kv=False)"
        return params.tp_shard_kv

    def build_runtime(self, *, mesh_device, hf_config, params: PrefillRunParams):
        """Construct the MLA model and return the runtime. The runtime (TtPrefillRuntime)
        is stateless w.r.t. the KV cache — the engine allocates it (allocate_kv_cache) and
        passes it into each runtime call; the runtime knows the layout to read/write it."""
        from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
        from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
        from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntimeConfig

        # Per-axis CCL topology derived from the opened fabric: Ring on a physically-wrapped axis
        # (FABRIC_2D_TORUS_{X,Y,XY}), Linear otherwise. Querying the active fabric keeps topology
        # consistent with what open_mesh_device set. (sp_axis_0, tp_axis_1).
        topology = per_axis_topology(mesh_device=mesh_device)
        logger.info(f"Per-axis CCL topology (sp, tp) = {topology}")

        runtime_config = TtPrefillRuntimeConfig(
            num_layers=params.num_layers,
            max_seq_len=params.max_seq_len,
            mesh_shape=params.mesh_shape,
            chunk_size=params.chunk_size,
            # Only an adapter whose runtime serves prefill_forward packs; otherwise the runner runs a forward of
            # several chunks as prefill_chunk per chunk, on a one-chunk runtime.
            forward_tokens_budget=(
                params.forward_chunks * params.chunk_size if self.packed_forward_chunks(params) > 1 else None
            ),
            num_users=params.num_users,
            sp_axis=params.sp_axis,
            tp_axis=params.tp_axis,
            num_links=params.num_links,
            topology=topology,
            capacity_factor=params.capacity_factor,
            gate_fallback_mode=GateComputeMode[params.gate_mode_name],
            weight_cache_path=params.weight_cache_path,
            model_cfg=self.model_config,
            first_layer_idx=params.first_layer_idx,
            is_first_rank=params.is_first_rank,
            is_last_rank=params.is_last_rank,
            kv_only_last_layer=params.kv_only_last_layer,
            dflash_enabled=params.dflash_enabled,
            dflash_checkpoint_path=params.dflash_checkpoint_path,
            mtp_levels=params.mtp_levels,
            mtp_decode_levels=params.mtp_decode_levels,
            routing_use_l1_small_for_semaphores=self.routing_use_l1_small_for_semaphores,
            sparse_kv_cache_format=self.resolve_sparse_kv_cache_format(params.sparse_kv_cache_format),
            use_trace=params.use_trace,
            overlap_shared_expert_with_dispatch=params.overlap_shared_expert_with_dispatch,
            tp_shard_kv=True if self._dense_tp_shard_kv(params) else None,
            build_missing_cache=self.builds_missing_weight_cache,
            hf_model_path=self.hf_model_path,
        )
        return self._new_runtime(
            mesh_device=mesh_device, hf_config=hf_config, params=params, runtime_config=runtime_config
        )

    def _new_runtime(self, *, mesh_device, hf_config, params: PrefillRunParams, runtime_config):
        """The runtime over ``runtime_config`` (cache-only: empty state_dict). A model with its own runtime class
        (GLM-5.4) overrides this."""
        from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

        return TtPrefillRuntime(
            mesh_device=mesh_device,
            hf_config=hf_config,
            state_dict={},
            config=runtime_config,
        )
