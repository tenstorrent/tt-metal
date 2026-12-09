# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Kimi-K3 MLA + MoE adapter.

Kimi-K3 is a **hybrid**: 93 layers, of which only 24 are full-attention (MLA) layers and 69 are KDA
linear-attention layers. Both arms exist here now, so the model is served end to end: this adapter
is registered in ``models/demos/common/prefill/adapter.py:ADAPTER_PATHS`` and ``PREFILL_MODEL=kimi_k3``
selects it.

It subclasses ``MLAPrefillAdapter`` for the config/cache/reference plumbing. The inherited
``allocate_kv_cache`` would size the cache to ``params.num_layers``, which is wrong for a stack
where only 24 of 93 layers own a slab, so this class overrides it -- along with ``build_runtime``,
``num_kv_cache_layers``, ``kv_slot_layer_ids``, ``layer_split_boundaries`` and
``pipeline_activation_planes`` -- to answer in MLA-slot space. The same override also allocates the
KDA layers' migration state (``KimiK3KvCaches.kda_states``), which ``TtKimiK3Runtime`` exposes as
migration stages 1 and 2 next to kvpe at 0 (issue #57403); on Kimi-K3.1 the DSA index cache is stage 1
and the KDA state moves to 2 and 3.

MoE scope (issue #51336): the latent-MoE structure -- routed experts at the reduced 3584 hidden,
896 experts / top-16, a latent RMSNorm, and one shared expert at 6144. Every FFN site runs the
checkpoint's **SiTU-GLU** on device: the routed experts through the fused kernel (#51351), the
shared expert and the layer-0 dense FFN through ttnn-level softcap/sigmoid/multiply (#53625), which
is correct but not yet tuned at their 6144 / 33792 widths. One deliberate limit remains:
  * in the MoE unit tests only the **gate** uses real checkpoint weights; experts, shared expert
    and the latent projections use seeded random weights, because everything routed is MXFP4 in
    the published checkpoint. Device PCC there is TT-vs-torch on identical seeded weights. The
    served model reads the dequantized export, which is why ``supports_pretrained`` is True.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Callable

from loguru import logger

from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config, kimi_k3_hf_config
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mla import MLAPrefillAdapter


class KimiK3Adapter(MLAPrefillAdapter):
    # --- identity ---
    name = "kimi_k3"
    model_config = KimiK3Config
    # Repo-local, dot-free (transformers' trust_remote_code import chokes on "." in a path). The dir
    # holds the TRIMMED upstream MLA reference, not a loadable full-model checkpoint.
    hf_model_default = "models/demos/deepseek_v3_d_p/reference/kimi_k3"
    default_gate_mode = "DEVICE_FP32"  # single expert group, as Kimi-K2.7
    builds_missing_weight_cache = False  # LatentMoE: the checkpoint reader has no latent-projection tensors

    # Single expert group + device gate: route routing-all-gather semaphores to L1_SMALL. Inherited
    # from the Kimi family; inert for the MLA-only tests but correct if a runtime is ever built.
    routing_use_l1_small_for_semaphores = True

    # Packed forwards (PREFILL_FORWARD_TOKENS_BUDGET > chunk size): TtKimiK3Runtime.prefill_forward. No indexer, so
    # supports_packed_forward_indexer_indices stays off. Traced, with each chunk's layers acked over D2H
    # (test_k3_prefill_multiuser), as kimi_k3_packed.json drives it through the runner on two pipeline ranks
    # (run_multirank_pcc.sh kimi_k3 sc1 --variant packed).
    supports_packed_forward = True
    supports_packed_forward_trace = True
    supports_packed_forward_d2h_acks = True

    # Image rows spliced into the first rank's token embeddings (kimi_k3/media_splice.py). K3.1 inherits this.
    # The reader is the media embedding store (Mooncake), or the stub reader with PREFILL_MEDIA_STUB_EMBEDDINGS=1
    # (_open_media_reader). The vision encoder is not started here. Traced media is K3.1's only
    # (supports_traced_media): K3's packed trace is not runner-driven, so prefill_runner.py refuses
    # PREFILL_MEDIA_MAX_REFS together with PREFILL_USE_TRACE for K3.
    supports_media = True

    # Dedups the MLA KV cache only. PREFILL_TP_SHARD_KV=0 rolls back to the TP-replicated cache.
    supports_tp_shard_kv = True
    tp_shard_kv_default = True

    # D2D relay with inter-mesh fabric traffic on VC0, as GLM-5.3. TT_METAL_FABRIC_DISABLE_INTERMESH_VC=0 rolls back.
    d2d_relay_default = True

    # RadixArk's Kimi-K3-DSpark: a DFlash-style drafter (num_target_layers=93) tapping 7/23/51/67/83.
    # Its golden is keyed to prefill_trace_default's prompt, so the two move together.
    #
    # DFlash2 (lightseekorg/kimi-k3-dflash2, MLA, taps 19/37/66/78/90) attaches the same way: point
    # DFLASH_HF_MODEL (or dflash_checkpoint_path) at its checkpoint and the runtime picks the MLA drafter from
    # its config.json (DFlashDrafterConfig.hf_attention_mode), writing one 576-wide latent cache that migrates
    # as the "dflash_latent" table config. Its golden is a latent_cache.safetensors (dflash_kv_validation) set
    # via PREFILL_DFLASH_GOLDEN_KV_DIR. Not the default: no K3 DFlash2 checkpoint or golden is staged yet, and
    # the DSpark golden below is what CI checks. Swap both defaults together once they are. (Kimi-K3.1's
    # DFlash2 is released and has its own taps: see KimiK31Adapter.)
    supports_dflash = True
    # The drafter partial is one more handoff plane (TtKimiK3Runtime._pack_activation), not a 2H width.
    dflash_partial_separate_plane = True
    dflash_model_default = "/mnt/weka/model-weights/llm/moonshotai/Kimi-K3-DSpark"
    dflash_golden_default = (
        "/mnt/models/deepseek-prefill-cache/golden/structured_traces/k3_dspark_trace_55k/structured_kv"
    )

    # --- test metadata ---
    hf_repo_id = "moonshotai/Kimi-K3"
    env_var = "KIMI_K3_HF_MODEL"
    default_local_path = Path("models/demos/deepseek_v3_d_p/reference/kimi_k3")
    # The download fallback fetches layers 0..N-1, and pretrained_mla_layer is 3.
    num_layers_to_download = 4
    ref_cache_env = "TT_KIMI_K3_PREFILL_HOST_REF_CACHE"
    mla_ref_cache_env = "KIMI_K3_MLA_REF_CACHE"
    ttnn_cache_env = "TT_KIMI_K3_PREFILL_TTNN_CACHE"
    # Kimi-K3 is NoPE: the KV cache's second half carries no rotation, so scoring it against the
    # golden must NOT re-base to the device's Meta interleave. With the RoPE default the nope half
    # still reads ~0.999 while the pe half collapses to ~0.02 -- a broken comparison that looks
    # exactly like a broken model.
    kv_pe_interleave = False
    l1_small_size = KimiK3Config.L1_SMALL_SIZE
    # Kimi-K3's (and K3.1's) MoE layers run on the MoE block (moe_impl.py).
    moe_impl = "block"
    # The MoE block's persistent words' slab a core: its busiest cores are the head's ports at chunk 5120 (4x4 SP-axis-1
    # stage and 8x4): the mailbox, the x gather's and routing exchange's words, the padded-forward metadata (64 B
    # aligned), the combine barrier, the dispatch semaphores and the router iteration words - 1696 B, plus 16. It sits in
    # L1_SMALL at the top of L1, above ring_mla's static CBs: every byte here is a byte less for them.
    moe_block_words_slab = 1712
    # `weight_cache_path` appends `{name}_{arch}_{N}dev/<checkpoint-id>/mesh{R}x{C}.tpaxis{T}`
    # (`weight_cache_key`), so this is the root only: the cache generator keys it by checkpoint, so a
    # different one cannot silently load another's tensors, and by TP axis, so either SP axis finds its own.
    ttnn_cache_default = "/mnt/weka/model-cache/scratch/moonshotai/Kimi-K3-Cache/Kimi-K3-Cache-prefill"
    # The runner prints this and the producer reads it only when PCC checking is on. Kimi-K3 has no
    # full-depth golden — the 1M trace records decoder_output for layers 0..24 of 93 — so a runner
    # run cannot check end-to-end accuracy and must not pretend to. It is named here because the
    # runner reads the attribute unconditionally at config-print time.
    # `stable/`, not `scratch/` -- see the GOLDEN_ROOT note in tests/kimi_k3/golden.py.
    prefill_trace_default = "/mnt/weka/model-cache/stable/deepseek-prefill-cache/golden/k3_vllm_code_debug_1M"
    # Loading the staged checkpoint wholesale needs an MXFP4 -> bf16 dequantizer that does not exist
    # yet, so the full-transformer fixtures stay skipped. The MoE gate is exempt: it is unquantized and read
    # through a prefix-filtered safe_open.
    # The dequantized export stores routed experts as plain bf16, so no MXFP4 dequantizer is
    # needed; the loader accepts both `language_model.model.` and `model.` key roots.
    supports_pretrained = True
    # MLA alone is loadable: quantization_config.ignore covers self_attn, so those weights are bf16.
    # The first full-attention layer, not 0 -- layers 0-2 are KDA and hold no MLA tensors.
    pretrained_mla_layer = KimiK3Config.mla_layer_ids()[0]
    mla_trace_defaults = (
        "/mnt/weka/model-cache/stable/deepseek-prefill-cache/golden/structured_traces/kimi_k3_100k_vllm",
    )
    # Left as None: shared_path feeds conftest's state_dict fixture, which pytest would resolve --
    # loading all 1.5 TB -- before the supports_pretrained skip in the fixture body runs.
    shared_path = None

    # Device vs upstream KimiSparseMoeBlock. Held at the TtMoe test_kimi_k3_moe's final_output_pcc (removed): the two
    # compare the same device tensor against references that agree to 2e-5, so they measure the same
    # thing and cannot carry different bars. The 8x4 value is 0.9696 (reference 0.969567,
    # final_output 0.969585) -- 8x4 spreads 896 experts over 32 chips instead of 8, so the top-16
    # combine accumulates across 4x as many chips in the bf8 latent space than on the 2x4 proxy
    # (0.995693). 0.965 keeps the usual ~0.005 of margin.
    #
    # Moving the routed experts onto SiTU-GLU did not cost anything here: 8x4 went 0.969434 ->
    # 0.969567 and 2x4 0.995692 -> 0.995693. K3's realistic activations sit well inside both tanh
    # caps, so the bf4 accuracy cost that _K3_SATURATION_CASES documents does not arise at these
    # scales.
    moe_pcc_threshold = 0.965

    @property
    def config_builder(self) -> Callable:
        """Hand-built config: upstream ``modeling_kimi_linear.py`` raises ImportError without
        ``fla-core``, so ``AutoConfig`` cannot load ``model_type: kimi_linear`` here."""
        return kimi_k3_hf_config

    @property
    def reference_attention_cls(self):
        from models.demos.deepseek_v3_d_p.reference.kimi_k3.modeling_kimi_k3_mla import KimiMLAAttention

        return KimiMLAAttention

    @property
    def reference_moe_cls(self):
        """K3's MoE block: DeepSeek-V3's, wrapped in the shared low-rank latent projection pair.

        The block applies one activation to routed and shared experts alike, which matches the
        device: ``run_reference_moe`` builds it with hidden_act="situ" for both halves.
        """
        from models.demos.deepseek_v3_d_p.reference.kimi_k3.modeling_kimi_moe import KimiSparseMoeBlock

        return KimiSparseMoeBlock

    def allocate_kv_cache(self, *, mesh_device, hf_config, params):
        """Size the KV cache to this rank's FULL-ATTENTION layers, not its layers.

        The inherited allocator takes `params.num_layers` and would reserve 93 slots per user for a
        model that writes 24. Worse, the slot arithmetic downstream
        (`cache_user_id * layer_num + cache_layer_idx`) is computed against whatever count the cache
        was sized to, so an oversized cache is not merely wasteful — it puts every user's rows at
        the wrong stride.

        The count is rank-local. `KimiK3Config.mla_kv_slot()` returns the model-wide slot and is the
        wrong tool here for any rank with `first_layer_idx > 0`; `KimiK3LayerSchedule` is the
        rank-local one. See `tt/kimi_k3/layer_schedule.py`.

        A K3 rank can legitimately hold ZERO full-attention layers — a 1-layer bring-up run is layer
        0, which is KDA, and then there is no KV cache to allocate; the KDA state slabs still are.

        The config decides what a full-attention layer stores. Kimi-K3's MLA is dense: a bf8 TILE kvpe
        cache (its adapter declares no sparse format). Kimi-K3.1's are Gated DSA layers (the config
        carries the indexer): sparse_sdpa reads the kvpe natively, so it is in the adapter's sparse
        format (scaled FP8 by default), and each layer's indexer writes its keys to a second, bf8 TILE
        ``index_head_dim``-wide cache (as GLM-5.3). Every DSA layer owns its indexer, so the index cache
        has the kvpe cache's slabs, slot for slot, and the same SP/TP split.
        """
        import ttnn
        from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KdaStates
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.kda_geometry import kimi_k3_kda_geometry
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.layer_schedule import KimiK3LayerSchedule
        from models.demos.deepseek_v3_d_p.tt.mla.indexer import resolve_has_indexer
        from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import KimiK3KvCaches
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
            MlaKvCacheFormat,
            init_kvpe_cache,
            init_mla_kv_cache,
        )

        has_indexer = resolve_has_indexer(hf_config)
        kvpe_format = MlaKvCacheFormat(
            self.resolve_sparse_kv_cache_format(params.sparse_kv_cache_format) or MlaKvCacheFormat.BFP8_TILE
        )
        if has_indexer == (kvpe_format == MlaKvCacheFormat.BFP8_TILE):
            raise ValueError(
                f"{self.name}: a {'DSA' if has_indexer else 'dense MLA'} model cannot use a {kvpe_format} kvpe "
                "cache; sparse_sdpa reads only sparse formats and the dense MLA path only bf8 TILE"
            )
        # Sparse ttMLA always writes and gathers TP-deduped kvpe and index caches; a TP-replicated allocation would
        # be written in the deduped layout with nothing to catch it.
        if has_indexer and not self._dense_tp_shard_kv(params):
            raise ValueError(f"{self.name}: DSA layers need TP-deduped KV caches; set tp_shard_kv")

        schedule = KimiK3LayerSchedule.build(KimiK3Config, params.first_layer_idx, params.num_layers)
        kvpe = index = None
        if schedule.num_mla_layers > 0:
            split = dict(
                mesh_device=mesh_device,
                seq_len=params.max_seq_len,
                mesh_shape=params.mesh_shape,
                sp_axis=params.sp_axis,
                num_kvpe_cache_layers=schedule.num_mla_layers,
                # num_users, plus the traced packed forward's scratch slot when the runtime packs under trace. The KDA
                # slabs below stay at num_users: their copies skip the scratch slot on device.
                num_users=self.kv_cache_slots(params),
                tp_axis=params.tp_axis if self._dense_tp_shard_kv(params) else None,
                bank_aligned=True,
            )
            kvpe = init_mla_kv_cache(cache_format=kvpe_format, hf_config=hf_config, **split)
            if has_indexer:
                index = init_kvpe_cache(kvpe_cache_head_dim=hf_config.index_head_dim, dtype=ttnn.bfloat8_b, **split)

        # The KDA carries' one store: a consolidated slab per state kind over this rank's KDA layers and
        # every slot, allocated from the config alone and handed to the model at compile(). Allocated
        # after the KV cache so both bases stay stable and low.
        kda_states = None
        kda_layer_ids = schedule.rank_kda_layer_ids()
        if kda_layer_ids:
            geometry = kimi_k3_kda_geometry(params.mesh_shape, params.sp_axis, params.tp_axis)
            kda_states = KdaStates.allocate(mesh_device, geometry, layer_ids=kda_layer_ids, num_slots=params.num_users)
        return KimiK3KvCaches(kvpe=kvpe, index=index, kda_states=kda_states)

    def layer_split_boundaries(self, num_layers: int):
        """Pipeline ranks may only start on an AttnRes block boundary.

        AttnRes seals every `ATTN_RES_BLOCK_SIZE` layers, and a rank starting at layer `F` inherits
        exactly `F // 12` sealed snapshots from upstream. Constraining `F` to a multiple of 12 makes
        that count static, which is what lets the cross-rank activation handoff have a fixed width
        instead of one that depends on where the split landed. GLM-5.3 constrains its splits for the
        same class of reason.
        """
        block = KimiK3Config.ATTN_RES_BLOCK_SIZE
        return {boundary for boundary in range(0, num_layers + 1, block)}

    @property
    def transformer_cls(self):
        """The model class the shared chunked-prefill harness should build.

        `run_chunked_transformer_updated` constructs a transformer directly rather than going
        through a runtime, so the `MODEL_CLS` seam on `TtKimiK3Runtime` does not reach it. Kimi-K3
        cannot use `TtPrefillTransformer`: its schedule is hybrid (only 24 of 93 layers are MLA), it
        carries KDA recurrent state, and its residual is a block-structured AttnRes walk.
        """
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.transformer import TtKimiK3Transformer

        return TtKimiK3Transformer

    def num_kv_cache_layers(self, num_layers: int) -> int:
        """How many KV slabs `num_layers` of this model actually need.

        Dense models answer `num_layers`. Kimi-K3 writes a slab only on full-attention layers, so a
        24-layer slice needs 6, not 24 — the same assumption that makes `build_kv_chunk_table`
        reject the model outright (#54892).
        """
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.layer_schedule import KimiK3LayerSchedule

        return KimiK3LayerSchedule.build(KimiK3Config, 0, num_layers).num_mla_layers

    def kv_slot_layer_ids(self, num_layers: int):
        """Cache slot -> GLOBAL layer index, for scoring KV against a golden keyed by layer.

        A hybrid model's slot is not its layer: 24 layers occupy 6 slots holding 3/7/11/15/19/23.
        Taking the head of `mla_layer_ids` is the tempting shortcut and is wrong for any rank that
        does not start at layer 0 (#54843); this derives the mapping from the schedule instead.
        """
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.layer_schedule import KimiK3LayerSchedule

        schedule = KimiK3LayerSchedule.build(KimiK3Config, 0, num_layers)
        return [
            schedule.global_index(local) for local, slot in enumerate(schedule.kv_slot_of_local) if slot is not None
        ]

    def pipeline_activation_planes(self, boundary_layer_idx: int) -> int:
        """The live stream, plus one plane per AttnRes snapshot sealed before this boundary.

        A read scores the live sum against every sealed snapshot, and the snapshots for layers
        upstream of the boundary are produced on another rank — nothing on this side can recompute
        them, so they ride the payload. `layer_split_boundaries` keeps `boundary_layer_idx` a
        multiple of the block size, which is what makes this count exact rather than approximate.
        """
        return 1 + boundary_layer_idx // KimiK3Config.ATTN_RES_BLOCK_SIZE

    # --- migration table configs: kvpe, the DSA index cache on K3.1, then KDA recurrent and convolution ---
    # K3: 0 kvpe / 1 recurrent / 2 convolution. K3.1: 0 kvpe / 1 index / 2 recurrent / 3 convolution.
    kda_golden_default = (
        "/mnt/weka/model-cache/stable/deepseek-prefill-cache/golden/structured_traces/k3_vllm_code_debug_1M_head_tail"
    )

    @functools.cached_property
    def _table_kinds(self) -> tuple[str, ...]:
        """Table config order, as `TtKimiK3Runtime.kv_migration_stages` emits it. The index cache is there
        exactly when the config has the DSA indexer, the same test `allocate_kv_cache` sizes it by."""
        from models.demos.deepseek_v3_d_p.tt.mla.indexer import resolve_has_indexer

        index = ("index",) if resolve_has_indexer(self.load_hf_config()) else ()
        return ("kvpe", *index, "kda_recurrent", "kda_convolution")

    def cache_kind(self, config_id: int) -> str:
        """What table config `config_id` describes; consumers must not infer this from the config count."""
        kinds = self._table_kinds
        return kinds[config_id] if 0 <= config_id < len(kinds) else "other"

    def cache_layer_rows(self, config_id: int, num_layers: int) -> dict[int, int]:
        """Global layer -> published table row, for the layers `num_layers` deep that own a row.

        Every config is published on the model's layer axis (`kv_table_layer_rows` /
        `kda_table_layer_rows`), so the map is the identity over the layers of that config's kind. K3.1's
        index cache sits on the full-attention layers, as kvpe does: every DSA layer owns its indexer.
        """
        kind = self.cache_kind(config_id)
        if kind in ("kvpe", "index"):
            ids = KimiK3Config.mla_layer_ids()
        elif kind in ("kda_recurrent", "kda_convolution"):
            ids = KimiK3Config.kda_layer_ids()
        else:
            return {}
        return {layer: layer for layer in ids if layer < num_layers}

    def cache_head_dim(self, config_id: int):
        """Logical row width of a token-addressed cache (the chunk bytes tell its encoding); None for the KDA
        state, which has no token axis."""
        kind = self.cache_kind(config_id)
        if kind == "kvpe":
            return KimiK3Config.KV_LORA_RANK + KimiK3Config.QK_ROPE_HEAD_DIM
        if kind == "index":
            return self.model_config.INDEX_HEAD_DIM
        return None

    def layer_position_range(self, layer_idx: int, real_len: int) -> tuple[int, int]:
        """MLA layers migrate the request's tokens; a KDA layer migrates its whole state, the one window
        `[0, W)` its Snapshot configs span, whatever the prompt length.

        Rows past the model's layers are the drafter's context caches (93..97, see `_dflash_stages`): token
        caches written over `[0, real_len)`. A drafter whose layers all slide (DFlash2: 1024 tokens) reads
        nothing below `real_len - window` once decode resumes at `real_len`, so only that window moves,
        rounded down to a 32-token chunk -- the range tt-blaze's decode spec names for these layers
        (`blaze/models/dflash/kv_migration.py:latent_context_range`). Full history otherwise."""
        if layer_idx >= KimiK3Config.NUM_LAYERS:
            import json

            from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import drafter_context_window

            env_path = os.environ.get("DFLASH_HF_MODEL")
            path = env_path or self.dflash_model_default
            window = drafter_context_window(path) if path else None
            if window is None:
                if env_path:
                    try:
                        with open(os.path.join(env_path, "config.json")) as f:
                            json.load(f)
                    except (OSError, ValueError) as e:
                        logger.warning(
                            f"[{self.name}] DFLASH_HF_MODEL={env_path!r} config.json unreadable ({e}); "
                            "migrating full drafter history"
                        )
                return 0, real_len
            return max(0, real_len - window) // 32 * 32, real_len
        if layer_idx in KimiK3Config.mla_layer_ids():
            return 0, real_len
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.kda_geometry import kimi_k3_kda_geometry
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import kda_window

        # The window depends on the global head count only; any legal mesh gives the same value.
        return 0, kda_window(kimi_k3_kda_geometry((1, 1), sp_axis=0, tp_axis=1))

    def moe_block_checkpoint(self) -> Path:
        """The checkpoint the MoE block's non-routed weights and routed-expert cache key come from: $KIMI_K3_CKPT, else the
        prefill runner's $PREFILL_HF_MODEL (its K3 runs set only that)."""
        return Path(os.environ.get("KIMI_K3_CKPT") or os.environ.get("PREFILL_HF_MODEL") or "")

    def moe_block_nonrouted_weights(self, layer_idx: int, hf_config=None) -> dict:
        """The layer's gate, shared expert and latent pair for the MoE block, from moe_block_checkpoint (float32)."""
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import (
            GATE_KEYS,
            LATENT_KEYS,
            SHARED_EXPERT_KEYS,
            layer_prefix,
            load_tensors,
        )

        ckpt = self.moe_block_checkpoint()
        assert (ckpt / "model.safetensors.index.json").is_file(), f"MoE block: no {self.name} checkpoint at {ckpt}"
        p = layer_prefix(ckpt, layer_idx)
        keys = {f"g.{k}": p + v for k, v in GATE_KEYS.items()}
        keys.update({f"s.{k}": p + v for k, v in SHARED_EXPERT_KEYS.items()})
        keys.update({f"l.{k}": p + v for k, v in LATENT_KEYS.items()})
        t = load_tensors(ckpt, keys)
        return {
            "router_weight": t["g.weight"].float(),
            "router_bias": t["g.e_score_correction_bias"].float(),
            "gate": t["s.gate_proj"].float(),
            "up": t["s.up_proj"].float(),
            "down": t["s.down_proj"].float(),
            "latent_down": t["l.down_proj"].float(),
            "latent_up": t["l.up_proj"].float(),
            "latent_norm": t["l.norm"].float(),
        }

    def weight_cache_key(self, mesh_shape: tuple, sp_axis: int) -> Path:
        """``<checkpoint-id>/mesh{R}x{C}.tpaxis{1 - sp_axis}``, as the cache generator writes it, for the checkpoint
        missing pieces are built from (``hf_model_path``; run_multirank_pcc.sh exports PREFILL_HF_MODEL and keys its
        check by it).
        """
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.cache_layout import checkpoint_cache_key

        checkpoint = Path(self.hf_model_path)
        assert (checkpoint / "model.safetensors.index.json").is_file(), (
            f"{self.name}: the weight cache is keyed by checkpoint, and there is none at '{checkpoint}' "
            "(set PREFILL_HF_MODEL)"
        )
        return checkpoint_cache_key(checkpoint, mesh_shape, 1 - sp_axis)

    def moe_block_routed_cache(self, mesh_shape: tuple, sp_axis: int = 0):
        """K3's TtMoe tensorbin cache for this mesh (weights.cache_root), keyed by moe_block_checkpoint."""
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import cache_root

        path = cache_root(self.moe_block_checkpoint(), tuple(mesh_shape), 1 - sp_axis)
        assert path is not None, "MoE block: the routed experts come from the TtMoe cache, and it is off"
        return path

    def load_hf_config(self):
        """The Kimi-K3 config, hand-built rather than loaded through `AutoConfig`.

        Kimi-K3's `model_type` is `kimi_linear`, and the checkpoint's remote code
        (`modeling_kimi_linear.py`) raises `ImportError` at module import without `fla-core`, which
        is not installed here — `AutoConfig(trust_remote_code=True)` therefore fails before it can
        return anything. `kimi_k3_hf_config` carries the same attributes the MLA and MoE paths read.
        `max_seq` is a placeholder; the runner overwrites `max_seq_len` on the result. Goes through
        `config_builder`, so a variant (Kimi-K3.1) swaps the config there alone.
        """
        return self.config_builder()

    def build_runtime(self, *, mesh_device, hf_config, params):
        """Construct the Kimi-K3 stack and return its runtime.

        Mirrors `MLAPrefillAdapter.build_runtime` — the runtime is stateless with respect to the KV
        cache, which the engine allocates and passes in — but drives `TtKimiK3Runtime`, whose
        `MODEL_CLS` is `TtKimiK3Transformer`. The transformer builds its own AttnRes walk from the
        weight cache; nothing here needs to supply a residual factory, and supplying a plain one
        would silently cost both accuracy and the 2N read sites that dominate its cost.
        """
        from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
        from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
        from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
        from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntimeConfig

        topology = per_axis_topology(mesh_device=mesh_device)
        logger.info(f"Kimi-K3 per-axis CCL topology (sp, tp) = {topology}")

        runtime_config = TtPrefillRuntimeConfig(
            num_layers=params.num_layers,
            max_seq_len=params.max_seq_len,
            mesh_shape=params.mesh_shape,
            chunk_size=params.chunk_size,
            # As MLAPrefillAdapter.build_runtime: without it the runtime packs nothing, while the runner sizes its
            # sockets and staging for the whole forward.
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
            routing_use_l1_small_for_semaphores=self.routing_use_l1_small_for_semaphores,
            sparse_kv_cache_format=self.resolve_sparse_kv_cache_format(params.sparse_kv_cache_format),
            use_trace=params.use_trace,
            overlap_shared_expert_with_dispatch=params.overlap_shared_expert_with_dispatch,
            tp_shard_kv=True if self._dense_tp_shard_kv(params) else None,
        )
        # Opened before the weights load, so a bad store config fails in seconds, as in MiniMax-M3's adapter.
        media_embedding_reader = self._open_media_reader(hf_config, params)
        try:
            return TtKimiK3Runtime(
                mesh_device=mesh_device,
                hf_config=hf_config,
                state_dict={},
                config=runtime_config,
                media_embedding_reader=media_embedding_reader,
            )
        except BaseException:
            if media_embedding_reader is not None:
                try:
                    media_embedding_reader.close()
                except Exception:
                    logger.exception("[kimi_k3] closing the media embedding reader after a failed build")
            raise

    @staticmethod
    def _open_media_reader(hf_config, params):
        """The first rank's image-embedding reader, or None when this run takes no media.

        The same contract as MiniMax-M3's adapter, so a deployment's settings carry over: with
        ``params.media_max_refs`` (PREFILL_MEDIA_MAX_REFS) > 0 on the first rank, the Mooncake reader when
        PREFILL_MEDIA_STORE_MASTER is set, else the stub reader when PREFILL_MEDIA_STUB_EMBEDDINGS=1, else refuse.
        """
        if not (params.is_first_rank and params.media_max_refs):
            return None
        from models.common.multimedia_store.config import MediaEmbeddingStoreConfig

        media_store_config = MediaEmbeddingStoreConfig.from_env()
        if media_store_config is not None:  # imports Mooncake only when the store is on
            from models.common.multimedia_store.mooncake_store import MooncakeEmbeddingReader

            return MooncakeEmbeddingReader.open(media_store_config)
        if os.environ.get("PREFILL_MEDIA_STUB_EMBEDDINGS") == "1":
            from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_stub_reader import StubEmbeddingReader

            return StubEmbeddingReader(hf_config.hidden_size)
        raise ValueError(
            "PREFILL_MEDIA_MAX_REFS > 0 needs the media embedding store (PREFILL_MEDIA_STORE_MASTER) "
            "or PREFILL_MEDIA_STUB_EMBEDDINGS=1"
        )
