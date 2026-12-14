# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""The prefill-runner ↔ model boundary: ``PrefillModelAdapter``.

The prefill runner (``prefill_runner.py``) is a model-agnostic orchestration
engine: it owns rank topology, the layer split, the H2D/D2D sockets, the
the request serving loop, lease/reclaim, LayerAck, and shutdown. Everything that
differs per model lives behind a ``PrefillModelAdapter``.

To add a model you implement (or subclass) one adapter and register it; the
engine never imports a model class directly. See ``ADDING_A_PREFILL_MODEL.md``.

Two layers:
  * ``PrefillModelAdapter`` (here) — the abstract contract the engine calls, plus
    the model registry (``get_adapter`` / ``ADAPTER_PATHS``). Both are common.
  * A concrete adapter per model, living in that model's own package. The
    DeepSeek-V3 family ships a shared ``MLAPrefillAdapter`` base (MLA attention +
    MoE) with thin ``DeepSeekV3Adapter`` / ``KimiK27Adapter`` subclasses; a
    different architecture subclasses ``PrefillModelAdapter`` directly with its own
    KV layout. See ``docs/ADDING_A_PREFILL_MODEL.md``.

Import-safety: this module and every concrete adapter must stay light enough to
import in the serving process — NO reference-modeling / safetensors imports at
module load. The registry resolves a model name to its adapter class LAZILY (by
dotted path), so importing this common module never pulls any model's device /
runtime stack. The test-only reference-model handles are likewise exposed as
properties that import lazily.
"""

from __future__ import annotations

import importlib
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from transformers.configuration_utils import PretrainedConfig

    import ttnn


@dataclass(frozen=True)
class PrefillRunParams:
    """The resolved (env-derived) knobs the engine hands an adapter to build a
    runtime. The runner fills this once from the environment + per-rank layer
    split; adapters read fields off it instead of re-reading os.environ, so the
    adapter method signatures stay stable as new knobs are added.

    Layer fields are THIS rank's slice: ``num_layers`` is the rank's layer count
    (== model total for single-rank) and ``first_layer_idx`` is the global index
    of its first layer.
    """

    mesh_shape: tuple  # (sp, tp)
    num_layers: int
    first_layer_idx: int
    is_first_rank: bool
    is_last_rank: bool
    max_seq_len: int
    chunk_size: int
    num_users: int
    capacity_factor: int
    num_links: int
    gate_mode_name: str  # GateComputeMode enum name
    kv_only_last_layer: bool
    weight_cache_path: Optional[Path]
    sp_axis: int = 0
    tp_axis: int = 1
    # Dense KV dedup; sparse models always dedup.
    tp_shard_kv: bool = False
    # Explicit semantic cache format selected by model/module configuration. Scaled FP8 is a packed
    # mixed-format row, so it must not be represented or inferred as a bare tensor dtype.
    sparse_kv_cache_format: Optional[object] = None
    # Capture the per-chunk forward as a (segmented) ttnn trace and replay it every chunk, instead of
    # re-dispatching op-by-op. Requires the mesh opened with a trace_region_size > 0. See prefill_runner.
    use_trace: bool = False
    # MoE shared-expert ∥ dispatch overlap (default on). Off => single-segment trace (no per-chunk
    # sub-device swaps), faster replay at the cost of the overlap. See TtPrefillRuntimeConfig.
    overlap_shared_expert_with_dispatch: bool = True
    # Build the DFlash drafter context-KV cache during prefill. Opt-in / default False so adding this
    # feature never breaks existing PrefillRunParams constructors (which need not pass it); the runner
    # derives it from the model capability (supports_dflash) + PREFILL_DFLASH + a drafter checkpoint.
    dflash_enabled: bool = False
    # Drafter checkpoint the runner resolved (DFLASH_HF_MODEL, else the adapter's own default). Carried
    # rather than re-read from the env downstream so one resolution decides which drafter gets built.
    dflash_checkpoint_path: str = ""
    mtp_levels: int = 0
    # Decode's MTP level count, 0 = mtp_levels. Levels past mtp_levels reuse its KV: table aliases + acks.
    mtp_decode_levels: int = 0
    # Chunks per forward, PREFILL_FORWARD_TOKENS_BUDGET // chunk_size.
    forward_chunks: int = 1
    # A looped model (pipeline_schedule() not None): the loop passes this rank runs its loop layers in, from the
    # rank's position range (PassSchedule.rank_slice). None for a model without a loop.
    loop_passes: Optional[tuple] = None
    # Most media refs per forward in the first rank's H2D metadata, PREFILL_MEDIA_MAX_REFS; 0 = no media.
    media_max_refs: int = 0

    @property
    def sp_factor(self) -> int:
        return self.mesh_shape[self.sp_axis]

    @property
    def tp_factor(self) -> int:
        return self.mesh_shape[self.tp_axis]


class KvCaches(ABC):
    """Opaque handle for a model's on-device KV cache(s), returned by ``allocate_kv_cache``. The engine
    never introspects it: it allocates it once, OWNS its lifetime, passes it back into every runtime call
    that touches it (compile / prefill_chunk / build_kv_chunk_table),
    and frees it with the mesh at shutdown. Each model returns its own concrete subclass shaped however
    fits its cache (a named struct of one or more device tensors), so the engine imposes no structure and
    growing/renaming a model's caches never touches it."""


class PrefillModelAdapter(ABC):
    """Per-model plumbing the prefill engine needs. One instance per model.

    Subclasses set the identity / default-path class attributes and implement the
    abstract methods. The DeepSeek-V3 family should subclass ``MLAPrefillAdapter``
    (which implements everything); only a genuinely different architecture needs
    to subclass this directly.
    """

    # --- identity & runner defaults (set on the concrete subclass) ---
    name: str  # registry key + weight-cache dir prefix ({name}_{arch}_{N}dev)
    model_config: type  # static model-dimension constants class (e.g. DeepSeekV3Config)
    hf_model_default: str  # config.json dir; PREFILL_HF_MODEL overrides
    ttnn_cache_default: str  # TTNN weight-cache root; PREFILL_TTNN_CACHE overrides
    prefill_trace_default: str  # golden trace dir (token_ids + KV); PREFILL_TRACE_DIR overrides
    default_gate_mode: str = "DEVICE_FP32"  # GateComputeMode name; PREFILL_GATE_FALLBACK_MODE overrides

    # --- device / mesh knobs ---
    # L1_SMALL carve-out at mesh-open time (0 = none). Needed when an op routes
    # its semaphores to L1_SMALL (see routing_use_l1_small_for_semaphores).
    l1_small_size: int = 0
    # Route the MoE routing all-gather's global semaphores to L1_SMALL instead of
    # pinning the main-L1 floor. Requires l1_small_size > 0.
    routing_use_l1_small_for_semaphores: bool = False
    # Emb-axis sharding of the cross-rank D2D hidden state (seq is always SP-sharded). True (default):
    # emb TP-sharded, [Shard(2), Shard(3)]. False: emb replicated across TP, [Shard(2), Replicate()].
    # Must match the layout the model's decoder layer consumes/produces.
    pipeline_activation_emb_tp_sharded: bool = True
    # Whether this model ships a DFlash speculative drafter the prefill runner can build during prefill
    supports_dflash: bool = False
    # With ``kv_slot_layer_ids`` (a hybrid stack): True if the runtime calls the layer-completion sink with the
    # layer's KV-slot index (the address table's layer) rather than its global layer index; the runner then maps
    # the slot back to the global layer for the record (``build_layer_completion_sink``).
    acks_in_kv_slot_space: bool = False
    # The drafter checkpoint trained against THIS verifier, and the context-KV golden for it. A drafter has
    # exactly one parent (tt_prefill_runtime asserts the match), so both belong to the model. Empty when the
    # model declares no drafter of its own; DFLASH_HF_MODEL / PREFILL_DFLASH_GOLDEN_KV_DIR override.
    dflash_model_default: str = ""
    dflash_golden_default: str = ""
    # The drafter partial travels as its own D2D plane next to the model's planes; False packs it beside the
    # hidden instead, widening the activation to 2H.
    dflash_partial_separate_plane: bool = False
    # Stored drafter K layout used when comparing against half-split HF goldens.
    dflash_rope_convention: str = "interleaved"
    supports_mtp: bool = False
    # The runtime's prefill_forward / prefill_chunk take media_refs on the first rank (PREFILL_MEDIA_MAX_REFS > 0).
    supports_media: bool = False
    supports_tp_shard_kv: bool = False
    # Builds any missing TTNN weight-cache pieces from the HF checkpoint (PREFILL_HF_MODEL) at start-up.
    builds_missing_weight_cache: bool = False
    tp_shard_kv_default: bool = False
    # The runtime implements prefill_forward; without it a forward of several chunks runs prefill_chunk per chunk.
    supports_packed_forward: bool = False
    # With supports_packed_forward, whether prefill_forward also serves PREFILL_USE_TRACE=1 (it stages each chunk's
    # inputs before a trace replay) and PREFILL_LAYER_ACK_D2H=1 (it sends one 12-byte (slot, start, end) record per
    # chunk per KV-writing layer; chunks may interleave layer by layer). Otherwise the runner refuses those at F > 1.
    supports_packed_forward_trace: bool = False
    supports_packed_forward_d2h_acks: bool = False
    # With supports_packed_forward and passes_indexer_indices, whether prefill_forward takes a pipeline boundary's
    # indexer indices for every chunk of the forward (indexer_indices=..., one tensor of indexer_indices_shape(), which
    # covers all forward_chunks chunks) and leaves its own the same way (outbound_indexer_indices). Otherwise the runner
    # refuses F > 1 on a split that passes indices.
    supports_packed_forward_indexer_indices: bool = False
    # Whether prefill_forward runs MTP over a packed forward (one lookahead block and one provided-levels count per
    # chunk). Otherwise the runner refuses PREFILL_MTP_LEVELS > 0 at F > 1.
    supports_packed_forward_mtp: bool = False
    # Whether a pipeline split can hand indexer indices from one rank to the next (cross-layer indexer reuse).
    passes_indexer_indices: bool = False
    # Fail PCC verification unless the producer drained exactly one completion per layer per chunk.
    verify_layer_completions: bool = False
    # Send the D2D traffic between galaxies over the direct cables through relay cores, with the inter-mesh
    # fabric traffic on VC0 (fabric intermesh VC disabled). TT_METAL_FABRIC_DISABLE_INTERMESH_VC overrides.
    d2d_relay_default: bool = False
    # The MoE the model's prefill blocks build (deepseek_v3_d_p/tt/moe_impl.py): "ttmoe" (TtMoe) or "block" (the MoE
    # block, ttnn.experimental.moe_block: its dims from model_config's fields, its weights from the two methods below).
    # $MOE_IMPL and a caller's moe_impl override it.
    moe_impl: str = "ttmoe"
    # The MoE block's persistent words' slab a core (bytes, in L1_SMALL: the model's L1_SMALL_SIZE holds it); None:
    # MoEBlockConfig.words_slab_bytes.
    moe_block_words_slab: Optional[int] = None

    def moe_block_nonrouted_weights(self, layer_idx: int, hf_config=None) -> dict:
        """A MoE layer's non-routed weights for the MoE block, from the model's checkpoint, in the checkpoint's expert
        order: float32 torch tensors router_weight [E, H], router_bias [E], the shared expert's gate / up [I, H] and
        down [H, I]; a latent MoE also latent_down / latent_up / latent_norm. A model that runs the block on its
        checkpoint implements it."""
        raise NotImplementedError(f"{type(self).__name__}: the MoE block's non-routed weights")

    def moe_block_routed_cache(self, mesh_shape: tuple, sp_axis: int = 0) -> Optional[Path]:
        """The TtMoe tensorbin cache the MoE block reads a layer's routed experts from when its caller gives no
        cache_path; None: the caller must give it."""
        return None

    def fabric_payload_size(self) -> int:
        """The fabric packet payload the mesh is opened with. It is fixed at mesh open, before the model is
        built, so a model whose ops need more room than ``model_config.FABRIC_PAYLOAD_SIZE`` returns it here."""
        return self.model_config.FABRIC_PAYLOAD_SIZE

    def cache_kind(self, config_id: int) -> str:
        """What migration-table config ``config_id`` holds. Generic consumers understand ``"kvpe"`` and
        ``"index"`` (a DSA indexer key cache) and treat any other value as an opaque cache they neither
        decode nor infer a width for; a model may return its own kinds (Kimi-K3: ``"kda_recurrent"``,
        ``"kda_convolution"``). The default keeps the historical convention (config 1 of a multi-config
        table is the index cache); a model whose second config is something else overrides this so the
        producer and the migration driver stop inferring the kind from the config count."""
        if config_id == 0:
            return "kvpe"
        return "index" if config_id == 1 else "other"

    def layer_position_range(self, layer_idx: int, real_len: int) -> tuple[int, int]:
        """Table positions one /migrate of layer ``layer_idx`` covers after a ``real_len``-token prefill.
        A token cache migrates ``[0, real_len)``. A model whose layer holds a cache on another axis
        (Kimi-K3's KDA state: one synthetic window per layer) overrides this; the migration driver
        issues one call per run of consecutive layers with equal ranges and byte-verifies that range."""
        return 0, real_len

    def pipeline_activation_planes(self, boundary_layer_idx: int) -> int:
        """Planes on dim 1 of the D2D payload at a rank boundary placed before `boundary_layer_idx`.

        One for every model whose cross-rank state is just the hidden activation. A model that also
        carries per-token state produced by EARLIER layers overrides this: the receiving rank cannot
        recompute what it does not hold, and the payload is the only channel. The count must be a
        function of the boundary alone, so the transfer keeps a static shape and stays trace-capturable.
        """
        return 1

    # =====================================================================
    # Glue the engine calls. The adapter is a factory + descriptor only: it says
    # where this model's config / weights live and how to build its runtime. All
    # operational behavior (running a chunk, the KV layout, the migration table,
    # PCC) lives on the runtime that build_runtime returns — see the runtime
    # contract in docs/ADDING_A_PREFILL_MODEL.md. The engine owns all comms.
    # =====================================================================
    @abstractmethod
    def load_hf_config(self) -> "PretrainedConfig":
        """Load (and normalize) the HF config from PREFILL_HF_MODEL (falling back
        to ``hf_model_default``). The runner sets ``max_seq_len`` on the result."""

    @property
    def hf_model_path(self) -> str:
        """The checkpoint this model serves from: PREFILL_HF_MODEL, else ``hf_model_default``. An adapter that
        resolves its checkpoint another way overrides this with that precedence."""
        return os.environ.get("PREFILL_HF_MODEL") or self.hf_model_default

    @property
    def default_sparse_kv_cache_format(self) -> Optional[object]:
        """Semantic primary-cache format used when the runner builds ``PrefillRunParams``.

        Models with a format choice override this property. Direct module users can instead put
        an explicit format in ``PrefillRunParams.sparse_kv_cache_format``.
        """
        return None

    def resolve_sparse_kv_cache_format(self, requested: Optional[object]) -> Optional[object]:
        """Return an explicit request, otherwise this adapter's model default."""
        return self.default_sparse_kv_cache_format if requested is None else requested

    @abstractmethod
    def weight_cache_path(self, mesh_shape: tuple, sp_axis: int = 0) -> Optional[Path]:
        """The TTNN weight-cache dir for this model + mesh, mirroring the layout
        the cache-populate run wrote. None only if the cache is explicitly empty.
        ``sp_axis`` is the mesh axis SP runs on; a model that only supports axis 0 raises on any other."""

    @abstractmethod
    def allocate_kv_cache(self, *, mesh_device: "ttnn.MeshDevice", hf_config, params: PrefillRunParams) -> KvCaches:
        """Allocate (and zero) this model's KV cache(s) on device and return them as a ``KvCaches`` — your
        model's own concrete subclass (a named struct of one or more device tensors). This is the single
        place a model's KV layout is defined; the engine OWNS the returned handle's lifetime (see
        ``KvCaches``). ``params`` carries the per-rank knobs (max_seq_len, mesh_shape, this rank's
        num_layers, num_users, …)."""

    def pipeline_schedule(self):
        """A looped model's pipeline positions, one per layer pass (``runners.pass_schedule.PassSchedule``), which
        the runner splits over ranks instead of the layers. ``None`` (default): every layer runs once, positions are
        layers."""
        return None

    def layer_split_boundaries(self, num_layers: int) -> Optional[set]:
        """Layer indices at which a pipeline rank may START (its ``first_layer_idx`` must be one of
        these). ``None`` => unconstrained (dense models — any split is fine). The runner
        (``compute_layer_split``) snaps the default even split onto these and rejects any split whose
        rank starts fall off them."""
        return None

    @abstractmethod
    def build_runtime(self, *, mesh_device: "ttnn.MeshDevice", hf_config, params: PrefillRunParams):
        """Construct the model for this rank and return a runtime handle. The runtime
        is stateless w.r.t. the KV cache — it receives the engine-owned ``KvCaches`` as an
        argument on each call. The engine then calls ``.compile(kv_caches)`` and drives
        it (make_chunk_input, prefill_chunk — or prefill_forward with ``supports_packed_forward`` — and,
        when enabled, build_kv_chunk_table / set_layer_completion_sink). ``params`` carries the per-rank
        knobs."""

    # =====================================================================
    # Test-only metadata (HF download coordinates + reference modeling).
    #
    # Consumed by the pytest fixtures in tests/conftest.py. Scalars are plain
    # class attributes; the reference-model class handles are properties so they
    # import the torch reference model lazily — importing an adapter never pulls
    # reference modeling into the serving import path.
    # =====================================================================
    hf_repo_id: str = ""  # HuggingFace repo id for weight/config download
    env_var: str = ""  # env var pointing at on-disk weights (e.g. DEEPSEEK_V3_HF_MODEL)
    default_local_path: Optional[Path] = None
    shared_path: Optional[Path] = None
    num_layers_to_download: int = 24
    ttnn_cache_env: Optional[str] = None
    ref_cache_env: Optional[str] = None
    mla_ref_cache_env: Optional[str] = None
    moe_pcc_threshold: float = 0.999
    mla_pcc_threshold: float = 0.999
    # Gate hidden-state PCCs on the per-token RMS-normalised score instead of the raw one. Set True
    # for a model with massive activation channels, where a raw whole-tensor PCC measures a few
    # hundred outliers rather than the layer (Mistral Small 4: absmax/rms ~150 by layer 30).
    gate_hidden_states_on_npcc: bool = False
    supports_pretrained: bool = True
    # Model layer whose ``self_attn.*`` holds the MLA weights; None if no checkpoint is reachable.
    pretrained_mla_layer: Optional[int] = 0
    # This variant's OWN golden MLA-trace dirs (each holding mla_io/ + kv_cache/), for the
    # MLA-level trace tests; one per user, cycled. Empty = no trace was ever recorded for it.
    mla_trace_defaults: tuple[str, ...] = ()
    # Use ``config_builder`` for pretrained tests too, instead of AutoConfig on the checkpoint. Set
    # True when the checkpoint's config loads but says something the TT stack would misread.
    config_builder_overrides_checkpoint: bool = False
    # Whether the tokenizer needs trust_remote_code=True (custom tokenizer code shipped in the repo,
    # e.g. Kimi's tiktoken-backed BBPE). DeepSeek-V3 uses a stock fast tokenizer, so it turns this off
    # to avoid the flat-config trust_remote_code import path that otherwise breaks its load.
    tokenizer_trust_remote_code: bool = True
    # Whether config/tokenizer resolution must copy the HF snapshot into a flat dir of real files.
    # Only needed when loading with trust_remote_code=True (transformers resolves the remote module to
    # its blobs/ realpath and then can't find relative-import siblings by name). Variants that load
    # stock config/tokenizers (trust_remote_code=False) use the snapshot dir directly and set this off.
    needs_flat_config_dir: bool = True
    # Hand-built HF-attribute config factory (zero-arg callable) for models whose
    # ``model_type`` transformers can't load via AutoConfig (unregistered, e.g. DeepSeek-V3.2's
    # ``deepseek_v32`` / GLM's ``glm_moe_dsa``). None → resolve the config the normal way
    # (AutoConfig, or the runner's ``load_hf_config``). A sparse-attention variant overrides this
    # (typically as a lazily-importing property) — see the sparse-MLA adapters. It is the single
    # source the sparse-MLA CPU reference derives its ModelArgs from, so device + truth share dims.
    config_builder: Optional[Callable] = None
    # Golden-trace on-disk layout: "single_file" (one safetensors/layer) or
    # "chunked_group_a_v1" (per-tensor dir of row-sharded shards). Tests dispatch on it.
    prefill_trace_layout: str = "single_file"
    # Golden trace the pytest block/transformer chunked tests read. Usually the same
    # as the runner's ``prefill_trace_default`` (and defaults to it via __init_subclass__
    # when left None); override only when the test golden differs from the serving one.
    test_prefill_trace_default: Optional[str] = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Default the test golden trace to the runner's, so a model that uses one
        # trace for both only sets ``prefill_trace_default``.
        if getattr(cls, "test_prefill_trace_default", None) is None:
            cls.test_prefill_trace_default = getattr(cls, "prefill_trace_default", None)

    @property
    def reference_model_cls(self) -> type:
        raise NotImplementedError(f"{type(self).__name__} has no reference model wired")

    @property
    def reference_attention_cls(self) -> Optional[type]:
        return None

    @property
    def reference_moe_cls(self) -> Optional[type]:
        return None

    @property
    def reference_rotary_cls(self) -> Optional[type]:
        """Rope module a standalone reference attention needs its ``(cos, sin)`` from.

        Only needed for references from transformers >= 5, which compute rope at the MODEL level and
        pass ``position_embeddings`` down, so an attention used on its own has to be handed them.
        The vendored DeepSeek/Kimi references build rope internally and leave this None."""
        return None


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
# The single source of truth mapping a model name to its adapter class, as a
# ``"module.path:ClassName"`` string resolved lazily by ``get_adapter``. Adding a
# model is one line here (plus the adapter class in that model's package). Keeping
# these as strings means importing this common module never imports a model's
# device/runtime stack — only the selected model is imported, at get_adapter time.
DEFAULT_MODEL = "kimi_k2_7"

ADAPTER_PATHS = {
    "llama_3p1_8b": "models.demos.llama_3p1_8b_d_p.tt.runners.adapters.llama_3p1_8b:Llama31PrefillAdapter",
    # DeepSeek-V3.2-Exp: DSA, still test-only (config + sparse-MLA reference parity; serving not wired).
    "deepseek_v32": "models.demos.deepseek_v3_d_p.tt.runners.adapters.sparse_mla:DeepSeekV32Adapter",
    "deepseek_v3_d_p": "models.demos.deepseek_v3_d_p.tt.runners.adapters.deepseek_v3:DeepSeekV3Adapter",
    # DeepSeek-V4: hyper-connection residual, per-layer SWA / HCA / CSA attention; serving is single-rank, eager.
    "deepseek_v4_flash": "models.demos.deepseek_v3_d_p.tt.runners.adapters.deepseek_v4:DeepSeekV4FlashAdapter",
    "deepseek_v4_pro": "models.demos.deepseek_v3_d_p.tt.runners.adapters.deepseek_v4:DeepSeekV4ProAdapter",
    # ERNIE-4.5-21B-A3B: GQA (20/4) + 64-expert top-6 MoE with 2 shared experts; single rank on a 1x4 BH mesh.
    "ernie45_d_p": "models.demos.ernie45_d_p.tt.runners.adapters.ernie45:Ernie45PrefillAdapter",
    "gemma4_d_p": "models.demos.gemma4_d_p.tt.runners.adapters.gemma4:Gemma4PrefillAdapter",
    "gemma4_a4b_d_p": "models.demos.gemma4_a4b_d_p.tt.runners.adapter:Gemma4A4BPrefillAdapter",
    # GLM-5.2: runnable through the runner only (no tests / CI); same architecture as GLM-5.3.
    "glm_5_2": "models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_2:GLM52Adapter",
    "glm_5_3": "models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3:GLM53Adapter",
    # GLM-5.3-Flash: KDA linear attention + DSA sparse MLA (NoPE, pooled-key indexer), mHC; 2x2 BH mesh.
    "glm53_flash_d_p": "models.demos.glm53_flash_d_p.tt.runners.adapter:Glm53FlashPrefillAdapter",
    # the same on the 8-chip LoudBox (2x4: KDA SP 2 x TP 4, EP 8, bfp4 experts), all 45 text layers.
    "glm53_flash_d_p_lb": "models.demos.glm53_flash_d_p.tt.runners.adapter:Glm53FlashLbPrefillAdapter",
    # GLM-5.4: GLM-5.3 with L27-54 looped twice (damp gates, two-bank pass 2); reads GLM-5.3's weights and cache.
    "glm_5_4": "models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4:GLM54Adapter",
    # GPT-OSS-120B: GQA (not MLA) + attention sinks + sliding/full alternation + EP MoE.
    "gpt_oss_d_p": "models.demos.gpt_oss_d_p.tt.runners.adapters.gpt_oss:GptOssPrefillAdapter",
    # Hy4 Preview (layers subset): gated DSA sparse MLA + sinks + indexer sharing, iHC, 256-expert MoE; 2x2 BH mesh.
    "hy4_preview_d_p": "models.demos.hy4_preview_d_p.tt.runners.adapter:Hy4PrefillAdapter",
    # Kimi-K2.7-Code: DeepSeek-V3 architecture (MLA + MoE), single expert group (adapters/kimi_k2_7.py).
    "kimi_k2_7": "models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k2_7:KimiK27Adapter",
    "kimi_k3": "models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3:KimiK3Adapter",
    # Kimi-K3.1: K3 + DSA indexer on its 24 MLA layers; selected through K3's stack (adapters/kimi_k3_1.py).
    "kimi_k3_1": "models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3_1:KimiK31Adapter",
    "minimax_m3": "models.demos.minimax_m3.tt.runners.adapters.minimax_m3:MiniMaxM3PrefillAdapter",
    # Mistral-Small-4-119B: dense MLA + MoE; config hand-built (transformers 5.x rope_parameters).
    "mistral_small_4": "models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_small_4:MistralSmall4Adapter",
    # Bring-up models (dnijemcevic/model_bringup)
    # DeepSeek-V4.1-Flash (layer subset, scaled on a 2x2 BH mesh): CSA window / compressed sparse attention, engram, mHC.
    "deepseek_v41_flash_d_p": "models.demos.deepseek_v41_flash_d_p.tt.runners.adapter:DS41PrefillAdapter",
    # Xing4.0-29B-A4B: dense MLA + mHC 4-stream residual + 64-expert top-4 MoE; 4x2 BH mesh (SP 4 x TP 2).
    "xing40_a4b_d_p": "models.demos.xing40_a4b_d_p.tt.runners.adapter:XingPrefillAdapter",
    # MiMo-V2.6-Flash-RL: full + sliding-window (sink) GQA, QK 192 / V 128, 256-expert top-8 MoE; 1x4 BH mesh.
    "mimo_v2_6_d_p": "models.demos.mimo_v2_6_d_p.tt.runners.adapter:MiMoPrefillAdapter",
    # MiMo-V2.6-Flash-RL on a 2x2 BH mesh (TP 4 over the flattened mesh, EP over 2 dispatch groups).
    "mimo_v2_6_d_p_2x2": "models.demos.mimo_v2_6_d_p_2x2.tt.runners.adapter:MiMo2x2PrefillAdapter",
    "mistral_large_4": "models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4:MistralLarge4PrefillAdapter",
}

_ADAPTER_INSTANCES: dict = {}
_ADAPTERS_OF_CONFIG: dict = {}


def get_adapter(name: str) -> PrefillModelAdapter:
    """Resolve (and memoize) a registered adapter by name; raises KeyError listing
    the valid set. The adapter class is imported lazily from ``ADAPTER_PATHS``."""
    try:
        dotted = ADAPTER_PATHS[name]
    except KeyError:
        raise KeyError(f"Unknown PREFILL_MODEL={name!r}; valid: {sorted(ADAPTER_PATHS)}")
    if name not in _ADAPTER_INSTANCES:
        module_path, cls_name = dotted.split(":")
        adapter_cls = getattr(importlib.import_module(module_path), cls_name)
        _ADAPTER_INSTANCES[name] = adapter_cls()
    return _ADAPTER_INSTANCES[name]


def adapter_of_model_config(model_config) -> Optional[PrefillModelAdapter]:
    """The registered adapter whose class declares this model_config (not one inheriting it, as GLM52Adapter does
    GLM53Adapter's), memoized; None when no registered adapter declares it. Adapters in the config's own demo package
    are looked at first; one that does not import here is skipped."""
    if not isinstance(model_config, type):  # (a test's stand-in config: no adapter)
        return None
    if model_config in _ADAPTERS_OF_CONFIG:
        return _ADAPTERS_OF_CONFIG[model_config]
    package = ".".join(getattr(model_config, "__module__", "").split(".")[:3])
    names = sorted(ADAPTER_PATHS, key=lambda n: not ADAPTER_PATHS[n].startswith(package))
    found = None
    for name in names:
        module_path, cls_name = ADAPTER_PATHS[name].split(":")
        try:
            cls = getattr(importlib.import_module(module_path), cls_name)
        except Exception:  # (an adapter whose module cannot import here declares no config we can use)
            continue
        if cls.__dict__.get("model_config") is model_config:
            found = get_adapter(name)
            break
    _ADAPTERS_OF_CONFIG[model_config] = found
    return found
