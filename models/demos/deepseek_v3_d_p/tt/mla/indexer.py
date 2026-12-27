# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V3.2/GLM DSA and DeepSeek-V4 CSA lightning indexers.

A self-contained component owned by ttMLA. It owns the indexer-only state (weights, device
index-key cache, RoPE tables, arch constants) and runs the on-device stems / RoPE / collectives
/ logits / top-k. The shared q_a latent (qr) is passed into forward() by ttMLA; everything else it
reuses from the MLA layer — the SP×TP mesh + axes, compute-kernel configs, softmax scale,
weight-cache location and the CCL handles — is injected through the constructor; the indexer holds
no reference back to ttMLA (and no MLA weights) and runs its own TP/SP collectives. Inert for dense
v3.1 (no indexer weights → ttMLA never builds it).
"""

import os
import time
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from types import SimpleNamespace

import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.mla.compressor import TtCSACompressor, rope_table_tokens
from models.demos.deepseek_v3_d_p.tt.mla.mla_config import get_indexer_key_chunk, get_indexer_q_chunk, get_matmul_config
from models.demos.deepseek_v3_d_p.tt.mla.rope import has_ssmax, interleaved_perm_matrix, ssmax_weight_host
from models.demos.deepseek_v3_d_p.tt.mla.utils import l1_if_fits
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import FastCacheChecker
from models.demos.deepseek_v3_d_p.utils.weight_cache_dump import weight_cache_dump_mode

# DSA indexer weight names are owned by TtIndexer.WEIGHT_NAMES (single source of truth). A
# module-level INDEXER_WEIGHT_NAMES alias is defined at the bottom of this file for back-compat.


# Opt-in diagnostic for the chunked-prefill end-to-end timer. The ring-indexer call is asynchronous,
# so this measures host operation setup / program-cache handling / command submission, not device completion.
# The test driver resets and reads the counters once per chunk.
_fused_ring_host_timing = {"calls": 0, "seconds": 0.0}


@dataclass(frozen=True)
class IndexerSelectionState:
    """Device score output and the runtime metadata needed to finish index selection.

    ``logits`` stays alive through ``select_local``. The returned local indices stay alive through
    ``finalize_distribution``. Splitting the stages lets sparse MLA overlap only the restricted-grid
    local top-k with its independent SP KV-prefix gather, then restore the default manager before the
    optional TP redistribution.
    """

    logits: ttnn.Tensor
    topk_valid_length: int | None
    requires_tp_redistribution: bool
    valid_length_tensor: ttnn.Tensor | None = None
    valid_length_offset: int = 0
    valid_end_tensor: ttnn.Tensor | None = None
    block_max: ttnn.Tensor | None = None
    # top-k's two-level cutover (with block_max): the search length from which it selects in two levels
    two_level_from: int | None = None


def _fused_ring_host_timing_enabled() -> bool:
    # The focused Galaxy prefill pipeline already gives every run a unique summary directory, so enable
    # this diagnostic there without a workflow change. Local/other CI invocations remain opt-in.
    return os.environ.get("TT_FUSED_RING_HOST_TIMING") == "1" or bool(os.environ.get("PREFILL_SUMMARIES"))


def reset_fused_ring_host_timing() -> None:
    if _fused_ring_host_timing_enabled():
        _fused_ring_host_timing["calls"] = 0
        _fused_ring_host_timing["seconds"] = 0.0


def get_fused_ring_host_timing() -> tuple[int, float]:
    return _fused_ring_host_timing["calls"], _fused_ring_host_timing["seconds"]


def normalized_hadamard_matrix(dim: int) -> torch.Tensor:
    """Return the Sylvester-order orthonormal Hadamard matrix used by the decode indexer."""
    assert dim > 0 and dim & (dim - 1) == 0, f"Hadamard dimension must be a power of two, got {dim}"
    matrix = torch.ones(1, 1, dtype=torch.float32)
    while matrix.shape[0] < dim:
        matrix = torch.cat(
            (torch.cat((matrix, matrix), dim=1), torch.cat((matrix, -matrix), dim=1)),
            dim=0,
        )
    return (matrix * (dim**-0.5)).to(torch.bfloat16)


def index_keys_hadamard_rotated(config) -> bool:
    """Whether the DSA indexer scores q and k, and stores k in its index cache, in the orthonormal Hadamard basis.

    ``config.index_hadamard``: absent -> True (DeepSeek-V3.2 / GLM: their decode stores and scores indexer keys in
    the H basis, and prefill's persistent index cache must match it). Kimi-K3.1 sets False: its vLLM reference and
    decode rotate neither q nor k, so its index cache holds natural-basis keys."""
    return getattr(config, "index_hadamard", True)


def rotate_index_keys(config, keys: torch.Tensor) -> torch.Tensor:
    """``keys`` [..., index_head_dim] between the natural basis and the index cache's basis.

    ``keys @ H`` when ``index_keys_hadamard_rotated(config)``, else ``keys``: H is symmetric and its own inverse, so
    the same map takes a natural-basis key into the cache's basis and a cached key back out."""
    if not index_keys_hadamard_rotated(config):
        return keys
    return (keys.float() @ normalized_hadamard_matrix(keys.shape[-1]).float()).to(keys.dtype)


class TtIndexerBase:
    """Shared implementation foundation for DSA and compressed indexer variants.

    The current DSA path remains here so its tracing, TP cache deduplication, and
    tuned data flow stay unchanged. Variants override weight conversion,
    initialization, key construction, and scoring where their geometry differs.
    """

    key_only = False  # set per instance by the DSA constructor; variants with their own __init__ keep this

    # NoPE variants can send each sequence stripe straight to its index cache owner.
    _sequence_sharded_keys = False

    # --- DSA ownership: weight names, config-field detection, host/cache API. ttMLA routes all
    # indexer weight-name / config-field / cache-file / placeholder decisions through these so the
    # DSA facts live here, not in ttMLA. Mirrors dense ttMLA's check/build/convert cache pattern.
    WEIGHT_NAMES = (
        "indexer.wq_b",
        "indexer.wk",
        "indexer.k_norm",
        "indexer.k_norm_bias",
        "indexer.weights_proj",
    )
    # What a key-only indexer (KV-only layer) loads: the key projection and its norm.
    KEY_WEIGHT_NAMES = ("indexer.wk", "indexer.k_norm", "indexer.k_norm_bias")
    # Per-weight device dtype, read by both the converter and check_cache_complete. as_tensor stamps
    # dtype.name into the tensorbin filename, so the completeness glob must pin the SAME dtype it will
    # request; a bare-stem glob accepts a stale bf16-only cache for a bf8 request, then silently loads
    # the empty placeholders as garbage weights. wq_b/wk are bf8; the rest bf16.
    WEIGHT_DTYPES = {
        "indexer.wq_b": ttnn.bfloat8_b,
        "indexer.wk": ttnn.bfloat8_b,
        "indexer.k_norm": ttnn.bfloat16,
        "indexer.k_norm_bias": ttnn.bfloat16,
        "indexer.weights_proj": ttnn.bfloat16,
    }
    # Mistral Large 4 (HF MistralLarge4TextIndexer): with no q latent the queries come from the hidden state, through a
    # LayerNorm with bias (q_input_norm) and wq_b [hidden -> heads * dim]; its SSMax (softmax_scaling, per head) scales
    # them before RoPE. Host keys keep HF's names; values are the cache stems.
    HIDDEN_QUERY_KEYS = {
        "indexer.q_input_norm.weight": "q_input_norm",
        "indexer.q_input_norm.bias": "q_input_norm_bias",
    }

    SSMAX_KEYS = {"indexer.softmax_scaling.scale": "ssmax_scale", "indexer.softmax_scaling.bias": "ssmax_bias"}
    # Config fields that mark a runtime config as DSA-sparse (index_rope_interleave is optional and
    # defaults to False; the three below are the discriminator vs a dense DeepSeek-V3 / R1 config).
    REQUIRED_CONFIG_FIELDS = ("index_topk", "index_n_heads", "index_head_dim")

    @classmethod
    def matches_config(cls, config) -> bool:
        """True iff the runtime config carries the DSA indexer fields (dense R1/V3 lacks them)."""
        return all(getattr(config, name, None) is not None for name in cls.REQUIRED_CONFIG_FIELDS)

    @staticmethod
    def queries_from_hidden(config) -> bool:
        """True when the indexer's queries come from the hidden state rather than the q latent: a model with no
        q latent (q_lora_rank None, Mistral Large 4). HF states the same reason (MistralLarge4TextIndexer)."""
        return config.q_lora_rank is None

    @classmethod
    def has_host_weights(cls, state_dict) -> bool:
        """True iff a live state dict carries all indexer host tensors (from-weights callers)."""
        return bool(state_dict) and all(f"{n}.weight" in state_dict for n in cls.WEIGHT_NAMES)

    @classmethod
    def extract_host_weights(cls, state_dict) -> dict:
        """Non-mutating pull of the indexer host tensors out of a state dict: keyed by WEIGHT_NAMES, plus the
        hidden-state query's and SSMax's tensors under their own (HF) keys when present."""
        host = {n: state_dict[f"{n}.weight"] for n in cls.WEIGHT_NAMES if f"{n}.weight" in state_dict}
        host.update({k: state_dict[k] for k in (*cls.HIDDEN_QUERY_KEYS, *cls.SSMAX_KEYS) if k in state_dict})
        return host

    @staticmethod
    def _cache_short_name(weight_name: str) -> str:
        # wq_b's replicated layout uses a distinct cache stem so the pre-replication TP-sharded
        # tensorbin cannot satisfy completeness checks or be loaded by cache-only construction.
        return "wq_b_repl" if weight_name == "indexer.wq_b" else weight_name.split(".")[-1]

    # The hidden-state query's wq_b [hidden, heads * dim] is sharded over TP on hidden (K), a layout neither wq_b_repl
    # (replicated, q latent input) nor the old column-sharded "wq_b" stem may alias.
    WQ_B_HIDDEN_STEM = "wq_b_kshard"
    # The SSMax weight [2, heads * dim] built from SSMAX_KEYS (rope.ssmax_weight_host).
    SSMAX_STEM = "ssmax"

    @classmethod
    def _cache_files(cls, *, key_only: bool, direct_q: bool, ssmax: bool) -> dict:
        """Cache stem -> device dtype of every indexer tensorbin a layer of this kind loads. ``direct_q``
        (queries_from_hidden) swaps wq_b's stem and adds the q_input_norm pair; ``ssmax`` adds the SSMax weight.
        A key-only layer loads neither."""
        files = {
            cls._cache_short_name(name): cls.WEIGHT_DTYPES[name]
            for name in (cls.KEY_WEIGHT_NAMES if key_only else cls.WEIGHT_NAMES)
        }
        if key_only:
            return files
        if direct_q:
            files[cls.WQ_B_HIDDEN_STEM] = files.pop(cls._cache_short_name("indexer.wq_b"))
            files.update({stem: ttnn.bfloat16 for stem in cls.HIDDEN_QUERY_KEYS.values()})
        if ssmax:
            files[cls.SSMAX_STEM] = ttnn.bfloat16
        return files

    @classmethod
    def cache_globs(
        cls, cache_name_prefix: str, key_only: bool = False, *, direct_q: bool = False, ssmax: bool = False
    ) -> tuple[str, ...]:
        """One glob per indexer tensorbin under cache_name_prefix (e.g. 'layer_0.mla'), AT ITS EXPECTED DTYPE.
        The glob pins ``_dtype_{name}_`` (WEIGHT_DTYPES) because as_tensor encodes dtype in the filename: a
        dtype-blind glob would accept a stale bf16-only cache for a now-bf8 weight, report complete, and let
        cache-only construction load the empty placeholder as garbage. Indexer files are `{prefix}.indexer_{short}`
        — a disjoint prefix space from the dense MLA names, so dense and indexer checks never alias. ``direct_q`` and
        ``ssmax`` are the model's (ttMLA.check_cache_complete's flags of the same names); see ``_cache_files``."""
        return tuple(
            f"{cache_name_prefix}.indexer_{short}_dtype_{dtype.name}_*.tensorbin"
            for short, dtype in cls._cache_files(key_only=key_only, direct_q=direct_q, ssmax=ssmax).items()
        )

    @classmethod
    def check_cache_complete(
        cls, cache_path, cache_name_prefix: str, key_only: bool = False, *, direct_q: bool = False, ssmax: bool = False
    ) -> bool:
        """True iff every indexer tensorbin of ``cache_globs`` exists. Lists the directory once with its own
        FastCacheChecker (no `init_checker`/global-state dependency) because this also runs at ttMLA
        construction time — the resolver / __init__ gate — where the global fast-cache checker is not
        necessarily initialized."""
        if cache_path is None or not Path(cache_path).is_dir():
            return False
        checker = FastCacheChecker(Path(cache_path))
        for pattern in cls.cache_globs(cache_name_prefix, key_only=key_only, direct_q=direct_q, ssmax=ssmax):
            if not checker.pattern_exists(pattern, "Indexer"):
                logger.debug(f"TTNN indexer cache missing: {pattern}")
                return False
        return True

    @classmethod
    def build_ttnn_cache(cls, idx_host, cache_path, mesh_device, config, layer_idx, sp_axis: int, tp_axis: int) -> None:
        """Write the indexer tensorbins to disk (device=None, no device copy)."""
        cls._convert_and_cache_weights(
            idx_host, mesh_device, config, layer_idx, sp_axis, tp_axis, cache_path=cache_path, device=None
        )

    @classmethod
    def _convert_and_cache_weights(
        cls,
        idx_host,
        mesh_device,
        config,
        layer_idx,
        sp_axis: int,
        tp_axis: int,
        cache_path=None,
        device=None,
        key_only: bool = False,
    ):
        """Indexer weights → device (or cache). Mirrors dense MLA's converter:
        - host tensors present: transpose/shard/replicate and (optionally) write the cache;
        - `idx_host` falsy + `device=mesh_device`: build `torch.empty()` placeholders in the host
          (pre-transpose) shapes and rely on existing tensorbins (`as_tensor` ignores the placeholder
          on a cache hit);
        - `device=None`: build the cache only, return None.
        Returns the device-tensor dict keyed by short name (wq_b/wk/weights_proj/k_norm/k_norm_bias),
        or None when device is None. Cache filenames stay byte-compatible with the previously
        opportunistic `layer_{i}.mla.indexer_*` files (same dtype/layout/mapper)."""
        # A sparse config must carry the indexer geometry; assert loudly rather than silently defaulting
        # to garbage shapes.
        _missing = [f for f in ("index_n_heads", "index_head_dim") if not hasattr(config, f)]
        assert not _missing, f"indexer weight conversion requires config field(s) {_missing}"
        index_n_heads = config.index_n_heads
        index_head_dim = config.index_head_dim
        q_lora_rank = config.q_lora_rank
        hidden_size = config.hidden_size
        # Queries from the hidden state (queries_from_hidden): wq_b reads hidden, not the q latent, after q_input_norm.
        direct_q = cls.queries_from_hidden(config)
        ssmax = has_ssmax(config)
        q_input_width = hidden_size if direct_q else q_lora_rank

        def _cache_name(short):
            return str(cache_path / f"layer_{layer_idx}.mla.indexer_{short}") if cache_path else None

        # A device load with no host weights must be backed by a complete tensorbin set, else
        # `as_tensor` converts the empty placeholders into garbage indexer weights. Mirror dense MLA's
        # lenient placeholder load (don't block construction) — but, unlike dense which is silent, WARN
        # loudly so the misuse is visible. The layer still stays sparse (binds TtIndexer); it does not
        # fall back to dense. (Build mode, device=None, is gated upstream by ttMLA.build_ttnn_cache.)
        if (
            not idx_host
            and device is not None
            and not cls.check_cache_complete(
                cache_path, f"layer_{layer_idx}.mla", key_only=key_only, direct_q=direct_q, ssmax=ssmax
            )
        ):
            logger.warning(
                f"Sparse MLA layer {layer_idx}: indexer has neither host weights nor a complete cache at "
                f"{cache_path!r}; loading from empty placeholders — indexer output will be garbage. "
                f"Build the indexer cache or pass the indexer weights."
            )

        if idx_host:
            # A key-only load needs only the key side, so host weights may omit the query side.
            wq_b = idx_host.get("indexer.wq_b") if key_only else idx_host["indexer.wq_b"]
            wk = idx_host["indexer.wk"]
            wproj = idx_host.get("indexer.weights_proj") if key_only else idx_host["indexer.weights_proj"]
            knorm = idx_host["indexer.k_norm"]
            knorm_b = idx_host["indexer.k_norm_bias"]
            query_extra = {k: idx_host[k] for k in cls.HIDDEN_QUERY_KEYS} if direct_q and not key_only else {}
            if ssmax and not key_only:
                query_extra[cls.SSMAX_STEM] = ssmax_weight_host(
                    *(idx_host[k] for k in cls.SSMAX_KEYS), head_dim=index_head_dim
                )
        else:  # cache-only: placeholders in host (pre-transpose) shapes; as_tensor ignores them on a hit
            wq_b = torch.empty(index_n_heads * index_head_dim, q_input_width)
            wk = torch.empty(index_head_dim, hidden_size)
            wproj = torch.empty(index_n_heads, hidden_size)
            knorm = torch.empty(index_head_dim)
            knorm_b = torch.empty(index_head_dim)
            query_extra = (
                {k: torch.empty(hidden_size) for k in cls.HIDDEN_QUERY_KEYS} if direct_q and not key_only else {}
            )
            if ssmax and not key_only:
                query_extra[cls.SSMAX_STEM] = torch.empty(1, 1, 2, index_n_heads * index_head_dim)

        # The TP reduce-scatter needs whole gate tiles. Only learned heads take part in scoring.
        pad = -index_n_heads % ttnn.TILE_SIZE
        if wproj is not None and pad:
            wproj = torch.nn.functional.pad(wproj, (0, 0, 0, pad))
        mem = ttnn.DRAM_MEMORY_CONFIG if device else None

        def repl(
            t, short, transpose=False, dtype=ttnn.bfloat16
        ):  # replicate across TP (transpose=True: host [out,in] -> device [in,out])
            return ttnn.as_tensor(
                (t.T if transpose else t).contiguous().to(torch.bfloat16),
                device=device,
                layout=ttnn.TILE_LAYOUT,
                dtype=dtype,
                memory_config=mem,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                cache_file_name=_cache_name(short),
                cache_dump_mode=weight_cache_dump_mode(),
            )

        def shard(
            t, axis, short, dtype=ttnn.bfloat16
        ):  # host [out, in] -> device [in, out], dim `axis` sharded across tp
            dims = [None, None]
            dims[tp_axis] = axis
            return ttnn.as_tensor(
                t.T.contiguous().to(torch.bfloat16),
                device=device,
                layout=ttnn.TILE_LAYOUT,
                dtype=dtype,
                memory_config=mem,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
                cache_file_name=_cache_name(short),
                cache_dump_mode=weight_cache_dump_mode(),
            )

        # wq_b is REPLICATED (all H_idx heads on every chip) so the indexer_score head-sum is COMPLETE
        # on-chip — no TP logit all-reduce. (Was col-parallel/TP-head-sharded; replicating trades a small
        # matmul/score compute bump for dropping the ~end_pos-wide 2-CCL logit all-reduce.) Cache name
        # "wq_b_repl" (not "wq_b") so a stale col-sharded tensorbin can never alias this layout. wk /
        # weights_proj contract over hidden (TP-sharded) → upload transposed+sharded, reduced by the fused matmul + RS.
        # wq_b/wk (Q/K projections) load as bf8, halving their DRAM read. wk tolerates it because the k_norm
        # LayerNorm applied right after it (write_k) cancels the bf8 magnitude error. wq_b has NO downstream
        # normalizer (RoPE only rotates), but the indexer score drives top-k SELECTION, not a value: the
        # head-summed logit absorbs the rounding without moving the selected keys across the top-k boundary
        # (per-layer PCC gate confirms). weights_proj (per-head gate) stays bf16 — the gate is precision-sensitive.
        # key_only (a KV-only layer only writes index keys): skip the query-side wq_b and weights_proj.
        # Queries from the hidden state: wq_b contracts over hidden, which is TP-sharded like wk's input, so it is
        # sharded on hidden (K) and reduced by the fused matmul + reduce-scatter over rows (score()), which lands this
        # TP rank's query rows with every head: what the replicated wq_b gives from the q latent's rows. 1/TP of the
        # replicated weight per chip. q_input_norm's weight and bias are sharded the same way (the distributed
        # LayerNorm normalizes each chip's hidden slice with the row's global statistics).
        if key_only:
            wq_b_dev = None
        elif direct_q:
            wq_b_dev = shard(wq_b, 0, cls.WQ_B_HIDDEN_STEM, dtype=cls.WEIGHT_DTYPES["indexer.wq_b"])  # [dim, H*D]
        else:
            wq_b_dev = repl(
                wq_b, cls._cache_short_name("indexer.wq_b"), transpose=True, dtype=cls.WEIGHT_DTYPES["indexer.wq_b"]
            )  # [q_lora_rank, H_idx*D_idx] replicated (all heads)

        def shard_row(t, short):  # a per-channel vector [hidden] -> [1, 1, 1, hidden], hidden sharded across tp
            dims = [None, None]
            dims[tp_axis] = 3
            return ttnn.as_tensor(
                t.reshape(1, 1, 1, -1).contiguous().to(torch.bfloat16),
                device=device,
                layout=ttnn.TILE_LAYOUT,
                dtype=ttnn.bfloat16,
                memory_config=mem,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims),
                cache_file_name=_cache_name(short),
                cache_dump_mode=weight_cache_dump_mode(),
            )

        query_dev = {
            stem: shard_row(query_extra[key], stem) for key, stem in cls.HIDDEN_QUERY_KEYS.items() if key in query_extra
        }
        if cls.SSMAX_STEM in query_extra:  # [1, 1, 2, H_idx*D_idx] replicated: every chip holds every head's queries
            query_dev[cls.SSMAX_STEM] = repl(query_extra[cls.SSMAX_STEM], cls.SSMAX_STEM)
        result = {
            **query_dev,
            "wq_b": wq_b_dev,
            "wk": shard(wk, 0, "wk", dtype=cls.WEIGHT_DTYPES["indexer.wk"]),  # [dim, D_idx] sharded on dim
            "weights_proj": (
                None if key_only else shard(wproj, 0, "weights_proj", dtype=cls.WEIGHT_DTYPES["indexer.weights_proj"])
            ),  # [dim, H_idx] sharded on dim
            "k_norm": repl(knorm, "k_norm", dtype=cls.WEIGHT_DTYPES["indexer.k_norm"]),  # [D_idx]
            "k_norm_bias": repl(knorm_b, "k_norm_bias", dtype=cls.WEIGHT_DTYPES["indexer.k_norm_bias"]),  # [D_idx]
        }
        if device is None:
            for v in result.values():
                del v
            return None
        return result

    def __init__(
        self,
        idx_host,
        *,
        config,
        mesh_device,
        sp_axis: int,
        tp_axis: int,
        default_compute_kernel_config,
        hifi4_fp32_compute_kernel_config,
        weight_cache_path,
        layer_idx: int,
        tt_ccl,
        ccl_num_links: int,
        sp_ccl_topology,
        tp_ccl_topology,
        seq_len: int = 1024,
        active_seq_len: int | None = None,
        slot_num: int = 1,
        layer_num: int = 1,
        first_layer_idx: int | None = None,
        output_tp_sequence_sharded: bool = False,
        key_only: bool = False,
    ):
        """Architecture constants are read from the HF config with no defaults (index_n_heads,
        index_head_dim, index_topk, index_rope_interleave — a sparse config that omits any of them
        fails loudly). θ / YaRN / rope table length come from the same config — single source of
        truth. Device index-key cache is grown by concat per chunk.

        Injected from ttMLA (the indexer keeps no back-reference): the SP×TP mesh + axes,
        compute-kernel configs, weight-cache location, and the CCL handles used by the inlined
        TP collectives and fused SP ring indexer. The indexer derives its own softmax scale
        (index_head_dim**-0.5) — it does NOT reuse MLA's qk_head_dim*mscale scale. The q_a latent
        (qr) is passed into forward(), not held here — so the indexer holds no MLA weights.

        key_only: the layer only writes index keys (a KV-only MLA): wq_b and weights_proj are not loaded and
        score()/forward() must not be called."""
        self.key_only = key_only
        self.config = config
        self.mesh_device = mesh_device
        self._is_blackhole = mesh_device.arch() == ttnn.Arch.BLACKHOLE
        self.sp_axis = sp_axis
        self.tp_axis = tp_axis
        mesh_shape = list(mesh_device.shape)
        self.sp_factor = mesh_shape[sp_axis]
        self.tp_factor = mesh_shape[tp_axis]
        # MLA's head-to-sequence redistribution consumes exactly the TP query shards scored here.
        # Other consumers retain the SP-only output contract (gather query rows over TP).
        self.output_tp_sequence_sharded = output_tp_sequence_sharded
        # KV dedup: the index key cache is sharded across SP*TP. The fused ring gathers it over the
        # complete mesh, so there is no separate TP leg; the cache write still passes tp_axis.
        self.default_compute_kernel_config = default_compute_kernel_config
        self.hifi4_fp32_compute_kernel_config = hifi4_fp32_compute_kernel_config
        self.weight_cache_path = weight_cache_path
        self.layer_idx = layer_idx
        # Total local layers in the shared key cache. The block-cyclic index_kv_cache is user-major
        # [num_users*layer_num, 1, T, D_idx] — the SAME layout as the MLA KVPE cache — so the flat slot
        # for (user, layer) is cache_user_id*layer_num + cache_layer_idx, where cache_layer_idx is the
        # LOCAL per-rank cache slot passed to forward (mirrors the KVPE cache; NOT self.layer_idx, which is
        # GLOBAL and diverges from the local slot under pipeline parallelism). Computed in forward and used
        # by both write_k and the fused ring indexer's in-kernel slot selection.
        self.layer_num = layer_num
        self.tt_ccl = tt_ccl
        self.ccl_num_links = ccl_num_links
        # Per-axis topology: the TP collectives use tp_ccl_topology, while the fused ring indexer
        # gathers on the SP axis with sp_ccl_topology. Conflating them would deadlock the SP ring
        # under an X-only torus (TP Ring, SP has no physical wrap) — mirrors ttMLA.
        self.sp_ccl_topology = sp_ccl_topology
        self.tp_ccl_topology = tp_ccl_topology
        # Indexer geometry comes from the config with no defaults: a sparse config that omits any of these
        # fields fails loudly here rather than silently binding a wrong-shaped indexer.
        _required = ("index_n_heads", "index_head_dim", "index_topk", "index_rope_interleave")
        _missing = [f for f in _required if not hasattr(config, f)]
        assert not _missing, f"sparse MLA config is missing indexer field(s) {_missing}; must define all of {_required}"
        self.index_args = SimpleNamespace(
            index_n_heads=config.index_n_heads,
            index_head_dim=config.index_head_dim,
            index_topk=config.index_topk,
            index_rope_interleave=config.index_rope_interleave,
        )
        # Indexer rope width: absent -> 64 (DS-V3.2 / GLM); 0 -> NoPE indexer (Kimi-K3.1), no rope tables read.
        self._index_rope_dim = getattr(config, "index_rope_dim", None)
        if self._index_rope_dim is None:
            self._index_rope_dim = 64
        assert self._index_rope_dim in (0, 64), f"indexer rope width must be 0 (NoPE) or 64; got {self._index_rope_dim}"
        # k_norm epsilon: absent -> 1e-6 (DS-V3.2 / GLM); Kimi-K3.1 sets its rms_norm_eps (vLLM KimiK3DSAIndexerKNorm).
        # Mistral Large 4's q_input_norm uses the same epsilon (HF hard-codes 1e-6 for both indexer LayerNorms).
        self._index_k_norm_eps = getattr(config, "index_k_norm_eps", 1e-6)
        # Where the queries come from, fixed by the config: the q latent ttMLA passes in (DS-V3.2, GLM, K3.1), or
        # this layer's hidden state (Mistral Large 4, no q latent). Both land this TP rank's query rows, every head,
        # at the same point of score(); everything after it is one path.
        self._queries_from_hidden = self.queries_from_hidden(config)
        # Their LayerNorm and wq_b are split over TP (_hidden_query_rows); ttMLA builds direct Q at TP > 1 only.
        assert not self._queries_from_hidden or self.tp_factor > 1, "hidden-state indexer queries need tp_factor > 1"
        # SSMax on the indexer queries (Mistral Large 4): per head, scale * ln(pos + 1) + bias, before RoPE. Only a
        # model without a q latent has it (ttMLA.check_supported), so it scales the hidden-state queries' bf16 rows.
        self._ssmax = has_ssmax(config)
        assert not self._ssmax or self._queries_from_hidden, "indexer SSMax is applied to hidden-state queries only"
        self.seq_len = seq_len
        # Keep the index tensor width fixed at the configured maximum, except on small-cache test /
        # deployment configurations where the cache itself cannot contain that many entries.  This
        # width is static for the model lifetime; early prefixes fill the unused suffix with the
        # sparse-SDPA sentinel through topk_large_indices(valid_length=...).
        self.index_topk_capacity = min(self.index_args.index_topk, self.seq_len)
        assert 16 <= self.index_topk_capacity <= 2048 and self.index_topk_capacity % 16 == 0, (
            "indexer top-k capacity must be in [16, 2048] and a multiple of 16; " f"got {self.index_topk_capacity}"
        )
        # Chunked sparse MLA has a fixed active prefill chunk.  The TP gathers below are activation
        # collectives, so their maximum output is this chunk (not the growing key-cache length).  Keep
        # the optional default for direct TtIndexer users that predate the explicit active-sequence arg.
        self.active_seq_len = active_seq_len if active_seq_len is not None else seq_len
        assert (
            self.active_seq_len % self.sp_factor == 0
        ), f"active_seq_len ({self.active_seq_len}) must divide SP factor ({self.sp_factor})"
        self.active_seq_len_local = self.active_seq_len // self.sp_factor
        # Block-cyclic key-cache path: mirrors the MLA KVPE cache — a persistent, per-user/layer,
        # block-cyclic ND-sharded key cache written by update_padded_kv_cache and scored by
        # indexer_score_dsa's block-cyclic reader. The rope is always the interleaved on-device INDEXED op
        # (rotary_embedding_indexed). GLM is natively interleaved; DS-v3.2's half-split rope is reconciled
        # by _rope_perm below (permute q/k rope halves so the interleaved op matches the DS reference).
        # ALWAYS block-cyclic: single-shot is folded onto this path as one full-seq chunk at start_pos=0
        # (numerically identical to natural order — the block-cyclic reorder degenerates to a contiguous
        # per-chip SP shard), so the key cache persists layer-stacked and migrates to decode. The MLA that
        # owns this indexer feeds it the indexed rope tables and a caller-allocated index_kv_cache in both
        # modes.
        # Block-cyclic key cache (persistent [num_users*_index_cache_layers,1,S/sp,D_idx]) is NOT owned
        # here: exactly like the MLA KVPE cache, the caller allocates it and passes it into
        # forward(index_kv_cache=...) every call; the indexer never self-allocates it. write_k puts the
        # key in decode's basis (index_keys_hadamard_rotated) and typecasts it to the cache's dtype before the
        # in-place write, so the caller controls the dtype.
        # GLM-5.3 cross-layer indexer reuse: the index key cache is allocated for full layers only, so this
        # layer writes/reads its compacted rank among them and the folded (user-major) slot stride is the
        # cache's full-layer count, not its layer count. _index_cache_layers is that stride.
        # `first_layer_idx` declares this instance a pipeline stage owning global layers
        # [first_layer_idx, first_layer_idx + layer_num): the cache then holds THAT stage's full layers
        # only, numbered from 0. None means the cache spans the whole model -- what a layer built outside
        # the transformer (unit tests) allocates.
        num_full = num_full_indexer_layers(config)
        self._is_index_compact = num_full is not None
        base = full_indexer_rank(config, first_layer_idx) if first_layer_idx is not None else 0
        if not self._is_index_compact:
            self._index_layer_idx = layer_idx
            self._index_cache_layers = self.layer_num
        else:
            self._index_layer_idx = full_indexer_rank(config, layer_idx) - base
            self._index_cache_layers = (
                num_full
                if first_layer_idx is None
                else full_indexer_rank(config, first_layer_idx + self.layer_num) - base
            )
        # Stable, worst-case TP gather outputs. Indexer layers execute serially, so they share each
        # buffer through TT_CCL. Allocate on first use because distributed ops may return a tensor owned
        # by a child mesh; high_bw_all_gather requires its persistent output to have that exact owner.
        self._k_all_gather_output = None
        self._topk_indices_all_gather_output = None
        self._q_norm_stats_gather_output = None
        if self.tp_factor > 1:
            assert (
                self.active_seq_len_local % self.tp_factor == 0
            ), f"local active_seq_len ({self.active_seq_len_local}) must divide TP factor ({self.tp_factor})"
            assert (self.active_seq_len_local // self.tp_factor) % ttnn.TILE_SIZE == 0, (
                "the TP-local query sequence length must contain whole tiles; "
                f"got {self.active_seq_len_local // self.tp_factor}"
            )
            assert self.index_args.index_head_dim % (self.tp_factor * ttnn.TILE_SIZE) == 0, (
                "the TP-local index head dimension must be tile aligned for high_bw_all_gather; "
                f"got {self.index_args.index_head_dim // self.tp_factor}"
            )
        self._upload_weights(idx_host)
        # DS block-cyclic uses the interleaved rotary_embedding_indexed op, but DS weights emit the
        # half-split (rotate_half) rope arrangement. Permute the rope half (half-split -> interleaved) so
        # the interleaved op pairs the right dims with each frequency; applied to BOTH q and k, the
        # permutation cancels in q·k, so the score (hence top-k) matches the DS half-split reference. GLM
        # is natively interleaved -> no permute. NOTE: the stored key is then in interleaved layout —
        # reindex by rope.interleaved_to_halfsplit_perm to compare it against a half-split reference.
        self._rope_perm = None
        if self._index_rope_dim and not self.index_args.index_rope_interleave:
            # rope.interleaved_perm_matrix owns the half-split -> interleaved convention (single source).
            self._rope_perm = ttnn.from_torch(
                interleaved_perm_matrix(64).to(torch.bfloat16),
                device=self.mesh_device,
                layout=ttnn.TILE_LAYOUT,
                dtype=ttnn.bfloat16,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
        # The index cache's key basis is the decode's (index_keys_hadamard_rotated): DS-V3.2 / GLM decode store
        # and score indexer keys in the orthonormal Hadamard basis, so prefill applies the same transform to both
        # Q and K -- scores are unchanged (H cancels in q.k) and the persistent index cache stays byte-compatible
        # with decode after migration. Kimi-K3.1's decode and reference rotate neither: natural basis, no H.
        self._index_hadamard = None
        if index_keys_hadamard_rotated(config):
            hadamard = normalized_hadamard_matrix(self.index_args.index_head_dim).reshape(
                1, 1, self.index_args.index_head_dim, self.index_args.index_head_dim
            )
            self._index_hadamard = ttnn.from_torch(
                hadamard,
                device=self.mesh_device,
                layout=ttnn.TILE_LAYOUT,
                dtype=ttnn.bfloat16,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
        else:
            # Unrotated keys are validated for the NoPE indexer only (Kimi-K3.1), whose query needs no
            # per-call transform after wq_b; a roped one would score a bf16 query (see score()).
            assert self._index_rope_dim == 0, "index_hadamard=False is only supported for a NoPE indexer"
        # The query leaves wq_b final (emitted BFP8, no per-call matmul in score()) unless a Hadamard follows
        # the rope. NoPE: wq_b -> per-head split -> Hadamard has nothing nonlinear between, so fold the Hadamard
        # into wq_b once here.
        self._q_hadamard_per_call = self._index_hadamard is not None and self._index_rope_dim != 0
        if self._index_hadamard is not None and self._index_rope_dim == 0 and self._idx_wq_b is not None:
            self._idx_wq_b = self._fold_q_hadamard(self._idx_wq_b)
        # Latent Q uses the fused projection. Direct Q reduces over TP first and uses the
        # same Q cores for SSMax. On its NoPE layers only the keys still need the rotation.
        rope = self._index_rope_dim != 0
        rotated = self._index_hadamard is not None
        self._use_fused_stem = (
            self._is_blackhole
            and self.tp_factor > 1
            and not key_only
            and self._rope_perm is None
            and ((self._ssmax and rotated) if self._queries_from_hidden else rope == rotated)
        )
        if self._use_fused_stem:
            # The op's shape limits a layer fixes at build, so a configuration that breaks them fails here rather than on
            # its first forward (no fallback by design). S: the TP-local tile-row check above (the runners pad every
            # chunk to the full slab, so S is the same on every call). H: up to 64 heads (NoPE) / 128 (RoPE), whole
            # tiles. L1: the op picks the row blocks itself.
            heads = self.index_args.index_n_heads
            assert heads % ttnn.TILE_SIZE == 0 and heads <= (128 if rope else 64), (
                f"indexer_fused takes index_n_heads <= {128 if rope else 64} in whole tiles ({'RoPE' if rope else 'NoPE'})"
                f", got {heads}"
            )
            # The ready_semaphore (kept for the model's life and shared by every layer) is made here: made on a first
            # call mid-forward it would land in a gap below the live tensors.
            self._fused_args = dict(
                ready_semaphore=tt_ccl.get_indexer_fused_semaphore(),
                num_layers=self._index_cache_layers,
                sp_axis=sp_axis,
                tp_axis=tp_axis,
                epsilon=self._index_k_norm_eps,
                rotation=self._index_hadamard,
                num_links=ccl_num_links,
            )

        # Direct Q can use the shared TP LayerNorm even if the rest of
        # indexer_fused is inapplicable (e.g. no SSMax or rotation).
        self._standalone_query_norm = getattr(config, "index_fused_query_norm", False) and (
            self._is_blackhole and self.tp_factor > 1 and not key_only
        )
        if self._queries_from_hidden and (self._use_fused_stem or self._standalone_query_norm):
            width = config.hidden_size // self.tp_factor
            self._q_norm_resources = tt_ccl.get_layer_shared(
                ("indexer_q_layernorm", self.active_seq_len_local, width, tp_axis, ccl_num_links),
                lambda: self._build_q_norm_resources(width),
            )

    def _build_q_norm_resources(self, width):
        """Keep two sets of stats and semaphores across trace replays to absorb TP skew."""
        mesh = self.mesh_device
        recip = ttnn.from_torch(
            torch.arange(1, width + 1, dtype=torch.float32).reciprocal().reshape(1, 1, 1, width),
            device=mesh,
            dtype=ttnn.float32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        x = ttnn.empty(
            (1, 1, self.active_seq_len_local, width),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        pairs = []
        for _ in range(2):
            semaphores = [ttnn.create_global_semaphore(mesh, self.tt_ccl.sub_device_crs, 0)]
            stats = ttnn.experimental.dit_fused_distributed_layernorm_create_stats_buffer(
                x, self.tp_axis, mesh, num_links=self.ccl_num_links
            )
            pairs.append((semaphores, stats))
        ttnn.deallocate(x)
        ttnn.synchronize_device(mesh)
        return recip, cycle(pairs)

    @property
    def tp_shard_kv_axis(self):
        """TP selects the local window of a gathered K slab. A row-scattered K is already local."""
        return self.tp_axis

    # Inlined TP/SP collectives — the indexer owns its own copy so it depends on tt_ccl, not on ttMLA
    # (the dense MLA forward keeps its own equivalents; both go through the same tt_ccl handles).
    def _get_high_bw_all_gather_buffer(self, *, name, shape, dtype, layout, device):
        """Return a shared persistent output owned by the collective input's exact mesh."""
        key = (name, tuple(shape), dtype, layout, device.id())
        output = self.tt_ccl.mla_high_bw_all_gather_buffers.get(key)
        if output is None or not output.is_allocated():
            output = ttnn.empty(
                shape,
                dtype=dtype,
                layout=layout,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.tt_ccl.mla_high_bw_all_gather_buffers[key] = output
        return output

    def _reserve_k_gather(self, device):
        self._k_all_gather_output = self._get_high_bw_all_gather_buffer(
            name="indexer_k_all_reduce",
            shape=[1, 1, self.active_seq_len_local, self.index_args.index_head_dim],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )

    def _tp_all_gather_k(self, t):
        """All-gather the k columns that the fused wk + TP reduce-scatter left scattered on dim 3."""
        assert tuple(t.shape) == (1, 1, self.active_seq_len_local, self.index_args.index_head_dim // self.tp_factor)
        self._reserve_k_gather(t.device())
        return ttnn.experimental.high_bw_all_gather(
            t,
            dim=3,
            output_tensor=self._k_all_gather_output,
            num_links=self.ccl_num_links,
            cluster_axis=self.tp_axis,
        )

    def _tp_reduce_scatter_sequence(self, t):
        """Sum TP partials while retaining only this rank's downstream query rows."""
        if self.tp_factor == 1:
            return t
        return ttnn.experimental.reduce_scatter_minimal_async(
            t,
            persistent_output_buffers=None,
            dim=2,
            multi_device_global_semaphore=self.tt_ccl.get_and_cycle_rs_semaphore_handles(cluster_axis=self.tp_axis),
            barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
            num_links=self.ccl_num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.tp_ccl_topology,
            cluster_axis=self.tp_axis,
            compute_kernel_config=self.hifi4_fp32_compute_kernel_config,
        )

    def _tp_all_gather(self, t, dim):
        """Gather TP-sequence shards into [1,1,S/sp,k], replicated across TP."""
        if self.tp_factor == 1:
            return t
        assert dim == 2, "TtIndexer only regathers TP-split sequence rows"
        assert tuple(t.shape) == (
            1,
            1,
            self.active_seq_len_local // self.tp_factor,
            self.index_topk_capacity,
        )
        self._topk_indices_all_gather_output = self._get_high_bw_all_gather_buffer(
            name="indexer_topk_indices",
            shape=[1, 1, self.active_seq_len_local, self.index_topk_capacity],
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=t.device(),
        )
        return ttnn.experimental.high_bw_all_gather(
            t,
            dim=dim,
            output_tensor=self._topk_indices_all_gather_output,
            num_links=self.ccl_num_links,
            cluster_axis=self.tp_axis,
        )

    def _fold_q_hadamard(self, wq_b: ttnn.Tensor) -> ttnn.Tensor:
        """wq_b [q_lora, H*D] with each head's D columns right-multiplied by the Hadamard, in wq_b's dtype."""
        k = wq_b.shape[-2]
        h, d = self.index_args.index_n_heads, self.index_args.index_head_dim
        w = ttnn.reshape(ttnn.typecast(wq_b, ttnn.bfloat16), (1, k, h, d))
        folded = ttnn.matmul(
            w, self._index_hadamard, dtype=ttnn.bfloat16, compute_kernel_config=self.hifi4_fp32_compute_kernel_config
        )
        ttnn.deallocate(w)
        result = ttnn.typecast(ttnn.reshape(folded, tuple(wq_b.shape)), wq_b.dtype)
        ttnn.deallocate(folded)
        ttnn.deallocate(wq_b)
        return result

    def _upload_weights(self, idx_host):
        """Indexer weights → device via the shared converter. `idx_host` may be a full host dict
        (from-weights) or falsy (cache-only: the converter builds placeholders and reads the
        `layer_{idx}.mla.indexer_*` tensorbins). The converter also writes the cache opportunistically
        on a from-weights load, exactly as before."""
        w = self._convert_and_cache_weights(
            idx_host,
            self.mesh_device,
            self.config,
            self.layer_idx,
            self.sp_axis,
            self.tp_axis,
            cache_path=self.weight_cache_path,
            device=self.mesh_device,
            key_only=self.key_only,
        )
        self._idx_wq_b = w["wq_b"]
        self._idx_wk = w["wk"]
        self._idx_wproj = None
        if not self.key_only:
            # Apply the static indexer scale to the persistent projection weight.
            wproj = w["weights_proj"]
            self._idx_wproj = ttnn.multiply(
                wproj, self.index_args.index_n_heads**-0.5 * self.index_args.index_head_dim**-0.5
            )
            ttnn.deallocate(wproj)
        self._idx_knorm_w = w["k_norm"]
        self._idx_knorm_b = w["k_norm_bias"]
        # Present only for queries from the hidden state / with SSMax (the converter returns them for those configs).
        self._idx_q_norm_w = w.get("q_input_norm")
        self._idx_q_norm_b = w.get("q_input_norm_bias")
        self._idx_ssmax = w.get(self.SSMAX_STEM)

    def _bc_rope_pe(
        self, x: ttnn.Tensor, rope_tensors: dict, kv_actual_global: int, metadata=None, seq_subshard_axis=None
    ) -> ttnn.Tensor:
        """Block-cyclic INDEXED RoPE on the rope half (first 64) of the last dim (block-cyclic path only).
        x [1, n_heads, S/sp, D_idx] SP-sharded on seq (optionally further split over seq_subshard_axis);
        rope_tensors retain the full-SP slab geometry and are the whole-cache block-cyclic
        cos/sin/trans built by RotarySetup.get_rope_tensors_indexed — reused verbatim from ttMLA (the
        interleaved table, same 64-dim, shared with the MLA q_pe/k_pe rope). The op derives each shard-row's
        block-cyclic global position on-device from kv_actual_global, exactly as MLA's _apply_rope_padded,
        so keys land at the same positions update_padded_kv_cache writes them to. For DS (half-split
        weights) self._rope_perm first reorders the rope half into the interleaved arrangement so this
        interleaved op matches the DS reference (the permutation cancels in q·k, applied to both q and k).
        A NoPE indexer returns x itself."""
        if self._index_rope_dim == 0:
            return x
        if self._rope_perm is None:
            assert x.shape[-1] == self.index_args.index_head_dim, "Indexer input width must match index_head_dim"
            return ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
                x,
                rope_tensors["cos_matrix"],
                rope_tensors["sin_matrix"],
                rope_tensors["trans_matrix"],
                metadata[1] if metadata is not None else kv_actual_global,
                cluster_axis=self.sp_axis,
                seq_subshard_axis=seq_subshard_axis,
                rotary_dim=64,
            )
        # DeepSeek's half-split permutation retains the established path.
        h, n = x.shape[1], x.shape[2]
        pe = ttnn.slice(x, [0, 0, 0, 0], [1, h, n, 64])
        nope = ttnn.slice(x, [0, 0, 0, 64], [1, h, n, self.index_args.index_head_dim])
        if self._rope_perm is not None:  # DS: half-split -> interleaved arrangement for the interleaved op
            pe_i = ttnn.linear(pe, self._rope_perm, compute_kernel_config=self.hifi4_fp32_compute_kernel_config)
            ttnn.deallocate(pe)
            pe = pe_i
        # Trace-safe metadata path: kv_actual_global is read on-device from metadata[1] (actual_start),
        # exactly as ttMLA._apply_rope_padded does, so the host scalar may be unknown here.
        if metadata is not None:
            pe = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
                pe,
                rope_tensors["cos_matrix"],
                rope_tensors["sin_matrix"],
                rope_tensors["trans_matrix"],
                metadata[1],  # actual_start = kv_actual_global (1-element tensor)
                cluster_axis=self.sp_axis,
                seq_subshard_axis=seq_subshard_axis,
            )
        else:
            pe = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
                pe,
                rope_tensors["cos_matrix"],
                rope_tensors["sin_matrix"],
                rope_tensors["trans_matrix"],
                kv_actual_global=kv_actual_global,
                cluster_axis=self.sp_axis,
                seq_subshard_axis=seq_subshard_axis,
            )
        out = ttnn.concat([pe, nope], dim=-1)
        ttnn.deallocate(pe)
        ttnn.deallocate(nope)
        return out

    def _cache_slot(self, cache_layer_idx: int) -> int:
        """Slot this layer owns in the index key cache. A compacted cache (GLM-5.3 cross-layer reuse)
        holds one slot per FULL layer, so the caller's per-layer KVPE slot does not address it; every
        entry point has to translate, not just forward()."""
        return self._index_layer_idx if self._is_index_compact else cache_layer_idx

    @property
    def index_cache_layers(self) -> int:
        """Layer stride of the block-cyclic key cache, including compacted full-layer layouts."""
        return self._index_cache_layers

    def _resolve_mm_cfg(self, weight_name: str, seq_len_local: int) -> dict | None:
        """Return the model-gated Blackhole config for an indexer matmul."""
        if not self._is_blackhole:
            return None
        entry = get_matmul_config(weight_name, seq_len_local)
        candidates = entry if isinstance(entry, list) else [entry]
        return next(
            (
                cfg
                for cfg in candidates
                if cfg is not None
                and cfg.get("num_heads") in (None, self.config.num_attention_heads)
                and cfg.get("q_lora_rank") in (None, getattr(self.config, "q_lora_rank", None))
            ),
            None,
        )

    def _hidden_query_rows(self, hidden_states: ttnn.Tensor) -> ttnn.Tensor:
        """This TP rank's query rows from the hidden state: wq_b(q_input_norm(hidden)), [1, 1, S/(sp*tp), H_idx*D_idx]
        bf16, the rows linear(qr_local, wq_b) gives on the q-latent path.

        Each TP rank owns a slice of hidden and wq_b. The distributed LayerNorm shares row statistics
        across ranks in one program on the fused path. The matmul reduces the partial projections over
        TP and scatters the resulting rows to their owners."""
        fused_norm = self._use_fused_stem or self._standalone_query_norm
        if fused_norm:
            recip, pairs = self._q_norm_resources
            semaphores, stats = next(pairs)
            normed = ttnn.experimental.dit_fused_distributed_layernorm(
                hidden_states,
                self.tp_axis,
                self.mesh_device,
                semaphores,
                topology=self.tp_ccl_topology,
                epsilon=self._index_k_norm_eps,
                weight=self._idx_q_norm_w,
                bias=self._idx_q_norm_b,
                persistent_output_buffer=stats,
                num_preferred_links=self.ccl_num_links,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                reciprocals=recip,
            )
        else:
            normed = self._normalize_query_rows(hidden_states)
        q = ttnn.experimental.matmul_reduce_scatter_prefill(
            normed,
            self._idx_wq_b,
            cluster_axis=self.tp_axis,
            scatter_dim=-2,
            topology=self.tp_ccl_topology,
            num_links=self.ccl_num_links,
            # Keep every matmul grid row for ML4's 640-row TP4 indexer projection.
            use_column_major_ccl=fused_norm and self.tp_factor == 4 and self.active_seq_len_local == 640,
        )
        ttnn.deallocate(normed)
        return q

    def _normalize_query_rows(self, hidden_states):
        stats = ttnn.layer_norm_pre_all_gather(
            hidden_states, compute_kernel_config=self.hifi4_fp32_compute_kernel_config, dtype=ttnn.float32
        )
        *outer, width = list(stats.shape)
        self._q_norm_stats_gather_output = self._get_high_bw_all_gather_buffer(
            name="indexer_q_norm_stats",
            shape=[*outer, width * self.tp_factor],
            dtype=stats.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=stats.device(),
        )
        gathered = ttnn.experimental.high_bw_all_gather(
            stats,
            dim=3,
            output_tensor=self._q_norm_stats_gather_output,
            num_links=self.ccl_num_links,
            cluster_axis=self.tp_axis,
        )
        ttnn.deallocate(stats)
        return ttnn.layer_norm_post_all_gather(
            hidden_states,
            gathered,
            epsilon=self._index_k_norm_eps,
            weight=self._idx_q_norm_w,
            bias=self._idx_q_norm_b,
            compute_kernel_config=self.hifi4_fp32_compute_kernel_config,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _ssmax_scale_rows(self, q: ttnn.Tensor, position_terms: ttnn.Tensor, dtype) -> ttnn.Tensor:
        """SSMax (HF MistralLarge4TextSoftmaxScaling on the indexer queries): q's rows [1, 1, S/(sp*tp), H_idx*D_idx]
        times each head's ``scale * ln(pos + 1) + bias``, written as ``dtype``. Consumes q.

        ``position_terms`` is ttMLA's per-chunk [1, 1, S/sp, 2] = [ln(pos + 1), 1] (the buffer its own SSMax reads);
        q holds this TP rank's block of those rows, so the matching block is taken. One matmul with the layer's
        [2, H_idx*D_idx] weight makes the multiplier, as in ttMLA._ssmax_scale. Applied before the head split, though
        HF applies it before RoPE on the heads: the factor is one scalar per (row, head), so it commutes with the
        head split, RoPE (a rotation inside a head) and the per-head Hadamard."""
        rows = ttnn.mesh_partition(position_terms, dim=2, cluster_axis=self.tp_axis)
        multiplier = ttnn.matmul(
            rows,
            self._idx_ssmax,
            compute_kernel_config=self.hifi4_fp32_compute_kernel_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(rows)
        scaled = ttnn.multiply(q, multiplier, dtype=dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(multiplier)
        ttnn.deallocate(q)
        return scaled

    def write_k(
        self,
        hidden_states,
        seq_len,
        start_pos,
        rope_tensors=None,
        cache_user_id=0,
        cache_layer_idx=0,
        index_kbuf=None,
        actual_end=None,
        metadata=None,
    ):
        """Device K stem (wk + TP all-reduce + k_norm + device rope) written into the device index-key
        cache. forward() calls this on every chunk so the key-cache stays complete — else later chunks
        score against missing keys for the early prefix. (Dense v3.1 binds a NullIndexer, so write_k never
        runs there.) Always block-cyclic (single-shot is folded onto it as one full-seq chunk at
        start_pos=0): rope the PER-CHIP shard at its block-cyclic positions, then write it in place via
        update_padded_kv_cache (per-(user,layer) slot, pad-aware kv_actual_global offset) — no SP
        all-gather, no O(n^2) concat; the cache stays SP-sharded.

        ``actual_end`` (end of the chunk's real tokens) clamps the write to them, so a chunk padding past
        the cache end needs only its real tokens to fit. forward() reads back the same prefix
        (``valid_pos``)."""
        # On an aligned window the same sequence scatter as Q places all K
        # columns on their cache owner. Only that chip needs to normalize
        # them. A rotated window crosses TP boundaries and still gathers.
        direct = (
            self._sequence_sharded_keys
            and self.tp_factor > 1
            and self._index_rope_dim == 0
            and self._index_hadamard is None
            and start_pos % (seq_len * self.sp_factor) == 0
        )
        if self.tp_factor > 1:
            k = ttnn.experimental.matmul_reduce_scatter_prefill(
                hidden_states,
                self._idx_wk,
                cluster_axis=self.tp_axis,
                scatter_dim=-2 if direct else -1,
                topology=self.tp_ccl_topology,
                num_links=self.ccl_num_links,
            )
            if direct:
                # Warm the shared fallback buffer on the projection's own mesh.
                # Its first rotated use may be after a full trace was captured.
                if self._k_all_gather_output is None:
                    self._reserve_k_gather(k.device())
            else:
                k = self._tp_all_gather_k(k)
        else:
            wk_cfg = self._resolve_mm_cfg("indexer.wk", seq_len)
            k = ttnn.linear(
                hidden_states,
                self._idx_wk,
                compute_kernel_config=self.default_compute_kernel_config,
                memory_config=wk_cfg["out_mem_config"] if wk_cfg is not None else ttnn.DRAM_MEMORY_CONFIG,
                **({"program_config": wk_cfg["program_config"]} if wk_cfg is not None else {}),
            )  # [1, 1, S/sp, D_idx]
        # With no rope or Hadamard after it, the norm writes the cache dtype itself (no typecast op).
        norm_dtype = index_kbuf.dtype if self._index_rope_dim == 0 and self._index_hadamard is None else None
        k = ttnn.layer_norm(
            k,
            weight=self._idx_knorm_w,
            bias=self._idx_knorm_b,
            epsilon=self._index_k_norm_eps,
            # The norm, RoPE and Hadamard outputs live for one op each until the cache write: L1 when small.
            memory_config=(k_mem := l1_if_fits(k.shape, 2, 4 << 20)),
            compute_kernel_config=self.hifi4_fp32_compute_kernel_config
            if self._queries_from_hidden
            else self.default_compute_kernel_config,
            dtype=norm_dtype,
        )

        # Rope the per-chip shard at its block-cyclic positions (kv_actual_global=start_pos), then write it
        # into this (user, layer) slot. update_padded_kv_cache places each chip's rows at the block-cyclic
        # offset (pad-aware) — the same math the query/key rope above uses. Single-shot is folded onto this
        # path as one full-seq chunk at start_pos=0, so the indexer is always block-cyclic. num_layers is the
        # compacted stride (_index_cache_layers) so it matches the cache_batch_idx computed in forward().
        cache_layer_idx = self._cache_slot(cache_layer_idx)
        k = self._bc_rope_pe(k, rope_tensors, start_pos, metadata=metadata)  # [1, 1, S/sp, D_idx] bf16
        # Into the cache's basis (index_keys_hadamard_rotated) and dtype.
        if self._index_hadamard is not None:
            k_hadamard_cfg = self._resolve_mm_cfg("indexer.k_hadamard", seq_len)
            k_cache = ttnn.matmul(
                k,
                self._index_hadamard,
                dtype=index_kbuf.dtype,
                memory_config=k_mem,
                compute_kernel_config=self.default_compute_kernel_config,
                **({"program_config": k_hadamard_cfg["program_config"]} if k_hadamard_cfg is not None else {}),
            )
        elif k.dtype != index_kbuf.dtype:
            k_cache = ttnn.typecast(k, index_kbuf.dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            k_cache = k
        if k_cache is not k:
            ttnn.deallocate(k)
        k = k_cache
        if direct:
            if tuple(k.shape) != (1, 1, seq_len // self.tp_factor, self.index_args.index_head_dim):
                raise ValueError("Expected one index-key stripe per chip")
            # The socket or embedding can carry a replicated SP label. The
            # SP slab and TP row scatter match the cache's full-mesh order.
            k.update_tensor_topology(index_kbuf.tensor_topology())
        cluster_axis = None if direct else self.sp_axis
        tp_axis = None if direct else self.tp_shard_kv_axis
        if metadata is not None:
            # Trace-safe: slot_idx (metadata[0]) + kv_actual_global (metadata[1]) read on-device. num_layers
            # stays the compacted stride so the kernel recomposes the same (user, layer) slot as the scalar path.
            #
            # valid_global clamps the write to the real token end, exactly as the dense KVPE write does
            # (mla.py's update_padded_kv_cache call). Without it a partial final chunk filled
            # [ceil32(actual_end), end_pos) with PAD keys, where eager leaves those rows untouched -- so the
            # traced index-K cache diverged from the untraced one on the only chunk shape that can differ.
            # A full chunk has actual_end == end_pos, making the clamp a no-op, which is why this went
            # unnoticed: the traced tests only ever drive full chunks.
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                index_kbuf,
                k,
                metadata[0],  # slot_idx tensor
                metadata[1],  # kv_actual_global tensor
                layer_idx=cache_layer_idx,
                num_layers=self._index_cache_layers,
                cluster_axis=cluster_axis,
                valid_global=metadata[2],  # actual_end tensor: real-token clamp, same as the dense path
                tp_axis=tp_axis,
            )
        else:
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                index_kbuf,
                k,
                slot_idx=cache_user_id,
                layer_idx=cache_layer_idx,
                num_layers=self._index_cache_layers,
                kv_actual_global=start_pos,
                cluster_axis=cluster_axis,
                valid_global=actual_end,
                tp_axis=tp_axis,
            )
        ttnn.deallocate(k)

    def _chain_stem(
        self,
        hidden_states,
        qr,
        qr_tp_local,
        seq_len,
        start_pos,
        rope_tensors,
        cache_user_id,
        cache_layer_idx,
        index_kv_cache,
        actual_end,
        metadata,
        query_scale_terms,
    ):
        """Run separate K, Q and head-weight ops for configurations outside the fused stem's contract.

        Blackhole TP groups use the fused path for supported Kimi, GLM and ML4 layers.
        See _use_fused_stem in __init__ for the exact conditions.
        """
        a = self.index_args
        self.write_k(
            hidden_states,
            seq_len,
            start_pos,
            rope_tensors=rope_tensors,
            cache_user_id=cache_user_id,
            cache_layer_idx=cache_layer_idx,
            index_kbuf=index_kv_cache,
            actual_end=actual_end,
            metadata=metadata,
        )

        tpsp = self.tp_factor > 1
        sq_local = seq_len // self.tp_factor
        # The dtype the head split receives: bf16 when the per-call Hadamard follows (it materializes BFP8 once),
        # else the final, scored BFP8 query (NoPE: Hadamard folded into wq_b, or no rotation).
        q_heads_dtype = ttnn.bfloat16 if self._q_hadamard_per_call else ttnn.bfloat8_b
        assert (query_scale_terms is not None) == self._ssmax, "SSMax position terms are passed exactly with SSMax"
        if self._queries_from_hidden:
            assert qr is None, "this indexer's queries come from the hidden state; it takes no q latent"
            q = self._hidden_query_rows(hidden_states)  # bf16
        else:
            # Select the indexer's query rows BEFORE the replicated Q projection/RoPE/Hadamard.
            # Keep the original shared latent alive: the main MLA Q stem consumes it after this forward.
            # qr_tp_local: the caller already reduced the q_a latent to these rows (see ttMLA._qkv_a_latent_tp_rows).
            qr_local = ttnn.mesh_partition(qr, dim=2, cluster_axis=self.tp_axis) if tpsp and not qr_tp_local else qr
            wq_b_cfg = self._resolve_mm_cfg("indexer.wq_b", sq_local)
            q = ttnn.linear(
                qr_local,
                self._idx_wq_b,
                compute_kernel_config=self.default_compute_kernel_config,
                memory_config=wq_b_cfg["out_mem_config"] if wq_b_cfg is not None else ttnn.DRAM_MEMORY_CONFIG,
                **({"program_config": wq_b_cfg["program_config"]} if wq_b_cfg is not None else {}),
                # Preserve the unquantized values through the per-call Hadamard, then materialize BFP8 once below.
                # Without one (NoPE: folded into wq_b, or no rotation), this is already the final query: emit BFP8.
                dtype=q_heads_dtype,
            )  # [1,1,S/(sp*tp),H_idx*D_idx] — all heads, only this TP rank's query rows
            if qr_local is not qr:
                ttnn.deallocate(qr_local)
        if self._ssmax:
            q = self._ssmax_scale_rows(q, query_scale_terms, q_heads_dtype)
        # The heads and their RoPE go to L1 when the per-call Hadamard writes the scored query to DRAM after them:
        # ring_indexer_score_dsa writes its logits where q is.
        q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            q,
            num_heads=a.index_n_heads,
            num_kv_heads=0,
            transpose_k_heads=False,
            memory_config=l1_if_fits(q.shape, 2, 8 << 20) if self._q_hadamard_per_call else ttnn.DRAM_MEMORY_CONFIG,
        )  # [1,H_idx,S/(sp*tp),D_idx] — all heads resident
        # Reuse the SP-sharded tables. The op preserves their original slab stride and adds this TP
        # query window after deriving the rotated start, including metadata-driven trace replays.
        q_dev = self._bc_rope_pe(
            q, rope_tensors, start_pos, metadata=metadata, seq_subshard_axis=self.tp_axis if tpsp else None
        )
        if q_dev is not q:  # a NoPE indexer returns q itself
            ttnn.deallocate(q)
        if self._q_hadamard_per_call:
            q_hadamard_cfg = self._resolve_mm_cfg("indexer.q_hadamard", sq_local)
            q_h = ttnn.matmul(
                q_dev,
                self._index_hadamard,
                dtype=ttnn.bfloat8_b,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,  # ring_indexer_score_dsa writes its logits where q is
                compute_kernel_config=self.default_compute_kernel_config,
                **({"program_config": q_hadamard_cfg["program_config"]} if q_hadamard_cfg is not None else {}),
            )
            ttnn.deallocate(q_dev)
            q_dev = q_h

        # weights_proj: device stem -> reduce TP partials and scatter query rows. The static scale is
        # already folded into the persistent projection weight in _upload_weights().
        if self.tp_factor > 1:
            # Sum TP partials and scatter the sequence rows consumed by local scoring.
            weights = ttnn.experimental.matmul_reduce_scatter_prefill(
                hidden_states,
                self._idx_wproj,
                cluster_axis=self.tp_axis,
                scatter_dim=-2,
                topology=self.tp_ccl_topology,
                num_links=self.ccl_num_links,
            )
        else:
            wproj_cfg = self._resolve_mm_cfg("indexer.weights_proj", seq_len)
            weights = ttnn.linear(
                hidden_states,
                self._idx_wproj,
                compute_kernel_config=self.default_compute_kernel_config,
                memory_config=wproj_cfg["out_mem_config"] if wproj_cfg is not None else ttnn.DRAM_MEMORY_CONFIG,
                **({"program_config": wproj_cfg["program_config"]} if wproj_cfg is not None else {}),
            )
        if weights.shape[-1] != a.index_n_heads:
            weights = weights[..., : a.index_n_heads]
        return q_dev, weights

    def _fused_stem(
        self,
        hidden_states,
        qr,
        qr_tp_local,
        seq_len,
        start_pos,
        rope_tensors,
        cache_user_id,
        cache_layer_idx,
        index_kv_cache,
        actual_end,
        metadata,
        query_scale_terms,
    ):
        assert (query_scale_terms is not None) == self._ssmax
        # cache_layer_idx arrives mapped (score() applies _cache_slot).
        # Positions: the runtime's persistent metadata tensors (read on device, rewritten between trace replays), else
        # host ints, which allocate nothing and are baked into a trace at capture, as the chain's are.
        if metadata is not None:
            slot, kv, valid = metadata[0], metadata[1], metadata[2]
        else:
            end_pos = start_pos + seq_len * self.sp_factor
            slot, kv, valid = int(cache_user_id), int(start_pos), int(end_pos if actual_end is None else actual_end)
        # Hidden states may be interleaved in L1 or DRAM. The fused Q cores consume
        # TP-local DRAM rows of either the latent or the two SSMax position terms.
        dram = ttnn.DRAM_MEMORY_CONFIG
        h_mc = hidden_states.memory_config()
        h_as_is = h_mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED and h_mc.buffer_type in (
            ttnn.BufferType.DRAM,
            ttnn.BufferType.L1,
        )
        h = hidden_states if h_as_is else ttnn.to_memory_config(hidden_states, dram)
        projected_q = None
        if self._queries_from_hidden:
            assert qr is None
            projected_q = self._hidden_query_rows(h)
            q_in = ttnn.mesh_partition(query_scale_terms, dim=2, cluster_axis=self.tp_axis)
        else:
            q_in = qr if qr_tp_local else ttnn.mesh_partition(qr, dim=2, cluster_axis=self.tp_axis)
        if q_in.memory_config() != dram:
            q_in = ttnn.to_memory_config(q_in, dram)
        q, weights = ttnn.experimental.indexer_fused(
            h,
            q_in,
            self._idx_wk,
            self._idx_knorm_w,
            self._idx_knorm_b,
            self._idx_ssmax if self._queries_from_hidden else self._idx_wq_b,
            self._idx_wproj,
            index_kv_cache,
            slot,
            kv,
            valid,
            layer_idx=cache_layer_idx,
            rope_tensors=rope_tensors if self._index_rope_dim != 0 else None,
            projected_q=projected_q,
            # HiFi2 misses ML4's indexer score error gate with SSMax.
            compute_kernel_config=self.hifi4_fp32_compute_kernel_config if self._queries_from_hidden else None,
            **self._fused_args,
        )
        if projected_q is not None:
            ttnn.deallocate(projected_q)
        if h is not hidden_states:
            ttnn.deallocate(h)
        if q_in is not qr:
            ttnn.deallocate(q_in)
        return q, weights

    def score(
        self,
        hidden_states: ttnn.Tensor,
        qr: ttnn.Tensor,
        seq_len: int,
        start_pos: int = 0,
        rope_tensors: dict = None,
        cache_user_id: int = 0,
        cache_layer_idx: int = 0,
        index_kv_cache: ttnn.Tensor = None,
        actual_end: int = None,
        metadata=None,
        qr_tp_local: bool = False,
        two_level_from: int | None = None,
        query_scale_terms: ttnn.Tensor = None,
    ) -> IndexerSelectionState:
        """Run indexer stems and scoring, returning device logits plus selection metadata.

        The score is SP-sharded on the query axis (each chip scores its own S/(sp*tp) rows; no Q/W
        all-gather). Selection and optional TP redistribution are deliberately separate stages so a
        caller can schedule another independent subdevice program beside local top-k.

        ``index_kv_cache``: the persistent per-user key cache, allocated by the caller and passed in every
        call — the same ownership as ttMLA's KVPE ``kvpe_cache``. ALWAYS required (the indexer never
        self-allocates it): the indexer is always block-cyclic, and single-shot is folded onto that path as
        one full-seq chunk at offset 0, so there is no natural path that skips the cache.

        ``qr`` is the shared q_a latent (q_a_proj + TP all-reduce + q_a_layernorm) — ttMLA computes it once
        and passes it in, or with ``qr_tp_local`` only this TP rank's normalized query rows; the indexer applies wq_b to it (no q_a stem of its own). ``qr`` is NOT deallocated
        here — ttMLA's _q_stem consumes it afterwards. ``hidden_states`` is still needed for the K stem
        (write_k) and the per-head weights (weights_proj). (write_k is called internally here; ttMLA.forward
        only ever calls self._indexer.forward — it never calls write_k directly.)

        Direct-Q models have no ``qr``: their queries come from normalized hidden rows, scaled for SSMax
        with the same per-chunk ``query_scale_terms`` as ttMLA.

        ``rope_tensors`` (the MLA's block-cyclic indexed cos/sin/trans) and ``cache_user_id`` (per-user slot)
        drive the per-user block-cyclic key cache + block-cyclic scoring. Scoring and transport are bounded
        by the written prefix, rounded to complete block-cyclic slabs for the fixed-size ring protocol."""
        assert not self.key_only, "a key-only indexer (KV-only layer) has no query weights; it only runs write_k"
        a = self.index_args
        cache_layer_idx = self._cache_slot(cache_layer_idx)
        glob = seq_len * self.sp_factor  # global query/key count this chunk
        end_pos = start_pos + glob
        # Read bound matching write_k's clamp, on the 32-row write grid: scoring and transport follow the
        # POPULATED prefix, not the padded window. Real query rows all sit below actual_end so their top-k
        # is unchanged; the pad rows past it have no keys, which indexer_score allows.
        valid_pos = end_pos if actual_end is None else min(end_pos, -(-actual_end // ttnn.TILE_SIZE) * ttnn.TILE_SIZE)
        # Block-cyclic key cache is caller-owned (like the KVPE cache) — required, never self-allocated.
        assert index_kv_cache is not None, (
            "block-cyclic indexer requires an externally-allocated index_kv_cache passed to forward() "
            "(same ownership as the MLA KVPE cache); none was provided"
        )
        # Flat user-major slot into the shared [num_users*_index_cache_layers, 1, T, D_idx] cache — same
        # formula as ttMLA._cache_batch_idx for the KVPE cache (cache_layer_idx is the LOCAL per-rank cache
        # slot, compacted to the full-layer rank above for GLM-5.3 cross-layer reuse). Written by write_k
        # and selected in-kernel by the fused ring indexer.
        cache_batch_idx = cache_user_id * self._index_cache_layers + cache_layer_idx
        tpsp = self.tp_factor > 1
        sq_local = seq_len // self.tp_factor
        stem = self._fused_stem if self._use_fused_stem else self._chain_stem
        q_dev, weights = stem(
            hidden_states,
            qr,
            qr_tp_local,
            seq_len,
            start_pos,
            rope_tensors,
            cache_user_id,
            cache_layer_idx,
            index_kv_cache,
            actual_end,
            metadata,
            query_scale_terms,
        )

        # Q and gate weights now have the same TP×SP query ownership. Scoring still uses the original
        # full-SP cache geometry below; only the input query count and its TP sub-offset are smaller.
        qc = get_indexer_q_chunk(a.index_n_heads, (64 if sq_local % 64 == 0 else 32) if tpsp else 64)

        # Causality is fused inside indexer_score (future columns -> -inf from chunk_start_idx), so no triu
        # mask here. All H_idx heads are resident on-chip (wq_b replicated), so the key cache is read ONCE --
        # but that needs L1 headroom, so the chunks are bounded by resident head count (DSA_INDEXER_CONFIG).
        k_chunk = get_indexer_key_chunk(a.index_n_heads)
        # k_chunk_size feeds the HASHED program config, so it must not vary per chunk (a per-chunk value
        # would compile a new program per chunk and defeat trace reuse). min(k_chunk, glob) is chunk-invariant
        # for a fixed config -- glob = seq_len*sp is the same on every chunk. The valid extent travels in the
        # hash-excluded kv_len.
        cfg = ttnn.IndexerScoreProgramConfig(q_chunk_size=qc, k_chunk_size=min(k_chunk, glob))
        # TP×SP-sharded queries: each chip scores its S/(sp*tp) rows while the fused ring gathers the
        # remote block-cyclic K slabs into a shared persistent full-T buffer, overlapping gather and compute.
        #
        # kv_len bounds the score to the populated prefix. It writes logits[..., :valid_pos] and leaves the
        # tail stale rather than -inf; top-k gets the same valid length so it never ranks that tail.
        #
        # The op takes the persistent multi-slot ND-sharded cache directly: the gather selects one slot and
        # moves only the block-cyclic slabs kv_len touches, and the score reader addresses its own shard.
        #
        # The index cache is always striped over sp*tp and TP-split Q leaves this chip Sq' rows, so the
        # mesh itself is the block-cyclic ring: one full-mesh snake replaces the SP ring plus a TP leg.
        # cluster_axis=None is what selects it; the op resolves the snake across both mesh axes.
        k_local = index_kv_cache
        k_full = self.tt_ccl.get_indexer_ring_k_buffer(local_k=k_local, sp_axis=None)
        # Trace-safe path: the start position, cache slot and valid length ride device tensors instead of
        # the host scalars a captured program would freeze at their capture-time values.
        traced = metadata is not None
        host_start = time.perf_counter() if _fused_ring_host_timing_enabled() else None
        # two_level_from: the score also writes each row's 32-key block maxima for search lengths from it, from which
        # top-k then selects in two levels (shorter searches run single-level); None: single-level. Two-level pays when
        # top-k runs alone, not beside the KV gather, so full layers start it at the full-layer dispatch cutoff.
        width = k_full.shape[2]
        block_max = None
        if (
            two_level_from is not None
            and self.index_topk_capacity == 2048
            # more than 2048 blocks, at most 2M keys: topk_large_indices' two-level widths
            and 65536 < width <= 2097152
            and width % 32 == 0
            and (traced or valid_pos % 32 == 0)
        ):
            block_max = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, q_dev.shape[2], width // 32]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                q_dev.device(),
                ttnn.DRAM_MEMORY_CONFIG,
            )
        logits = ttnn.experimental.ring_indexer_score_dsa(
            q_dev,
            k_full,
            weights,
            k_local,
            self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=None),
            cluster_axis=None,
            topology=self.sp_ccl_topology,
            num_links=self.ccl_num_links,
            program_config=cfg,
            # Chunk start and valid extent. Under trace the kernel derives kv_len as
            # chunk_start + sp*chunk_local, the same value the scalar path passes.
            chunk_start_idx=None if traced else start_pos,
            chunk_start_idx_tensor=metadata[1] if traced else None,
            kv_len=None if traced else valid_pos,
            # The kernel then CAPS that derived kv_len at ceil32(valid_end_tensor), which is exactly the
            # scalar path's min(end_pos, ceil32(actual_end)). Passing the real end is what makes the two
            # paths agree on a PARTIAL chunk: uncapped, the traced score covered columns the request never
            # wrote, and while real query rows are causally shielded from them (every such key sits at
            # s > t), PAD query rows are not, so their top-k diverged from the scalar path's. It also
            # narrows the scored extent instead of always paying for the full padded window.
            valid_end_tensor=metadata[2] if traced else None,
            # Cache slot. The full-mesh gather reads the multi-slot cache itself rather than a rebuilt
            # batch-1 slab, so there is a slot to select; the reader recomposes user*layers + layer_idx.
            cache_batch_idx=None if traced else cache_batch_idx,
            cache_batch_idx_tensor=metadata[0] if traced else None,
            index_cache_num_layers=self._index_cache_layers,
            index_cache_layer_idx=cache_layer_idx,
            # Full mesh leaves the sequence-axis roles empty: sp == mesh_size already expresses both the
            # sp*tp striping and the TP query split, so naming either axis would double-apply it.
            seq_subshard_axis=None,
            block_cyclic_sp_axis=None,
            # The per-device slab is this chip's Q rows.
            block_cyclic_chunk_local=q_dev.shape[2],
            block_max_output=block_max,
            # top-k's two-level cutover: below it top-k runs single-level and never reads them.
            block_max_from_length=two_level_from or 0,
            # The full mesh stripes the key cache over every device already.
            block_cyclic_cache_tp_sharded=False,
            # Q rows and the index cache are SP-major (sp_coord*tp + tp_coord): row-major on the mesh at
            # sp_axis=0, column-major at sp_axis=1.
            full_mesh_outer_axis=self.sp_axis,
        )
        if host_start is not None:
            _fused_ring_host_timing["calls"] += 1
            _fused_ring_host_timing["seconds"] += time.perf_counter() - host_start
        # wq_b replicated -> each chip already holds the COMPLETE head-summed logit, so there is NO
        # partial-logit all-reduce over tp. This is the win: the removed step was a 2-CCL (RS+AG) all-reduce
        # spanning the full end_pos-wide logit (+ a TILE<->ROW_MAJOR round-trip), the indexer's dominant cost.
        # Top-k key indices [1,1,S/(sp*tp),k] (ROW_MAJOR uint32). Future/pad -inf columns surface as the
        # 0xFFFFFFFF sentinel that sparse_mla drops. The indexer score/cache contract requires a
        # 16-element-aligned key prefix; this is independent of fixed top-k capacity.
        # Host-side end_pos is unknown under capture (start_pos is read on-device), so the metadata path
        # asserts the invariant that actually has to hold: the per-chunk stride. actual_start's
        # 16-alignment is already a precondition of update_padded_kv_cache, which writes the same cache.
        if metadata is not None:
            assert glob % 16 == 0, f"indexer chunk stride must be 16-element aligned; got glob={glob}"
        else:
            assert valid_pos % 16 == 0, f"indexer cache prefix must be 16-element aligned; got valid_pos={valid_pos}"
        # Block-cyclic logits are the full preallocated width T with a stale tail beyond the scored prefix
        # (kv_len only wrote that prefix); valid_length bounds top-k to it so the tail is never ranked.
        # topk_large_indices also requires valid_length <= T, which valid_pos satisfies.
        topk_valid_length = None if metadata is not None else valid_pos
        # Metadata path: top-k's bound must MATCH the score's kv_len or it ranks a stale tail (kv_len too
        # small) or drops real keys (too large). Both are derived from the same metadata[1] word plus the
        # same structural chunk_global, so they cannot drift: valid_length = actual_start + glob = end_pos.
        return IndexerSelectionState(
            logits=logits,
            topk_valid_length=topk_valid_length,
            valid_length_tensor=metadata[1] if metadata is not None else None,
            # Same cap as the score op above, from the same tensor. These two bounds MUST match: a looser
            # score with a tighter top-k drops real keys, the reverse ranks a stale tail.
            valid_end_tensor=metadata[2] if metadata is not None else None,
            valid_length_offset=glob if metadata is not None else 0,
            requires_tp_redistribution=tpsp and not self.output_tp_sequence_sharded,
            block_max=block_max,
            two_level_from=two_level_from,
        )

    def select_local(
        self,
        state: IndexerSelectionState,
        *,
        subdevice_id: ttnn.SubDeviceId | None = None,
        sub_core_grids: ttnn.CoreRangeSet | None = None,
        dram_read_noc: ttnn.NOC | None = None,
    ) -> ttnn.Tensor:
        """Select local top-k indices, optionally confined to one loaded subdevice/core grid.

        dram_read_noc picks the NoC top-k streams the logits from DRAM on (None = the op's default).
        """
        metadata_kwargs = {}
        if state.valid_length_tensor is not None:
            metadata_kwargs.update(
                valid_length_tensor=state.valid_length_tensor,
                valid_length_offset=state.valid_length_offset,
                valid_end_tensor=state.valid_end_tensor,
            )
        if state.block_max is not None:
            metadata_kwargs.update(block_max_tensor=state.block_max, two_level_cutover=state.two_level_from)
        return ttnn.experimental.topk_large_indices(
            state.logits,
            k=self.index_topk_capacity,
            valid_length=state.topk_valid_length,
            **metadata_kwargs,
            subdevice_id=subdevice_id,
            sub_core_grids=sub_core_grids,
            dram_read_noc=dram_read_noc,
        )

    def finalize_distribution(
        self,
        local_indices: ttnn.Tensor,
        state: IndexerSelectionState,
    ) -> ttnn.Tensor:
        """Preserve TP-sharded indices or restore [1,1,S/sp,k] after local top-k.

        This stage contains default/full-grid layout conversions and the TP high-bandwidth gather. It
        must run only after a sparse-MLA overlap manager has been cleared and both restricted branches
        have joined.
        """
        idx = local_indices
        # Head-to-sequence attention consumes the local TP query shards directly.
        # Only head-sharded attention needs all S/sp query rows gathered on each TP rank.
        if state.requires_tp_redistribution:
            # The dedicated gather supports ROW_MAJOR uint32 on a partial mesh axis.
            idx_local = idx
            idx = self._tp_all_gather(idx_local, dim=2)  # [1,1,S/sp,k] ROW_MAJOR
            ttnn.deallocate(idx_local)
            # high_bw_all_gather returns a fresh wrapper around model-owned scratch; do not
            # deallocate its backing buffer on the hot path.
        return idx

    def forward(
        self,
        hidden_states: ttnn.Tensor,
        qr: ttnn.Tensor,
        seq_len: int,
        start_pos: int = 0,
        rope_tensors: dict = None,
        cache_user_id: int = 0,
        cache_layer_idx: int = 0,
        index_kv_cache: ttnn.Tensor = None,
        actual_end: int = None,
        metadata=None,
        qr_tp_local: bool = False,
        query_scale_terms: ttnn.Tensor = None,
    ) -> ttnn.Tensor:
        """Sequential compatibility wrapper for direct callers and non-overlapped sparse MLA."""
        state = self.score(
            hidden_states,
            qr,
            seq_len,
            start_pos=start_pos,
            rope_tensors=rope_tensors,
            cache_user_id=cache_user_id,
            cache_layer_idx=cache_layer_idx,
            index_kv_cache=index_kv_cache,
            actual_end=actual_end,
            metadata=metadata,
            qr_tp_local=qr_tp_local,
            query_scale_terms=query_scale_terms,
        )
        local_indices = self.select_local(state)
        return self.finalize_distribution(local_indices, state)


class TtIndexer(TtIndexerBase):
    """DeepSeek-V3.2/GLM DSA indexer.

    All behavior intentionally remains inherited from the pre-variant
    implementation so the refactor does not alter the optimized DSA path.
    """


class TtCsaIndexer(TtIndexerBase):
    """DeepSeek-V4 ratio-4 indexer backed by compressed block-cyclic keys.

    ``seq_len`` and ``active_seq_len`` are global token counts at construction. ``self.seq_len`` and
    ``index_entries`` are compressed-entry counts, while ``active_seq_len_local`` and forward's
    ``seq_len`` remain token counts.
    """

    WEIGHT_NAMES = (
        "compressor.indexer.q_b_proj",
        "compressor.indexer.kv_proj",
        "compressor.indexer.gate_proj",
        "compressor.indexer.position_bias",
        "compressor.indexer.kv_norm",
        "compressor.indexer.scorer.weights_proj",
    )
    WEIGHT_DTYPES = {
        "compressor.indexer.q_b_proj": ttnn.bfloat8_b,
        "compressor.indexer.kv_proj": ttnn.bfloat8_b,
        "compressor.indexer.gate_proj": ttnn.bfloat8_b,
        "compressor.indexer.position_bias": ttnn.bfloat16,
        "compressor.indexer.kv_norm": ttnn.bfloat16,
        "compressor.indexer.scorer.weights_proj": ttnn.bfloat16,
    }
    REQUIRED_CONFIG_FIELDS = ("index_topk", "index_n_heads", "index_head_dim", "compress_rates")

    @classmethod
    def matches_config(cls, config) -> bool:
        return super().matches_config(config) and config.compress_rates.get("compressed_sparse_attention") is not None

    @staticmethod
    def _cache_short_name(weight_name: str) -> str:
        short = weight_name.split(".")[-1]
        if short == "q_b_proj":
            short = "q_b_repl"
        return f"csa_{short}"

    @classmethod
    def has_host_weights(cls, state_dict) -> bool:
        if not state_dict:
            return False
        return all(
            (name in state_dict if name.endswith("position_bias") else f"{name}.weight" in state_dict)
            for name in cls.WEIGHT_NAMES
        )

    @classmethod
    def extract_host_weights(cls, state_dict) -> dict:
        if not state_dict:
            return {}
        result = {}
        for name in cls.WEIGHT_NAMES:
            key = name if name.endswith("position_bias") else f"{name}.weight"
            if key in state_dict:
                result[name] = state_dict[key]
        return result

    @classmethod
    def from_reference(cls, reference, **kwargs) -> "TtCsaIndexer":
        idx_host = {
            "compressor.indexer.q_b_proj": reference.q_b_proj.weight,
            "compressor.indexer.kv_proj": reference.kv_proj.weight,
            "compressor.indexer.gate_proj": reference.gate_proj.weight,
            "compressor.indexer.position_bias": reference.position_bias,
            "compressor.indexer.kv_norm": reference.kv_norm.weight,
            "compressor.indexer.scorer.weights_proj": reference.scorer.weights_proj.weight,
        }
        return cls(idx_host, rotary_emb=reference.rotary_emb, **kwargs)

    @classmethod
    def _convert_and_cache_weights(
        cls, idx_host, mesh_device, config, layer_idx, sp_axis: int, tp_axis: int, cache_path=None, device=None
    ):
        index_n_heads = config.index_n_heads
        index_head_dim = config.index_head_dim
        hidden_size = config.hidden_size
        q_lora_rank = config.q_lora_rank
        compress_rate = config.compress_rates["compressed_sparse_attention"]

        def cache_name(name):
            short = cls._cache_short_name(name)
            return str(cache_path / f"layer_{layer_idx}.mla.indexer_{short}") if cache_path else None

        if not idx_host and (device is None or not cls.check_cache_complete(cache_path, f"layer_{layer_idx}.mla")):
            raise RuntimeError(
                f"CSA indexer layer {layer_idx} has neither host weights nor a complete cache at {cache_path!r}"
            )
        tensors = (
            dict(idx_host)
            if idx_host
            else {
                "compressor.indexer.q_b_proj": torch.empty(index_n_heads * index_head_dim, q_lora_rank),
                "compressor.indexer.kv_proj": torch.empty(2 * index_head_dim, hidden_size),
                "compressor.indexer.gate_proj": torch.empty(2 * index_head_dim, hidden_size),
                "compressor.indexer.position_bias": torch.empty(compress_rate, 2 * index_head_dim),
                "compressor.indexer.kv_norm": torch.empty(index_head_dim),
                "compressor.indexer.scorer.weights_proj": torch.empty(index_n_heads, hidden_size),
            }
        )
        memory_config = ttnn.DRAM_MEMORY_CONFIG if device else None

        def as_tensor(name, tensor, *, transpose=False, shard_hidden=False, reshape=None):
            value = tensor.detach() if hasattr(tensor, "detach") else tensor
            if transpose:
                value = value.T
            if reshape is not None:
                value = value.reshape(reshape)
            mapper = ttnn.ReplicateTensorToMesh(mesh_device)
            if shard_hidden:
                dims = [None, None]
                dims[tp_axis] = 0
                mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims)
            return ttnn.as_tensor(
                value.contiguous().to(torch.bfloat16),
                device=device,
                layout=ttnn.TILE_LAYOUT,
                dtype=cls.WEIGHT_DTYPES[name],
                memory_config=memory_config,
                mesh_mapper=mapper,
                cache_file_name=cache_name(name),
                cache_dump_mode=weight_cache_dump_mode(),
            )

        result = {
            "q_b_proj": as_tensor(
                "compressor.indexer.q_b_proj", tensors["compressor.indexer.q_b_proj"], transpose=True
            ),
            "kv_proj": as_tensor(
                "compressor.indexer.kv_proj",
                tensors["compressor.indexer.kv_proj"],
                transpose=True,
                shard_hidden=True,
            ),
            "gate_proj": as_tensor(
                "compressor.indexer.gate_proj",
                tensors["compressor.indexer.gate_proj"],
                transpose=True,
                shard_hidden=True,
            ),
            "position_bias": as_tensor(
                "compressor.indexer.position_bias",
                tensors["compressor.indexer.position_bias"],
                reshape=(1, 1, compress_rate, 2 * index_head_dim),
            ),
            "kv_norm": as_tensor(
                "compressor.indexer.kv_norm",
                tensors["compressor.indexer.kv_norm"],
                reshape=(1, 1, 1, index_head_dim),
            ),
            "weights_proj": as_tensor(
                "compressor.indexer.scorer.weights_proj",
                tensors["compressor.indexer.scorer.weights_proj"],
                transpose=True,
                shard_hidden=True,
            ),
        }
        if device is None:
            for value in result.values():
                del value
            return None
        return result

    def __init__(
        self,
        idx_host,
        *,
        rotary_emb,
        config,
        mesh_device,
        sp_axis: int,
        tp_axis: int,
        default_compute_kernel_config,
        hifi4_fp32_compute_kernel_config,
        weight_cache_path,
        layer_idx: int,
        tt_ccl,
        ccl_num_links: int,
        sp_ccl_topology,
        tp_ccl_topology,
        seq_len: int = 1024,
        active_seq_len: int | None = None,
        slot_num: int = 1,
        layer_num: int = 1,
        first_layer_idx: int | None = None,
    ):
        assert slot_num >= 1, f"slot_num must be positive, got {slot_num}"
        # One overlap-state pair per cache-user slot: the key cache is multi-slot (keyed by
        # cache_user_id) and a chunk's terminal compressor state is the next chunk's predecessor, so
        # slots must not share the pair or one user would consume another's boundary state.
        self._slot_num = slot_num
        self.compress_rate = int(config.compress_rates["compressed_sparse_attention"])
        assert self.compress_rate == 4, f"V4 CSA requires compression ratio 4, got {self.compress_rate}"
        assert seq_len % self.compress_rate == 0

        self.config = config
        self.mesh_device = mesh_device
        self.sp_axis = sp_axis
        self.tp_axis = tp_axis
        self.sp_factor = mesh_device.shape[sp_axis]
        self.tp_factor = mesh_device.shape[tp_axis]
        self.tp_shard_kv = False
        self.default_compute_kernel_config = default_compute_kernel_config
        self.hifi4_fp32_compute_kernel_config = hifi4_fp32_compute_kernel_config
        self.weight_cache_path = weight_cache_path
        self.layer_idx = layer_idx
        self.layer_num = layer_num
        self.tt_ccl = tt_ccl
        self.ccl_num_links = ccl_num_links
        self.sp_ccl_topology = sp_ccl_topology
        self.tp_ccl_topology = tp_ccl_topology
        self.index_args = SimpleNamespace(
            index_n_heads=config.index_n_heads,
            index_head_dim=config.index_head_dim,
            index_topk=config.index_topk,
            index_rope_interleave=getattr(config, "index_rope_interleave", True),
        )

        active_tokens = active_seq_len if active_seq_len is not None else seq_len
        assert active_tokens % (self.compress_rate * self.sp_factor) == 0
        assert (
            seq_len // self.compress_rate // self.sp_factor
        ) % ttnn.TILE_SIZE == 0, "the local compressed cache must be tile aligned"
        assert (
            active_tokens // self.compress_rate
        ) % 16 == 0, "each compressed prefix increment must satisfy topk_large_indices alignment"
        self.max_token_seq_len = seq_len  # tokens; self.seq_len below is compressed entries
        self.seq_len = seq_len // self.compress_rate
        self.index_topk_capacity = min(self.index_args.index_topk, self.seq_len)
        assert 16 <= self.index_topk_capacity <= 2048 and self.index_topk_capacity % 16 == 0
        self.active_seq_len = active_tokens
        self.active_seq_len_local = active_tokens // self.sp_factor

        num_full = num_full_indexer_layers(config)
        self._is_index_compact = num_full is not None
        base = full_indexer_rank(config, first_layer_idx) if first_layer_idx is not None else 0
        if not self._is_index_compact:
            self._index_layer_idx = layer_idx
            self._index_cache_layers = layer_num
        else:
            self._index_layer_idx = full_indexer_rank(config, layer_idx) - base
            self._index_cache_layers = (
                num_full if first_layer_idx is None else full_indexer_rank(config, first_layer_idx + layer_num) - base
            )

        self._k_all_gather_output = None
        self._topk_indices_all_gather_output = None
        if self.tp_factor > 1:
            assert self.active_seq_len_local % self.tp_factor == 0
            assert (self.active_seq_len_local // self.tp_factor) % ttnn.TILE_SIZE == 0

        self._upload_weights(idx_host)
        hadamard = normalized_hadamard_matrix(self.index_args.index_head_dim).reshape(
            1, 1, self.index_args.index_head_dim, self.index_args.index_head_dim
        )
        self._index_hadamard = ttnn.from_torch(
            hadamard,
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self.rope_head_dim = int(config.qk_rope_head_dim)
        self._compressor = TtCSACompressor(
            mesh_device,
            kv_proj_weight=None,
            gate_proj_weight=None,
            position_bias=None,
            kv_norm_weight=None,
            head_dim=self.index_args.index_head_dim,
            compress_rate=self.compress_rate,
            rope_head_dim=self.rope_head_dim,
            rotary_emb=rotary_emb,
            rms_norm_eps=config.rms_norm_eps,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            topology=(sp_ccl_topology, tp_ccl_topology) if sp_ccl_topology != tp_ccl_topology else sp_ccl_topology,
            preloaded_weights={
                "kv_proj": self._idx_kv_proj,
                "gate_proj": self._idx_gate_proj,
                "position_bias": self._idx_position_bias,
                "kv_norm": self._idx_knorm,
            },
        )
        self._compressor.alloc_tables(seq_len, active_tokens)
        token_table_rows = rope_table_tokens(seq_len, active_tokens)
        self._query_rope = self._compressor.ops.build_rope_table(token_table_rows, 1)
        self._query_index = self._compressor.ops.rope_index_base(self.active_seq_len_local)
        self.reset_overlap_state()

    def _upload_weights(self, idx_host):
        weights = self._convert_and_cache_weights(
            idx_host,
            self.mesh_device,
            self.config,
            self.layer_idx,
            self.sp_axis,
            self.tp_axis,
            cache_path=self.weight_cache_path,
            device=self.mesh_device,
        )
        self._idx_wq_b = weights["q_b_proj"]
        self._idx_wproj = ttnn.multiply(
            weights["weights_proj"],
            self.index_args.index_n_heads**-0.5 * self.index_args.index_head_dim**-0.5,
        )
        ttnn.deallocate(weights["weights_proj"])
        self._idx_kv_proj = weights["kv_proj"]
        self._idx_gate_proj = weights["gate_proj"]
        self._idx_position_bias = weights["position_bias"]
        self._idx_knorm = weights["kv_norm"]

    def reset_overlap_state(self, cache_user_id: int | None = None) -> None:
        """Start over from no predecessor window, for slot ``cache_user_id`` or, when None, for every
        cache-user slot. The inner compressor owns the layout, since it is the one that consumes and emits
        these. TtCSA.new_state resets a slot alongside the block compressor so both states begin at the
        same token position.

        One pair per slot: two users sharing this instance must not share the overlap state, or the
        second user's first chunk would consume the first user's terminal state (see __init__). Resetting
        one slot leaves the others where they are, since their users may be mid-prefill."""
        if cache_user_id is not None:
            assert (
                0 <= cache_user_id < self._slot_num
            ), f"cache_user_id {cache_user_id} is outside [0, {self._slot_num})"
            # Allocated before the old pair is freed, so a failed allocation leaves the slot as it was.
            kv_state, score_state = self._compressor.alloc_overlap_state()
            old = (self._overlap_kv_state[cache_user_id], self._overlap_score_state[cache_user_id])
            self._overlap_kv_state[cache_user_id] = kv_state
            self._overlap_score_state[cache_user_id] = score_state
            for state in old:
                ttnn.deallocate(state)
            return
        if hasattr(self, "_overlap_kv_state"):
            for state in (*self._overlap_kv_state, *self._overlap_score_state):
                ttnn.deallocate(state)
        self._overlap_kv_state = []
        self._overlap_score_state = []
        for _ in range(self._slot_num):
            kv_state, score_state = self._compressor.alloc_overlap_state()
            self._overlap_kv_state.append(kv_state)
            self._overlap_score_state.append(score_state)

    @property
    def index_entries(self) -> int:
        """Compressed-entry capacity, as opposed to the token counts accepted by forward."""
        return self.seq_len

    def _apply_index_hadamard(self, tensor: ttnn.Tensor, *, dtype) -> ttnn.Tensor:
        return ttnn.matmul(
            tensor,
            self._index_hadamard,
            dtype=dtype,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.default_compute_kernel_config,
        )

    def _q_stem(self, qr: ttnn.Tensor) -> ttnn.Tensor:
        q = ttnn.linear(
            qr,
            self._idx_wq_b,
            compute_kernel_config=self.default_compute_kernel_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
        )
        q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            q,
            num_heads=self.index_args.index_n_heads,
            num_kv_heads=0,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return q

    def _head_weights(self, hidden_states: ttnn.Tensor) -> ttnn.Tensor:
        weights = ttnn.linear(
            hidden_states,
            self._idx_wproj,
            compute_kernel_config=self.default_compute_kernel_config,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return self._tp_reduce_scatter_sequence(weights)

    def _rotate_query(self, q: ttnn.Tensor, start_pos: int) -> ttnn.Tensor:
        batch, heads, rows, head_dim = q.shape
        nope_dim = head_dim - self.rope_head_dim
        nope = ttnn.slice(q, [0, 0, 0, 0], [batch, heads, rows, nope_dim])
        rope = ttnn.slice(q, [0, 0, 0, nope_dim], [batch, heads, rows, head_dim])
        index = self._compressor.ops.rope_index(self._query_index, start_pos)
        cos, sin = self._compressor.ops.rope_gather(self._query_rope, index)
        rope = ttnn.experimental.rotary_embedding_llama(
            rope, cos, sin, self._compressor.trans_mat, is_decode_mode=False
        )
        return ttnn.concat([nope, rope], dim=-1)

    def write_k(
        self,
        hidden_states: ttnn.Tensor,
        *,
        seq_len: int,
        start_pos: int,
        cache_user_id: int,
        cache_layer_idx: int,
        index_kbuf: ttnn.Tensor,
        seq_len_actual: int | None = None,
    ) -> None:
        """``seq_len_actual`` is the chunk's real pre-pad length, defaulting to the whole padded slab.
        It has to be the real one whenever another chunk follows: the outgoing overlap state is what that
        chunk's first window reads, so a state that advanced over pad rows would hand it the wrong
        predecessor. The cache write itself always covers the padded width, which the next chunk
        overwrites and the score op's causal mask ignores until then."""
        assert start_pos % self.compress_rate == 0
        assert cache_user_id < self._slot_num, f"cache_user_id {cache_user_id} >= slot_num {self._slot_num}"
        prior_kv_state = self._overlap_kv_state[cache_user_id]
        prior_score_state = self._overlap_score_state[cache_user_id]
        local_keys, kv_state, score_state = self._compressor(
            hidden_states,
            prior_kv_state,
            prior_score_state,
            seq_len_actual=seq_len * self.sp_factor if seq_len_actual is None else seq_len_actual,
            first_window_position=start_pos,
            gather_sp=False,
        )
        keys_h = self._apply_index_hadamard(local_keys, dtype=ttnn.bfloat16)
        ttnn.deallocate(local_keys)
        if keys_h.dtype != index_kbuf.dtype:
            keys = ttnn.typecast(keys_h, index_kbuf.dtype)
            ttnn.deallocate(keys_h)
        else:
            keys = keys_h
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            index_kbuf,
            keys,
            slot_idx=cache_user_id,
            layer_idx=self._cache_slot(cache_layer_idx),
            num_layers=self._index_cache_layers,
            kv_actual_global=start_pos // self.compress_rate,
            cluster_axis=self.sp_axis,
        )
        ttnn.deallocate(keys)
        ttnn.deallocate(prior_kv_state)
        ttnn.deallocate(prior_score_state)
        self._overlap_kv_state[cache_user_id] = self._compressor.terminal_state(kv_state)
        self._overlap_score_state[cache_user_id] = self._compressor.terminal_state(score_state)

    def _score(
        self,
        q: ttnn.Tensor,
        weights: ttnn.Tensor,
        index_kv_cache: ttnn.Tensor,
        *,
        cache_batch_idx: int,
        seq_len: int,
        start_pos: int,
    ) -> ttnn.Tensor:
        valid_keys = (start_pos + seq_len * self.sp_factor) // self.compress_rate
        if self.tp_factor > 1:
            q_full = q
            q = ttnn.mesh_partition(q, dim=2, cluster_axis=self.tp_axis)
            ttnn.deallocate(q_full)
            sq_local = seq_len // self.tp_factor
            q_chunk = 64 if sq_local % 64 == 0 else 32
        else:
            q_chunk = 64
        q_chunk = get_indexer_q_chunk(self.index_args.index_n_heads, q_chunk)
        key_chunk = get_indexer_key_chunk(self.index_args.index_n_heads)
        chunk_keys = seq_len * self.sp_factor // self.compress_rate
        program_config = ttnn.IndexerScoreProgramConfig(
            q_chunk_size=q_chunk,
            k_chunk_size=min(key_chunk, chunk_keys),
        )
        gathered_k = self.tt_ccl.get_indexer_ring_k_buffer(local_k=index_kv_cache, sp_axis=self.sp_axis)
        logits = ttnn.experimental.ring_indexer_score_dsa(
            q,
            gathered_k,
            weights,
            index_kv_cache,
            self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.sp_axis),
            cluster_axis=self.sp_axis,
            topology=self.sp_ccl_topology,
            num_links=self.ccl_num_links,
            chunk_start_idx=start_pos,
            program_config=program_config,
            seq_subshard_axis=self.tp_axis if self.tp_factor > 1 else None,
            cache_batch_idx=cache_batch_idx,
            block_cyclic_sp_axis=self.sp_axis,
            block_cyclic_chunk_local=seq_len,
            kv_len=valid_keys,
            key_compression_ratio=self.compress_rate,
        )
        idx = ttnn.experimental.topk_large_indices(logits, k=self.index_topk_capacity, valid_length=valid_keys)
        if self.tp_factor > 1:
            idx_local = idx
            idx = self._tp_all_gather(idx_local, dim=2)
            ttnn.deallocate(idx_local)
        return idx

    def forward(
        self,
        hidden_states: ttnn.Tensor,
        qr: ttnn.Tensor,
        seq_len: int,
        start_pos: int = 0,
        cache_user_id: int = 0,
        cache_layer_idx: int = 0,
        index_kv_cache: ttnn.Tensor = None,
        seq_len_actual: int | None = None,
    ) -> ttnn.Tensor:
        """``seq_len`` is the padded local slab width in tokens; ``seq_len_actual`` is the chunk's real
        global pre-pad token count, which only the overlap state needs (see write_k)."""
        assert index_kv_cache is not None, "CSA indexer requires a caller-owned block-cyclic index key cache"
        assert seq_len == self.active_seq_len_local, (
            f"forward(seq_len=) is the local slab width in tokens: got {seq_len}, expected "
            f"{self.active_seq_len_local} ({self.active_seq_len_local // self.compress_rate} entries)"
        )
        assert start_pos % self.compress_rate == 0
        cache_layer_idx = self._cache_slot(cache_layer_idx)
        cache_batch_idx = cache_user_id * self._index_cache_layers + cache_layer_idx
        self.write_k(
            hidden_states,
            seq_len=seq_len,
            start_pos=start_pos,
            cache_user_id=cache_user_id,
            cache_layer_idx=cache_layer_idx,
            index_kbuf=index_kv_cache,
            seq_len_actual=seq_len_actual,
        )
        q = self._q_stem(qr)
        q_rotated = self._rotate_query(q, start_pos)
        ttnn.deallocate(q)
        q_h = self._apply_index_hadamard(q_rotated, dtype=ttnn.bfloat8_b)
        ttnn.deallocate(q_rotated)
        weights = self._head_weights(hidden_states)
        return self._score(
            q_h,
            weights,
            index_kv_cache,
            cache_batch_idx=cache_batch_idx,
            seq_len=seq_len,
            start_pos=start_pos,
        )


class NullIndexer:
    """Dense v3.1 stand-in for TtIndexer: forward() is a no-op returning None (no top-k, no K-cache
    write). Lets ttMLA bind self._indexer once at construction and call it unconditionally in forward.
    Mirrors TtIndexer.forward's contract — keep the two in sync if that signature/return changes."""

    def forward(self, *args, **kwargs):
        return None


class ReuseIndexer:
    """GLM-5.3 ``shared`` DSA layer stand-in: owns no indexer weights and never computes. The layer is
    still sparse (top-k SDPA) but reuses a prior ``full`` layer's top-k indices, injected at
    ttMLA.forward(indexer_indices=...). forward() is unreachable there (the injected indices short-
    circuit it); it raises if ever called, so a shared layer missing its reused indices fails loudly
    instead of silently going dense."""

    def forward(self, *args, **kwargs):
        raise RuntimeError(
            "ReuseIndexer.forward called: a GLM-5.3 shared DSA layer must receive reused top-k indices "
            "via MLA.forward(indexer_indices=...)."
        )


# Back-compat alias; TtIndexer.WEIGHT_NAMES is the single source of truth.
INDEXER_WEIGHT_NAMES = TtIndexer.WEIGHT_NAMES


def resolve_has_indexer(config, state_dict=None, explicit=None, weight_cache_path=None, cache_name_prefix=None) -> bool:
    """Single source of truth for "is this a sparse DSA layer?", used by every ttMLA cache/check/
    build/load path so they cannot disagree. Resolution order:
      1. explicit override when not None,
      2. config.has_indexer when present (absence = unknown, NOT False),
      3. TtIndexer.matches_config(config) — runtime config carries DSA index_* fields,
      4. TtIndexer.has_host_weights(state_dict) — live from-weights callers,
      5. TtIndexer.check_cache_complete(...) — cache-only callers with a complete indexer cache,
      6. otherwise dense.
    Never resolve sparse detection through getattr(config, "has_indexer", False): a default-False
    flag silently disables sparse for cache-only construction (the bug this whole path fixes)."""
    if explicit is not None:
        return explicit
    flag = getattr(config, "has_indexer", None)
    if flag is not None:
        return bool(flag)
    if TtIndexer.matches_config(config):
        return True
    if TtIndexer.has_host_weights(state_dict):
        return True
    if weight_cache_path is not None and cache_name_prefix is not None:
        return TtIndexer.check_cache_complete(weight_cache_path, cache_name_prefix)
    return False


def indexer_layer_is_reused(config, layer_idx: int) -> bool:
    """GLM-5.3 ``shared`` layer: sparse attention but owns NO indexer (it reuses a prior ``full`` layer's
    top-k). True iff ``config.indexer_types[layer_idx] == "shared"``. Absent the map (v3.1 / v3.2)
    every layer is a full indexer owner -> current behavior. Single source of truth for the
    device construction (ReuseIndexer binding) and the cache build (skip the indexer tensorbins)."""
    types = getattr(config, "indexer_types", None)
    return bool(types) and layer_idx < len(types) and types[layer_idx] == "shared"


def num_full_indexer_layers(config):
    """Count how many entries equal ``"full"`` in ``config.indexer_types``. Returns ``None`` when the list
    is absent or empty."""
    types = getattr(config, "indexer_types", None)
    if not types:
        return None
    return sum(1 for t in types if t == "full")


def full_indexer_rank(config, layer_idx: int) -> int:
    """Prefix rank over ``config.indexer_types``: count how many entries equal ``"full"`` before position
    ``layer_idx`` (exclusive), renumbering the matching positions into dense 0-based ranks. Returns
    ``layer_idx`` unchanged when the list is absent or empty."""
    types = getattr(config, "indexer_types", None)
    if not types:
        return layer_idx
    return sum(1 for t in types[:layer_idx] if t == "full")
