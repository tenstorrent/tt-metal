# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Gemma4 Model — full on-device implementation following gpt-oss pattern.

Architecture:
- 30 decoder layers with [5 sliding, 1 full] x 5 pattern
- Two RoPE configs: sliding (head_dim=256, theta=10k) and global (head_dim=512, theta=1M)
- Embedding scaled by sqrt(hidden_size)
- final_logit_softcapping = 30.0
- tie_word_embeddings = True

Supports both prefill and decode modes with paged attention.
Compatible with tt_transformers Generator interface.
"""

import os
import time

import torch
from loguru import logger
from tracy import signpost

import ttnn
from models.common.sampling.generator import SamplingGenerator, SeedManager
from models.common.utility_functions import is_blackhole
from models.demos.gemma4.config import gemma4_kv_bfp8_enabled
from models.demos.gemma4.tt import pli_env
from models.demos.gemma4.tt.attention import Gemma4AttentionConfig, flush_deferred_bounded_fills
from models.demos.gemma4.tt.compute_config import global_prefill_sdpa_fidelity
from models.demos.gemma4.tt.generator_trace import short_prefill_stash_skipped
from models.demos.gemma4.tt.kv_pair_shard import KV_PAIR_SHARD_ENV, half_block_write_tables, kv_pair_shard_enabled
from models.demos.gemma4.tt.layer import Gemma4DecoderLayer
from models.demos.gemma4.tt.mesh_orientation import decode_flag, measured_shape_default, set_decode_fusion_profile
from models.demos.gemma4.tt.rms_norm import RMSNorm
from models.demos.gemma4.tt.sdpa_pair_split import pair_split_reason
from models.demos.gemma4.utils.general_utils import cast_host_for_ttnn, get_cache_file_name
from models.demos.gemma4.utils.substate import substate

# Tracy signpost headers — paired begin/end with the same name. The
# ``models/tt_transformers/scripts/op_perf_results.py --signpost <NAME>``
# tool consumes these to filter the op CSV to a single region. Targets
# from issue #44953: lm_head + sampling ≤ 10% of decode step time and
# sampling alone < 5%. On-device sampling itself runs in the
# tt_transformers Generator (the model returns logits in sampling layout),
# so it is profiled there / by op name (SamplingDeviceOperation, TopK).
LM_HEAD_SIGNPOST = "gemma4_lm_head"


def _compute_per_device_vocab(vocab_size, num_tp):
    """Per-device vocab width: tile-aligned then rounded to next power of 2.

    Power-of-2 rounding enables ttnn.topk's multi-core bitonic sort.
    Must match between LM head weight padding and sampling args.
    """
    per_device = (((vocab_size + num_tp - 1) // num_tp + 31) // 32) * 32
    return 1 << (per_device - 1).bit_length()


def _get_lm_head_program_config(mesh_device, m: int, k: int, n: int):
    """Build a 1D-mcast matmul program config for the LM head.

    LM head shape is [B, 1, H] x [H, V_per_dev] with B padded to 32 for
    decode (so M_tiles=1). Primary target is gemma-4-31B-it on T3K (1x8):
    H=5376 (K_tiles=168), vocab=262144, V_per_dev=32768 (N_tiles=1024).
    Layout: the activation tile is small,
    the weight slab is large — mcast in0 across the whole compute grid and
    split N evenly across cores.

    Picks per_core_N = ceil(N_tiles / num_cores) — the kernel pads the
    trailing core when num_cores doesn't divide N_tiles (e.g. 80 BH cores
    against 1024 tiles → 13 per core with a partial tail). in0_block_w is
    the largest power of 2 dividing K_tiles, capped at 32 so the in0 CB
    stays small. out_subblock_w stays <=4 to fit the dest register file.
    """
    tile_size = 32
    grid = mesh_device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y

    m_tiles = max(1, (m + tile_size - 1) // tile_size)
    k_tiles = max(1, k // tile_size)
    n_tiles = max(1, n // tile_size)

    # Scope the explicit 1D-mcast config to the regime it is tuned for:
    # the sharded-vocab decode / last-token shape [B<=32, 1, H] x [H, V_per_dev]
    # with M_tiles==1 and a per-device vocab shard bounded at 64K (the same
    # width at which on-device sampling stays enabled, i.e. TP shards the 262144
    # vocab down to <=64K). Outside that regime this config overruns L1:
    #   - tp==1 (e.g. E2B on a single WH N150) keeps the full 262144-wide vocab
    #     on one chip, so per_core_N explodes and the in1 CB grows to ~8 MB,
    #     well past the ~1.4 MB L1 (program.cpp circular-buffer validation throw);
    #   - a non-last-token prefill slice (get_last_token==-1 -> M==seq_len) scales
    #     the output CB by M_tiles.
    # In those cases return None so ttnn.linear falls back to its default matmul
    # heuristic, which blocks N/M to fit L1 (the pre-tuning behaviour).
    if m_tiles > 1 or n > 64 * 1024:
        return None

    per_core_n = max(1, (n_tiles + num_cores - 1) // num_cores)

    in0_block_w = 32
    while in0_block_w > 1 and k_tiles % in0_block_w != 0:
        in0_block_w //= 2
    # GEMMA4_LM_HEAD_IN0_BLOCK_W: K-block override for the sweep (must divide the K tiles; 31B 168 tiles -> 8 by the
    # power-of-two rule above, 12 / 14 / 21 / 24 / 28 are the other candidates).
    env_block = int(os.environ.get("GEMMA4_LM_HEAD_IN0_BLOCK_W", "0"))
    if env_block > 0 and k_tiles % env_block == 0:
        in0_block_w = env_block

    out_subblock_w = min(per_core_n, 4)
    while out_subblock_w > 1 and per_core_n % out_subblock_w != 0:
        out_subblock_w -= 1

    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y),
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=out_subblock_w,
        per_core_M=m_tiles,
        per_core_N=per_core_n,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


def create_rope_caches(mesh_device, hf_config, max_seq_len):
    """Create HF-format cos/sin caches for both sliding and global layer types.

    Returns:
        caches_4d: dict mapping layer_type -> (cos_tt, sin_tt) [1,1,max_seq_len,head_dim] for prefill
        caches_2d: dict mapping layer_type -> (cos_tt, sin_tt) [max_seq_len,head_dim] for decode embedding lookup
    """
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

    is_mesh = hasattr(mesh_device, "shape")
    replicate = ttnn.ReplicateTensorToMesh(mesh_device) if is_mesh else None

    rope = Gemma4TextRotaryEmbedding(hf_config)
    x_dummy = torch.randn(1, max_seq_len, hf_config.hidden_size)
    pos_ids = torch.arange(max_seq_len).unsqueeze(0)

    caches_4d = {}
    caches_2d = {}
    for layer_type in set(hf_config.layer_types):
        cos, sin = rope(x_dummy, pos_ids, layer_type=layer_type)
        # cos, sin: [1, max_seq_len, head_dim]
        # Cast to bfloat16 on host so from_torch's requested dtype matches the
        # source: a dtype conversion inside from_torch queries tile metadata on
        # the row-major host intermediate and emits the #18536 warning.
        cos = cos.to(torch.bfloat16)
        sin = sin.to(torch.bfloat16)

        # 4D for prefill: [1, 1, max_seq_len, head_dim]
        cos_4d = ttnn.from_torch(
            cos.unsqueeze(0),
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=replicate,
        )
        sin_4d = ttnn.from_torch(
            sin.unsqueeze(0),
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=replicate,
        )
        caches_4d[layer_type] = (cos_4d, sin_4d)

        # 2D for decode embedding lookup: [max_seq_len, head_dim].
        # ROW_MAJOR is the layout ttnn.embedding needs for its weight; storing
        # these TILE forced an Untilize of the whole [max_seq_len, head_dim]
        # cache on *every* per-layer RoPE lookup (240 Untilize ops / decode,
        # ~25 us each). ROW_MAJOR storage drops that conversion entirely — the
        # embedding op gathers the position rows and tilizes only the small
        # [1, 32, head_dim] result.
        cos_2d = ttnn.from_torch(
            cos.squeeze(0),
            device=mesh_device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=replicate,
        )
        sin_2d = ttnn.from_torch(
            sin.squeeze(0),
            device=mesh_device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=replicate,
        )
        caches_2d[layer_type] = (cos_2d, sin_2d)

    return caches_4d, caches_2d


def _inject_missing_kv_shared_attention_weights(state_dict, hf_config, kv_shared_layer_map):
    """Add placeholder K/V tensors for checkpoint-omitted kv-shared layers.

    Gemma4 E2B/E4B checkpoints can omit K/V projections for layers that reuse a
    source layer's KV cache. The runtime correctly skips K/V work for those
    layers, but the constructor still builds a fused QKV tensor before that
    runtime flag is known. Zero K/V placeholders make weight loading complete;
    they are discarded under ``is_kv_shared=True``.
    """
    if not state_dict or not kv_shared_layer_map:
        return

    for layer_idx in kv_shared_layer_map:
        cfg = Gemma4AttentionConfig(hf_config, layer_idx)
        kv_size = cfg.num_key_value_heads * cfg.head_dim
        for prefix in ("model.language_model.", "model."):
            attn_prefix = f"{prefix}layers.{layer_idx}.self_attn"
            q_key = f"{attn_prefix}.q_proj.weight"
            if q_key not in state_dict:
                continue

            weight_dtype = state_dict[q_key].dtype
            norm_dtype = state_dict.get(f"{attn_prefix}.q_norm.weight", state_dict[q_key]).dtype
            state_dict.setdefault(
                f"{attn_prefix}.k_proj.weight",
                torch.zeros((kv_size, hf_config.hidden_size), dtype=weight_dtype),
            )
            if not cfg.use_kv_tying:
                state_dict.setdefault(
                    f"{attn_prefix}.v_proj.weight",
                    torch.zeros((kv_size, hf_config.hidden_size), dtype=weight_dtype),
                )
            state_dict.setdefault(
                f"{attn_prefix}.k_norm.weight",
                torch.ones((cfg.head_dim,), dtype=norm_dtype),
            )


def splitfree_layer_specs(hf_config, n_layers: int, tp: int, mode: str):
    """The attention layers ``GEMMA4_SDPA_DECODE_SPLITFREE=mode`` covers ("1": the global layers, "2": the sliding
    layers too, anything else: none) as a set of layer indices, and their per-chip planner specs ``(kv groups,
    q heads per group, head_dim, window)`` at ``tp`` (a KV head count below ``tp`` is replicated: one local
    group), sorted."""
    tp = max(1, int(tp))
    covered, specs = set(), set()
    for i in range(int(n_layers) if mode in ("1", "2") else 0):
        cfg = Gemma4AttentionConfig(hf_config, i)
        if cfg.is_sliding and mode != "2":
            continue
        covered.add(i)
        nkv_local = 1 if cfg.num_key_value_heads < tp else cfg.num_key_value_heads // tp
        hq_local = max(1, cfg.num_attention_heads // tp)
        specs.add((nkv_local, hq_local // nkv_local, int(cfg.head_dim), cfg.sliding_window if cfg.is_sliding else None))
    return covered, sorted(specs, key=str)


def lane_page_table_device_rows(host_rows: int, lanes: int, lane_slots: int) -> int:
    """Rows a host per-layer page table occupies per mesh column once lane-sharded.

    Mirrors ``Gemma4Model._page_table_host_layout``: a single-row table lands on its
    owner lane (one row per column), a ``lanes``-row table is the lane-parallel prefill
    layout (one row per column), anything else pads to the ``lanes * lane_slots`` frame
    (``lane_slots`` rows per column). The persistent-buffer grow check compares against
    this; mapping the lane-parallel layout to the frame reallocated the buffers and
    dropped the decode traces after every lane-router prefill.
    """
    full = lanes * lane_slots
    if host_rows == 1 or (host_rows == lanes and lanes != full):
        return 1
    return lane_slots


class _Gemma4HostSeedManager(SeedManager):
    """The Gemma 4 sampler's seed manager: an unseeded DRAWING step pushes one host seed per slot every step.

    ``TTSampling`` draws the sampled token on every device replica into its own copy of the decode token-feedback
    buffer; the host returns device 0's and the next decode step embeds each device's own copy. For an all-unseeded
    batch the stock ``SeedManager`` pushes one entropy seed, then SKIP, then nothing, so each device's PRNG advances on
    its own; in the Gemma 4 serving step the replicas' PRNG states drift apart and the replicas draw different tokens,
    so the model continues from a token the client never saw ("was joined joined by", "left of of the frame"). The
    device work that breaks the replicas' PRNG continuity is not identified: the stand-alone sampler stays in sync
    (32 devices, 48 unseeded steps), so this manager removes the dependency instead of a root fix in the step.
    Served 31B / 12B Galaxy engines, 2026-12-07: 12 / 73 adjacent repeated words in ~20K / ~24K unseeded sampled
    words before, 0 / 0 with this manager; decode tok/s within noise. Explicit request seeds already get a host seed
    every step.

    A drawing step's seed tensor changes every step, so it reports ``has_active_request_seed`` and samples eagerly
    (``SamplingGenerator.sample``), as explicit seeds do; a force-argmax (all-greedy) step reads no seed and keeps the
    stock path, its trace and no per-step copy. The subclass adds no state (``_Gemma4SamplingGenerator`` re-classes
    the stock manager).
    """

    def get_new_values(self, empty_slots=None, replicate_seeds=False):
        if self._seed_active or self.tt_sampling.force_argmax_sampling:
            return super().get_new_values(empty_slots, replicate_seeds=replicate_seeds)
        new_seeds = [self._next_device_seed_from_rng(self.rngs[slot]) for slot in range(self.max_batch_size)]
        self.write_device_seed_values(new_seeds)
        self._reseted = False
        self._needs_skip = False
        self._active_request_seed = True
        return tuple(new_seeds)


class _Gemma4SamplingGenerator(SamplingGenerator):
    """Gemma 4's on-device sampler: the stock ``SamplingGenerator`` with a ``_Gemma4HostSeedManager``."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # re-class, not rebuild: every field and constructor argument of the stock manager carries over
        assert type(self.seed_manager) is SeedManager, type(self.seed_manager)
        self.seed_manager.__class__ = _Gemma4HostSeedManager


class _LaneSamplingGenerator(_Gemma4SamplingGenerator):
    """The lane engine's on-device sampler. ``apply_prefill_state`` receives the lane engine's GLOBAL slot
    (``lane * lane_slots + row``: the shared prefill loop passes ``user_id % max_batch_size`` with the lanes'
    folded batch, e.g. 128). The seed state spans that whole batch (32 rows x the lane groups) and keeps the
    global slot; the per-row host lists of the sampling params and the log-probs mode (``TTSampling.reset_params``
    -> ``set_log_probs_mode``) span one group's rows and take the row within the lane (the prefill params are
    broadcast to every row of the batch, so the row's value is the request's). Without the remap a request on
    lanes 1-3 raised IndexError in ``set_log_probs_mode`` (2026-10-25, the first prefill with device sampling on
    the lane engine)."""

    def apply_prefill_state(self, *, sampling_params, prompt_tokens, empty_slots, replicate_seeds=True):
        group = int(self.tt_sampling.max_batch_size)
        rows = [int(slot) % group for slot in empty_slots]
        self.reset_sampling_params(sampling_params, empty_slots=rows)
        seed = getattr(sampling_params, "seed", None)
        assert seed is not None, "sampling_params must be formatted (seed should be a list, not None)"
        self.seed_manager.reset_seed(seed, empty_slots)
        self.seed_manager.get_new_values(empty_slots, replicate_seeds=replicate_seeds)
        if prompt_tokens is not None:
            self.reset_prompt_tokens(prompt_tokens)
        self.reset_output_state()


SAMPLING_TRACE_ENV = "GEMMA4_SAMPLING_TRACE"
# Blackhole mesh shapes where the replayed sampling trace is the default (measured: see sampling_trace_default).
SAMPLING_TRACE_DEFAULT_SHAPES = ()


def sampling_trace_default(mesh_device, mesh_config=None) -> bool:
    """Whether a decode step's device sampler replays its own captured trace
    instead of running its programs eagerly after every decode-trace replay.

    ``Gemma4Model._tt_disable_sampling_trace`` is the inverse. The shared generator captures a sampling trace at
    every decode-trace capture already; Gemma4 never replayed it (#48037: one trace for every decode bucket, bound
    to the bucket that captured it). With this on the mixin keys the sampling traces by decode bucket, captures the
    plain greedy (force-argmax) keys during the warmup sweep and replays them (a sampled key samples eagerly: its
    seeds change every step, ``_Gemma4HostSeedManager``); requests with an
    explicit seed, penalties, log probs or a grammar mask keep the eager sampler (the seed tensor is rewritten
    every token on the host), as does any key without a captured trace outside the warmup (no capture under load).
    ``GEMMA4_SAMPLING_TRACE=1|0`` overrides. Policy when unset: on for the Blackhole mesh shapes in
    ``SAMPLING_TRACE_DEFAULT_SHAPES`` (none: on the 12B 1x4 QB2 block the replay lost at single-user sampled, TTFT
    99 -> 206 ms with decode-trace re-captures, measured while the sampled key still replayed), off elsewhere. Never
    on the lane engine or a fractured mesh, whatever the env says (the lane sampler groups rows per lane column; the
    fracture-aware sampler drops the top-k programs).
    """
    if mesh_config is not None and (
        getattr(mesh_config, "lane_sharded", False) or getattr(mesh_config, "weight_fracture", False)
    ):
        return False
    env = os.environ.get(SAMPLING_TRACE_ENV, "").strip().lower()
    if env:
        return env in ("1", "true", "yes", "on")
    shape = tuple(int(s) for s in mesh_device.shape) if hasattr(mesh_device, "shape") else ()
    return is_blackhole() and shape in SAMPLING_TRACE_DEFAULT_SHAPES


SHARE_PAGE_TABLES_ENV = "GEMMA4_SHARE_PAGE_TABLES"
# Blackhole mesh shapes where the per-group page-table buffers are the default (measured: see share_page_tables_default).
# (1, 4): measured 2026-11-06 on a Galaxy QB2 block (12B P300X2 entry, same seeds): the 48 per-layer page-table
# copies per prefill become 6 per-group ones (install 9.2 -> 5.7 ms x2), TTFT 128/128 c1 99 -> 90 ms, decode flat,
# coherence PASS, PCC bit-identical.
# (1, 8): measured 2026-11-07 on the Galaxy DP4 engines with the six port knobs together (see default_ccl_oneshot).
SHARE_PAGE_TABLES_DEFAULT_SHAPES = ((1, 4), (1, 8))


def page_table_group_slots(layer_types, kv_shared_layer_map=None):
    """vLLM's hybrid KV-cache grouping as one slot per layer: ``spec_decode.serving_kv_group_slots`` over the layers
    that own a cache (the 12B: five sliding groups of 8 layers and one full group, disjoint block ids), a KV-shared
    layer taking its source's slot (it has no cache and the generator hands it the source's table,
    ``_apply_kv_share_to_per_layer_page_tables``). Returns ``(slot_per_layer, n_slots)``."""
    from models.demos.gemma4.tt.spec_decode import serving_kv_group_slots

    shared = {int(k): int(v) for k, v in (kv_shared_layer_map or {}).items()}
    owners = [i for i in range(len(layer_types)) if i not in shared]
    owner_slots, n_slots = serving_kv_group_slots([layer_types[i] for i in owners])
    slots = [None] * len(layer_types)
    for i, slot in zip(owners, owner_slots):
        slots[i] = slot
    for i, source in shared.items():
        slots[i] = slots[source] if 0 <= source < len(slots) else None
    return slots, n_slots


def share_page_tables_default(mesh_device, mesh_config=None, *, bounded_sliding=False, kv_shared=False) -> bool:
    """Whether the layers of one vLLM KV-cache group share one persistent page-table device buffer: an install then costs one H2D copy per group (six on the 12B) instead of one per layer
    (48), the host cost that sat at 9-16 ms of a 128-token prefill on the QB2 block (every served prefill follows
    a decode step, which forces the re-upload). The buffers are keyed on the model's group slots
    (``page_table_group_slots``), never on the host objects a call carries: the warmup broadcasts one legacy table
    to every layer, so the earlier host-identity sharing put all 48 layers on one buffer and had to rebuild them
    under the captured decode traces and the speculative records at the first real request (the 2026-11-05 hang).
    ``GEMMA4_SHARE_PAGE_TABLES=1|0`` overrides. Policy when unset: on for the Blackhole mesh shapes in
    ``SHARE_PAGE_TABLES_DEFAULT_SHAPES`` (those where the served A/B measured a win with the PCC gates intact: the
    12B 1x4 QB2 block and the (1,8) Galaxy DP4 engine), off elsewhere (Wormhole; a (1,8) line outside a Blackhole
    Galaxy, e.g. the unmeasured P150x8 LoudBox: ``measured_shape_default``). Never on the lane engine or a fractured
    mesh (the device layout is per layer), under bounded sliding (the ring remap is per layer) or with KV-shared
    layers (the grouping is unverified there), whatever the env says.
    """
    if mesh_config is not None and (
        getattr(mesh_config, "lane_sharded", False) or getattr(mesh_config, "weight_fracture", False)
    ):
        return False
    if bounded_sliding or kv_shared:
        return False
    env = os.environ.get(SHARE_PAGE_TABLES_ENV, "").strip().lower()
    if env:
        return env in ("1", "true", "yes", "on")
    shape = tuple(int(s) for s in mesh_device.shape) if hasattr(mesh_device, "shape") else ()
    return is_blackhole() and measured_shape_default(shape, SHARE_PAGE_TABLES_DEFAULT_SHAPES)


PREFILL_TAIL_TRACE_ENV = "GEMMA4_PREFILL_TAIL_IN_TRACE"
# Blackhole mesh shapes where the traced prefill tail is the default (measured: see prefill_tail_in_trace_default).
# (1, 4): measured 2026-11-06 on a Galaxy QB2 block (12B P300X2 entry, same seeds): TTFT 2K/128 c1 346 -> 329 ms,
# 128/128 flat, decode flat, coherence PASS, traced tail bit-exact vs the eager tail.
# (1, 8): measured 2026-11-07 on the Galaxy DP4 engines with the six port knobs together (see default_ccl_oneshot).
PREFILL_TAIL_TRACE_DEFAULT_SHAPES = ((1, 4), (1, 8))


def prefill_tail_in_trace_default(mesh_device, mesh_config=None) -> bool:
    """Whether a single-user prefill capture ends with the last-token tile, the lm_head and the softcap
    instead of returning the hidden states for an eager tail after every replay. The tile
    is sliced at persistent device bounds the generator rewrites before the replay (one program per bucket), the
    logits stay TP-sharded on their chips: the host reads one row per chip and concatenates the vocabulary
    (``process_output_prefill``), the device sampler takes the shards as it does for decode. The eager tail stays
    for the batched form, the traced chunk walk and bounded sliding (``_prefill_tail_in_trace_applies``).
    ``GEMMA4_PREFILL_TAIL_IN_TRACE=1|0`` overrides. Policy when unset: on for the Blackhole mesh shapes in
    ``PREFILL_TAIL_TRACE_DEFAULT_SHAPES`` (those where the served A/B measured a win with the PCC gates intact: the
    12B 1x4 QB2 block and the (1,8) Galaxy DP4 engine), off elsewhere (Wormhole; a (1,8) line outside a Blackhole
    Galaxy, e.g. the unmeasured P150x8 LoudBox: ``measured_shape_default``). Never on the lane engine or a fractured
    mesh (the owner-lane readback and the fracture-aware sampler read the gathered tile), whatever the env says.
    """
    if mesh_config is not None and (
        getattr(mesh_config, "lane_sharded", False) or getattr(mesh_config, "weight_fracture", False)
    ):
        return False
    env = os.environ.get(PREFILL_TAIL_TRACE_ENV, "").strip().lower()
    if env:
        return env in ("1", "true", "yes", "on")
    shape = tuple(int(s) for s in mesh_device.shape) if hasattr(mesh_device, "shape") else ()
    return is_blackhole() and measured_shape_default(shape, PREFILL_TAIL_TRACE_DEFAULT_SHAPES)


def apply_build_profile(mesh_shape, hf_config, *, blackhole=None, galaxy=None) -> dict:
    """Record the build's decode fusion defaults (tt/mesh_orientation.py, every GEMMA4_* flag still an override) and
    return them. ``kv_pairs``: the global layers' KV heads sit on chip pairs at TP over a one-row mesh's columns (the
    31B on the (1,8) line), which selects the line profile with the pair-split decode attention and the prefix-LSE
    verify. ``create_tt_model`` calls it before keying the weight cache (the profile decides which tensorbins a build
    needs: the pair QKV / o_proj copies), ``Gemma4Model`` before building its layers. ``blackhole`` / ``galaxy``:
    the arch and whether the cluster is a Blackhole Galaxy (None: read them; the cluster type only for the (1,8)
    line, ``mesh_orientation.measured_shape_default``)."""
    mesh_shape = tuple(int(d) for d in mesh_shape)
    kv_pairs = False
    if len(mesh_shape) == 2 and mesh_shape[0] == 1:
        for i in range(hf_config.num_hidden_layers):
            cfg = Gemma4AttentionConfig(hf_config, i)
            if not cfg.is_sliding:
                kv_pairs = (
                    pair_split_reason(
                        is_sliding=False,
                        num_q_heads=cfg.num_attention_heads,
                        num_kv_heads=cfg.num_key_value_heads,
                        tp=mesh_shape[1],
                        mesh_shape=mesh_shape,
                        kv_replicated=cfg.num_key_value_heads < mesh_shape[1],
                    )
                    is None
                )
                break
    return set_decode_fusion_profile(
        mesh_shape,
        blackhole=is_blackhole() if blackhole is None else blackhole,
        moe=hf_config.enable_moe_block,
        kv_pairs=kv_pairs,
        galaxy=galaxy,
    )


class Gemma4Model:
    # Generator-interface flag. PLI models (E2B/E4B) recompute host per-layer
    # inputs from the token every step, so their decode-trace input buffers
    # must be restaged every replay. Non-PLI models (12B/26B/31B) keep this
    # False and rely on on-device token feedback + position plus_one — required
    # for async scheduling (#51186); host restage under async lag re-processes
    # the previous token ("TheThe user user...").
    # Overridden in ``__init__`` from ``hidden_size_per_layer_input``.
    _tt_vllm_always_refresh_decode_trace_inputs = True
    # PLI is the safe class-level default. ``__init__`` enables feedback only
    # for variants whose token input has the rank-4 sampling output layout.
    _tt_supports_decode_token_feedback = False
    # Sampling writes a tile-aligned [1,1,1,32] token vector; decode embeds only
    # the active batch. Non-PLI prepare_decode pads tokens to this width so the
    # sampled ids can be written straight back into the trace input buffer.
    _DECODE_TOKEN_FEEDBACK_WIDTH = 32
    # NOTE: This is a runtime capability (depends on mesh shape / per-device vocab).
    # It is set during __init__ after the sampling module is constructed.
    _supports_on_device_sampling = False
    # On-device greedy at B=sampling_max (#48037, mirrors qwen3_vl / qwen25_vl):
    # Gemma4 only captures the sampling *trace* at sampling_max (B=32). Replaying
    # that trace freezes ``all_gather_async`` semaphores from capture time, so the
    # gather corrupts from the 2nd decode step. B=1 already sampled eagerly
    # (batch != sampling_max) and stayed correct. Run sampling eagerly so each
    # step re-acquires a fresh semaphore. Non-PLI keeps device token feedback
    # (``_tt_vllm_always_refresh_decode_trace_inputs=False``) for async; the
    # eagerly sampled id is still written into the padded feedback buffer.
    _tt_disable_sampling_trace = True

    def __init__(
        self,
        mesh_device,
        hf_config,
        state_dict,
        ccl_manager,
        dtype=ttnn.bfloat16,
        tensor_cache_path=None,
        mesh_config=None,
        max_seq_len=131072,
        max_local_batch_size=1,
        num_layers=None,
        paged_attention_config=None,
        create_kv_cache=True,
        precision=None,
        bounded_sliding_kv_cache: bool = False,
        # Legacy parameters — ignored
        transformation_mats=None,
    ):
        self.mesh_device = mesh_device
        # The build profile (fused decode defaults, the pair split on the (1,8) line) is recorded before the layers
        # are built, since the weight loaders and the norm modules read the switches at construction.
        apply_build_profile(tuple(mesh_device.shape), hf_config)
        self.tensor_cache_path = tensor_cache_path
        # Keep prompt-dependent slice bounds in persistent buffers. Literal
        # offsets compile a new program after prefill traces are already live.
        self._tail_slice_start = ttnn.from_torch(
            torch.zeros(4, dtype=torch.int32),
            device=mesh_device,
            mesh_mapper=self._replicate_to_mesh_mapper(),
        )
        self._tail_slice_end = ttnn.from_torch(
            torch.zeros(4, dtype=torch.int32),
            device=mesh_device,
            mesh_mapper=self._replicate_to_mesh_mapper(),
        )
        self.hf_config = hf_config
        self.mesh_config = mesh_config
        # Lanes fold every lane's users into one batch; users_row_sharded makes the shared prefill
        # loop forward the real slot as global_user_id instead of rewriting user_id to 0.
        if mesh_config is not None and getattr(mesh_config, "lane_sharded", False):
            self.users_row_sharded = True
        self.hidden_size = hf_config.hidden_size
        self.vocab_size = hf_config.vocab_size
        self.final_logit_softcapping = hf_config.final_logit_softcapping
        self.embed_scale = hf_config.hidden_size**0.5
        self.ccl_manager = ccl_manager
        self.max_seq_len = max_seq_len
        self.hidden_size_per_layer_input = getattr(hf_config, "hidden_size_per_layer_input", 0) or 0
        # Host restage every step only when PLI must be recomputed from the token.
        # Non-PLI keeps device token/pos continuity for async decode (#51186).
        # Debug/kill-switch: GEMMA4_ALWAYS_REFRESH_DECODE=1 forces host restage
        # (disables async-safe continuity; platform will also disable async).
        force_refresh = os.environ.get("GEMMA4_ALWAYS_REFRESH_DECODE", "0").lower() in (
            "1",
            "true",
            "yes",
        )
        self._tt_vllm_always_refresh_decode_trace_inputs = bool(self.hidden_size_per_layer_input) or force_refresh
        self._tt_supports_decode_token_feedback = not self._tt_vllm_always_refresh_decode_trace_inputs
        n_layers = num_layers or hf_config.num_hidden_layers

        # Per-module dtype resolution. ``precision`` (Gemma4Precision) holds
        # any overrides loaded from precision_overrides.json; modules without
        # an override fall back to ``dtype`` (the model-wide default). Dtypes
        # are then threaded explicitly through DecoderLayer / used directly
        # for embedding + lm_head, so each weight loads at the right precision
        # and lands in a cache file tagged with that dtype.
        from models.demos.gemma4.tt.precision import Gemma4Precision

        if precision is None:
            precision = Gemma4Precision()
        shared_mlp_dtype = precision.get("shared_mlp", dtype)
        attention_dtype = precision.get("attention", dtype)
        experts_dtype = precision.get("experts", dtype)
        router_dtype = precision.get("router", dtype)
        embedding_dtype = precision.get("embedding", dtype)
        lm_head_dtype = precision.get("lm_head", dtype)
        global_prefill_sdpa_fidelity()  # GEMMA4_PREFILL_SDPA_GLOBAL_FIDELITY: a bad value fails at build

        # KV sharing map: layers after (full_n_layers - num_kv_shared_layers) share KV
        # from the last non-shared layer of the same type
        full_n_layers = hf_config.num_hidden_layers
        num_kv_shared = getattr(hf_config, "num_kv_shared_layers", 0) or 0
        first_shared_idx = full_n_layers - num_kv_shared
        self.kv_shared_layer_map = {}  # layer_idx -> source_layer_idx
        if num_kv_shared > 0 and first_shared_idx < n_layers:
            prev_layers = hf_config.layer_types[:first_shared_idx]
            for i in range(first_shared_idx, n_layers):
                lt = hf_config.layer_types[i]
                if lt in prev_layers:
                    source = len(prev_layers) - 1 - list(prev_layers)[::-1].index(lt)
                    if source < n_layers:  # Source must be within our layer range
                        self.kv_shared_layer_map[i] = source
            if self.kv_shared_layer_map:
                logger.info(f"KV sharing enabled: {len(self.kv_shared_layer_map)} layers share KV from earlier layers")

        _inject_missing_kv_shared_attention_weights(state_dict, hf_config, self.kv_shared_layer_map)

        # GEMMA4_SHARE_PAGE_TABLES: one persistent page-table device buffer per vLLM KV-cache group slot
        # (share_page_tables_default); the slots follow the model structure (page_table_group_slots).
        self._page_table_slots, self._page_table_n_slots = page_table_group_slots(
            list(hf_config.layer_types[:n_layers]), self.kv_shared_layer_map
        )
        self._share_page_tables = share_page_tables_default(
            mesh_device,
            mesh_config,
            bounded_sliding=bool(bounded_sliding_kv_cache),
            kv_shared=bool(self.kv_shared_layer_map),
        )

        # RoPE caches per layer type (sliding vs global)
        # Needs real HF text config (set by create_tt_model via _hf_text_config)
        hf_text_config = getattr(hf_config, "_hf_text_config", None)
        if hf_text_config is not None:
            self.rope_caches, self.rope_caches_2d = create_rope_caches(mesh_device, hf_text_config, max_seq_len)
        else:
            # Fallback: no automatic RoPE — caller must pass rope_mats explicitly
            self.rope_caches = {}
            self.rope_caches_2d = {}

        # Device tensors for traced multi-chunk RoPE slicing (chunk_start_idx tensor
        # → [start, start+chunk) without leaving the captured graph). Lazy-init
        # the per-head-dim ends buffers; zeros are shared.
        self._tt_slice_start_zeros_4 = None
        self._tt_seq_len_buffer_by_hd = {}

        # Embedding
        is_mesh = hasattr(mesh_device, "shape")
        replicate = ttnn.ReplicateTensorToMesh(mesh_device) if is_mesh else None
        tp = mesh_config.tp if mesh_config else 1
        tp_suffix = f"_tp{tp}" if tp > 1 else ""

        from models.demos.gemma4.tt.precision import dtype_to_str

        if state_dict and "model.language_model.embed_tokens.weight" in state_dict:
            embed_key = "model.language_model.embed_tokens.weight"
        elif state_dict and "model.embed_tokens.weight" in state_dict:
            embed_key = "model.embed_tokens.weight"
        else:
            embed_key = None

        if embed_key and state_dict:
            embed_weight = state_dict[embed_key]

            # Embedding: column-parallel (shard hidden dim across TP devices)
            # Each device holds [vocab, hidden/TP]; all-gather after lookup.
            if tp > 1:
                embed_mapper = mesh_config.column_parallel(mesh_device)
            else:
                embed_mapper = replicate
            embed_suffix = f"_{dtype_to_str(embedding_dtype)}"
            self.embedding_weight = ttnn.as_tensor(
                cast_host_for_ttnn(embed_weight.unsqueeze(0).unsqueeze(0), embedding_dtype),
                device=mesh_device,
                dtype=embedding_dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=embed_mapper,
                cache_file_name=get_cache_file_name(tensor_cache_path, f"embed_tokens.weight{tp_suffix}{embed_suffix}"),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

            # LM head (tied with embeddings): column-parallel (shard vocab dim)
            # Each device holds [hidden, vocab/TP]; all-gather logits after softcapping.
            # Default is bfloat16 — bfloat8_b is generally too lossy for 262k-vocab
            # argmax, but the override is exposed for systems that genuinely
            # need the DRAM relief and can tolerate the precision loss.
            lm_head_weight = embed_weight.transpose(0, 1).unsqueeze(0).unsqueeze(0)
            if tp > 1:
                lm_mapper = mesh_config.column_parallel(mesh_device)
            else:
                lm_mapper = replicate
            lm_head_suffix = f"_{dtype_to_str(lm_head_dtype)}"
            self.lm_head_weight = ttnn.as_tensor(
                lm_head_weight,
                device=mesh_device,
                dtype=lm_head_dtype,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=lm_mapper,
                cache_file_name=get_cache_file_name(tensor_cache_path, f"lm_head.weight{tp_suffix}{lm_head_suffix}"),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        else:
            self.embedding_weight = None
            self.lm_head_weight = None

        # Per-layer input embeddings (E2B/E4B) — kept as CPU torch tensors for computation
        # Also store embedding weight reference for decode per-layer input
        self._embed_weight_cpu = None
        if embed_key and state_dict:
            self._embed_weight_cpu = state_dict[embed_key]

        # Stash for prefill inputs computed in ``prepare_inputs_prefill``.
        # The Generator interface splits prefill into prepare→forward, but
        # forward's signature doesn't carry the host-side input_ids/embeds
        # the model needs for per-layer inputs, so we cache them here.
        # Direct callers (text_demo, unit tests) pass them explicitly to
        # ``ttnn_prefill_forward`` and bypass this stash.
        self._prefill_input_ids_torch = None
        self._prefill_page_table_host = None
        self._prefill_embeds_torch = None
        # The eager continuation's device inputs (attention/continuation.py), per prefill call.
        self._g4_prefill_continuation = None
        # Multimodal prefill (vLLM bridge): the host-merged text + soft-token embeddings
        # of the user being prefilled, as ``(embeds [N, hidden] bf16, base_offset)`` with
        # row ``i`` = prompt position ``base_offset + i``. ``prepare_inputs_prefill`` feeds
        # them in place of ``embed_tokens`` so the text prefill's page-table, per-layer
        # table, chunk and APC handling is reused unchanged. Installed per call by
        # ``Gemma4Generator._prefill_single_user_with_embeds``.
        self._g4_mm_prefill_embeds = None
        # Host block ids ([prompt_len], -1 = text) of the prompt behind the embeds override; turns into
        # the absolute (start, end) vision spans of the prompt being prefilled, installed by the generator
        # for the call; the layers get their image-span attention masks from them (GEMMA4_MM_BIDIR_MASK, on).
        self._g4_mm_prefill_blocks = None

        # Stash for the per-layer-input (PLI) device tensor produced in
        # ``prepare_decode_inputs_host``. ``Generator``'s decode path
        # unpacks only the first 4 elements of ``prepare_inputs_decode``'s
        # return tuple, dropping the trailing PLI tensor (E2B/E4B), so we
        # cache it here and have ``ttnn_decode_forward`` fall back to it
        # when the explicit kwarg is None — same pattern as the prefill
        # stash above.
        self._decode_pli_combined = None
        self.per_layer_input_weights = {}
        if self.hidden_size_per_layer_input and state_dict:
            pli_size = self.hidden_size_per_layer_input
            # Try both key formats
            for prefix in ["model.language_model.", "model."]:
                pli_embed_key = f"{prefix}embed_tokens_per_layer.weight"
                pli_proj_key = f"{prefix}per_layer_model_projection.weight"
                pli_norm_key = f"{prefix}per_layer_projection_norm.weight"
                if pli_embed_key in state_dict:
                    self.per_layer_input_weights = {
                        "embed_tokens_per_layer": state_dict[pli_embed_key],  # [vocab_pli, n_layers * pli_size]
                        "per_layer_model_projection": state_dict[pli_proj_key],  # [n_layers * pli_size, hidden]
                        "per_layer_projection_norm": state_dict[pli_norm_key],  # [pli_size]
                    }
                    self.per_layer_input_scale = 2.0**-0.5
                    self.per_layer_model_projection_scale = hf_config.hidden_size**-0.5
                    self.per_layer_embed_scale = pli_size**0.5

                    logger.info(f"Per-layer input embeddings loaded (pli_size={pli_size})")
                    break

        # Decoder layers (each creates its own KV cache if requested)
        self.bounded_sliding_kv_cache = bounded_sliding_kv_cache
        # Speculative decoding exemption: the it-assistant drafter is KV-SHARED --
        # it computes only Q and cross-attends into the TARGET's caches, taking the
        # LAST layer of each type (see get_shared_kv_caches / last_kv_layer_by_type).
        # A bounded sliding layer is a 1024-slot ring, and a drafter reading it gets
        # the wrong slots: measured acceptance 0.02/5 at 256k (with coherent bf16
        # output, so this is not the precision bug). Full-attention layers are
        # already unbounded, so exactly ONE layer -- the last sliding one -- has to
        # stay unbounded for the drafter to work at long context.
        #
        # Cost measured on 31B/tp=8 at 256k: 0.54 GB/device for that layer vs 2.1 MB
        # bounded, i.e. ~1.7% of a 32 GB chip, while the other sliding layers keep
        # their bounded footprint. This is what qwen3.6's MTP head gets for free by
        # owning its own KV cache (models/demos/blackhole/qwen36/tt/mtp.py); gemma4's
        # drafter checkpoint has no k/v projections at all, so it cannot.
        #
        # OPT-IN ONLY (GEMMA4_SPEC_UNBOUNDED_DRAFTER_LAYER=1); the spec-decode
        # demo path sets it. It defaulted ON, which corrupted PLAIN bounded
        # decode: the exempt layer gets a FULL-length cache with
        # cache_position_modulo=None, but the plain demo's build_hybrid_page_tables
        # still marks it sliding and hands it a 16-block table with a zero-padded
        # tail -- so every position >= sliding_window indexed past the valid
        # prefix and clobbered block 0 (the hazard kv_cache_hybrid.py documents).
        # Measured: plain greedy bounded diverged from unbounded at 4k/32k.
        # Without a drafter the exemption also buys nothing and costs 0.54
        # GB/device at 256k, so plain bounded decode must not pay for it.
        self._spec_unbounded_layer = None
        if bounded_sliding_kv_cache and os.environ.get("GEMMA4_SPEC_UNBOUNDED_DRAFTER_LAYER", "0") == "1":
            _sliding = [i for i in range(n_layers) if hf_config.layer_types[i] == "sliding_attention"]
            if _sliding:
                self._spec_unbounded_layer = max(_sliding)
                logger.info(
                    f"Bounded sliding KV: exempting layer {self._spec_unbounded_layer} (last sliding) "
                    "so the KV-shared spec-decode drafter reads unbounded positions"
                )
        self.layers = []
        for i in range(n_layers):
            layer = Gemma4DecoderLayer(
                mesh_device=mesh_device,
                hf_config=hf_config,
                state_dict=state_dict,
                layer_idx=i,
                ccl_manager=ccl_manager,
                dtype=dtype,
                shared_mlp_dtype=shared_mlp_dtype,
                attention_dtype=attention_dtype,
                experts_dtype=experts_dtype,
                router_dtype=router_dtype,
                tensor_cache_path=tensor_cache_path,
                mesh_config=mesh_config,
                max_seq_len=max_seq_len,
                max_local_batch_size=max_local_batch_size,
                bounded_sliding_kv_cache=(bounded_sliding_kv_cache and i != self._spec_unbounded_layer),
            )
            # Create KV cache for non-shared layers only
            # Shared layers will use their source layer's KV cache
            if create_kv_cache and i not in self.kv_shared_layer_map:
                from models.demos.gemma4.tt.attention.kv_cache import init_kv_cache

                attn_cfg = Gemma4AttentionConfig(hf_config, i)
                # Bounded SlidingWindowSpec allocation for sliding layers: only enough
                # physical blocks to cover one sliding-window-sized region per user,
                # instead of one max_seq_len-sized region. Mirrors vLLM's hybrid
                # kv_cache_groups. Full-attention layers keep the existing allocation.
                max_num_blocks_override = None
                if (
                    bounded_sliding_kv_cache
                    # the drafter-visible layer keeps a FULL-length cache (see
                    # _spec_unbounded_layer above); sizing it as a ring here would
                    # undo the exemption and hand the drafter wrapped positions.
                    and i != self._spec_unbounded_layer
                    and attn_cfg.is_sliding
                    and attn_cfg.sliding_window is not None
                    and paged_attention_config is not None
                ):
                    # Size to the RING (window + spec headroom), not the window:
                    # the ring is what positions wrap into. See bounded_ring_modulo.
                    from models.demos.gemma4.tt.attention import bounded_ring_modulo

                    _ring = bounded_ring_modulo(attn_cfg.sliding_window)
                    sliding_blocks_per_seq = _ring // paged_attention_config.block_size
                    max_num_blocks_override = sliding_blocks_per_seq * max_local_batch_size
                kv_cache = init_kv_cache(
                    mesh_device=mesh_device,
                    config=attn_cfg,
                    mesh_config=mesh_config,
                    max_batch_size=max_local_batch_size,
                    max_seq_len=max_seq_len,
                    paged_attention_config=paged_attention_config,
                    # GEMMA4_KV_BFP8=1: bfp8_b paged KV halves pool DRAM and decode KV-read bytes; off by default.
                    cache_dtype=(ttnn.bfloat8_b if gemma4_kv_bfp8_enabled() else ttnn.bfloat16),
                    max_num_blocks_override=max_num_blocks_override,
                )
                layer.self_attn.kv_cache = kv_cache
            self.layers.append(layer)

        # GEMMA4_KV_PAIR_SHARD (tt/kv_pair_shard.py): the global layers whose KV head sits on a chip pair (the
        # pair-split view) keep half of every logical block per chip; their cache writes go through per-chip
        # write tables, persistent device buffers beside the read tables (_attach_kv_write_tables), keyed by the
        # read buffer they derive from.
        self._kv_pair_shard_layers = frozenset()
        self._kv_write_table_by_read = {}
        if kv_pair_shard_enabled():
            shard = [i for i, layer in enumerate(self.layers) if layer.self_attn.weights.pair is not None]
            if not shard:
                raise ValueError(
                    f"{KV_PAIR_SHARD_ENV}=1 needs the pair-split view on the global layers (GEMMA4_SDPA_PAIR_SPLIT, "
                    f"each global KV head on one chip pair of a one-row mesh); mesh {tuple(mesh_device.shape)}"
                )
            self._kv_pair_shard_layers = frozenset(shard)
            logger.info(f"{KV_PAIR_SHARD_ENV}: global layers {sorted(shard)} keep half of every KV block per chip")

        # GEMMA4_SDPA_DECODE_SPLITFREE: the split-independent paged decode SDPA's persistent fp32 scratch
        # (``attach_sdpa_splitfree_scratch``), allocated with the KV caches. The vLLM build creates no caches here
        # (create_kv_cache=False): its generator attaches the scratch once the plugin has allocated the paged
        # caches, before the decode warmup captures the traces (tt/generator_vllm.py allocate_kv_cache*).
        self.sdpa_splitfree_scratch = None
        if create_kv_cache and paged_attention_config is not None:
            self.attach_sdpa_splitfree_scratch(kv_dtype=(ttnn.bfloat8_b if gemma4_kv_bfp8_enabled() else ttnn.bfloat16))

        # Extract KV caches for external access (Generator interface)
        # Shared layers point to their source layer's cache
        self.tt_kv_cache = []
        for i, layer in enumerate(self.layers):
            if i in self.kv_shared_layer_map:
                source_idx = self.kv_shared_layer_map[i]
                self.tt_kv_cache.append(self.layers[source_idx].self_attn.kv_cache)
            else:
                self.tt_kv_cache.append(layer.self_attn.kv_cache)

        # Last layer index of each attention type — these are the layers whose
        # KV the Gemma4 *it-assistant* drafter cross-attends into (HF
        # ``shared_kv_states`` exposes "the last layer of each layer_type"). Used
        # by speculative decoding (see tt/assistant/model.py + tt/spec_decode.py).
        self.last_kv_layer_by_type = {}
        for i in range(n_layers):
            self.last_kv_layer_by_type[hf_config.layer_types[i]] = i

        # Final norm
        if state_dict and "model.language_model.norm.weight" in state_dict:
            norm_state = substate(state_dict, "model.language_model.norm")
        elif state_dict and "model.norm.weight" in state_dict:
            norm_state = substate(state_dict, "model.norm")
        else:
            norm_state = {}

        self.norm = RMSNorm(
            mesh_device=mesh_device,
            hf_config=hf_config,
            state_dict=norm_state,
            tensor_cache_path=f"{tensor_cache_path}/final_norm" if tensor_cache_path else None,
            mesh_config=mesh_config,
        )

        # sampling_dp: number of independent sampling groups (one per mesh row).
        # This is 1 for standard TP-only meshes (e.g. 1x8), and >1 for multi-row
        # meshes where each row samples users independently (e.g. Galaxy 4x8).
        #
        # tt_transformers' Generator reads this attribute via _get_sampling_contract.
        _fractured = bool(mesh_config is not None and getattr(mesh_config, "weight_fracture", False))
        # Fractured: mesh rows are the vocab/TP axis, not sampling groups, unless lanes make each
        # lane column its own sampling group.
        _lanes_on = bool(mesh_config is not None and getattr(mesh_config, "lane_sharded", False))
        if _fractured:
            self.sampling_dp = mesh_config.lanes if _lanes_on else 1
        else:
            # The non-TP axis counts the sampling groups (the rows under the default column TP; the columns
            # when GEMMA4_TP_AXIS=0 puts the TP group on the rows, e.g. the 4-chip line as MeshShape(4, 1)).
            _dp_axis = 1 - int(getattr(mesh_config, "tp_axis", 1)) if mesh_config is not None else 0
            self.sampling_dp = mesh_device.shape[_dp_axis] if is_mesh else 1

        # dFlash residual-tap capture (armed by dflash_capture_taps; consumed by
        # the dFlash drafter — see tt/dflash_drafter.py).
        self._dflash_tap_layers = None
        self._dflash_taps = []
        self._dflash_tap_buffers = None

        # GEMMA4_SAMPLING_TRACE: replay the sampler's trace (sampling_trace_default) or run it eagerly (#48037).
        # A model that restages its decode inputs from the host every step (PLI: no device token feedback) has no
        # persistent token buffer for the trace to write into and keeps the eager sampler.
        self._tt_disable_sampling_trace = not (
            sampling_trace_default(mesh_device, mesh_config) and not self._tt_vllm_always_refresh_decode_trace_inputs
        )
        # GEMMA4_PREFILL_TAIL_IN_TRACE: the single-user prefill capture ends with the last-token tile, the lm_head and
        # the softcap (prefill_tail_in_trace_default); the host reads one row of the TP shards per chip, so the
        # vocabulary must split evenly over the shards (no per-shard padding to concatenate around).
        _vocab_splits_evenly = tp <= 1 or (
            hf_config.vocab_size % tp == 0
            and _compute_per_device_vocab(hf_config.vocab_size, tp) == hf_config.vocab_size // tp
        )
        self._prefill_tail_in_trace = prefill_tail_in_trace_default(mesh_device, mesh_config) and _vocab_splits_evenly
        # On-device sampling (greedy/top-k/top-p) — avoids reading full vocab logits to CPU
        self.sampling = None
        if is_mesh and tp > 1:
            per_device_padded = _compute_per_device_vocab(hf_config.vocab_size, tp)
            if per_device_padded <= 64 * 1024:
                sampling_args = self._make_sampling_args(hf_config, mesh_device, tp, mesh_config)
                # Match sampling all-gather topology to Gemma4 CCLManager (Ring on
                # BH≥8, Linear elsewhere / GEMMA4_CCL_TOPOLOGY). Without this,
                # TTSampling defaults to Linear while model collectives use Ring.
                #
                # allow_force_argmax=True (#48037): greedy (temp=0 → k=1,p=0,temp=1)
                # must take the single-gather argmax path. With it disabled (the
                # previous Gemma4 default), greedy went through the heavy
                # top-k/top-p multi-gather pipeline that corrupts at B=32.
                # Requires a real TT_CCL (semaphores for force-argmax
                # all_gather_async) — passing tt_ccl=None made force-argmax
                # unusable, which is why it was previously forced off.
                from models.tt_transformers.tt.ccl import TT_CCL

                if ccl_manager is not None:
                    sampling_args.model_config["SAMPLING_AG_CONFIG"] = {
                        "allow_force_argmax": True,
                        "num_links": ccl_manager.num_links,
                        "topology": ccl_manager.topology,
                    }
                sampling_tt_ccl = TT_CCL(mesh_device)
                # the lane engine's prefill slots are global (lane * lane_slots + row): see _LaneSamplingGenerator
                self.sampling = (_LaneSamplingGenerator if _lanes_on else _Gemma4SamplingGenerator)(
                    args=sampling_args,
                    mesh_device=mesh_device,
                    tt_ccl=sampling_tt_ccl,
                )
                _apply_gemma4_single_untilize_override(self.sampling.tt_sampling)
                if bool(self.mesh_config is not None and getattr(self.mesh_config, "weight_fracture", False)):
                    # Penalty and top-k programs are not fracture-aware (per-chip vocab sharding breaks
                    # their eltwise shapes); skipping them makes the sampler reject such requests.
                    self.sampling.tt_sampling._allow_penalties_sampling = False
                    self.sampling.tt_sampling._allow_topk_sampling = False
                topo = getattr(self.sampling.tt_sampling, "ag_topology", None)
                topo_name = "Ring" if topo == ttnn.Topology.Ring else "Linear"
                logger.info(
                    f"On-device sampling initialized (vocab={hf_config.vocab_size}, "
                    f"per_device={per_device_padded}, ag_topology={topo_name}, "
                    f"force_argmax=1, disable_sampling_trace={int(self._tt_disable_sampling_trace)})"
                )
        # Generator/vLLM entry points gate on this flag (and sampling != None).
        self._supports_on_device_sampling = self.sampling is not None

        # Trace-safe bounded-fill cap: one persistent 1-element int32 device
        # tensor shared by every sliding layer. Traced prefill runs with
        # get_last_token=-1 (lm_head deferred), so the host-side valid_seq_len
        # slice is skipped; the generator refreshes this tensor out-of-trace
        # and paged_fill_cache's writer reads it at runtime to skip padding
        # tiles that would otherwise wrap the circular KV window.
        self.prefill_valid_len_dev = None
        if bounded_sliding_kv_cache:
            self._init_prefill_valid_len_dev()

    def attach_sdpa_splitfree_scratch(self, *, kv_dtype=None, max_context=None):
        """GEMMA4_SDPA_DECODE_SPLITFREE ("1": the global layers, "2": the sliding layers too): allocate the
        split-independent paged decode SDPA's persistent fp32 scratch (custom_ops/sdpa_decode_splitfree) ONCE per
        model, sized for 32 padded rows (a decode graph's Q tile) at ``max_context`` (default ``max_seq_len``)
        over the covered layer types (``splitfree_layer_specs``), and attach it to the covered attention layers
        (decode.py reads it as ``sdpa_scratch``; the op allocates nothing at call time). Called with the KV
        caches, before any decode trace capture: by ``__init__`` when the model allocates its own paged caches,
        by the vLLM generator once the plugin has allocated them (``create_kv_cache=False`` builds). A later call
        keeps a scratch that is large enough. Returns the scratch, or None when the flag is off (the stock op
        serves; the layers' ``sdpa_scratch`` stays None)."""
        mode = decode_flag("GEMMA4_SDPA_DECODE_SPLITFREE")
        if mode not in ("1", "2"):
            return None
        from models.demos.gemma4.custom_ops.sdpa_decode_splitfree import SdpaDecodeSplitfree

        tp = max(1, int(getattr(self.mesh_config, "tp", 1) or 1))
        covered, specs = splitfree_layer_specs(self.hf_config, len(self.layers), tp, mode)
        if kv_dtype is None:
            kv_dtype = ttnn.bfloat8_b if gemma4_kv_bfp8_enabled() else ttnn.bfloat16
        max_context = int(self.max_seq_len if max_context is None else max_context)
        tiles = SdpaDecodeSplitfree.scratch_tiles(self.mesh_device, 32, specs, max_context, kv_dtype=kv_dtype)
        scratch = self.sdpa_splitfree_scratch
        if scratch is None or SdpaDecodeSplitfree.scratch_capacity(scratch) < tiles:
            if scratch is not None:
                scratch.deallocate(True)
            scratch = SdpaDecodeSplitfree.allocate_scratch(self.mesh_device, tiles)
            self.sdpa_splitfree_scratch = scratch
            logger.info(
                f"GEMMA4_SDPA_DECODE_SPLITFREE={mode}: decode SDPA scratch {tiles} fp32 tiles "
                f"({tiles * 4096 / 2**20:.1f} MiB) for 32 rows at {max_context} over {specs} "
                f"(kv {kv_dtype}, {len(covered)} of {len(self.layers)} layers)"
            )
        for i, layer in enumerate(self.layers):
            layer.self_attn.sdpa_scratch = scratch if i in covered else None
        return scratch

    def _init_prefill_valid_len_dev(self):
        """Allocate the persistent valid_seq_len tensor and stash it on every
        bounded sliding layer's attention config (``prefill_valid_len_dev``).
        """
        is_mesh = hasattr(self.mesh_device, "shape")
        self.prefill_valid_len_dev = ttnn.from_torch(
            torch.tensor([0], dtype=torch.int32),
            device=self.mesh_device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.int32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device) if is_mesh else None,
        )
        for layer in self.layers:
            cfg = getattr(getattr(layer, "self_attn", None), "config", None)
            if cfg is not None and getattr(cfg, "cache_position_modulo", None) is not None:
                cfg.prefill_valid_len_dev = self.prefill_valid_len_dev

    def update_prefill_valid_seq_len(self, valid_seq_len: int):
        """Refresh the persistent valid_seq_len device tensor (out of trace).

        ``valid_seq_len`` is the real (unpadded) token count for the current
        prefill chunk. The writer kernel block-aligns it; callers pass the raw
        length (``last_token_idx - num_cached_tokens + 1``).
        """
        if self.prefill_valid_len_dev is None:
            return
        if valid_seq_len is None or int(valid_seq_len) <= 0:
            return
        is_mesh = hasattr(self.mesh_device, "shape")
        host = ttnn.from_torch(
            torch.tensor([int(valid_seq_len)], dtype=torch.int32),
            device=None,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.int32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device) if is_mesh else None,
        )
        ttnn.copy_host_to_device_tensor(host, self.prefill_valid_len_dev)

    @property
    def _lane_sharded(self):
        return bool(self.mesh_config is not None and getattr(self.mesh_config, "lane_sharded", False))

    @property
    def _lane_slots(self):
        return int(getattr(self, "lane_slots", 0) or 32)

    def lane_device_indices(self):
        """Row-major device index of each lane's first chip (lanes run along ``sp_axis``)."""
        rows, cols = (int(x) for x in self.mesh_config.mesh_shape)
        if self.mesh_config.sp_axis == 1:
            return list(range(cols))
        return [r * cols for r in range(rows)]

    @staticmethod
    def _make_sampling_args(hf_config, mesh_device, tp, mesh_config=None):
        """Create minimal args object for SamplingGenerator/TTSampling."""

        class _Args:
            pass

        args = _Args()
        args.vocab_size = hf_config.vocab_size
        per_device_vocab = _compute_per_device_vocab(args.vocab_size, tp)
        args.padded_vocab_size = per_device_vocab * tp
        args.cluster_shape = tuple(mesh_device.shape)
        if mesh_config is not None and getattr(mesh_config, "weight_fracture", False):
            # One-instance fracture: vocab/TP on the tp axis; one pooled sampler
            # unless lanes make each lane column its own sampling group.
            args.sampling_all_gather_axis = mesh_config.tp_axis
            args.sampling_dp = mesh_config.lanes if getattr(mesh_config, "lane_sharded", False) else 1
        else:
            # gather across the TP axis (the columns unless GEMMA4_TP_AXIS=0); the other axis is the DP axis
            _tp_axis = int(getattr(mesh_config, "tp_axis", 1)) if mesh_config is not None else 1
            args.sampling_all_gather_axis = _tp_axis
            args.sampling_dp = mesh_device.shape[1 - _tp_axis]
            args.is_galaxy = mesh_device.shape[1 - _tp_axis] > 1
        args.num_devices = mesh_device.get_num_devices()
        args.model_config = {}
        args.use_topk_logprobs = False
        # vLLM path: same-seed requests must reproduce identically (n>1 children already
        # arrive with distinct seeds), so keep SeedManager salting off, as llama3_70b_galaxy does.
        args.salt_duplicate_seeds = False
        return args

    def _compute_per_layer_inputs(self, input_ids_torch, embeds_torch):
        """Compute per-layer input embeddings on CPU (E2B/E4B).

        Returns list of [1, seq_len, pli_size] tensors, one per layer, or None
        if the model is not configured with per-layer inputs.

        Raises ValueError if the model has PLI configured but input_ids_torch or
        embeds_torch are missing — silently dropping PLI produces garbage decode
        output without any other failure signal.
        """
        if not self.hidden_size_per_layer_input or not self.per_layer_input_weights:
            return None
        if input_ids_torch is None or embeds_torch is None:
            raise ValueError(
                "Model has per-layer inputs configured but input_ids_torch/embeds_torch "
                "are missing. Pass pli_combined (decode) or pli_device_tensors instead, "
                "or supply input_ids_torch and embeds_torch."
            )

        import torch.nn.functional as F

        w = self.per_layer_input_weights
        pli_size = self.hidden_size_per_layer_input
        n_layers = len(self.layers)
        # The per-layer embedding weight has ALL layers baked in
        # Infer full layer count from the weight shape, not the (possibly overridden) config
        embed_w = w["embed_tokens_per_layer"]  # [vocab_pli, full_n_layers * pli_size]
        full_n_layers = embed_w.shape[-1] // pli_size

        # 1. Per-layer token embedding: embed_tokens_per_layer(input_ids)
        pli_embed = F.embedding(input_ids_torch.long(), embed_w) * self.per_layer_embed_scale
        pli_embed = pli_embed.reshape(*input_ids_torch.shape, full_n_layers, pli_size)

        # 2. Projection from main embeddings
        proj_w = w["per_layer_model_projection"]  # [full_n_layers * pli_size, hidden]
        pli_proj = F.linear(embeds_torch.float(), proj_w.float()) * self.per_layer_model_projection_scale
        pli_proj = pli_proj.reshape(*embeds_torch.shape[:-1], full_n_layers, pli_size)

        # 3. Norm the projection
        norm_w = w["per_layer_projection_norm"]  # [pli_size]
        eps = self.hf_config.rms_norm_eps
        pli_proj_f = pli_proj.float()
        var = pli_proj_f.pow(2).mean(-1, keepdim=True)
        pli_proj = (pli_proj_f * torch.rsqrt(var + eps) * norm_w.float()).to(pli_proj.dtype)

        # 4. Combine: (projection + embed) * scale
        per_layer_inputs = (pli_proj + pli_embed.float()) * self.per_layer_input_scale

        # Return as list of per-layer tensors
        return [per_layer_inputs[:, :, i, :].to(torch.bfloat16) for i in range(n_layers)]

    def _decode_pli_on_device(self):
        """Plain decode uses device PLI only on a loaded PLI target with GEMMA4_PLI=device."""
        if not (self.hidden_size_per_layer_input and self.per_layer_input_weights):
            return False
        return pli_env.pli_on_device(default=False)

    def _validate_pli_stacked(self, pli_stacked):
        if self.hidden_size_per_layer_input and pli_stacked.shape[0] != len(self.layers):
            raise ValueError(
                f"pli_stacked has {pli_stacked.shape[0]} layer entries in dim 0 "
                f"but PLI model has {len(self.layers)} layers"
            )

    def init_pli_device_weights(self):
        """Upload per-layer-input weights before device execution or trace capture."""
        if getattr(self, "_pli_dev_ready", False):
            return
        weights = self.per_layer_input_weights
        if not self.hidden_size_per_layer_input or not weights:
            raise ValueError("init_pli_device_weights requires a PLI target")
        pli_size = self.hidden_size_per_layer_input
        embed_weight = weights["embed_tokens_per_layer"]
        if embed_weight.shape[-1] % pli_size:
            raise ValueError("per-layer embedding width must be divisible by pli_size")
        self._pli_full_layers = embed_weight.shape[-1] // pli_size
        if self._pli_full_layers < len(self.layers):
            raise ValueError("per-layer embedding table has fewer layers than this model")
        mapper = self._replicate_to_mesh_mapper()
        self._pli_embed_tt = ttnn.as_tensor(
            embed_weight.unsqueeze(0).unsqueeze(0),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
            cache_file_name=get_cache_file_name(self.tensor_cache_path, "pli_embed_table"),
        )
        self._pli_proj_tt = ttnn.as_tensor(
            weights["per_layer_model_projection"].transpose(-2, -1).unsqueeze(0).unsqueeze(0),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
            cache_file_name=get_cache_file_name(self.tensor_cache_path, "pli_proj_w"),
        )
        self._pli_norm_tt = ttnn.as_tensor(
            weights["per_layer_projection_norm"].reshape(1, 1, 1, pli_size),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
            cache_file_name=get_cache_file_name(self.tensor_cache_path, "pli_norm_w"),
        )
        self._pli_kernel_cfg = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self._pli_dev_ready = True

    def compute_pli_device(self, ids_tt, embeds_tt):
        """Compute [n_layers, 1, rows, pli_size] PLI from device token IDs.

        ``embeds_tt`` must be the already scaled main embedding returned by
        ``embed_tokens``. This follows the host embedding/projection/norm/merge
        order; BF16 device weights can still differ by a rounding unit from the
        FP32 host projection. Call ``init_pli_device_weights`` first, outside any
        trace capture.
        """
        if not getattr(self, "_pli_dev_ready", False):
            raise RuntimeError("device PLI weights must be initialized before compute_pli_device")
        pli_size = self.hidden_size_per_layer_input
        full_layers = self._pli_full_layers
        rows = int(embeds_tt.shape[-2])
        active_layers = len(self.layers)

        embedded_raw = ttnn.embedding(ids_tt, self._pli_embed_tt, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        if len(embedded_raw.shape) == 3:
            embedded_raw = ttnn.unsqueeze_to_4D(embedded_raw)
        embedded = ttnn.multiply(embedded_raw, self.per_layer_embed_scale)
        ttnn.deallocate(embedded_raw)

        projected_raw = ttnn.linear(embeds_tt, self._pli_proj_tt, compute_kernel_config=self._pli_kernel_cfg)
        projected = ttnn.multiply(projected_raw, self.per_layer_model_projection_scale)
        ttnn.deallocate(projected_raw)

        def fold(tensor):
            row_major = ttnn.to_layout(tensor, ttnn.ROW_MAJOR_LAYOUT)
            folded = ttnn.reshape(row_major, (1, 1, rows * full_layers, pli_size))
            tiled = ttnn.to_layout(folded, ttnn.TILE_LAYOUT)
            ttnn.deallocate(row_major)
            return tiled

        embedded_folded, projected_folded = fold(embedded), fold(projected)
        ttnn.deallocate(embedded)
        ttnn.deallocate(projected)
        normalized = ttnn.rms_norm(
            projected_folded,
            epsilon=self.hf_config.rms_norm_eps,
            weight=self._pli_norm_tt,
            compute_kernel_config=self._pli_kernel_cfg,
        )
        ttnn.deallocate(projected_folded)
        summed = ttnn.add(normalized, embedded_folded)
        combined = ttnn.multiply(summed, self.per_layer_input_scale)
        ttnn.deallocate(summed)
        ttnn.deallocate(normalized)
        ttnn.deallocate(embedded_folded)
        row_major = ttnn.to_layout(combined, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(combined)
        reshaped = ttnn.reshape(row_major, (1, rows, full_layers, pli_size))
        reordered = ttnn.permute(reshaped, (2, 0, 1, 3))
        ttnn.deallocate(row_major)
        if full_layers != active_layers:
            selected = ttnn.slice(reordered, [0, 0, 0, 0], [active_layers, 1, rows, pli_size])
            ttnn.deallocate(reordered)
            reordered = selected
        output = ttnn.to_layout(reordered, ttnn.TILE_LAYOUT)
        ttnn.deallocate(reordered)
        return output

    def _ensure_rope_slice_bufs(self, head_dim: int):
        """Allocate shared start-zeros / ends buffers for device RoPE slicing."""
        mesh_mapper = ttnn.ReplicateTensorToMesh(self.mesh_device)
        if self._tt_slice_start_zeros_4 is None:
            self._tt_slice_start_zeros_4 = ttnn.from_torch(
                torch.tensor([0, 0, 0, 0], dtype=torch.int32),
                device=self.mesh_device,
                mesh_mapper=mesh_mapper,
            )
        if head_dim not in self._tt_seq_len_buffer_by_hd:
            self._tt_seq_len_buffer_by_hd[head_dim] = ttnn.from_torch(
                torch.tensor([1, 1, self.max_seq_len, head_dim], dtype=torch.int32),
                device=self.mesh_device,
                mesh_mapper=mesh_mapper,
            )

    def _slice_prefill_rot_mats(self, rot_mats, chunk_start_idx, seq_len):
        """Device-slice full RoPE mats to ``[chunk_start_idx, chunk_start_idx+seq_len)``.

        Uses the tensor-args ``ttnn.slice`` path (``slice_dim`` + ``num_devices``)
        so the start offset can be refreshed out-of-trace while the graph stays
        fixed. ``num_devices`` is overloaded as ``max_seq_len // seq_len`` so the
        fixed output length equals the prefill chunk (same pattern as Galaxy /
        tt_transformers traced APC RoPE).
        """
        if rot_mats is None or chunk_start_idx is None or not isinstance(chunk_start_idx, ttnn.Tensor):
            return rot_mats
        full_rot_cos, full_rot_sin = rot_mats
        if full_rot_cos.shape[2] == seq_len:
            return rot_mats
        if self.max_seq_len % seq_len != 0:
            raise ValueError(
                f"Traced multi-chunk RoPE requires max_seq_len ({self.max_seq_len}) "
                f"divisible by chunk seq_len ({seq_len})"
            )
        num_parts = self.max_seq_len // seq_len
        head_dim = int(full_rot_cos.shape[3])
        self._ensure_rope_slice_bufs(head_dim)
        z = self._tt_slice_start_zeros_4
        tt_slice_starts = ttnn.concat([z[0:2], chunk_start_idx, z[3:4]], dim=0)
        ends = self._tt_seq_len_buffer_by_hd[head_dim]
        rot_cos_slice = ttnn.slice(
            input_tensor=full_rot_cos,
            starts=tt_slice_starts,
            ends=ends,
            slice_dim=2,
            num_devices=num_parts,
        )
        rot_sin_slice = ttnn.slice(
            input_tensor=full_rot_sin,
            starts=tt_slice_starts,
            ends=ends,
            slice_dim=2,
            num_devices=num_parts,
        )
        return (rot_cos_slice, rot_sin_slice)

    def _get_rope_mats(self, layer_idx, seq_len=None, for_decode=False, start_pos=0):
        """Get (cos, sin) for a given layer.

        Args:
            seq_len: If set, slice 4D cache to this length (prefill).
            for_decode: If True, return 2D caches [max_seq_len, head_dim] for embedding lookup.
            start_pos: Absolute position of the first token in this prefill call.
                Non-zero only for generator-level multi-chunk prefill (chunk N starts
                at ``N*chunk_size``); the RoPE slice must cover
                ``[start_pos, start_pos+seq_len)`` so chunk tokens get their true
                positions instead of restarting at 0. When ``start_pos`` is a device
                tensor, returns the *full* cache so ``_slice_prefill_rot_mats`` can
                cut it inside the traced graph.
        """
        layer_type = self.hf_config.layer_types[layer_idx]
        if for_decode:
            return self.rope_caches_2d[layer_type]
        cos, sin = self.rope_caches[layer_type]
        if isinstance(start_pos, ttnn.Tensor):
            return (cos, sin)
        if seq_len is not None:
            cos = cos[:, :, start_pos : start_pos + seq_len, :]
            sin = sin[:, :, start_pos : start_pos + seq_len, :]
        return (cos, sin)

    def __call__(
        self,
        hidden_states,
        rope_mats=None,
        position_idx=None,
        page_table=None,
        kv_caches=None,
        is_decode=True,
        token_index=None,
        input_ids_torch=None,
        embeds_torch=None,
        pli_device_tensors=None,
        pli_stacked=None,
        position_idx_cache=None,
        pli_combined=None,
        get_last_token=-1,
        page_tables_per_layer=None,
        batch_size=1,
        user_id=0,
        return_hidden=False,
        sequential_kv_write=False,
        packed=None,
        chunk_start_idx=None,
        chunk_page_table=None,
        valid_seq_lens=None,
        keep_sharded_for_sampling=False,
        mm_attn_masks=None,
        hidden_only=False,
    ):
        """
        Forward pass through decoder layers + final norm + lm_head + softcapping.

        ``return_hidden`` (decode only): also return the post-norm hidden states
        ``[1,1,B,hidden]`` alongside logits, as ``(logits, hidden)``. The Gemma4
        it-assistant drafter consumes the target's last-token hidden state, and
        the multi-token verify forward (``ttnn_verify_forward``) needs the hidden
        states for every verified position to seed the next drafter iteration.

        ``keep_sharded_for_sampling``: when True (decode + on-device sampling),
        leave lm_head logits TP-sharded. Host sampling / full-vocab reads must
        leave this False so decode all-gathers the 262k vocab.

        ``hidden_only`` (decode + ``return_hidden``): stop after the final norm
        and return ``(None, hidden)``, the post-norm hidden itself: no clone,
        no lm_head, no softcap, no vocab all-gather. The serving records' seed
        forward only feeds the drafter (GEMMA4_SPEC_LEAN_SEED).

        Args:
            hidden_states: [1, 1, seq_len, hidden_size] on device (post-embedding)
            rope_mats: (cos, sin) override, or dict {layer_type: (cos, sin)} for pre-sliced decode
            position_idx: decode position tensor ([1,32] uint32 for embedding RoPE, or [1] int32 legacy)
            page_table: paged attention table
            kv_caches: list of [k, v] per layer, or None (uses self.tt_kv_cache)
            is_decode: True for decode, False for prefill
            token_index: int for decode RoPE slicing (None when using embedding-based RoPE)
            input_ids_torch: CPU tensor of input_ids for per-layer input computation (E2B)
            embeds_torch: CPU tensor of embeddings for per-layer input projection (E2B)
            pli_device_tensors: optional list of pre-computed PLI device tensors (trace mode)
            pli_stacked: optional [n_layers,1,rows,pli_size] device tensor from
                ``compute_pli_device``, sliced by layer.
            position_idx_cache: optional [batch] int32 tensor for KV cache update (when position_idx is uint32)
            pli_combined: optional [1,1,n_layers,pli_size] device tensor of pre-computed PLI (decode)
            page_tables_per_layer: optional list of per-layer page tables, one
                entry per decoder layer. When set, each layer's attention
                receives ``page_tables_per_layer[i]`` instead of ``page_table``.
                The vLLM hybrid kv-cache manager produces this list so
                sliding-window layers can index a smaller paged pool than
                full-attention layers (KV cache groups).
            packed: optional packed-verify dict (decode only). Carries the
                P-position packed attention inputs; layer-type-specific entries
                (attn_mask_full / attn_mask_sliding, embed_idx_full /
                embed_idx_sliding, rope_packed per type) are selected per layer
                here and routed to ``packed_decode_forward``.
        """
        seq_len = hidden_states.shape[2]
        rope_seq_len = seq_len // batch_size if (not is_decode and batch_size > 1) else seq_len
        caches = kv_caches or self.tt_kv_cache
        # The traced short single-user bucket under bounded sliding (generator_trace.short_prefill_stash_skipped):
        # the attention zeroes the ring before its capped fill and records no cross-chunk sliding-tail stash;
        # every eager prefill keeps the stash.
        traced_short_bucket = (not is_decode) and short_prefill_stash_skipped(
            seq_len,
            batch_size,
            bounded=bool(getattr(self, "bounded_sliding_kv_cache", False)),
            trace_mode=bool(getattr(self, "_prefill_trace_mode", False)),
        )

        # Real (unpadded) prefill length for KV fill cap. Scalar from
        # ``get_last_token`` (B=1 / uniform), or per-slot list for batched
        # prefill with hetero actual lengths (``valid_seq_lens``). Batched
        # path keeps ``get_last_token=-1`` so lm_head stays deferred.
        prefill_valid_len = None
        if not is_decode and get_last_token is not None and get_last_token >= 0:
            prefill_valid_len = get_last_token + 1
        elif not is_decode and valid_seq_lens is not None:
            prefill_valid_len = valid_seq_lens

        if page_tables_per_layer is not None and len(page_tables_per_layer) != len(self.layers):
            raise ValueError(
                f"page_tables_per_layer has {len(page_tables_per_layer)} entries "
                f"but model has {len(self.layers)} layers"
            )

        # Compute per-layer inputs (E2B/E4B)
        # Decode: PLI pre-computed on host (pli_combined); main embed on device
        # Prefill: computed on CPU from input_ids_torch / embeds_torch
        pli_combined_tt = None
        per_layer_inputs = None
        if pli_combined is not None:
            pli_combined_tt = pli_combined
        elif pli_stacked is not None:
            self._validate_pli_stacked(pli_stacked)
        elif pli_device_tensors is not None:
            # Pre-computed device tensors provided externally (legacy trace mode).
            # For PLI models every layer must receive its per-layer input: a short
            # list would silently run the remaining layers with pli_tt=None, which
            # drops PLI and produces bad output with no other failure signal. The
            # normal _compute_per_layer_inputs path treats missing PLI as a hard
            # error, so enforce the same invariant at this boundary.
            if self.hidden_size_per_layer_input and len(pli_device_tensors) != len(self.layers):
                raise ValueError(
                    f"pli_device_tensors has {len(pli_device_tensors)} entries "
                    f"but PLI model has {len(self.layers)} layers"
                )
        else:
            per_layer_inputs = self._compute_per_layer_inputs(input_ids_torch, embeds_torch)

        is_mesh = hasattr(self.mesh_device, "shape")

        # Decode never has a single active lane: the EP experts' single-lane prefill fast path must
        # not see a stale owner from the last prefill (the vLLM decode path does not pass through
        # prepare_inputs_decode, and the fast path's all-reduce is not capturable in a decode trace).
        if is_decode and self.mesh_config is not None and getattr(self.mesh_config, "lane_sharded", False):
            self.mesh_config._g4_single_lane_prefill_owner = None

        # Determine which layers are KV sources (their K/V will be shared)
        kv_source_indices = set(self.kv_shared_layer_map.values()) if not is_decode else set()
        # Store K/V from source layers for sharing during prefill
        shared_kv_store = {}  # source_layer_idx -> (tt_k, tt_v) kept alive on device

        # Decode RoPE: slice cos/sin ONCE per layer_type and share across all layers.
        # There are only two layer_types (sliding / global), so the position-gather
        # (ttnn.embedding) runs twice per decode step instead of once per layer. The
        # gathered [1, 1, batch_pad, head_dim] tensors are passed down with
        # rope_presliced=True and freed after the layer loop. Only taken on the
        # internal-cache decode path (rope_mats override paths keep their behavior).
        decode_rope_presliced = {}
        if is_decode and rope_mats is None and self.rope_caches_2d and position_idx is not None:
            used_types = {self.hf_config.layer_types[i] for i in range(len(self.layers))}
            for lt in used_types:
                if lt not in self.rope_caches_2d:
                    continue
                cos_2d, sin_2d = self.rope_caches_2d[lt]
                cos_pos = ttnn.unsqueeze_to_4D(ttnn.embedding(position_idx, cos_2d, layout=ttnn.TILE_LAYOUT))
                sin_pos = ttnn.unsqueeze_to_4D(ttnn.embedding(position_idx, sin_2d, layout=ttnn.TILE_LAYOUT))
                decode_rope_presliced[lt] = (cos_pos, sin_pos)
        # Per-step, per-layer-type scratch for the batch>1 RoPE: the transposed/sliced cos/sin and their
        # head-repeated forms are built by the first layer of a type and reused by the rest (6 ops/layer
        # fewer); freed with the presliced tensors after the loop.
        decode_rope_prepared = {lt: {} for lt in decode_rope_presliced}

        # The eager continuation (a prefix-cache hit, a later scheduler / generator chunk at a Python-int offset):
        # the device inputs ``prepare_inputs_prefill`` built for this (start, length), else None (cold prefill,
        # traced chunk, batched prefill, direct callers).
        continuation = None
        if (
            not is_decode
            and chunk_start_idx is not None
            and not isinstance(chunk_start_idx, ttnn.Tensor)
            and int(chunk_start_idx) > 0
            and chunk_page_table is not None
            and batch_size == 1
        ):
            candidate = getattr(self, "_g4_prefill_continuation", None)
            if (
                candidate is not None
                and candidate.chunk_start == int(chunk_start_idx)
                and candidate.seq_len == int(rope_seq_len)
            ):
                continuation = candidate

        # GEMMA4_PREFILL_SEQ_PARALLEL: the layers take and return this chip's S / tp rows (ccl.py)
        seq_shard = self._prefill_seq_parallel_applies(hidden_states, is_decode, batch_size)
        if seq_shard:
            if not getattr(self, "_g4_seq_parallel_logged", False):
                self._g4_seq_parallel_logged = True
                logger.info(
                    f"GEMMA4_PREFILL_SEQ_PARALLEL: prefill rows sharded over tp={self.mesh_config.tp} "
                    f"({int(hidden_states.shape[-2])} rows)"
                )
            hidden_states = ttnn.mesh_partition(
                hidden_states, dim=2, cluster_axis=self.mesh_config.tp_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )

        # copy-mode dFlash taps index buffers per forward
        self._dflash_tap_idx = 0
        for i, layer in enumerate(self.layers):
            # Per-layer RoPE: sliding and global layers have different cos/sin
            rope_presliced = False
            layer_rope_prepared = None
            if rope_mats is not None:
                if isinstance(rope_mats, dict):
                    # Dict mapping layer_type -> (cos, sin) — pre-sliced for trace decode
                    layer_type = self.hf_config.layer_types[i]
                    layer_rope = rope_mats[layer_type]
                else:
                    layer_rope = rope_mats  # Single (cos, sin) override (backward compat / tests)
            elif is_decode and decode_rope_presliced:
                # Decode: use the per-layer-type cos/sin gathered once before the loop.
                layer_rope = decode_rope_presliced[self.hf_config.layer_types[i]]
                layer_rope_prepared = decode_rope_prepared[self.hf_config.layer_types[i]]
                rope_presliced = True
            elif is_decode:
                # Decode fallback: return 2D caches for on-device embedding lookup
                layer_rope = self._get_rope_mats(i, for_decode=True)
            else:
                # Generator-level multi-chunk prefill: chunk N's tokens occupy
                # absolute positions [chunk_start_idx, chunk_start_idx+seq_len);
                # offset the RoPE slice so they aren't re-encoded from 0.
                # Device-tensor offsets stay inside the traced graph.
                if isinstance(chunk_start_idx, ttnn.Tensor):
                    layer_rope = self._slice_prefill_rot_mats(
                        self._get_rope_mats(i, start_pos=chunk_start_idx),
                        chunk_start_idx,
                        rope_seq_len,
                    )
                elif continuation is not None and self.hf_config.layer_types[i] in self.rope_caches_2d:
                    # The chunk's positions gathered from the 2-D caches (once per layer type, as decode does):
                    # the 4-D cache slice at the start position keys a new slice program per position.
                    layer_type = self.hf_config.layer_types[i]
                    layer_rope = continuation.rope_mats(layer_type, self.rope_caches_2d[layer_type])
                else:
                    rope_start_pos = int(chunk_start_idx) if chunk_start_idx is not None else 0
                    layer_rope = self._get_rope_mats(i, seq_len=rope_seq_len, start_pos=rope_start_pos)

            # Convert per-layer input to device tensor if available
            pli_tt = None
            if pli_combined_tt is not None:
                # On-device decode: slice layer i from combined [1, 1, n_layers, pli_size]
                pli_tt = pli_combined_tt[:, :, i : i + 1, :]
            elif pli_stacked is not None:
                pli_tt = pli_stacked[i : i + 1]
            elif pli_device_tensors is not None:
                # Pre-computed device tensors (legacy trace mode). Length was
                # validated to match len(self.layers) for PLI models above.
                pli_tt = pli_device_tensors[i]
            elif per_layer_inputs is not None and i < len(per_layer_inputs):
                pli_layer = per_layer_inputs[i]
                if batch_size > 1 and pli_layer.dim() == 3:
                    pli_4d = pli_layer.reshape(1, 1, -1, pli_layer.shape[-1])
                else:
                    pli_4d = pli_layer.unsqueeze(0).unsqueeze(0)  # [1, 1, seq, pli_size]
                pli_tt = ttnn.from_torch(
                    pli_4d,
                    device=self.mesh_device,
                    layout=ttnn.TILE_LAYOUT,
                    dtype=ttnn.bfloat16,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device) if is_mesh else None,
                )

            kv_cache = caches[i] if caches else None

            # KV sharing: determine if this layer shares or provides K/V
            shared_kv = None
            keep_kv = False
            is_kv_shared = i in self.kv_shared_layer_map
            if not is_decode and is_kv_shared:
                source_idx = self.kv_shared_layer_map[i]
                shared_kv = shared_kv_store.get(source_idx)
            elif not is_decode and i in kv_source_indices:
                keep_kv = True

            layer_page_table = page_tables_per_layer[i] if page_tables_per_layer is not None else page_table
            layer_kv_write_table = self.kv_write_table_for(i, layer_page_table)

            layer_packed = None
            if packed is not None:
                lt = self.hf_config.layer_types[i]
                sliding = lt == "sliding_attention"
                rope_packed = packed.get("rope_packed") or {}
                # Per-type hot pages (ring vs full pool under bounded sliding);
                # explicit None checks -- never truthiness on a ttnn.Tensor.
                _hot = packed.get("hot_pt_sliding") if sliding else packed.get("hot_pt_full")
                if _hot is None:
                    _hot = packed.get("hot_pt")
                # GEMMA4_SPEC_VERIFY_MULTIPOS: a global layer's causal multi-position SDPA inputs (its group table)
                _mp = packed.get("verify_multipos")
                _mp_pt = _mp["page_tables"][i] if _mp is not None and not sliding else None
                # GEMMA4_SPEC_VERIFY_PREFIX_LSE: a global layer's prefix positions, row biases and fresh mask
                _pl = packed.get("verify_prefix_lse")
                layer_packed = {
                    "packed_p": packed["packed_p"],
                    "position_idx": packed["position_idx"],
                    "kv_write_idxs": packed.get("kv_write_idxs"),
                    "attn_mask": packed["attn_mask_sliding"] if sliding else packed["attn_mask_full"],
                    "rope_packed": rope_packed.get(lt),
                    "embed_idx": packed.get("embed_idx_sliding") if sliding else packed.get("embed_idx_full"),
                    "hot_pt": _hot,
                    "kv_modulo": packed.get("kv_modulo_sliding") if sliding else None,
                    "multipos": (
                        {"plan": _mp["plan"], "cur_pos": _mp["cur_pos"], "page_table": _mp_pt}
                        if _mp_pt is not None
                        else None
                    ),
                    "prefix_lse": _pl if _pl is not None and not sliding else None,
                }

            hidden_states = layer(
                hidden_states,
                rope_mats=layer_rope,
                position_idx=position_idx,
                page_table=layer_page_table,
                kv_cache=kv_cache,
                is_decode=is_decode,
                token_index=token_index,
                per_layer_input=pli_tt,
                shared_kv=shared_kv,
                keep_kv=keep_kv,
                is_kv_shared=is_kv_shared,
                position_idx_cache=position_idx_cache,
                batch_size=batch_size,
                user_id=user_id,
                valid_seq_len=prefill_valid_len,
                sequential_kv_write=sequential_kv_write,
                rope_presliced=rope_presliced,
                rope_prepared=layer_rope_prepared,
                packed=layer_packed,
                chunk_start_idx=chunk_start_idx,
                chunk_page_table=chunk_page_table,
                mm_attn_mask=mm_attn_masks,
                traced_short_bucket=traced_short_bucket,
                continuation=continuation.for_layer(i) if continuation is not None else None,
                seq_shard=seq_shard,
                kv_write_table=layer_kv_write_table,
            )

            # For KV source layers during prefill, capture the K/V from the attention
            # The K/V are kept alive on device (not deallocated) when keep_kv=True
            if keep_kv and layer.self_attn._last_kv is not None:
                shared_kv_store[i] = layer.self_attn._last_kv

            # dFlash tap capture: stash the post-layer residual at the drafter's
            # tap layers (dflash_capture_taps(...) arms it; pop_dflash_taps()
            # drains). Two modes:
            #  - clone-append (untraced paths only: clone allocates);
            #  - copy-into-persistent-buffers (trace-safe: allocation-free, the
            #    buffers are boot-owned — used inside the fused dFlash trace).
            if self._dflash_tap_layers is not None and i in self._dflash_tap_layers:
                if self._dflash_tap_buffers is not None:
                    j = self._dflash_tap_idx
                    if self._dflash_tap_buffers[j] is None:
                        # lazy first-use allocation (compile pass, pre-capture):
                        # guarantees the buffer matches the real tap shape. The
                        # copy runs too so its program is compiled BEFORE the
                        # trace capture replays this hook via the copy path
                        # ("cannot load new binaries during trace capture").
                        self._dflash_tap_buffers[j] = ttnn.clone(hidden_states)
                    ttnn.copy(hidden_states, self._dflash_tap_buffers[j])
                    self._dflash_tap_idx += 1
                else:
                    self._dflash_taps.append(ttnn.clone(hidden_states))
                    keep = getattr(self, "_dflash_tap_keep", None)
                    if keep and len(self._dflash_taps) > keep:
                        self._dflash_taps.pop(0).deallocate(True)

        if continuation is not None:
            continuation.release()
            if getattr(self, "_g4_prefill_continuation", None) is continuation:
                self._g4_prefill_continuation = None

        # Free the per-layer-type decode RoPE tensors shared across the loop.
        for cos_pos, sin_pos in decode_rope_presliced.values():
            cos_pos.deallocate(True)
            sin_pos.deallocate(True)
        for prepared in decode_rope_prepared.values():
            for pair in prepared.values():
                for t in pair:
                    t.deallocate(True)

        # Deallocate any stored shared K/V tensors
        for kv_pair in shared_kv_store.values():
            if kv_pair is not None:
                kv_pair[0].deallocate(True)
                kv_pair[1].deallocate(True)

        # Single-user intermediate generator-level chunks (get_last_token=-1 with
        # a chunk_page_table, not in prefill-trace mode) only need the KV fill
        # from the layer loop above — their logits are discarded by the chunk
        # loop, so skip the expensive full-sequence lm_head.
        # Gate on chunk_page_table: get_last_token defaults to -1 for all direct
        # ttnn_prefill_forward callers (unit tests, demos), which still need logits.
        if (
            not is_decode
            and get_last_token == -1
            and batch_size == 1
            and chunk_page_table is not None
            and not getattr(self, "_prefill_trace_mode", False)
        ):
            # Intermediate generator chunk: do not flush (last chunk owns the ring).
            return None

        if seq_shard:  # back to the replicated rows the final norm / last-token tile / lm_head expect
            from models.demos.gemma4.tt.ccl import ccl_allgather

            hidden_states = ccl_allgather(hidden_states, self.mesh_config, self.ccl_manager, dim=2)

        # Final norm (must run before batched early-return). Generator then
        # defers lm_head per slot via ``process_logits_after_prefill_trace``,
        # which expects *post-norm* hidden (same contract as traced prefill).
        # Returning pre-norm here skipped RMSNorm and corrupted next-token
        # logits → decode garbage on metal batch-32 / hetero batched prefill.
        hidden_states = self.norm.forward(hidden_states)

        if not is_decode and get_last_token == -1 and batch_size > 1:
            self._flush_deferred_bounded_fills_if_needed()
            return hidden_states

        # Speculative decoding seed: the it-assistant drafter's recurrent hidden
        # is HF's ``model_outputs.hidden_states[-1]``. For the gemma4_unified text
        # model that output is the POST-norm ``last_hidden_state`` (the model only
        # returns ``last_hidden_state``; there is no recorded pre-norm tuple), so
        # the drafter seed is captured AFTER ``self.norm``.
        post_norm_hidden = ttnn.clone(hidden_states) if (is_decode and return_hidden and not hidden_only) else None

        # Traced prefill returns post-norm hidden states and runs the lm_head
        # OUTSIDE the trace, on just the last-token tile (see
        # process_logits_after_prefill_trace). The lm_head over the full padded
        # sequence (262k vocab) dwarfs the entire model body — ~40x the body at
        # 4k tokens — so baking it into the trace makes traced prefill far
        # SLOWER than non-traced. The last-token slice is a literal index per
        # prompt, so the whole lm_head is deferred to host-side post-processing
        # on a 32-row slice of these hidden states -- unless the tile is sliced
        # at persistent device bounds (GEMMA4_PREFILL_TAIL_IN_TRACE): then the
        # tile, the lm_head and the softcap are part of the capture and the
        # trace's output is the TP-sharded last-token logits.
        if not is_decode and getattr(self, "_prefill_trace_mode", False):
            if self._prefill_tail_in_trace_applies(batch_size, chunk_page_table):
                return self._prefill_tail_sharded(hidden_states)
            return hidden_states

        # Speculative decoding: logits and the returned drafter seed both come
        # from the post-final-norm hidden, matching the target model's
        # ``last_hidden_state`` used by the assistant candidate generator.
        # lm_head deallocates its input.
        if is_decode and return_hidden:
            if hidden_only:
                # The drafter seed is the post-norm hidden: nothing reads the
                # logits, so the lm_head (and the clone above) are skipped.
                return None, hidden_states
            # Spec-decode reads full-vocab logits on host — gathered unless the
            # caller asks for the shards: dFlash verify consumes SHARDED logits
            # (the on-device sampling module handles the gather + force-argmax
            # itself), and the serving records' sharded verify argmax
            # (``ttnn_packed_verify_forward(keep_logits_sharded=True)``) takes
            # the ids from the shards and gathers the vocab on host.
            logits = self._apply_lm_head(
                hidden_states,
                is_decode=True,
                keep_sharded_for_sampling=bool(keep_sharded_for_sampling)
                or getattr(self, "_dflash_sharded_logits", False),
            )
            return logits, post_norm_hidden

        # Slice to the last token tile before lm_head when caller only wants
        # next-token logits (prefill). Keeps the 262k-vocab matmul output at
        # 32 rows instead of seq_len rows — without this, prefill at seq_len
        # >= 4k OOMs DRAM on smaller WH SKUs (lm_head logits = seq_len * vocab
        # * 2B; at seq=4096 that's 2 GiB, doesn't fit in DRAM with weights).
        if get_last_token != -1:
            # Tile-align here so callers may pass the true last-token index
            # (bounded fill length) without undershooting the lm_head slice.
            tile_start = (int(get_last_token) // 32) * 32
            hidden_states = ttnn.slice(
                hidden_states,
                (0, 0, tile_start, 0),
                (1, 1, tile_start + 32, hidden_states.shape[-1]),
            )

        logits = self._apply_lm_head(
            hidden_states,
            is_decode=is_decode,
            keep_sharded_for_sampling=bool(keep_sharded_for_sampling and is_decode),
        )
        if not is_decode:
            # After lm_head only — mid-forward / pre-lm_head flush corrupts token-0 on TP.
            self._flush_deferred_bounded_fills_if_needed()
        return logits

    def _flush_deferred_bounded_fills_if_needed(self):
        """Commit stashed bounded ring K/V after lm_head (or batched-hidden return)."""
        if getattr(self, "bounded_sliding_kv_cache", False):
            flush_deferred_bounded_fills(self.layers)

    def _apply_lm_head(self, hidden_states, is_decode=False, keep_sharded_for_sampling=False, deallocate_input=True):
        """Project post-norm hidden states to vocab logits, softcap, all-gather.

        Factored out of ``__call__`` so traced prefill can defer it (the trace
        returns post-norm hidden states and this runs on a 32-row last-token
        slice outside the trace; see ``process_logits_after_prefill_trace``).

        - lm_head is column-parallel on the vocab dim when TP > 1.
        - Decode + prefill last-token both feed an M=32-row tile here (decode
          batch <=32 pads to a tile; prefill is sliced to 32 above), so the
          1D-mcast program config from ``_get_lm_head_program_config`` is shared
          across both paths. ttnn.linear's default heuristic picks a generic
          config that doesn't account for the 1024-N-tile width of the 262k-vocab
          shard; pinning an explicit MatmulMultiCoreReuseMultiCast1DProgramConfig
          keeps the split across the full compute grid (8x8 WH / 8x10 BH)
          deterministic.
        - Softcapping (``tanh(logits/cap)*cap``) is element-wise and works on the
          sharded vocab. ttnn.mul/ttnn.tanh are not in-place, so the results are
          captured — dropping them silently no-ops the cap and tanks PCC vs HF.
        - The sharded vocab is all-gathered back to full width unless
          ``keep_sharded_for_sampling`` (on-device sampling consumes shards).
          Host-sample decode must gather — skipping solely because
          ``self.sampling`` exists truncates argmax to ~vocab/TP and causes
          thought-loop / garbage generations on TP meshes.
        """
        # Bracket the lm_head matmul + softcap with a Tracy signpost so the
        # op_perf_results.py --signpost gemma4_lm_head filter sums just this
        # region (issue #44953 — measure LM head dispatch share of decode step).
        # Gated on is_decode so prefill last-token calls don't mix into the
        # decode region totals.
        if is_decode:
            signpost(header=LM_HEAD_SIGNPOST)
        if self.lm_head_weight is not None:
            lm_head_pc = _get_lm_head_program_config(
                self.mesh_device,
                m=hidden_states.shape[2],
                k=self.hidden_size,
                n=self.lm_head_weight.shape[-1],
            )
            logits = ttnn.linear(hidden_states, self.lm_head_weight, program_config=lm_head_pc)
            # ``deallocate_input=False`` is required when the caller owns a
            # *persistent* buffer that outlives this call — notably the batched
            # prefill-sampling trace, whose input is written by
            # copy_host_to_device_tensor on every replay. Freeing it inside the
            # capture leaves that copy writing into dead memory (segfault).
            if deallocate_input:
                hidden_states.deallocate(True)
        else:
            logits = hidden_states

        if self.final_logit_softcapping and self.final_logit_softcapping > 0:
            cap = self.final_logit_softcapping
            if decode_flag("GEMMA4_SOFTCAP_FUSED") == "1":
                logits = ttnn.softcap(logits, cap)  # cap * tanh(logits / cap) as one program
            else:
                logits = ttnn.mul(logits, 1.0 / cap)
                logits = ttnn.tanh(logits)
                logits = ttnn.mul(logits, cap)
        if is_decode:
            signpost(header=LM_HEAD_SIGNPOST)

        if self.mesh_config is not None and self.mesh_config.tp > 1 and self.lm_head_weight is not None:
            if keep_sharded_for_sampling or (not is_decode and getattr(self, "_prefill_keep_logits_sharded", False)):
                pass  # On-device sampling module consumes TP-sharded logits.
            else:
                from models.demos.gemma4.tt.ccl import ccl_allgather

                logits = ccl_allgather(logits, self.mesh_config, self.ccl_manager)

        return logits

    def embed_tokens(self, tokens):
        """Embed input tokens and scale by sqrt(hidden_size).

        Embedding is column-parallel (hidden dim sharded across TP devices).
        All-gather reconstructs full hidden dim after lookup.
        """
        if self.embedding_weight is None:
            raise RuntimeError("Embedding weights not loaded")
        embeds = ttnn.embedding(tokens, self.embedding_weight, dtype=ttnn.bfloat16)
        embeds = ttnn.mul(embeds, self.embed_scale)

        # All-gather sharded hidden dim back to full hidden
        if self.mesh_config is not None and self.mesh_config.tp > 1:
            embeds = ttnn.unsqueeze_to_4D(embeds)
            from models.demos.gemma4.tt.ccl import ccl_allgather

            embeds = ccl_allgather(embeds, self.mesh_config, self.ccl_manager)
        return embeds

    def raw_embed(self, tokens):
        """Token embedding table lookup without the sqrt(hidden) scale.

        This helper exposes the raw table for diagnostics/compatibility. The
        it-assistant drafter path intentionally uses ``embed_tokens()``, matching
        HF ``get_input_embeddings()(ids)`` where Gemma4 applies the embedding
        scale inside the module.
        """
        if self.embedding_weight is None:
            raise RuntimeError("Embedding weights not loaded")
        embeds = ttnn.embedding(tokens, self.embedding_weight, dtype=ttnn.bfloat16)
        if self.mesh_config is not None and self.mesh_config.tp > 1:
            embeds = ttnn.unsqueeze_to_4D(embeds)
            from models.demos.gemma4.tt.ccl import ccl_allgather

            embeds = ccl_allgather(embeds, self.mesh_config, self.ccl_manager)
        return embeds

    def get_shared_kv_caches(self):
        """Return the target KV caches the it-assistant drafter cross-attends to.

        ``{layer_type: [k_cache, v_cache]}`` for the last full-attention and last
        sliding-attention layer — the EAGLE/MTP ``shared_kv_states`` contract.
        """
        return {lt: self.tt_kv_cache[idx] for lt, idx in self.last_kv_layer_by_type.items()}

    def dflash_capture_taps(self, layer_ids, buffers=None, keep_last=None):
        """Arm (list of layer indices) or disarm (None) dFlash tap capture.

        ``buffers``: optional list of persistent device tensors (one per tap
        layer, shape == the forward's hidden). When given, taps are ttnn.copy'd
        into them (allocation-free — safe inside a metal trace); otherwise taps
        are cloned (untraced paths only).

        ``keep_last``: retain the clones of at most this many forwards; a
        chunked prefill fires the hook once per chunk, and the drafter needs
        only the chunks that cover its context window. Older groups are freed
        as newer ones arrive.
        """
        self._dflash_tap_layers = set(layer_ids) if layer_ids is not None else None
        self._dflash_taps = []
        self._dflash_tap_idx = 0
        self._dflash_tap_buffers = buffers
        self._dflash_tap_keep = (
            int(keep_last) * len(self._dflash_tap_layers) if keep_last and self._dflash_tap_layers else None
        )

    def pop_dflash_taps(self):
        """Drain captured taps: list of [1,1,rows,H] device tensors, tap order."""
        taps, self._dflash_taps = self._dflash_taps, []
        return taps

    def _verify_pli_device_tensors(self, token_ids_host, pli_device_tensors):
        """Build one PLI tensor per layer for speculative verification."""
        if pli_device_tensors is not None:
            if self.hidden_size_per_layer_input and len(pli_device_tensors) != len(self.layers):
                raise ValueError(
                    f"pli_device_tensors has {len(pli_device_tensors)} entries "
                    f"but PLI model has {len(self.layers)} layers"
                )
            return pli_device_tensors
        if not (self.hidden_size_per_layer_input and self.per_layer_input_weights):
            return None
        if token_ids_host is None:
            raise ValueError(
                "This target uses per-layer inputs, so verification requires token_ids_host, "
                "pli_device_tensors, or pli_on_device=True"
            )
        pli_host = self.compute_host_pli_batch(token_ids_host)
        pli_all = ttnn.from_torch(
            pli_host,
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=self._replicate_to_mesh_mapper(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return [pli_all[i : i + 1] for i in range(pli_host.shape[0])]

    def ttnn_verify_forward(
        self,
        x,
        current_pos,
        current_pos_cache=None,
        page_table=None,
        kv_cache=None,
        page_tables_per_layer=None,
        hidden_only=False,
        token_ids_host=None,
        pli_device_tensors=None,
        pli_on_device=False,
    ):
        """Multi-token speculative *verify* forward (batch holds the candidates).

        The K candidate tokens occupy the batch dimension at consecutive
        positions ``current_pos = [p+1, ..., p+K]`` with the user's page-table
        row replicated K times. This reuses the ordinary batched-decode path:
        ``paged_update_cache`` writes all K tokens' KV before SDPA, so the
        per-position ``paged_scaled_dot_product_attention_decode`` (with the
        per-batch ``cur_pos`` and sliding window) yields exactly-correct causal +
        sliding-window verify attention — token p+i attends to [0..p+i] (full) or
        the last window (sliding). Rejected positions are simply overwritten on
        the next iteration (KV rollback = position bookkeeping at batch=1).

        Args:
            x: [1, K] uint32 candidate token ids (or precomputed [1,1,K,hidden] embeds).
            current_pos: [1,32] uint32 padded positions (first K = p+1..p+K).
            page_table: [K, num_blocks] int32 (the user's row replicated K times).
            kv_cache: optional KV cache override (defaults to self.tt_kv_cache).
            hidden_only: return ``(None, hidden)`` without the lm_head, its
                softcap and the vocab all-gather (the serving records' seed
                forward under GEMMA4_SPEC_LEAN_SEED only feeds the drafter).
            token_ids_host: host candidate ids used to compute PLI for PLI targets.
            pli_device_tensors: optional list with exactly one PLI tensor per layer.
            pli_on_device: derive PLI from token IDs and scaled embeddings on device.

        Returns:
            (logits, hidden) — logits [1,1,K,vocab] from the post-norm hidden;
            ``hidden`` is the post-final-norm hidden [1,1,K,hidden], the
            it-assistant drafter's recurrent seed.
        """
        if pli_on_device and pli_device_tensors is not None:
            raise ValueError("pass either pli_on_device=True or pli_device_tensors, not both")
        if not pli_on_device:
            pli_device_tensors = self._verify_pli_device_tensors(token_ids_host, pli_device_tensors)

        if x.dtype in (ttnn.uint32, ttnn.int32):
            input_embeds = self.embed_tokens(x)
            if len(input_embeds.shape) == 3:
                input_embeds = ttnn.unsqueeze_to_4D(input_embeds)
            input_embeds = ttnn.to_layout(input_embeds, ttnn.TILE_LAYOUT)
        else:
            input_embeds = ttnn.to_layout(x, ttnn.TILE_LAYOUT)
        pli_stacked = None
        owns_pli_stacked = pli_on_device and bool(self.hidden_size_per_layer_input)
        if owns_pli_stacked:
            if x.dtype not in (ttnn.uint32, ttnn.int32):
                raise ValueError("device PLI verification requires token-id input")
            pli_stacked = self.compute_pli_device(x, input_embeds)

        token_index = None if self.rope_caches_2d else 0
        if page_tables_per_layer is None:
            page_tables_per_layer = getattr(self, "_active_page_tables_per_layer", None)
        page_tables_per_layer = self._page_tables_to_ttnn(page_tables_per_layer)

        result = self(
            hidden_states=input_embeds,
            position_idx=current_pos,
            page_table=page_table,
            kv_caches=kv_cache,
            is_decode=True,
            token_index=token_index,
            position_idx_cache=current_pos_cache if current_pos_cache is not None else current_pos,
            page_tables_per_layer=page_tables_per_layer,
            pli_device_tensors=pli_device_tensors,
            pli_stacked=pli_stacked,
            return_hidden=True,
            # Default True (race-safe). A timing/experiment harness can set
            # `_verify_seq_kv_write=False` to measure the cost of the per-candidate
            # serialized KV-write loop (KV is corrupted when False — timing only).
            sequential_kv_write=getattr(self, "_verify_seq_kv_write", True),
            hidden_only=bool(hidden_only),
        )
        if owns_pli_stacked:
            pli_stacked.deallocate(True)
        return result

    def ttnn_packed_verify_forward(
        self,
        x,
        position_idx,
        attn_mask_full,
        attn_mask_sliding,
        packed_p,
        page_table=None,
        kv_cache=None,
        kv_write_idxs=None,
        embed_idx_full=None,
        embed_idx_sliding=None,
        hot_pt=None,
        hot_pt_full=None,
        hot_pt_sliding=None,
        page_tables_per_layer=None,
        keep_logits_sharded=False,
        kv_modulo_sliding=None,
        verify_multipos=None,
        verify_prefix_lse=None,
        token_ids_host=None,
        pli_device_tensors=None,
        pli_on_device=False,
    ):
        """Packed-query speculative verify — all P candidates in ONE batch=1 pass.

        Unlike ``ttnn_verify_forward`` (candidates in the batch dim, K+1
        pseudo-users, sequential per-candidate KV writes), this packs the P =
        K+1 positions into the query-heads dim: one QKV projection / norm /
        RoPE over P rows, ONE non-causal SDPA per layer with an additive mask
        that bakes in each packed row's causal upper bound (and the sliding
        window on sliding layers), and a loop-free staging KV write (one
        paged_fill_cache per K/V) when staging is provided.

        Args:
            x: [1, P] uint32 token ids ``[anchor, d1..dK]``.
            position_idx: [1, P] uint32 positions (p..p+K), used for RoPE
                gathers; also reused row-wise for the KV-write fallback.
            attn_mask_full / attn_mask_sliding: [1, 1, H_local*P, S_k] bf16
                TILE additive masks (S_k a multiple of 64).
            packed_p: P.
            kv_write_idxs: optional list of P int32 [1] tensors (per-position
                fallback writes when staging isn't wired).
            embed_idx_full / embed_idx_sliding: [1, nkv_local*S2] uint32 merge
                gather indices (loop-free staging path; nkv differs per type).
            hot_pt: [1, PV_HOT_BLOCKS] int32 physical fill pages (-1 = skip).
            kv_modulo_sliding: the sliding layers' KV write modulo when their
                verify tables are the serving records' sliding span ring
                (``spec_decode.serving_ring_window_table``: position x writes
                ring slot x mod R through that table); None writes by the
                layer's own ``cache_position_modulo``.
            keep_logits_sharded: leave the lm_head logits TP-sharded, the
                chip's vocab slice ``[1,1,P,vocab / tp]`` (the serving records'
                sharded verify argmax, GEMMA4_SPEC_SHARDED_VERIFY_ARGMAX: no
                vocab all-gather in the record). Default False gathers the
                full vocab as before.
            verify_multipos: GEMMA4_SPEC_VERIFY_MULTIPOS (the serving
                records): ``{"plan", "cur_pos", "page_tables"}`` -- the
                record's MultiposPlan, the [B*P] int32 candidate positions and
                one [B*G, cols] table per layer (None for sliding layers); the
                global layers then attend causally per candidate and
                ``attn_mask_full`` may be None (tt/verify_multipos.py).
            verify_prefix_lse: GEMMA4_SPEC_VERIFY_PREFIX_LSE (the serving
                records): ``{"plan", "cur_pos", "bias", "fresh_mask"}`` -- the
                record's PrefixLsePlan, the [B] int32 prefix positions, the
                [1, B, R, 1] fp32 row biases and the constant [1, B, R, 32]
                fresh mask; the global layers then attend each row's prefix
                causally plus the candidates' own K / V and ``attn_mask_full``
                may be None (tt/verify_prefix_lse.py).
            token_ids_host: host candidate ids used to compute PLI for PLI targets.
            pli_device_tensors: optional list with exactly one PLI tensor per layer.
            pli_on_device: compute PLI from ``x`` inside the device forward.

        Returns:
            (logits [1,1,P,vocab], hidden [1,1,P,hidden]) — same contract as
            ``ttnn_verify_forward``.
        """
        if pli_on_device and pli_device_tensors is not None:
            raise ValueError("pass either pli_on_device=True or pli_device_tensors, not both")
        if not pli_on_device:
            pli_device_tensors = self._verify_pli_device_tensors(token_ids_host, pli_device_tensors)
        input_embeds = self.embed_tokens(x)
        if len(input_embeds.shape) == 3:
            input_embeds = ttnn.unsqueeze_to_4D(input_embeds)
        input_embeds = ttnn.to_layout(input_embeds, ttnn.TILE_LAYOUT)
        pli_stacked = None
        owns_pli_stacked = pli_on_device and bool(self.hidden_size_per_layer_input)
        if owns_pli_stacked:
            pli_stacked = self.compute_pli_device(x, input_embeds)

        # Pre-gather RoPE once per layer type (identical for all layers of a
        # type — saves 2 embedding gathers per layer).
        rope_packed = {}
        for lt, (cos_2d, sin_2d) in self.rope_caches_2d.items():
            cos_bp = ttnn.unsqueeze_to_4D(ttnn.embedding(position_idx, cos_2d, layout=ttnn.TILE_LAYOUT))
            sin_bp = ttnn.unsqueeze_to_4D(ttnn.embedding(position_idx, sin_2d, layout=ttnn.TILE_LAYOUT))
            rope_packed[lt] = (cos_bp, sin_bp)

        packed = {
            "packed_p": packed_p,
            "position_idx": position_idx,
            "kv_write_idxs": kv_write_idxs,
            "attn_mask_full": attn_mask_full,
            "attn_mask_sliding": attn_mask_sliding,
            "rope_packed": rope_packed,
            "embed_idx_full": embed_idx_full,
            "embed_idx_sliding": embed_idx_sliding,
            "hot_pt": hot_pt,
            # Bounded sliding: ring pools wrap the hot block, so the physical
            # fill pages differ per layer TYPE (ring vs full pool). Falls back
            # to the shared ``hot_pt`` when unset (unbounded callers).
            "hot_pt_full": hot_pt_full,
            "hot_pt_sliding": hot_pt_sliding,
            "kv_modulo_sliding": kv_modulo_sliding,
            "verify_multipos": verify_multipos,
            "verify_prefix_lse": verify_prefix_lse,
        }

        # Same per-layer page-table contract as ttnn_verify_forward: bounded
        # sliding runs hybrid tables where each layer addresses its own pool.
        if page_tables_per_layer is None:
            page_tables_per_layer = getattr(self, "_active_page_tables_per_layer", None)
        page_tables_per_layer = self._page_tables_to_ttnn(page_tables_per_layer)

        out = self(
            hidden_states=input_embeds,
            position_idx=position_idx,
            page_table=page_table,
            kv_caches=kv_cache,
            is_decode=True,
            token_index=None if self.rope_caches_2d else 0,
            return_hidden=True,
            packed=packed,
            page_tables_per_layer=page_tables_per_layer,
            keep_sharded_for_sampling=bool(keep_logits_sharded),
            pli_device_tensors=pli_device_tensors,
            pli_stacked=pli_stacked,
        )
        for cos_bp, sin_bp in rope_packed.values():
            cos_bp.deallocate(True)
            sin_bp.deallocate(True)
        if owns_pli_stacked:
            pli_stacked.deallocate(True)
        return out

    def compute_host_pli(self, token_id):
        """Compute per-layer input (PLI) on CPU for a single decode token.

        Main token embeddings are looked up on device via ``embed_tokens``;
        this path only builds the E2B/E4B PLI tensor still computed on host.

        Returns:
            pli_combined: torch.Tensor [1, 1, n_layers, pli_size] bfloat16, or None
        """
        import torch.nn.functional as F

        if not self.hidden_size_per_layer_input or not self.per_layer_input_weights:
            return None

        token_tensor = torch.tensor([[token_id]], dtype=torch.long)
        embeds = F.embedding(token_tensor, self._embed_weight_cpu).float() * self.embed_scale
        pli_list = self._compute_per_layer_inputs(token_tensor.int(), embeds)
        if pli_list is None:
            return None
        return torch.stack(pli_list, dim=2)  # [1, 1, n_layers, pli_size]

    def compute_host_pli_batch(self, token_ids):
        """Compute deterministic per-candidate PLI.

        Returns ``[n_layers, 1, B, pli_size]`` bfloat16, or ``None`` for a
        target without per-layer inputs. Each candidate is evaluated through
        the same single-row host path as plain decode. Host BLAS can select a
        different reduction kernel for a multi-row matrix, and its small FP32
        differences can cross a bfloat16 rounding boundary.
        """
        if not self.hidden_size_per_layer_input or not self.per_layer_input_weights:
            return None

        import torch.nn.functional as F

        tokens = torch.as_tensor(token_ids, dtype=torch.long).reshape(1, -1)
        if tokens.shape[1] == 0:
            raise ValueError("compute_host_pli_batch requires at least one token id")
        embeds = F.embedding(tokens, self._embed_weight_cpu).float() * self.embed_scale
        per_row = [
            self._compute_per_layer_inputs(tokens[:, row : row + 1].int(), embeds[:, row : row + 1])
            for row in range(tokens.shape[1])
        ]
        if per_row[0] is None:
            return None
        pli_by_layer = [torch.cat([row[layer] for row in per_row], dim=1) for layer in range(len(per_row[0]))]
        return torch.stack([layer_pli.reshape(1, -1, layer_pli.shape[-1]) for layer_pli in pli_by_layer], dim=0).to(
            torch.bfloat16
        )

    def compute_host_embeddings(self, token_id):
        """Host token embedding + PLI (legacy fallback).

        Decode should use ``embed_tokens`` on device plus ``compute_host_pli``.
        Kept for callers/tests that still compare against the old host path.

        Returns:
            (embeds, pli_combined) where:
            - embeds: torch.Tensor [1, 1, 1, hidden_size] bfloat16
            - pli_combined: torch.Tensor [1, 1, n_layers, pli_size] bfloat16, or None
        """
        import torch.nn.functional as F

        token_tensor = torch.tensor([[token_id]], dtype=torch.long)
        embeds = F.embedding(token_tensor, self._embed_weight_cpu).float() * self.embed_scale
        pli_combined = self.compute_host_pli(token_id)
        embeds = embeds.reshape(1, 1, 1, self.hidden_size).to(torch.bfloat16)
        return embeds, pli_combined

    # ── Generator-compatible interface ────────────────────────────────────

    def _replicate_to_mesh_mapper(self):
        """ReplicateTensorToMesh on multi-device meshes; None on single device."""
        is_mesh = hasattr(self.mesh_device, "shape")
        if is_mesh and self.mesh_device.get_num_devices() > 1:
            return ttnn.ReplicateTensorToMesh(self.mesh_device)
        return None

    def _lane_scratch_block_for(self, layer_idx):
        """Block that non-owner lanes write a single-user prefill through.

        Full layers use null block 0; bounded sliding layers use their reserved block, since block 0 is live.
        """
        if layer_idx is None:
            return 0
        cfg = getattr(getattr(self.layers[layer_idx], "self_attn", None), "config", None)
        if cfg is None or not getattr(cfg, "cache_position_modulo", None):
            return 0
        return int(getattr(self, "_lane_scratch_block", 0) or 0)

    def _page_table_host_layout(self, page_table_torch, target_w=None, layer_idx=None):
        """Host layout and mesh mapper for a per-layer page table.

        Lanes shard dim 0 over the lane axis (otherwise replicate): full tables pad to the global frame,
        a single-row prefill table lands on its owner lane with scratch rows elsewhere.
        """
        pt = page_table_torch if page_table_torch.dim() > 1 else page_table_torch.unsqueeze(0)
        pt = pt.to(dtype=torch.int32)
        if target_w is not None and int(pt.shape[-1]) != int(target_w):
            w = int(target_w)
            out = torch.zeros((int(pt.shape[0]), w), dtype=torch.int32)
            out[:, : min(w, int(pt.shape[-1]))] = pt[:, : min(w, int(pt.shape[-1]))]
            pt = out
        lane_sharded = self._lane_sharded
        if not lane_sharded:
            return pt, self._replicate_to_mesh_mapper()
        lanes = self.mesh_config.lanes
        slots = self._lane_slots
        full = lanes * slots
        rows = int(pt.shape[0])
        if rows == 1:
            owner = int(getattr(self, "_g4_active_owner_lane", 0) or 0) % lanes
            host = torch.full((lanes, int(pt.shape[-1])), self._lane_scratch_block_for(layer_idx), dtype=torch.int32)
            host[owner] = pt[0]
        elif rows == lanes and lanes != full:
            # Lane-parallel prefill: one row per lane, shard as-is (each
            # column sees its own [1, w] single-user table).
            host = pt
        else:
            host = pt
            if rows < full:
                host = torch.cat([pt, torch.zeros((full - rows, int(pt.shape[-1])), dtype=torch.int32)], dim=0)
            elif rows > full:
                host = pt[:full]
        return host, self.mesh_config.lane_shard_mapper(self.mesh_device, 0)

    def _page_table_torch_to_ttnn(self, page_table_torch, layer_idx=None):
        """Build a page-table device tensor from a torch tensor.

        Prefill is usually batch=1; decode warmup/runtime pass the full
        ``max_batch_size`` rows. Preserve the host batch dim so
        ``paged_update_cache`` sees ``page_table.shape[0] == input.shape[1]``
        (per COLUMN under lanes — see ``_page_table_host_layout``).
        """
        host, mapper = self._page_table_host_layout(page_table_torch, layer_idx=layer_idx)
        return ttnn.from_torch(
            host,
            device=self.mesh_device,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=mapper,
        )

    @staticmethod
    def _host_page_tables_batch(page_tables_per_layer) -> int | None:
        for pt in page_tables_per_layer or []:
            if pt is not None and isinstance(pt, torch.Tensor):
                return int(pt.shape[0]) if pt.dim() > 1 else 1
        return None

    def _page_tables_to_ttnn(self, page_tables_per_layer):
        """Lazy-allocate persistent device tensors for per-layer page tables.

        Buffers are stored **per host batch** so B=1 and B=max decode traces
        each bind stable addresses without cross-batch realloc (which used to
        orphan Metal decode traces and hang B=32 after sequential prefill).

        Within a batch key: never shrink; pad host up to the device shape in
        :meth:`update_persistent_per_layer_page_tables`. Grow only when host
        is strictly larger (and invalidate traces).

        Layers in upstream's HMA tensor-sharing layout that point at the
        same DRAM buffer still get their own page table object here — the
        per-layer block IDs are what differs across them, even when the
        underlying KV tensor is shared.
        """
        if page_tables_per_layer is None:
            return None
        # Already-device lists (e.g. the packed verify's width-matched tables)
        # pass straight through -- there is nothing to allocate or track, and
        # _host_page_tables_batch would return None for them.
        if all(pt is None or isinstance(pt, ttnn.Tensor) for pt in page_tables_per_layer):
            return page_tables_per_layer
        by_batch = getattr(self, "_persistent_pt_by_batch", None)
        if by_batch is None:
            by_batch = {}
            self._persistent_pt_by_batch = by_batch
        batch_key = self._host_page_tables_batch(page_tables_per_layer)
        if batch_key is None:
            return None
        persistent = by_batch.get(batch_key)
        n = len(page_tables_per_layer)
        needs_alloc = persistent is None or len(persistent) != n
        needs_grow = False
        if not needs_alloc and persistent is not None:
            for i, pt in enumerate(page_tables_per_layer):
                if pt is None or isinstance(pt, ttnn.Tensor) or persistent[i] is None:
                    continue
                try:
                    host_b = int(pt.shape[0]) if pt.dim() > 1 else 1
                    host_w = int(pt.shape[-1]) if pt.dim() > 1 else int(pt.shape[0])
                    dev_b = int(persistent[i].shape[0])
                    dev_w = int(persistent[i].shape[-1])
                except (TypeError, IndexError, AttributeError):
                    continue
                if self.mesh_config is not None and getattr(self.mesh_config, "lane_sharded", False):
                    # Device shapes are per column under lanes (see _page_table_host_layout).
                    host_b = lane_page_table_device_rows(host_b, self.mesh_config.lanes, self._lane_slots)
                if host_b > dev_b or host_w > dev_w:
                    needs_grow = True
                    break
        if needs_alloc or needs_grow:
            # An allocation event for the decode-trace guard's ``alloc`` arming mode (read and cleared by the
            # generator after the prefill call).
            self._g4_persistent_alloc_event = "grown" if needs_grow else f"allocated for batch key {batch_key}"
            if needs_grow or by_batch:
                # Growing after decode-trace capture would leave execute_trace reading stale
                # addresses, and a batch key first seen after the capture (a lane group, a wider
                # merged prefill) allocates where the replays scribble -- either way the next
                # decode re-captures, whatever the trace guard's budget. The process's first key
                # is the warmup's own and needs nothing.
                self._invalidate_decode_traces_after_page_table_realloc = True
                self._g4_page_table_realloc_reason = (
                    "grow" if needs_grow else f"new batch key {batch_key} (keys {sorted(by_batch)})"
                )
            persistent = []
            # GEMMA4_SHARE_PAGE_TABLES: the layers of one vLLM KV-cache group slot share one device buffer
            # (_page_table_buffer_slots, from the layer types: never the host objects a call carries, which the
            # warmup broadcasts to every layer), so an update costs one H2D copy per group. Lane-sharded layouts
            # depend on the layer and keep per-layer buffers.
            slots = self._page_table_buffer_slots(page_tables_per_layer)
            by_slot: dict = {}
            for i, pt in enumerate(page_tables_per_layer):
                if pt is None:
                    persistent.append(None)
                    continue
                if isinstance(pt, ttnn.Tensor):
                    persistent.append(pt)
                    continue
                slot = slots[i] if slots is not None else None
                shared = by_slot.get(slot) if slot is not None else None
                if shared is None:
                    shared = self._page_table_torch_to_ttnn(pt, layer_idx=i)
                    if slot is not None:
                        by_slot[slot] = shared
                persistent.append(shared)
            if self._kv_pair_shard_layers:
                for t in by_batch.get(batch_key) or ():
                    self._kv_write_table_by_read.pop(id(t), None)
            by_batch[batch_key] = persistent
            if self._kv_pair_shard_layers:
                self._attach_kv_write_tables(page_tables_per_layer, persistent)
        self._persistent_per_layer_page_tables = persistent
        return persistent

    # GEMMA4_KV_PAIR_SHARD: set by __init__ when the knob is on (an instance built without it, e.g. a host-test
    # stub, has no pair-sharded layer)
    _kv_pair_shard_layers = frozenset()

    def _kv_write_tables_host(self, pt_host):
        """A pair-sharded global layer's per-chip write tables (``half_block_write_tables``) for its padded host
        read table, as a host tensor sharded column by column."""
        return ttnn.from_torch(
            half_block_write_tables(pt_host, int(self.mesh_device.shape[1])),
            device=None,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh_device, dim=0),
        )

    def _attach_kv_write_tables(self, host_tables, persistent):
        """Allocate the write tables of the pair-sharded layers' freshly built read buffers (one per buffer: the
        layers of a KV-cache group slot share it), filled from the same host tables."""
        for i in sorted(self._kv_pair_shard_layers):
            read, pt = persistent[i], host_tables[i]
            if read is None or isinstance(pt, ttnn.Tensor) or id(read) in self._kv_write_table_by_read:
                continue
            pt_host = self._pad_page_table_host_to_shape(
                pt if pt.dim() > 1 else pt.unsqueeze(0), int(read.shape[0]), int(read.shape[-1])
            )
            self._kv_write_table_by_read[id(read)] = ttnn.to_device(
                self._kv_write_tables_host(pt_host), self.mesh_device
            )

    def kv_write_table_for(self, layer_idx, read_table):
        """The per-chip write table of a pair-sharded global layer reading through ``read_table`` (a persistent
        buffer of ``_page_tables_to_ttnn``), None for every other layer. A pair-sharded layer whose read table
        has no write table raises: its cache writes would land in both halves."""
        if layer_idx not in self._kv_pair_shard_layers or read_table is None:
            return None
        wt = self._kv_write_table_by_read.get(id(read_table))
        if wt is None:
            raise ValueError(
                f"{KV_PAIR_SHARD_ENV}: layer {layer_idx}'s page table is not a persistent read buffer with a write "
                "table (a device table handed straight through?)"
            )
        return wt

    def _page_table_buffer_slots(self, page_tables_per_layer):
        """The KV-cache group slot of every layer (``page_table_group_slots``) when the persistent buffers are shared
        per slot (``share_page_tables_default``), else None: one buffer per layer."""
        if not getattr(self, "_share_page_tables", False):
            return None
        if self.mesh_config is not None and getattr(self.mesh_config, "lane_sharded", False):
            return None
        slots = getattr(self, "_page_table_slots", None)
        if not slots or len(slots) != len(page_tables_per_layer):
            return None
        return slots

    @staticmethod
    def _pad_page_table_host_to_shape(pt_host, target_b, target_w):
        """Pad a host page table with 0 up to ``(target_b, target_w)``."""
        pt_host = pt_host if pt_host.dim() > 1 else pt_host.unsqueeze(0)
        host_b, host_w = int(pt_host.shape[0]), int(pt_host.shape[-1])
        if host_b == target_b and host_w == target_w:
            return pt_host
        if host_b > target_b or host_w > target_w:
            # Caller should have grown the device buffer already.
            return pt_host[:target_b, :target_w].contiguous()
        out = torch.zeros((target_b, target_w), dtype=torch.int32)
        out[:host_b, :host_w] = pt_host.to(dtype=torch.int32)
        return out

    def update_persistent_per_layer_page_tables(self, page_tables_per_layer, force: bool = False):
        """Update the content of persistent per-layer page-table device
        tensors in place.

        Trace replay reads block IDs from stable device addresses, so we
        ``copy_host_to_device`` rather than reallocate. Called by the
        vLLM hybrid bridge before each forward (out-of-trace) so the
        next traced call observes the new block IDs.

        Prefill often passes B < max_batch (e.g. sequential B=31); pad the
        host table to the captured device shape so we never reallocate and
        orphan decode-trace addresses. Skip the H2D when the host table is
        unchanged from the last update for this batch key (decode steps
        within a KV block). ``force`` uploads regardless: a prefill always
        re-uploads, so a device table a trace replay may have overwritten is
        never trusted on the host's say-so.
        """
        if page_tables_per_layer is None:
            return
        batch_key = self._host_page_tables_batch(page_tables_per_layer)
        persistent = self._page_tables_to_ttnn(page_tables_per_layer)
        if persistent is None:
            return
        last_by_batch = getattr(self, "_last_host_pt_by_batch", None)
        if last_by_batch is None:
            last_by_batch = {}
            self._last_host_pt_by_batch = last_by_batch
        last_hosts = last_by_batch.get(batch_key)
        # Sliding layers often share one remapped host table; copy each unique
        # (padded) host tensor once and fan out to every persistent buffer.
        host_cache = {}
        new_last = [None] * len(page_tables_per_layer)
        # A device buffer shared by the layers of one KV-cache group slot is written once per update, from the
        # slot's first layer; every other layer of the slot must carry that table (the same object: the plugin hands
        # the layers of one kv-cache group one tensor, padded or not, vllm-tt-plugin#397; or equal content, from a
        # plugin that still pads per layer), or the grouping assumption is wrong and the call fails loudly instead of
        # reallocating under the captured traces.
        written: dict = {}
        # The layers of one kv-cache group are handed the same host tensor: pad it,
        # compare it with the last upload and snapshot it once per distinct
        # (table, device shape), not once per layer (the lane-sharded layout is
        # per layer and keeps the per-layer work).
        lane_layout = self.mesh_config is not None and getattr(self.mesh_config, "lane_sharded", False)
        padded_cache: dict = {}
        equal_cache: dict = {}
        clone_cache: dict = {}
        for i, pt in enumerate(page_tables_per_layer):
            if pt is None or persistent[i] is None or isinstance(pt, ttnn.Tensor):
                continue
            pt_host = pt if pt.dim() > 1 else pt.unsqueeze(0)
            first = written.get(id(persistent[i]))
            if first is not None:
                first_i, first_host, first_pt = first
                if pt is not first_pt and not (
                    tuple(pt_host.shape) == tuple(first_host.shape) and torch.equal(pt_host, first_host)
                ):
                    raise ValueError(
                        f"Gemma4: the per-layer page tables of layers {first_i} and {i} differ inside one KV-cache "
                        f"group slot (page_table_group_slots); the shared persistent buffers keep one table per "
                        f"slot ({SHARE_PAGE_TABLES_ENV}=0 keeps one buffer per layer)"
                    )
                new_last[i] = new_last[first_i]
                continue
            written[id(persistent[i])] = (i, pt_host, pt)
            try:
                target_b = int(persistent[i].shape[0])
                target_w = int(persistent[i].shape[-1])
            except (TypeError, IndexError, AttributeError):
                target_b = int(pt_host.shape[0])
                target_w = int(pt_host.shape[-1])
            lane_pt_mapper = None
            key = (id(pt), target_b, target_w)
            if lane_layout:
                # Rebuild the sharded host layout (owner stack / frame pad) so
                # the H2D copy matches the lane-sharded persistent tensor.
                pt_padded, lane_pt_mapper = self._page_table_host_layout(pt_host, target_w, layer_idx=i)
            else:
                pt_padded = padded_cache.get(key)
                if pt_padded is None:
                    pt_padded = self._pad_page_table_host_to_shape(pt_host, target_b, target_w)
                    padded_cache[key] = pt_padded
            if not force and last_hosts is not None and i < len(last_hosts) and last_hosts[i] is not None:
                eq_key = (key, id(last_hosts[i])) if not lane_layout else None
                unchanged = equal_cache.get(eq_key) if eq_key is not None else None
                if unchanged is None:
                    unchanged = torch.equal(last_hosts[i], pt_padded)
                    if eq_key is not None:
                        equal_cache[eq_key] = unchanged
                if unchanged:
                    new_last[i] = last_hosts[i]
                    continue
            if pt_padded is None:
                new_last[i] = None
            elif lane_layout:
                new_last[i] = pt_padded.detach().clone()
            else:
                snapshot = clone_cache.get(key)
                if snapshot is None:
                    snapshot = clone_cache[key] = pt_padded.detach().clone()
                new_last[i] = snapshot
            # Cache key includes target shape so B=1 and B=32 pads don't collide.
            host_pt = host_cache.get(key)
            if host_pt is None:
                host_pt = ttnn.from_torch(
                    pt_padded,
                    device=None,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=lane_pt_mapper if lane_pt_mapper is not None else self._replicate_to_mesh_mapper(),
                )
                host_cache[key] = host_pt
            ttnn.copy_host_to_device_tensor(host_pt, persistent[i])
            wt = self._kv_write_table_by_read.get(id(persistent[i])) if self._kv_pair_shard_layers else None
            if wt is not None:
                ttnn.copy_host_to_device_tensor(self._kv_write_tables_host(pt_padded), wt)
        last_by_batch[batch_key] = new_last

    def prepare_inputs_prefill(
        self,
        tokens,
        start_pos=0,
        page_table=None,
        chunk_page_table=None,
        chunk_start_idx=None,
        trace_enabled=False,
        last_token_idx=None,
        global_user_id=None,
        batch_size=1,
        user_id=0,
        batched_prefill=False,
        lane_parallel=False,
        **kwargs,
    ):
        """Build prefill device inputs and cache the host-side state needed
        for per-layer inputs.

        Returns a 6-tuple matching
        ``models/tt_transformers/tt/model.py:prepare_inputs_prefill``:
        ``(tt_input, None, None, tt_page_table, tt_chunk_page_table,
        tt_chunk_start_idx)``. ``tt_input`` is host-staged token IDs when
        ``trace_enabled`` (so the trace owns the embed step) and tile-laid
        embeddings otherwise. The two ``None`` slots are placeholders for
        ``rot_mats_global``/``rot_mats_local`` — Gemma4 computes RoPE
        internally from layer state. ``tt_chunk_start_idx`` is a device
        scalar when tracing multi-chunk / APC (so RoPE + chunked SDPA can
        refresh the absolute start via ``copy_host_to_device``); otherwise
        ``None`` and the generator passes a Python int into
        ``ttnn_prefill_forward``.
        """
        import torch.nn.functional as F

        prefill_start = int(start_pos or 0)
        del start_pos, last_token_idx, batched_prefill, kwargs
        # Single-user lane prefill (one page-table row: the owner lane holds the real rows, the other
        # lanes compute on scratch): tell the EP experts which lane's rows are real so they skip the
        # other lanes' padding (see Gemma4Experts.__call__). Lane-parallel prefill keeps every lane.
        # Eager prefill only: a captured prefill trace would bake one lane's row slice, and the owner
        # lane changes per request (served text prefill replays the trace for whichever lane the
        # request landed on). Lane-parallel prefill keeps every lane.
        if self.mesh_config is not None and getattr(self.mesh_config, "lane_sharded", False):
            self.mesh_config._g4_single_lane_prefill_owner = (
                None
                if (lane_parallel or trace_enabled)
                else int(getattr(self, "_g4_active_owner_lane", 0) or 0) % self.mesh_config.lanes
            )

        device = None if trace_enabled else self.mesh_device
        mesh_mapper = self._replicate_to_mesh_mapper()
        tok_mapper = mesh_mapper

        tokens_torch = tokens.to(torch.long)
        if lane_parallel:
            # Lane-parallel prefill: row i of ``tokens`` is lane i's user; sharding rows over the lane
            # axis lets each column prefill its own user with batch_size=1 semantics; nothing downstream changes.
            # ``batch_size=k`` > 1: row i is lane i's k users as one stream of k * seq tokens, the batched
            # prefill form per column (its [k, blocks] page table rows, per-user valid lengths, deferred lm_head).
            assert getattr(self.mesh_config, "lane_sharded", False), "lane_parallel requires GEMMA4_GALAXY_LANES"
            assert batch_size >= 1, "lane_parallel runs one user or a batched stream per column"
            # ``trace_enabled``: the traced lane frame (generator._g4_capture_lane_prefill_trace) takes the host-staged
            # token ids and page table this returns as its persistent trace inputs; the trace embeds the tokens.
            if self.hidden_size_per_layer_input:
                raise NotImplementedError("lane_parallel prefill does not support PLI models")
            lanes = self.mesh_config.lanes
            assert (
                tokens_torch.dim() == 2 and tokens_torch.shape[0] == lanes and tokens_torch.shape[-1] % batch_size == 0
            ), f"lane_parallel tokens must be [lanes={lanes}, k * seq] (k={batch_size}), got {tuple(tokens_torch.shape)}"
            per_user_seq_len = tokens_torch.shape[-1] // batch_size
            tokens_for_embed = tokens_torch
            tok_mapper = self.mesh_config.lane_shard_mapper(self.mesh_device, 0)
        elif batch_size > 1:
            assert tokens_torch.dim() == 2, "batched prefill tokens must be [batch, seq_len]"
            per_user_seq_len = tokens_torch.shape[-1]
            tokens_for_embed = tokens_torch.reshape(1, 1, 1, -1)
        else:
            per_user_seq_len = tokens_torch.shape[-1]
            # Match test_full_model / vLLM parity: [1, seq_len] token rows, not
            # [1, 1, 1, seq_len]. The flattened layout is for batched-prefill streams.
            tokens_for_embed = tokens_torch

        tt_tokens = ttnn.from_torch(
            tokens_for_embed,
            device=device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=tok_mapper,
        )

        # Lane-sharded prefill: every column runs the same prefill, but only the owner lane may write
        # real KV, so the page table is stacked per lane (owner rows real, scratch elsewhere) and lane-sharded.
        lane_sharded = self._lane_sharded

        def _lane_stack(table):
            lanes = self.mesh_config.lanes
            gid = global_user_id if global_user_id is not None else user_id
            # Matches the decode reshape [global] -> [lanes, local]: global slot s lives on lane
            # s // lane_slots at per-lane row s % lane_slots.
            slots = self._lane_slots
            owner = 0 if gid is None else (int(gid) // slots) % lanes
            stacked = torch.zeros((lanes,) + tuple(table.shape), dtype=table.dtype)
            stacked[owner] = table
            # Flatten to [lanes*rows, blocks] so dim-0 sharding hands each column a 2-D [rows, blocks]
            # table; a 3-D per-column view makes paged_fill read shape[1]=1 as "one block per seq".
            return stacked.reshape(-1, stacked.shape[-1])

        def _lane_table(table):
            # Lane-parallel callers pass pre-stacked [lanes, rows, blocks] tables;
            # flatten them the same way _lane_stack flattens an owner-stacked one.
            if lane_parallel:
                return table.reshape(-1, table.shape[-1])
            return _lane_stack(table)

        pt_mapper = mesh_mapper
        if lane_sharded and page_table is not None:
            page_table = _lane_table(page_table)
            pt_mapper = self.mesh_config.lane_shard_mapper(self.mesh_device, 0)

        # GEMMA4_KV_PAIR_SHARD: the host table, broadcast by ttnn_prefill_forward when no per-layer stash comes
        self._prefill_page_table_host = page_table if not lane_sharded else None
        tt_page_table = None
        if page_table is not None:
            tt_page_table = ttnn.from_torch(
                page_table,
                device=device,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=pt_mapper,
            )

        tt_chunk_page_table = None
        if chunk_page_table is not None:
            cpt_mapper = mesh_mapper
            if lane_sharded:
                chunk_page_table = _lane_table(chunk_page_table)
                cpt_mapper = self.mesh_config.lane_shard_mapper(self.mesh_device, 0)
            tt_chunk_page_table = ttnn.from_torch(
                chunk_page_table,
                device=device,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=cpt_mapper,
            )

        # Device scalar for traced multi-chunk / APC: refresh absolute start via
        # copy_host_to_device (RoPE + chunked SDPA flexible offset). Skip for
        # cold single-chunk (start=0, no chunk_page_table) so existing 4k traces
        # stay unchanged.
        tt_chunk_start_idx = None
        if trace_enabled and chunk_start_idx is not None:
            start_i = int(chunk_start_idx) if not isinstance(chunk_start_idx, ttnn.Tensor) else None
            need_tensor = chunk_page_table is not None or (start_i is not None and start_i > 0)
            if isinstance(chunk_start_idx, ttnn.Tensor):
                tt_chunk_start_idx = chunk_start_idx
            elif need_tensor:
                tt_chunk_start_idx = ttnn.from_torch(
                    torch.tensor([int(chunk_start_idx)], dtype=torch.int32),
                    device=device,
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=mesh_mapper,
                )

        # The eager continuation's position-independent inputs (attention/continuation.py): built here with the
        # page table in its device layout, picked up by ``__call__`` for the same (start, length) and released
        # after its layer loop. Cold prefills (start 0), traced chunks and batched prefills keep the plain paths.
        from models.demos.gemma4.tt.attention.continuation import PrefillContinuation, continuation_chunked_sdpa_enabled

        previous = getattr(self, "_g4_prefill_continuation", None)
        if previous is not None:
            previous.release()
        self._g4_prefill_continuation = None
        if (
            not trace_enabled
            and prefill_start > 0
            and chunk_page_table is not None
            and batch_size == 1
            and continuation_chunked_sdpa_enabled()
        ):
            self._g4_prefill_continuation = PrefillContinuation(
                self.mesh_device,
                mesh_mapper,
                chunk_start=prefill_start,
                seq_len=per_user_seq_len,
                legacy_table=page_table,
                legacy_mapper=pt_mapper,
                max_seq_len=getattr(self, "max_seq_len", None),
            )

        self._prefill_input_ids_torch = tokens_torch
        self._prefill_batch_size = batch_size
        self._prefill_seq_len_per_user = per_user_seq_len
        if self._embed_weight_cpu is not None:
            self._prefill_embeds_torch = F.embedding(tokens_torch, self._embed_weight_cpu).float() * self.embed_scale
        else:
            self._prefill_embeds_torch = None

        if trace_enabled:
            return tt_tokens, None, None, tt_page_table, tt_chunk_page_table, tt_chunk_start_idx

        mm_override = getattr(self, "_g4_mm_prefill_embeds", None)
        if mm_override is not None:
            tt_embeds = self._mm_prefill_embeds_to_device(
                mm_override, prefill_start, per_user_seq_len, batch_size=batch_size, lane_parallel=lane_parallel
            )
            return tt_embeds, None, None, tt_page_table, tt_chunk_page_table, None

        tt_embeds = self.embed_tokens(tt_tokens)
        if batch_size > 1:
            if len(tt_embeds.shape) == 3:
                tt_embeds = ttnn.unsqueeze_to_4D(tt_embeds)
        else:
            tt_embeds = ttnn.reshape(tt_embeds, (1, 1, per_user_seq_len, self.hidden_size))
        tt_embeds = ttnn.to_layout(tt_embeds, ttnn.TILE_LAYOUT)

        return tt_embeds, None, None, tt_page_table, tt_chunk_page_table, None

    def _mm_prefill_embeds_to_device(self, override, prefill_start, seq_len, *, batch_size=1, lane_parallel=False):
        """Device prefill input from the installed multimodal embeddings.

        Rows ``[prefill_start - base, +seq_len)`` of the merged prompt: ``prefill_start``
        is this chunk's absolute start (``start_pos`` of ``prepare_inputs_prefill``) and
        ``base`` the cached prefix the generator sliced off, so the two line up for the
        single-chunk, multi-chunk and APC-continuation prefills alike. Rows past the
        prompt are zero (they mirror the token path's pad ids and are never read back).
        """
        if batch_size != 1 or lane_parallel:
            raise NotImplementedError("multimodal prefill runs one user at a time (no batched / lane-parallel prefill)")
        embeds, base = override
        rel = int(prefill_start) - int(base)
        total = int(embeds.shape[0])
        if rel < 0 or rel > total:
            raise ValueError(
                f"multimodal prefill chunk start {prefill_start} lies outside the merged embeddings "
                f"(base={base}, rows={total})"
            )
        rows = embeds[rel : rel + seq_len]
        if int(rows.shape[0]) < seq_len:
            pad = torch.zeros(seq_len - int(rows.shape[0]), int(embeds.shape[1]), dtype=embeds.dtype)
            rows = torch.cat([rows, pad], dim=0)
        return ttnn.from_torch(
            rows.to(torch.bfloat16).reshape(1, 1, seq_len, self.hidden_size).contiguous(),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=self._replicate_to_mesh_mapper(),
        )

    def prepare_prefill_inputs_trace(self, tokens, **kwargs):
        return self.prepare_inputs_prefill(tokens, trace_enabled=True, **kwargs)

    def _reshape_prefill_embeds(self, tt_embeds, seq_len):
        if len(tt_embeds.shape) == 3:
            return ttnn.reshape(tt_embeds, (1, 1, seq_len, self.hidden_size))
        if tt_embeds.shape[2] != seq_len:
            return ttnn.reshape(tt_embeds, (1, 1, seq_len, self.hidden_size))
        return tt_embeds

    def transform_and_embed_prefill_inputs_device(
        self, tokens, tt_page_table, tt_chunk_page_table, tt_chunk_start_idx=None
    ):
        """Inside-trace input transform: lookup embeddings and tile-lay them.

        Called when the captured trace owns the embed step (so the input
        tensor is the raw token tensor staged by ``prepare_inputs_prefill``
        with ``trace_enabled=True``).

        ``tt_chunk_start_idx`` is threaded through unchanged so the return
        tuple lines up with ``Generator``'s traced-prefill unpack
        (``transformed_inputs[3]`` → ``ttnn_prefill_forward(chunk_start_idx=...)``).
        """
        if len(tokens.shape) == 4 and tokens.shape[1] == 1 and tokens.shape[2] == 1:
            seq_len = tokens.shape[3]
            tokens = ttnn.reshape(tokens, (1, seq_len))
        else:
            seq_len = tokens.shape[-1]
        tt_embeds = self.embed_tokens(tokens)
        tt_embeds = self._reshape_prefill_embeds(tt_embeds, seq_len)
        tt_embeds = ttnn.to_layout(tt_embeds, ttnn.TILE_LAYOUT)
        return tt_embeds, tt_page_table, tt_chunk_page_table, tt_chunk_start_idx

    def _prefill_seq_parallel_applies(self, hidden_states, is_decode, batch_size) -> bool:
        """GEMMA4_PREFILL_SEQ_PARALLEL=1 on an eager single-user prefill over a TP axis whose rows split into
        whole tiles per chip (S % (32 tp) == 0). Excluded: decode, batched prefill, the prefill trace, fractured /
        lane-sharded meshes, MoE layers whose expert path for these rows does not hand back TP partials
        (``Gemma4Experts.tp_partial_prefill``), per-layer inputs and dFlash taps (they read the full residual), and a
        mesh opened without an L1_SMALL region: its reduce-scatter / all-to-all make their semaphores on every new
        prefill length, in worker L1 a captured decode trace rewrites (``ccl_semaphores_in_l1_small``)."""
        from models.demos.gemma4.tt.ccl import ccl_semaphores_in_l1_small, prefill_seq_parallel_enabled

        if is_decode or batch_size != 1 or not prefill_seq_parallel_enabled():
            return False
        if not ccl_semaphores_in_l1_small(self.mesh_device):
            return False
        mc = self.mesh_config
        if mc is None or int(getattr(mc, "tp", 1) or 1) <= 1:
            return False
        if getattr(mc, "weight_fracture", False) or getattr(mc, "lane_sharded", False):
            return False
        if getattr(self, "_prefill_trace_mode", False) or self._dflash_tap_layers is not None:
            return False
        if any(layer.hidden_size_per_layer_input for layer in self.layers):
            return False
        shape = [int(s) for s in hidden_states.shape]
        if not (len(shape) == 4 and shape[0] == 1 and shape[1] == 1 and shape[2] % (32 * int(mc.tp)) == 0):
            return False
        return all(
            layer.moe.experts.tp_partial_prefill(hidden_states) for layer in self.layers if layer.enable_moe_block
        )

    def ttnn_prefill_forward(
        self,
        x,
        rot_mats_global=None,
        rot_mats_local=None,
        user_id=0,
        page_table=None,
        chunk_page_table=None,
        chunk_start_idx=None,
        get_last_token=-1,
        kv_cache=None,
        batch_size=1,
        input_ids_torch=None,
        embeds_torch=None,
        pli_device_tensors=None,
        page_tables_per_layer=None,
        valid_seq_lens=None,
        **kwargs,
    ):
        """Prefill forward — Generator-compatible signature.

        Generator-irrelevant kwargs (``rot_mats_*``) are accepted and discarded —
        the model computes RoPE internally. ``chunk_start_idx`` /
        ``chunk_page_table`` drive generator-level multi-chunk prefill (eager
        Python int or traced device tensor). ``input_ids_torch``/``embeds_torch``
        may be passed directly by callers that compute them inline (text demos,
        unit tests); the Generator path stashes them on ``self`` during
        ``prepare_inputs_prefill`` and they're picked up here when the explicit
        kwargs are None.

        ``page_tables_per_layer`` likewise comes via a stash
        (``_active_page_tables_per_layer``) when running under the vLLM
        hybrid bridge — Generator's prefill internals don't thread the
        kwarg, so the bridge attaches it to the model object before
        invoking us. When None, falls back to legacy single-page-table
        behavior.

        ``get_last_token`` is passed down so the last-token slice happens
        *before* lm_head — slicing after would still allocate full-seq
        logits first. ``valid_seq_lens`` is the per-slot real token count for
        batched prefill KV fill (hetero prompts in one pad bucket).
        """
        del rot_mats_global, rot_mats_local, kwargs
        if input_ids_torch is None:
            input_ids_torch = self._prefill_input_ids_torch
        if embeds_torch is None:
            embeds_torch = self._prefill_embeds_torch
        if page_tables_per_layer is None:
            page_tables_per_layer = getattr(self, "_active_page_tables_per_layer", None)
        if page_tables_per_layer is None and self._kv_pair_shard_layers:
            # GEMMA4_KV_PAIR_SHARD: no per-layer stash (a prefill outside the vLLM bridge, e.g. the boot warmups):
            # every layer takes the legacy host table, so the pair-sharded ones get a write table beside it
            host = self._prefill_page_table_host
            if host is None:
                raise ValueError(f"{KV_PAIR_SHARD_ENV}: a prefill without a host page table")
            page_tables_per_layer = [host if host.dim() > 1 else host.unsqueeze(0)] * len(self.layers)
        continuation = getattr(self, "_g4_prefill_continuation", None)
        if continuation is not None and page_tables_per_layer is not None:
            # The hybrid groups' host tables, cut on the host per group (the device layout is the model's).
            continuation.attach_per_layer_tables(page_tables_per_layer, self._page_table_host_layout)
        page_tables_per_layer = self._page_tables_to_ttnn(page_tables_per_layer)
        mm_attn_masks = self._g4_mm_prefill_vision(x, chunk_start_idx)
        try:
            return self(
                hidden_states=x,
                position_idx=None,
                page_table=page_table,
                kv_caches=kv_cache,
                is_decode=False,
                input_ids_torch=input_ids_torch,
                embeds_torch=embeds_torch,
                pli_device_tensors=pli_device_tensors,
                get_last_token=get_last_token,
                page_tables_per_layer=page_tables_per_layer,
                batch_size=batch_size,
                user_id=user_id,
                chunk_start_idx=chunk_start_idx,
                chunk_page_table=chunk_page_table,
                valid_seq_lens=valid_seq_lens,
                mm_attn_masks=mm_attn_masks,
            )
        finally:
            # Masks are per-prefill device tensors: a persistent cache kept buffers alive across the
            # decode trace replays, whose baked-in addresses then overlapped them (served 26B on the
            # lane engine decoded garbage after the first multimodal request).
            if mm_attn_masks is not None:
                mm_attn_masks.deallocate()

    def _g4_mm_prefill_vision(self, x, chunk_start_idx):
        """The vision spans this chunk's attention must keep bidirectional, or None (plain causal).

        ``_g4_mm_prefill_blocks`` holds the prompt's absolute vision spans for the call (set by the
        generator for every multimodal prefill: whole prompt, cached-prefix continuation or generator
        chunk). The layers ask the returned ``MMPrefillVision`` for the mask of the square they attend in
        memory, or for the rows the paged full-attention path recomputes against the KV cache; None when
        no span touches this chunk ``[chunk_start_idx, +seq_len)``. Traced prefills carry no spans.
        """
        spans = getattr(self, "_g4_mm_prefill_blocks", None)
        if not spans or isinstance(chunk_start_idx, ttnn.Tensor):
            return None
        from models.demos.gemma4.tt.common import gemma4_env_flag

        # Default on: without it the 12B describes a different image (A/B on a (1,8) column: a
        # hallucinated "person's face" vs the real subject); GEMMA4_MM_BIDIR_MASK=0 restores causal.
        if not gemma4_env_flag("GEMMA4_MM_BIDIR_MASK", default="1"):
            return None
        from models.demos.gemma4.tt.attention.mm_prefill_vision import MMPrefillVision

        vision = MMPrefillVision(
            spans, 0 if chunk_start_idx is None else int(chunk_start_idx), int(x.shape[-2]), self.mesh_device
        )
        return vision if vision.in_chunk() else None

    def _g4_pf_add(self, key: str, seconds: float) -> None:
        """Accumulate a prefill phase's host wall (ms) for the vLLM bridge's ``[gemma4-vllm-perf]`` line."""
        d = self.__dict__.get("_g4_pf_ms")
        if d is None:
            d = self._g4_pf_ms = {}
        d[key] = d.get(key, 0.0) + seconds * 1000.0

    def process_output_prefill(self, tt_out, last_token_idx):
        """Read prefill logits to host and slice to the last token's vocab row.

        Under TP, Gemma4 all-gathers logits inside the model so a single
        device tensor already holds the full vocab. Under lanes only the owner lane's
        column prefilled against the real page tables, so read that lane's chip: the
        mixin's ``_append_lane_prefill_result`` queues that one shard while the user's
        owner lane is current (a one-shard host tensor here IS the owner's tile; the
        ``_g4_active_owner_lane`` fallback below names the last prefilled user's lane,
        wrong for the earlier users of a serial batch). A one-row host tensor is the
        last token's row already (``_append_prefill_result`` sliced it on one device
        before the readback).
        """
        t0 = time.perf_counter()
        try:
            if int(tt_out.shape[-2]) == 1:
                try:
                    shards = ttnn.get_device_tensors(tt_out)
                except Exception:  # noqa: BLE001 - a single-shard host tensor
                    shards = [tt_out]
                if len(shards) > 1 and int(shards[0].shape[-1]) < self.vocab_size:
                    # One row of the TP-sharded logits per chip (the traced tail keeps the shards on their chips,
                    # GEMMA4_PREFILL_TAIL_IN_TRACE): the vocabulary is concatenated here, not all-gathered on the
                    # device.
                    return torch.cat([ttnn.to_torch(s) for s in shards], dim=-1)[..., 0, : self.vocab_size]
                return ttnn.to_torch(shards[0])[..., 0, : self.vocab_size]
            if self._lane_sharded:
                try:
                    shards = ttnn.get_device_tensors(tt_out)
                except Exception:  # noqa: BLE001 - a single-shard host tensor
                    shards = [tt_out]
                if len(shards) == 1:
                    torch_output = ttnn.to_torch(shards[0])
                else:
                    owner = int(getattr(self, "_g4_active_owner_lane", 0) or 0) % self.mesh_config.lanes
                    torch_output = ttnn.to_torch(shards[self.lane_device_indices()[owner]])
            elif self.mesh_config is not None and self.mesh_config.tp > 1:
                shards = ttnn.get_device_tensors(tt_out)
                if len(shards) > 1 and int(shards[0].shape[-1]) < self.vocab_size:
                    # the traced tail's TP-sharded tile read back whole (GEMMA4_PREFILL_ROW_READBACK=0)
                    torch_output = torch.cat([ttnn.to_torch(s) for s in shards], dim=-1)
                else:
                    torch_output = ttnn.to_torch(shards[0])
            else:
                torch_output = ttnn.to_torch(tt_out)
            return torch_output[..., last_token_idx, : self.vocab_size]
        finally:
            self._g4_pf_add("readback", time.perf_counter() - t0)

    def _g4_retire_scavenge(self):
        """Free device tensors this model handed to the shared consumption.

        Trace replay bakes buffer addresses; any device intermediate alive
        across a replay is silent corruption (#30187 class). The shared
        tt_transformers consumption keeps our returned logits (and its own
        per-slot slices) alive briefly — gemma4 owns the hygiene by
        deallocating everything it retired on the NEXT model call, which is
        always before the next trace replay.
        """
        lst = getattr(self, "_g4_retired_dev_tensors", None)
        if lst:
            for t in lst:
                # Already-freed tensors are the benign case (the shared
                # consumption released them); a real deallocation failure
                # must PROPAGATE — continuing would let the next trace
                # replay run with a retired buffer still allocated (the
                # exact #30187 aliasing this scavenge exists to prevent).
                if hasattr(t, "is_allocated") and not t.is_allocated():
                    continue
                t.deallocate(True)
            lst.clear()

    def _g4_retire(self, t):
        lst = getattr(self, "_g4_retired_dev_tensors", None)
        if lst is None:
            lst = []
            self._g4_retired_dev_tensors = lst
        lst.append(t)

    def _prefill_tail_in_trace_applies(self, batch_size, chunk_page_table) -> bool:
        """Whether this prefill capture ends with the last-token tile, the lm_head and the softcap
        (``prefill_tail_in_trace_default``): the single-user, single-chunk form only. The batched form's consumer
        reads its own rows of the hidden states, the traced chunk walk's chunks keep the eager tail on the last one,
        and a bounded-sliding prefill commits its deferred ring fills after the eager lm_head."""
        return (
            bool(getattr(self, "_prefill_tail_in_trace", False))
            and int(batch_size) == 1
            and chunk_page_table is None
            and not getattr(self, "bounded_sliding_kv_cache", False)
        )

    def _write_prefill_tail_bounds(self, tile_start: int, width=None) -> None:
        """Rewrite the persistent bounds of the last-token tile: rows ``tile_start`` .. +32 of the padded prefill,
        ``width`` columns (the hidden size). Out of any trace: the capture and every replay read the buffers."""
        width = int(self.hidden_size if width is None else width)
        for device_tensor, values in (
            (self._tail_slice_start, [0, 0, int(tile_start), 0]),
            (self._tail_slice_end, [1, 1, int(tile_start) + 32, width]),
        ):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    torch.tensor(values, dtype=torch.int32),
                    mesh_mapper=self._replicate_to_mesh_mapper(),
                ),
                device_tensor,
            )

    def _slice_prefill_tail_tile(self, hidden_states):
        """The 32-row tile of ``hidden_states`` the persistent bounds name (one program for every prompt length of a
        bucket: the bounds are runtime data)."""
        return ttnn.slice(
            input_tensor=hidden_states,
            starts=self._tail_slice_start,
            ends=self._tail_slice_end,
            slice_dim=2,
            num_devices=int(hidden_states.shape[-2]) // 32,
        )

    def _prefill_tail_sharded(self, hidden_states):
        """The traced prefill tail: the last-token tile through the lm_head and the softcap, TP-sharded
        ``[1, 1, 32, vocab / TP]`` (no vocabulary all-gather: the host concatenates one row per chip, the device
        sampler consumes the shards)."""
        sliced = self._slice_prefill_tail_tile(hidden_states)
        return self._apply_lm_head(sliced, is_decode=False, keep_sharded_for_sampling=True)

    def process_logits_after_prefill_trace(self, hidden_states, last_token_idx):
        """Deferred lm_head for traced prefill (timed; see :meth:`_process_logits_after_prefill_trace`)."""
        t0 = time.perf_counter()
        try:
            return self._process_logits_after_prefill_trace(hidden_states, last_token_idx)
        finally:
            self._g4_pf_add("lm_head", time.perf_counter() - t0)

    def _process_logits_after_prefill_trace(self, hidden_states, last_token_idx):
        """Deferred lm_head for traced prefill.

        The trace returns post-norm hidden states ``[1,1,seq,hidden]`` when
        ``_prefill_trace_mode`` is set (lm_head skipped inside the trace).
        Slice the 32-row tile containing ``last_token_idx`` and run lm_head +
        softcap on those rows only.

        If the last dim is already vocab-sized (legacy / batched path that ran
        lm_head inside the trace), only slice and return.

        Trace-safety contract (owned here, NOT in tt_transformers), applied
        only to the BATCHED consumption (``_g4_batched_prefill_consumption``
        set by the vLLM bridge around a batched call): the caller's per-slot
        input slice and every intermediate are deallocated before the next
        trace replay, and the return is already ROW_MAJOR so the caller's
        ``to_layout`` is a no-op and creates nothing new. The single-user
        path is untouched: its input is the trace's PERSISTENT output buffer
        (must not be deallocated) and its consumer untilizes a TILE return.
        """
        batched = bool(getattr(self, "_g4_batched_prefill_consumption", False))
        # Scavenge unconditionally: the retired list only ever holds batched
        # logits (host-consumed), but the LAST batch's entry must not survive
        # into the next replay via a batched-only gate (single-user prefill or
        # decode may be the next call).
        self._g4_retire_scavenge()
        if int(hidden_states.shape[-2]) == 32 and int(hidden_states.shape[-1]) != self.hidden_size:
            # The traced tail's output (GEMMA4_PREFILL_TAIL_IN_TRACE): the last-token tile is already through the
            # lm_head and the softcap, TP-sharded, and it is the trace's persistent output buffer.
            sliced = hidden_states
        else:
            self._write_prefill_tail_bounds((last_token_idx // 32) * 32, width=int(hidden_states.shape[-1]))
            sliced = self._slice_prefill_tail_tile(hidden_states)
            if batched and hidden_states is not sliced:
                hidden_states.deallocate(True)
        if sliced.shape[-1] == self.hidden_size:
            logits = self._apply_lm_head(sliced, is_decode=False)
            if batched and logits is not sliced:
                sliced.deallocate(True)
        else:
            logits = sliced
        # Trace deferred lm_head: commit bounded ring fills after logits.
        self._flush_deferred_bounded_fills_if_needed()
        if not batched:
            return logits
        if logits.layout == ttnn.ROW_MAJOR_LAYOUT:
            logits_rm = logits
        else:
            logits_rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            if logits_rm is not logits:
                logits.deallocate(True)
        self._g4_retire(logits_rm)
        return logits_rm

    def extract_last_tokens_batched_prefill(
        self, hidden_states, last_token_idx_list, padded_batch, prefill_seq_len, target_batch=None
    ):
        """Extract each user's last-token hidden from batched prefill output.

        Generator reshapes deferred post-norm hidden to
        ``[padded_batch, 1, prefill_seq_len, H]`` then calls this before
        on-device prefill sampling (``GEMMA4_HOST_SAMPLE=0``).

        Gemma4 residuals are full-width (replicated) after embed all-gather /
        layer all-reduces — unlike tt_transformers column-sharded activations —
        so host gather uses one device shard and re-uploads with
        ``ReplicateTensorToMesh``. Returns ``[1, 1, target_batch, H]``.
        """
        del prefill_seq_len  # layout already [B,1,S,H]; S unused after reshape
        active_indices = [lt for lt in last_token_idx_list if lt > 0]
        all_same = len(set(active_indices)) <= 1

        if all_same and active_indices:
            common_last = active_indices[0]
            get_last = (common_last // 32) * 32
            R = common_last % 32
            block = ttnn.slice(
                hidden_states,
                (0, 0, get_last, 0),
                (padded_batch, 1, get_last + 32, hidden_states.shape[-1]),
            )
        else:
            block = hidden_states
            R = None

        host_tensors = [ttnn.to_torch(dt) for dt in ttnn.get_device_tensors(block)]
        if host_tensors[0].shape[-1] == self.hidden_size:
            host_full = host_tensors[0]
        else:
            host_full = torch.cat(host_tensors, dim=-1)

        if R is not None:
            combined = host_full[:, :, R : R + 1, :].reshape(1, 1, padded_batch, -1).contiguous()
        else:
            rows = []
            for slot in range(padded_batch):
                lt_idx = int(last_token_idx_list[slot])
                rows.append(host_full[slot : slot + 1, :, lt_idx : lt_idx + 1, :])
            combined = torch.cat(rows, dim=0).reshape(1, 1, padded_batch, -1).contiguous()

        target_batch = padded_batch if target_batch is None else int(target_batch)
        if target_batch < padded_batch:
            raise ValueError(f"target_batch {target_batch} must be >= padded_batch {padded_batch}")
        if target_batch > padded_batch:
            padded_combined = torch.zeros(
                1,
                1,
                target_batch,
                combined.shape[-1],
                dtype=combined.dtype,
            )
            padded_combined[:, :, :padded_batch, :] = combined
            combined = padded_combined

        return ttnn.from_torch(
            combined,
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=self._replicate_to_mesh_mapper(),
        )

    def _apply_norm_and_lm_head(self, x, deallocate_input=True):
        """Batched-prefill sampling: final norm already applied; run lm_head.

        Called by ``Generator`` after :meth:`extract_last_tokens_batched_prefill`.
        Keep logits TP-sharded for on-device sampling.

        ``deallocate_input=False`` when ``x`` is a persistent trace-input buffer
        that must survive the capture (see
        ``Gemma4Generator._capture_trace_prefill_sampling``).
        """
        return self._apply_lm_head(
            x, is_decode=False, keep_sharded_for_sampling=True, deallocate_input=deallocate_input
        )

    def switch_mode(self, mode):
        """Generator compatibility — no prefetcher to reinitialize."""

    def prepare_decode_inputs_host(self, tokens, current_pos, page_table=None):
        """Create host tensors for one decode step (token IDs + optional PLI).

        Called by Generator._capture_decode_trace_text and _decode_forward_trace_text.
        Returns tuple of host ttnn tensors that copy_host_to_device will transfer.

        Index 0 is a uint32 token tensor (not precomputed embeddings). Embedding
        lookup runs on device inside ``ttnn_decode_forward`` via ``embed_tokens``.

        Args:
            tokens: torch.Tensor [batch] of token IDs
            current_pos: torch.Tensor [batch] of current positions
            page_table: optional torch.Tensor [batch, max_blocks] page table
        """
        import torch.nn.functional as F

        is_mesh = hasattr(self.mesh_device, "shape")
        replicate = (
            ttnn.ReplicateTensorToMesh(self.mesh_device) if is_mesh and self.mesh_device.get_num_devices() > 1 else None
        )

        tok_flat = tokens.reshape(-1)
        pos_flat = current_pos.reshape(-1)
        batch = tok_flat.shape[0]

        # Lane-sharded decode: callers pass the global lane-major batch (lanes x lane_slots, pad rows at
        # pos -1); each control tensor shards its batch dim over the lane axis, so nothing downstream changes.
        lane_sharded = self._lane_sharded
        if lane_sharded:
            lanes = self.mesh_config.lanes
            lane_slots = self._lane_slots
            full = lanes * lane_slots
            if batch > full:
                raise ValueError(f"lane-sharded decode batch {batch} exceeds the slot space {full}")
            if batch < full:
                # Pad to the lane-major frame with vLLM-style dead rows; covers B<full callers such as
                # the decode warmup's small buckets.
                pad = full - batch
                tok_flat = torch.cat([tok_flat, torch.zeros(pad, dtype=tok_flat.dtype)])
                pos_flat = torch.cat([pos_flat, torch.full((pad,), -1, dtype=pos_flat.dtype)])
                if page_table is not None:
                    page_table = torch.cat(
                        [page_table, torch.zeros(pad, page_table.shape[-1], dtype=page_table.dtype)], dim=0
                    )
                batch = full
            if self.hidden_size_per_layer_input and self.per_layer_input_weights:
                raise NotImplementedError("lane-sharded decode with per-layer inputs (E2B/E4B) is not supported")
            lane_map = lambda d: self.mesh_config.lane_shard_mapper(self.mesh_device, d)  # noqa: E731
            batch_local = lane_slots
        else:
            lanes = 1
            batch_local = batch

        # Stage token IDs (not embeddings): embed_tokens runs on device in
        # ttnn_decode_forward. Non-PLI models pad to sampling width [1,1,1,32] so
        # ``ttnn.sampling(output_tensor=...)`` can write the next token into this
        # buffer for async continuity. PLI models keep compact [1, batch] and
        # restage from host every step (always_refresh=True).
        # int64 (not int32) source: ttnn downcasts int64 to uint32 host-side, so the
        # C++ to_dtype path is skipped. An int32->uint32 conversion would instead query
        # tile metadata on a row-major host buffer and emit the #18536 warning.
        tok_i64 = tok_flat.to(torch.int64)
        tok_mapper = replicate
        if self._tt_vllm_always_refresh_decode_trace_inputs:
            tok_host = tok_i64.reshape(1, batch)
            if lane_sharded:
                tok_mapper = lane_map(1)
        else:
            pad_w = self._DECODE_TOKEN_FEEDBACK_WIDTH
            if batch_local > pad_w:
                raise ValueError(f"Decode batch {batch_local} exceeds token feedback width {pad_w}")
            if lane_sharded:
                # Pad each lane's row up to the feedback width (local batches
                # below 32 exist when lane_slots < 32, e.g. per-rung builds).
                tok_lanes = tok_i64.reshape(lanes, batch_local)
                if batch_local < pad_w:
                    tok_lanes = F.pad(tok_lanes, (0, pad_w - batch_local), "constant", 0)
                tok_host = tok_lanes.reshape(1, 1, lanes, pad_w)
                tok_mapper = lane_map(2)
            else:
                if batch < pad_w:
                    tok_i64 = F.pad(tok_i64, (0, pad_w - batch), "constant", 0)
                tok_host = tok_i64.reshape(1, 1, 1, pad_w)
        tokens_tt = ttnn.from_torch(
            tok_host,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.uint32,
            mesh_mapper=tok_mapper,
        )

        # Position: [1, 32] uint32 padded — per-user positions in the first
        # `batch` entries. The decode RoPE embedding lookup gathers one cos/sin
        # row per user, so different users can sit at different positions.
        # int64 source for the uint32 tensor (see tokens above): avoids the int32->uint32
        # host conversion that triggers the #18536 row-major get_tile() warning.
        #
        # Inactive decode rows (vLLM pad) use position -1 so paged_update / SDPA
        # skip them (kernel treats -1 as UINT32_MAX). RoPE embedding cannot take
        # that sentinel — clamp negatives to 0 for the uint32 lookup only; the
        # int32 cache/SDPA tensor below keeps the real -1 skip markers.
        pos_i64 = pos_flat.to(torch.int64).clone()
        pos_rope = pos_i64.clone()
        pos_rope[pos_rope < 0] = 0
        pos_rope = pos_rope.reshape(1, batch)
        pos_padded = F.pad(pos_rope, (0, 32 - batch), "constant", 0) if batch < 32 else pos_rope
        pos_tt = ttnn.from_torch(
            pos_padded,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.uint32,
            mesh_mapper=lane_map(1) if lane_sharded else replicate,
        )

        # int32 positions [batch] for KV cache update + SDPA (per user).
        pos_int32_tt = ttnn.from_torch(
            pos_i64.to(torch.int32),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.int32,
            mesh_mapper=lane_map(0) if lane_sharded else replicate,
        )

        # Page table [batch, max_blocks] — one row per user.
        page_table_tt = None
        if page_table is not None:
            pt = page_table if page_table.dim() > 1 else page_table.unsqueeze(0)
            page_table_tt = ttnn.from_torch(
                pt,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                dtype=ttnn.int32,
                mesh_mapper=lane_map(0) if lane_sharded else replicate,
            )

        # PLI (E2B/E4B per-layer inputs). 31B has none. Batched PLI would need
        # per-user stacking + model-side per-user slicing — not yet wired up.
        pli_tt = None
        if self.hidden_size_per_layer_input and self.per_layer_input_weights:
            if batch != 1:
                raise NotImplementedError("Batched decode with per-layer inputs (E2B/E4B) is not yet supported")
            if self._decode_pli_on_device():
                # Host preparation precedes trace capture; upload the opt-in
                # table here so no weight allocation occurs inside capture.
                self.init_pli_device_weights()
            else:
                _, pli = self.compute_host_embeddings(int(tok_flat[0].item()))
                if pli is not None:
                    pli_tt = ttnn.from_torch(
                        pli.to(torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, mesh_mapper=replicate
                    )

        return (tokens_tt, pos_tt, pos_int32_tt, page_table_tt, pli_tt)

    def prepare_inputs_decode(self, tokens, current_pos, page_table=None):
        """Wrapper: prepare_decode_inputs_host + copy to device."""
        from models.tt_transformers.tt.common import copy_host_to_device

        if self.mesh_config is not None and getattr(self.mesh_config, "lane_sharded", False):
            self.mesh_config._g4_single_lane_prefill_owner = None  # decode: every lane's rows are real
        host_inputs = self.prepare_decode_inputs_host(tokens, current_pos, page_table)
        device_inputs = copy_host_to_device(host_inputs, mesh_device=self.mesh_device)
        self.bind_decode_trace_inputs(device_inputs)
        return device_inputs

    def bind_decode_trace_inputs(self, device_inputs):
        """Stash extra (>4) device inputs on ``self`` so
        ``ttnn_decode_forward`` can pick them up.

        ``Generator``'s decode paths only thread the first four
        elements of ``prepare_inputs_decode``'s return tuple through
        the call signature; anything beyond that — Gemma4's
        host-precomputed per-layer-input (PLI) at index 4 — has to
        reach the model via a side channel. ``Generator`` calls this
        hook in both the no-trace path (through this wrapper) and at
        trace-capture time (so traced ops bind against
        ``trace_inputs_decode[i][4]`` rather than the compile-run
        buffer); see :meth:`Generator._capture_decode_trace_text`.
        """
        if len(device_inputs) > 4:
            self._decode_pli_combined = device_inputs[4]

    def ttnn_decode_forward(
        self,
        x,
        current_pos,
        rot_mat_idxs=None,
        page_table=None,
        kv_cache=None,
        on_device_logits=False,
        pli_combined=None,
        page_tables_per_layer=None,
    ):
        """Decode forward — matches tt_transformers Generator interface.

        x is a uint32 token tensor from prepare_decode_inputs_host (ROW_MAJOR).
        Generator calls: prepare_decode_inputs_host → copy_host_to_device → ttnn_decode_forward.

        Args:
            x: [1,1,1,1] or [1,1] uint32 ROW_MAJOR device tensor (decode token id).
            current_pos: [1,32] uint32 position tensor for RoPE embedding lookup.
            rot_mat_idxs: Unused (RoPE computed internally from current_pos).
            page_table: Optional paged attention table.
            kv_cache: Optional KV cache override.
            on_device_logits: If True, return logits in on-device sampling layout.
            pli_combined: Optional [1,1,n_layers,pli_size] device tensor of host-precomputed
                per-layer inputs (E2B/E4B). Required for Gemma3n-style models in decode.
            page_tables_per_layer: Optional list of per-layer page tables. Falls back to
                ``self._active_page_tables_per_layer`` (set by the vLLM hybrid bridge,
                since ``Generator``'s decode path doesn't thread the kwarg).
        """
        # Two input conventions are accepted:
        #   * uint32/int32 token-id tensor → run embed_tokens on device. This is
        #     the batched-decode path (one device embedding op handles all B
        #     users; the host-embedding path is hardcoded single-token).
        #   * bf16 pre-computed embedding → use directly (legacy / unit tests).
        # Active batch comes from the int32 KV-position tensor (exact B). The
        # token buffer may be sampling-width padded ([1,1,1,32]) for feedback.
        active_batch = None
        if rot_mat_idxs is not None:
            active_batch = int(rot_mat_idxs.shape[-1])
        if x.dtype in (ttnn.uint32, ttnn.int32):
            x_embed = x
            if active_batch is not None and len(x.shape) == 4 and int(x.shape[-1]) > active_batch:
                x_embed = ttnn.slice(x, [0, 0, 0, 0], [1, 1, 1, active_batch])
            if len(x_embed.shape) == 4:
                # embed_tokens expects a compact [1, B] (or [B]) id tensor.
                x_embed = ttnn.reshape(x_embed, (1, int(x_embed.shape[-1])))
            input_embeds = self.embed_tokens(x_embed)
            if len(input_embeds.shape) == 3:
                input_embeds = ttnn.unsqueeze_to_4D(input_embeds)
            input_embeds = ttnn.to_layout(input_embeds, ttnn.TILE_LAYOUT)
        else:
            input_embeds = ttnn.to_layout(x, ttnn.TILE_LAYOUT)

        # RoPE: always use internal 2D caches with on-device embedding lookup
        token_index = None if self.rope_caches_2d else 0

        position_idx_cache = rot_mat_idxs  # Generator passes pos_int32 as rot_mat_idxs

        if page_tables_per_layer is None:
            page_tables_per_layer = getattr(self, "_active_page_tables_per_layer", None)
        page_tables_per_layer = self._page_tables_to_ttnn(page_tables_per_layer)

        # ``Generator``'s decode path slices ``prepare_inputs_decode``'s
        # return tuple to its first 4 elements before calling here, so
        # the PLI tensor produced by ``prepare_decode_inputs_host`` for
        # E2B/E4B per-layer inputs is dropped on the way in. Fall back
        # to the cached value the host-prep step stashed on ``self``.
        if pli_combined is None:
            pli_combined = self._decode_pli_combined

        pli_stacked = None
        if self._decode_pli_on_device():
            if x.dtype not in (ttnn.uint32, ttnn.int32):
                raise ValueError("device PLI decode requires token-id input")
            pli_stacked = self.compute_pli_device(x_embed, input_embeds)
            pli_combined = None

        logits = self(
            hidden_states=input_embeds,
            position_idx=current_pos,
            page_table=page_table,
            kv_caches=kv_cache,
            is_decode=True,
            token_index=token_index,
            position_idx_cache=position_idx_cache,
            pli_combined=ttnn.to_layout(pli_combined, ttnn.TILE_LAYOUT) if pli_combined is not None else None,
            pli_stacked=pli_stacked,
            page_tables_per_layer=page_tables_per_layer,
            # Only skip vocab all-gather when this step feeds on-device sampling.
            # Host-sample decode must gather full 262k vocab (see _apply_lm_head).
            keep_sharded_for_sampling=on_device_logits,
        )
        if pli_stacked is not None:
            pli_stacked.deallocate(True)

        if on_device_logits:
            assert self.sampling is not None, (
                "decode forward got on_device_logits=True but no on-device sampling "
                "module exists (self.sampling is None)."
            )
            # Advance device positions for the next decode step (async-safe).
            # Mirror tt_transformers Transformer._increment_decode_positions_device.
            # ``rot_mat_idxs`` is Gemma4's int32 cache/SDPA position buffer (vLLM
            # pads inactive decode rows with -1). Without skip_negative, those
            # rows leave the skip sentinel (-1→0→1…) and paged_update can touch
            # KV. Page-table pad is 0 (null block); skip is the position sentinel.
            if not self._tt_vllm_always_refresh_decode_trace_inputs:
                if current_pos is not None:
                    ttnn.plus_one(current_pos, skip_negative_entries=True)
                if rot_mat_idxs is not None:
                    ttnn.plus_one(rot_mat_idxs, skip_negative_entries=True)
            batch_dim = logits.shape[2]
            if batch_dim < 32:
                logits = ttnn.pad(logits, padding=[(0, 0), (0, 0), (0, 32 - batch_dim), (0, 0)], value=0.0)
            return logits

        return logits, None

    def process_output_decode(self, tt_out, B, S=1, is_tokens=False, is_log_probs=False):
        """Read decode logits or sampled tokens to host.

        Under TP, decode logits are already all-gathered across devices
        inside the model forward, so a single device tensor contains the
        full vocab.
        """
        lane_sharded = self._lane_sharded

        def _lane_shards():
            # Under lanes ``B`` is the global slot space; each lane's first chip
            # holds that lane's rows and they are reassembled in lane order.
            shards = ttnn.get_device_tensors(tt_out)
            return [ttnn.to_torch(shards[d]) for d in self.lane_device_indices()]

        if is_tokens or is_log_probs:
            if lane_sharded:
                # Each column's sample row is padded to the feedback width; keep only its lane_slots real
                # entries so the concat does not hand later lanes the first lane's padding.
                _ls = self._lane_slots
                torch_out = torch.cat([t.reshape(-1)[:_ls] for t in _lane_shards()], dim=0)
            elif self.mesh_config is not None and self.mesh_config.tp > 1:
                torch_out = ttnn.to_torch(_first_shard(tt_out)).reshape(-1)
            else:
                torch_out = ttnn.to_torch(tt_out).reshape(-1)
            return torch_out[:B]

        if lane_sharded:
            _ls = self._lane_slots
            torch_out = torch.cat([t[:, :, :_ls, :] for t in _lane_shards()], dim=2)
        elif self.mesh_config is not None and self.mesh_config.tp > 1:
            torch_out = ttnn.to_torch(_first_shard(tt_out))
        else:
            torch_out = ttnn.to_torch(tt_out)
        return _decode_logits_rows(torch_out[:, :, :B, : self.vocab_size], B, S)


def _first_shard(tt_out):
    """Shard 0 of a mesh tensor; a one-shard host tensor (the GEMMA4_TOKEN_READ_SHARD0 readback) as it is."""
    try:
        return ttnn.get_device_tensors(tt_out)[0]
    except Exception:  # noqa: BLE001 - a single-shard host tensor
        return tt_out


def _decode_logits_rows(logits, B, S=1):
    """``[1, 1, rows, vocab]`` host logits as ``[B, S, vocab]``.

    Pads when nearest-bucket decode ran fewer rows than ``B``; ``view`` would fold the vocab axis into rows."""
    rows = int(logits.shape[-2])
    if rows < B:
        logits = torch.nn.functional.pad(logits, (0, 0, 0, B - rows))
    return logits.reshape(B, S, -1)


def _apply_gemma4_single_untilize_override(tt_sampling) -> None:
    """Keep Gemma4's wide-vocab argmax on the single-untilize path (Blackhole).

    Upstream ``TTSampling`` (#53167) untilizes wide logit rows in
    ``TOPK_MAX_WIDTH`` (64Ki) chunks and rebuilds the row with
    ``ttnn.concat(..., dim=3)``. The chunking avoids a wide-row untilize clash,
    but the concat re-materializes the same full-width row, and for Gemma4's
    262144 vocab that needs a ~4MB circular-buffer page against Blackhole's
    ~1.43MB per-core L1::

        TT_FATAL: ttnn.concat: required CB page size (4194304 B)
                  exceeds per-core L1 capacity (1461376 B)

    That aborts on-device sampling at init, forcing the host path (a full
    262144-vocab logits readback every decode step) and costing ~36% decode
    throughput (12B/P150x8 batch-32: 32.5 -> 19.2 tok/s/user).

    ``_untilize_chunk_count`` is a ``@staticmethod`` invoked as
    ``self._untilize_chunk_count(...)``, so an instance attribute shadows it.
    Scoping the override to Gemma4's own ``TTSampling`` instance leaves the
    shared ``models/common/sampling/tt_sampling.py`` untouched for every other
    model.

    Measured good on Blackhole (12B P150x8, batch-1 and batch-32, coherent
    output) and now on Wormhole too: on a real WH T3K the upstream chunk+concat
    path *hard-fails* rather than degrading, because Gemma4's 262144-vocab row
    needs the same ~4MB CB page against WH's ~1.33MB per-core L1::

        TT_FATAL: ttnn.concat: required CB page size (4194304 B)
                  exceeds per-core L1 capacity (1393472 B)

    That aborts prefill warmup, so text_demo_v2 batch-1 / batch-8 / batch-32 all
    fail outright on WH. With the single-untilize override the same three cases
    pass with coherent per-user output at 24.9 / 20.5 / 16.2 tok/s (12B, T3K), so
    the wide-row clash the chunking guards against does not reproduce here.
    Enabled on both arches; override with ``GEMMA4_SAMPLING_SINGLE_UNTILIZE``
    (1 = force on, 0 = force off) to fall back to upstream chunking.
    """
    env = os.environ.get("GEMMA4_SAMPLING_SINGLE_UNTILIZE")
    if env is not None:
        enable = env.lower() in ("1", "true", "yes")
    else:
        enable = True
    if not enable or tt_sampling is None:
        return
    if not hasattr(type(tt_sampling), "_untilize_chunk_count"):
        # Upstream dropped/renamed the hook - leave stock behaviour alone.
        return
    # Plain function, not staticmethod(): instance attributes bypass the
    # descriptor protocol, so this is called unbound as f(width). Wrapping in
    # staticmethod() only works on py>=3.10 where those objects became directly
    # callable; this form has no version dependency.
    tt_sampling._untilize_chunk_count = lambda width: 1
    logger.info("Gemma4 sampling: single-untilize argmax path (avoids wide-row ttnn.concat L1 overflow)")
