# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Gemma4 Attention module.

Uses HF-style ttnn.experimental.rotary_embedding — no Meta-format weight conversion,
no transformation matrices. Cos/sin caches are passed directly.

Supports two layer types:
- sliding_attention: head_dim=256, 8 KV heads, separate K/V, full RoPE, window=1024
- full_attention: head_dim=512, 2 KV heads, K=V tying, partial RoPE (0.25), full context
"""

import os

from loguru import logger

import ttnn
from models.demos.gemma4.config import MeshConfig, Mode

from .weights import AttentionWeights, load_attention_weights
from .kv_cache import init_kv_cache
from .decode import decode_forward, packed_decode_forward
from .prefill import flush_deferred_bounded_fills, prefill_forward

# Named sentinel for optional per-request arguments (clearer than a bare `...`).
_UNSET = object()


#: Ring headroom, in 64-token blocks, added on top of the sliding window.
#: 0 (default) keeps the historical exact-window ring.
SPEC_RING_HEADROOM_ENV = "GEMMA4_SPEC_RING_HEADROOM_BLOCKS"
_RING_HEADROOM_BLOCK = 64


def bounded_ring_modulo(sliding_window):
    """Ring size for a bounded sliding layer: the window plus optional headroom.

    A ring of EXACTLY ``sliding_window`` slots is correct for plain decode (slot
    p%W holds exactly the window), but it breaks SPECULATIVE decode: verify
    writes candidates at p+1..p+K, and slot (p+j)%W currently holds position
    p+j-W, which for j>=1 is still inside the live window [p-W+1, p]. Every
    draft therefore evicts an in-window token, accepted or rejected. Measured at
    32k: K=1 stays token-correct, K=5 corrupts from the first token.

    Extra blocks push those speculative slots outside the window; SDPA still
    masks to the true ``sliding_window``, so decode semantics are unchanged.
    Opt-in (the spec path sets it) because it costs one block per user per
    sliding layer.
    """
    if sliding_window is None:
        return None
    try:
        extra = int(os.environ.get(SPEC_RING_HEADROOM_ENV, "0"))
    except ValueError:
        extra = 0
    ring = int(sliding_window) + max(0, extra) * _RING_HEADROOM_BLOCK
    # The ring must stay a power of two. Chunk starts have to be multiples of the
    # ring (paged_fill_cache writes row r to slot r % ring, with no start offset)
    # AND of SDPA's q_chunk_size, which TT_FATALs otherwise. An odd factor makes
    # those two nearly unsatisfiable (a 1088 ring aligns only every 8704 tokens).
    if ring & (ring - 1):
        raise ValueError(
            f"bounded sliding ring must be a power of two, got {ring} "
            f"(sliding_window={sliding_window}, {SPEC_RING_HEADROOM_ENV}={extra} blocks). "
            f"Pick headroom that doubles the window, e.g. {int(sliding_window) // _RING_HEADROOM_BLOCK} blocks."
        )
    return ring


def _stashed_tail_end(chunk_start_idx, valid_seq_len, seq_len):
    """Absolute position one past the last row of the sliding tail a prefill call stashes.

    The tail is the last rows of ``min(seq_len, valid_seq_len)`` K/V rows of a
    chunk starting at ``chunk_start_idx``. None when the offset is a device tensor
    (traced) or the valid length is per slot (batched).
    """
    if isinstance(chunk_start_idx, ttnn.Tensor) or isinstance(valid_seq_len, (list, tuple, ttnn.Tensor)):
        return None
    rows = int(seq_len) if valid_seq_len is None else min(int(seq_len), int(valid_seq_len))
    return int(chunk_start_idx or 0) + rows


class Gemma4AttentionConfig:
    """Configuration for a single attention layer, derived from HF config + layer type."""

    def __init__(self, hf_config, layer_idx):
        self.layer_type = hf_config.layer_types[layer_idx]
        self.hidden_size = hf_config.hidden_size
        self.num_attention_heads = hf_config.num_attention_heads
        self.rms_norm_eps = hf_config.rms_norm_eps
        # Propagated for weight-load policy (e.g. skip DRAM-shard on MoE for PCC).
        self.enable_moe_block = bool(getattr(hf_config, "enable_moe_block", False))

        self.is_sliding = self.layer_type == "sliding_attention"
        self.use_kv_tying = getattr(hf_config, "attention_k_eq_v", False) and not self.is_sliding

        if self.is_sliding:
            self.num_key_value_heads = hf_config.num_key_value_heads
            self.head_dim = hf_config.head_dim
            self.sliding_window = hf_config.sliding_window
            self.rope_theta = hf_config.rope_theta
            self.partial_rotary_factor = 1.0
        else:
            # Global KV heads: use num_global_key_value_heads if set, else fall back to sliding
            global_kv = getattr(hf_config, "num_global_key_value_heads", None)
            self.num_key_value_heads = global_kv if global_kv else hf_config.num_key_value_heads
            self.head_dim = getattr(hf_config, "global_head_dim", hf_config.head_dim)
            self.sliding_window = None
            self.rope_theta = hf_config.global_rope_theta
            self.partial_rotary_factor = hf_config.partial_rotary_factor

        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads

        # When set (only on sliding-window layers wired with bounded allocations),
        # the three paged ops (paged_fill_cache / paged_update_cache /
        # paged_scaled_dot_product_attention_decode) wrap the absolute position
        # into a circular buffer of this many tokens before the page_table lookup.
        # Mirrors vLLM's SlidingWindowSpec: physical cache holds only
        # cache_position_modulo / block_size blocks per sequence; the per-layer
        # page_table is zero-padded out to max_model_len / block_size.
        self.cache_position_modulo = None


class Gemma4Attention:
    def __init__(
        self,
        mesh_device,
        config,
        state_dict,
        ccl_manager,
        mesh_config,
        program_config,
        layer_idx,
        tensor_cache_path=None,
        create_kv_cache=False,
        max_batch_size=1,
        max_seq_len=131072,
        weight_dtype=ttnn.bfloat16,
        bounded_sliding_kv_cache: bool = False,
        # Legacy parameter — ignored (no longer needed with HF-style RoPE)
        transformation_mats=None,
        # False: no GEMMA4_SDPA_PAIR_SPLIT pair weights for this layer whatever the knob (load_attention_weights)
        sdpa_pair_split: bool = True,
    ):
        self.mesh_device = mesh_device
        self.config = config
        self.ccl_manager = ccl_manager
        self.mesh_config = mesh_config
        self.layer_idx = layer_idx

        # vLLM-style hybrid kv_cache_groups: SlidingWindowSpec layers allocate only
        # sliding_window/block_size blocks per sequence and pass cache_position_modulo
        # to the three paged ops, which wrap absolute positions into the bounded slots.
        # Full-attention layers leave cache_position_modulo unset and take the legacy
        # unbounded path. Setting the field here is harmless when paged mode is off:
        # the call sites only read it inside their ``if page_table is not None`` branch.
        self.bounded_sliding_kv_cache = (
            bounded_sliding_kv_cache and config.is_sliding and config.sliding_window is not None
        )
        if self.bounded_sliding_kv_cache:
            config.cache_position_modulo = bounded_ring_modulo(config.sliding_window)

        self.weights = load_attention_weights(
            mesh_device=mesh_device,
            config=config,
            state_dict=state_dict,
            mesh_config=mesh_config,
            tensor_cache_path=tensor_cache_path,
            weight_dtype=weight_dtype,
            allow_pair_split=sdpa_pair_split,
        )

        if create_kv_cache:
            self.kv_cache = init_kv_cache(
                mesh_device=mesh_device,
                config=config,
                max_batch_size=max_batch_size,
                max_seq_len=max_seq_len,
                tensor_cache_path=tensor_cache_path,
                mesh_config=mesh_config,
            )
        else:
            self.kv_cache = None

        # Persistent hot-block staging for the packed-verify loop-free KV write.
        # Allocated lazily by the spec-decode driver (see tt/spec_decode.py);
        # None means packed_decode_forward falls back to the per-position loop.
        self.kv_staging = None

        # The split-independent decode SDPA's persistent fp32 scratch (GEMMA4_SDPA_DECODE_SPLITFREE,
        # custom_ops/sdpa_decode_splitfree): ONE per model, attached with the KV caches before any trace capture
        # (Gemma4Model.attach_sdpa_splitfree_scratch: the model's own paged caches, or the vLLM generator's once
        # the plugin has allocated them); None keeps the stock op.
        self.sdpa_scratch = None

        # Trace-safe cross-chunk sliding-tail pool. The stash's runtime-allocated
        # clones can land on a live prefill trace's baked scratch, and an
        # INTERLEAVED request's trace replay then clobbers them (#30187 class —
        # proven by put/get checksums: fluent nondeterministic corruption of the
        # victim's continuation at conc>=2 with 1024-bucket remnants). Boot-time
        # allocation reserves addresses no later capture can alias; tails are
        # ttnn.copy'd in at stash time and cloned out (transient, same-call) at
        # consume time.
        # GEMMA4_TAIL_POOL_SLOTS bounds concurrent chunked-prefill requests per
        # sliding layer (evict-oldest beyond it, spilling to the legacy stash).
        # The pool is boot-DRAM-resident on every sliding layer; 0 disables it
        # and falls back to the legacy runtime stash, which is NOT trace-safe
        # under interleaved replay (the G8 clobber) — use only for bring-up.
        self._tail_pool = None
        self._tail_pool_map = {}
        tp = max(1, int(getattr(mesh_config, "tp", 1)))
        nkv_local = 1 if self.weights.kv_replicated else max(1, config.num_key_value_heads // tp)
        _pool_env = os.environ.get("GEMMA4_TAIL_POOL_SLOTS")
        if _pool_env is not None:
            _pool_slots = max(0, int(_pool_env))
        else:
            # Footprint-aware default: the per-chip tail shard grows as
            # kv_heads/tp, so a flat 8 slots costs 31B/tp=4 (QB2) ~1.6 GB/chip
            # — enough to exhaust that cell's serving DRAM margin (vLLM CI OOM
            # at the first conc32 burst with 33.6/33.7 GB allocated) — and OOMs
            # 31B/tp=8 boot on 12 GB/chip WH. Budget a per-layer pool size by
            # DRAM class and derive slots from the K+V bf16 tail footprint:
            # BH: 12B/tp>=4 and 31B/tp=8 -> 8, 31B/tp=4 -> 4, 12B/tp=1 -> 2;
            # WH: 12B/T3K -> 8, 31B/T3K -> 4 (all previously validated points).
            from models.common.utility_functions import is_blackhole

            per_slot_layer_bytes = 2 * nkv_local * int(config.sliding_window or 0) * int(config.head_dim) * 2
            per_layer_budget = (16 if is_blackhole() else 8) * 1024 * 1024
            _pool_slots = int(min(8, max(2, per_layer_budget // max(1, per_slot_layer_bytes))))
        if config.is_sliding and config.sliding_window and layer_idx == 0:
            if _pool_slots == 0:
                logger.warning(
                    "GEMMA4_TAIL_POOL_SLOTS=0: cross-chunk sliding tails use the "
                    "runtime clone stash, which is NOT trace-safe under interleaved "
                    "replay (#30187 class) — bring-up only, do not serve with this."
                )
            else:
                logger.info(
                    f"gemma4 sliding-tail pool: {_pool_slots} slots/layer "
                    f"({'env' if _pool_env is not None else 'footprint default'}, "
                    f"nkv_local={nkv_local}, tp={tp})"
                )
        if config.is_sliding and config.sliding_window and _pool_slots:
            shape = [1, nkv_local, int(config.sliding_window), int(config.head_dim)]
            self._tail_pool = [
                (
                    ttnn.zeros(
                        shape,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=mesh_device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    ),
                    ttnn.zeros(
                        shape,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=mesh_device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    ),
                )
                for _ in range(_pool_slots)
            ]

    def __call__(
        self,
        hidden_states,
        rope_mats=None,
        position_idx=None,
        page_table=None,
        kv_cache=None,
        is_decode=True,
        token_index=None,
        shared_kv=None,
        keep_kv=False,
        is_kv_shared=False,
        position_idx_cache=None,
        batch_size=1,
        user_id=0,
        valid_seq_len=None,
        sequential_kv_write=False,
        rope_presliced=False,
        rope_prepared=None,
        packed=None,
        chunk_start_idx=None,
        chunk_page_table=None,
        mm_attn_mask=None,
        traced_short_bucket=False,
        continuation=None,
        kv_write_table=None,
    ):
        """
        Attention forward pass — dispatches to on-device decode or prefill.

        Args:
            hidden_states: [1, 1, seq_len, hidden_size] on device
            rope_mats: (cos_cache, sin_cache) TT tensors, shape [1, 1, max_seq_len, head_dim]
            position_idx: position tensor for KV cache update (decode only)
            page_table: paged attention page table
            kv_cache: [k_cache, v_cache] or None
            is_decode: True for decode mode
            token_index: int position for decode RoPE slicing (decode only)
            shared_kv: optional (tt_k, tt_v) from source layer for KV sharing (prefill only)
            keep_kv: if True, keep K/V alive for sharing with later layers (prefill only)
            is_kv_shared: if True, this layer shares KV from source (skip K/V proj + cache update)
            packed: optional packed-verify dict (decode only) — keys packed_p,
                position_idx, kv_write_idxs, attn_mask, rope_packed, embed_idx,
                hot_pt, kv_modulo, multipos, prefix_lse; routes to packed_decode_forward (P positions, one pass)
        """
        cache = kv_cache or self.kv_cache
        cos_cache, sin_cache = rope_mats

        # Do NOT release the sliding prefill tail on decode. Under vLLM
        # ``async_scheduling``, another request's decode can interleave between
        # APC continuation prefills of a different request; wiping the single
        # per-layer stash here drops ``sliding_tail_in`` for ``chunk_start>0``
        # (shield QB2: ``chunk_start=384 without sliding_tail_in``). Tails are
        # released when a new prefill starts at ``chunk_start_idx==0`` (below)
        # or when the generator explicitly clears them around trace capture.

        if is_decode and packed is not None:
            return packed_decode_forward(
                hidden_states=hidden_states,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                weights=self.weights,
                kv_cache=cache,
                config=self.config,
                mesh_config=self.mesh_config,
                mesh_device=self.mesh_device,
                position_idx=packed["position_idx"],
                kv_write_idxs=packed.get("kv_write_idxs"),
                attn_mask=packed["attn_mask"],
                packed_p=packed["packed_p"],
                page_table=page_table,
                ccl_manager=self.ccl_manager,
                is_kv_shared=is_kv_shared,
                rope_packed=packed.get("rope_packed"),
                kv_staging=self.kv_staging,
                embed_idx=packed.get("embed_idx"),
                hot_pt=packed.get("hot_pt"),
                kv_modulo=packed.get("kv_modulo"),
                multipos=packed.get("multipos"),
                prefix_lse=packed.get("prefix_lse"),
                kv_write_table=kv_write_table,
            )

        if is_decode:
            return decode_forward(
                hidden_states=hidden_states,
                sdpa_scratch=self.sdpa_scratch,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                weights=self.weights,
                kv_cache=cache,
                config=self.config,
                mesh_config=self.mesh_config,
                mesh_device=self.mesh_device,
                position_idx=position_idx,
                token_index=token_index,
                page_table=page_table,
                ccl_manager=self.ccl_manager,
                is_kv_shared=is_kv_shared,
                position_idx_cache=position_idx_cache,
                sequential_kv_write=sequential_kv_write,
                rope_presliced=rope_presliced,
                rope_prepared=rope_prepared,
                kv_write_table=kv_write_table,
            )
        else:
            # Sliding-window layers under generator-level chunked prefill carry a
            # rolling K/V window tail across chunks (stored on this per-layer
            # instance). Reset it at the start of a prefill (single-chunk, or the
            # first generator chunk with chunk_start_idx==0). Traced multi-chunk
            # passes a device tensor offset — the generator resets tails before
            # the first chunk; do not int()-cast the tensor here.
            # Cross-chunk sliding tails are PER REQUEST: under vLLM, chunks of
            # different requests interleave through this layer in scheduler
            # order (and rows are re-ordered between rounds — plugin PR #68's
            # "mutable live-batch indexing" lesson), so a single per-layer slot
            # hands one request's window tail to another request's continuation
            # (fluent nondeterministic corruption of the victim's final chunk,
            # measured at conc3/9k). Key the stash by the request's stable
            # identity — its first global block id — set by the generator via
            # ``config._g4_active_req_key``; None (demo / non-vLLM paths) keys a
            # single legacy slot.
            _req_key = getattr(self.config, "_g4_active_req_key", None)
            if isinstance(chunk_start_idx, ttnn.Tensor):
                pass
            elif chunk_start_idx is None or int(chunk_start_idx) == 0:
                # First chunk of THIS request: drop only this request's stale
                # tail — releasing the shared slot here wiped tails other
                # requests still needed (second victim mode of the same bug).
                self._release_sliding_prefill_tail(req_key=_req_key)
            tail_ends = getattr(self, "_sliding_tail_ends", None)
            if tail_ends is None:
                tail_ends = {}
                self._sliding_tail_ends = tail_ends
            tt_out, kept_kv, sliding_tail_out = prefill_forward(
                hidden_states=hidden_states,
                cos_cache=cos_cache,
                sin_cache=sin_cache,
                weights=self.weights,
                kv_cache=cache,
                config=self.config,
                mesh_config=self.mesh_config,
                mesh_device=self.mesh_device,
                page_table=page_table,
                ccl_manager=self.ccl_manager,
                shared_kv=shared_kv,
                keep_kv=keep_kv,
                batch_size=batch_size,
                user_id=user_id,
                valid_seq_len=valid_seq_len,
                chunk_start_idx=chunk_start_idx,
                chunk_page_table=chunk_page_table,
                sliding_tail_in=self._get_sliding_tail(_req_key),
                sliding_tail_end=tail_ends.get(_req_key),
                mm_attn_mask=mm_attn_mask,
                traced_short_bucket=traced_short_bucket,
                continuation=continuation,
                kv_write_table=kv_write_table,
            )
            # prefill_forward consumed (deallocated) the incoming tail; stash the
            # new one for the next chunk under this request's key.
            self._put_sliding_tail(_req_key, sliding_tail_out)
            tail_ends.pop(_req_key, None)
            if sliding_tail_out is not None:
                end = _stashed_tail_end(chunk_start_idx, valid_seq_len, hidden_states.shape[-2])
                if end is not None:
                    tail_ends[_req_key] = end
                while len(tail_ends) > self._SLIDING_TAIL_MAX_KEYS:
                    tail_ends.pop(next(iter(tail_ends)))
            self._last_kv = kept_kv
            return tt_out

    # ── per-request sliding-tail stash ─────────────────────────────────────
    _SLIDING_TAIL_MAX_KEYS = 33  # max concurrent requests (32) + legacy None slot

    def _get_sliding_tail(self, req_key):
        # Pool path: clone out of the boot-allocated (trace-safe) slot. The
        # transient clones are consumed within this same forward call, before
        # any other request's replay can run.
        pool_map = getattr(self, "_tail_pool_map", None) or {}
        slot = pool_map.get(req_key) if req_key else None
        if slot is not None and self._tail_pool is not None:
            kb, vb = self._tail_pool[slot]
            return (
                ttnn.clone(kb, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                ttnn.clone(vb, memory_config=ttnn.DRAM_MEMORY_CONFIG),
            )
        tails = getattr(self, "_sliding_tails_by_key", None)
        if tails is None:
            return None
        entry = tails.get(req_key)
        if entry is not None:
            tails[req_key] = None  # consumed by prefill_forward (it deallocates)
        return entry

    def _put_sliding_tail(self, req_key, tail):
        if tail is None:
            return
        pool = self._tail_pool
        # Pool only for real runtime requests (truthy key): warmup/traced paths
        # must keep the legacy stash — a ttnn.copy during capture TT_FATALs
        # ("Cannot load new binaries during trace capture").
        if pool is not None and req_key:
            k, v = tail
            hist = int(self.config.sliding_window)
            if int(k.shape[-2]) != hist:
                from .prefill import _left_pad_kv_to_hist

                k, v = _left_pad_kv_to_hist(k, v, hist, self.config.head_dim, deallocate_inputs=True)
            kb_shape = list(pool[0][0].shape)
            if list(k.shape) == kb_shape and list(v.shape) == kb_shape:
                pool_map = self._tail_pool_map
                slot = pool_map.pop(req_key, None)
                if slot is None:
                    used = set(pool_map.values())
                    free = [i for i in range(len(pool)) if i not in used]
                    if free:
                        slot = free[0]
                    else:
                        # Evict oldest — but spill its tail into the legacy
                        # stash first: dropping it would make the evicted
                        # request's next chunk attend without its previous
                        # window (silently wrong). The spilled clone carries
                        # the G8 trace-clobber risk only for that request,
                        # only while chunked concurrency exceeds the pool.
                        oldest_key = next(iter(pool_map))
                        slot = pool_map.pop(oldest_key)
                        okb, ovb = pool[slot]
                        spill = (
                            ttnn.clone(okb, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                            ttnn.clone(ovb, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                        )
                        tails = getattr(self, "_sliding_tails_by_key", None)
                        if tails is None:
                            tails = {}
                            self._sliding_tails_by_key = tails
                        self._dealloc_tail(tails.pop(oldest_key, None))
                        tails[oldest_key] = spill
                pool_map[req_key] = slot
                kb, vb = pool[slot]
                ttnn.copy(k, kb)
                ttnn.copy(v, vb)
                for t in (k, v):
                    try:
                        t.deallocate(True)
                    except Exception:
                        pass
                return
            tail = (k, v)  # shape mismatch — fall back to the clone stash
        tails = getattr(self, "_sliding_tails_by_key", None)
        if tails is None:
            tails = {}
            self._sliding_tails_by_key = tails
        old = tails.pop(req_key, None)
        self._dealloc_tail(old)
        tails[req_key] = tail
        while len(tails) > self._SLIDING_TAIL_MAX_KEYS:
            evict_key = next(iter(tails))
            self._dealloc_tail(tails.pop(evict_key))

    def _dealloc_tail(self, tail):
        if not tail:
            return
        persistent = getattr(self.config, "sliding_prefill_tail_persistent", None)
        if persistent is not None and len(tail) == 2 and len(persistent) == 2 and tail[0] is persistent[0]:
            return  # persistent ring buffers are owned by the traced path
        for t in tail:
            try:
                t.deallocate(True)
            except Exception:
                pass

    def _release_sliding_prefill_tail(self, *, clear_persistent: bool = False, req_key=_UNSET, all_keys: bool = False):
        """Drop cross-chunk sliding tails.

        Default (``req_key`` given): drop only that request's tail — the shared
        single-slot release wiped tails other in-flight requests still needed.
        ``all_keys`` / no ``req_key``: drop every stashed tail (generator-level
        clears around trace capture). Traced multi-chunk binds persistent K/V
        ring buffers into the captured graph. Soft release keeps those buffers
        so runtime replay can ``ttnn.copy`` into the same addresses. Hard clear
        (``clear_persistent``) is only for sp0 compile↔capture: both passes must
        take the first-alloc path — leaving persistent set makes capture hit
        ``ttnn.copy`` without that program in cache (TT_FATAL
        !is_capturing_trace, WH-T3K nightly).
        """
        tails = getattr(self, "_sliding_tails_by_key", None) or {}
        pool_map = getattr(self, "_tail_pool_map", None)
        tail_ends = getattr(self, "_sliding_tail_ends", None) or {}
        if req_key is not _UNSET and not all_keys and not clear_persistent:
            tail_ends.pop(req_key, None)  # an evicted owner's next chunk can reuse this key
            self._dealloc_tail(tails.pop(req_key, None))
            if pool_map is not None:
                pool_map.pop(req_key, None)  # pool buffers persist (boot-owned)
            return
        tail_ends.clear()
        persistent = getattr(self.config, "sliding_prefill_tail_persistent", None)
        if clear_persistent:
            seen: set[int] = set()
            groups = list(tails.values()) + ([persistent] if persistent is not None else [])
            for group in groups:
                if group is None:
                    continue
                for t in group:
                    tid = id(t)
                    if tid in seen:
                        continue
                    seen.add(tid)
                    try:
                        t.deallocate(True)
                    except Exception:
                        pass
            tails.clear()
            if pool_map is not None:
                pool_map.clear()  # pool buffers persist (boot-owned); mappings must not
            self.config.sliding_prefill_tail_persistent = None
            return
        for key in list(tails.keys()):
            self._dealloc_tail(tails.pop(key))
        if pool_map is not None:
            pool_map.clear()  # pool buffers persist (boot-owned)
