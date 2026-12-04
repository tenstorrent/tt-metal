# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compressed Sparse Attention (V4-Flash even layers 2..42) in ttnn -- path B (dense mask) and path A (sparse_sdpa).

``TtCSACompressor`` (two-series rate-4 compressor, W = 512 for the attention entries and W = 128 for the lightning
indexer's keys) follows ``tt/v4/attention/csa_math.py`` exactly: kv/gate are SP-all-gathered so every chip computes
every entry of the chunk (replicated, no cross-shard window dependency), the 8-slot softmax is done as exp with one
per-channel constant + constant 0/1 window-sum / shift matmuls, window 0 takes the previous chunk's last-window Ca
rows from the state. ``TtCSAIndexer`` scores every (query, entry) pair per head (``relu(q_h . k) * w_h``, TP over
heads, all-reduce), applies the causal cut, and turns the top-512 into an additive 0/-inf selection mask by
THRESHOLD (k-th largest score per row), so no scatter is needed. ``TtCSA`` is ``TtHCA`` with that compressor, the
indexer's mask folded into the compressed columns of the persistent mask, and tile-aligned entry writes (1280
entries per 5120-token chunk -- no tail tile).

Path B (the default, and chunk 0 on the eager path): TtHCA's dense SDPA over ``[carry | chunk | entries(cap) | pad]``
with sinks -- correct at any length, ~4x HCA's cost at 64k. Path A (``PREFILL_CSA_SPARSE=1``, DS4F-0252/0255;
``_attention_sparse`` / ``_sparse_core``): once every query sees a full window and >= top-k entries, ``sparse_sdpa``
with the sink over ``[128 window rows | top-k entries]`` per query, gathered from a persistent row-major slab, from the
indexer's top-k INDICES. Path A2 is its fused indexer scorer (``PREFILL_CSA_FUSED_INDEXER``, default on); path A3 runs
it as trace islands (``traceable`` / ``forward_pre`` / ``glue_chunk`` / ``forward_attn`` / ``epilogue_chunk``, with
DS4F-0300's capacity buckets and a chunk-0 island whose index rows are sentinel-packed).
"""

from __future__ import annotations

import os

import torch

import ttnn


def _jw_prope_ok(t):
    import os as _os

    return (
        _os.environ.get("V41_PARTIAL_ROPE", "0") == "1"
        and t.dtype == ttnn.bfloat16
        and t.layout == ttnn.TILE_LAYOUT
        and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )

_RAGGED_FULL_CUT = (
    os.environ.get("PREFILL_RAGGED_FULL_CUT", "1") == "1"
)  # DS4F-0300: full-width cut on a ragged chunk (default on: bit-exact, v3)
_TRACED_CHUNK0 = (
    os.environ.get("PREFILL_TRACED_CHUNK0", "1") == "1"
)  # DS4F-0300: chunk 0 on a captured A2 island (default on)
# DS4F-0300 capacity buckets: extra A2 islands per CSA layer whose static scorer + top-k cover only the first kv_b key-cache
# columns (kv_b on a ladder below the full capacity); a chunk replays the smallest bucket that holds its live entries + the
# scorer's sp*S_l phantom columns. Exact: the columns past kv_b are -inf in the score mask for that chunk.
_CAP_BUCKETS = os.environ.get("PREFILL_CSA_CAP_BUCKETS", "1") == "1"
_BUCKET_STEP = int(os.environ.get("PREFILL_CSA_BUCKET_STEP", "32768"))  # ladder step, key-cache columns (= CSA entries)
from models.demos.deepseek_v3_d_p.tt.mla.heavily_compressed_attention import (
    SharedScalar,
    TtHCA,
    TtHCACompressor,
    TtHCAState,
    _rope_table_tokens,
    _TtHCABase,
)
from models.demos.deepseek_v3_d_p.tt.v4.attention import csa_math as C

__all__ = ["TtCSACompressor", "TtCSAIndexer", "TtCSA", "TtCSAState"]


class TtCSAState(TtHCAState):
    """TtHCAState plus the indexer key cache and the two compressors' overlap priors (last 32 real Ca rows of the
    previous chunk: kv and biased gate, fp32)."""

    def __init__(self, *, compressed_kv, index_k, sliding_carry, prior_c, prior_i, max_seq_len):
        super().__init__(compressed_kv=compressed_kv, sliding_carry=sliding_carry, tail=None, max_seq_len=max_seq_len)
        self.index_k = index_k
        self.slab_rm = None  # path A v2: persistent RM slab [1,1,128 + chunk + capacity, 512] (ND-sharded bf16), lazy
        self.score_mask = (
            None  # traced path A3: persistent [1,1,S_l,cap] bf16 TILE additive mask (-inf beyond the live entries)
        )
        self.mask_zeroed_upto = (
            0  # entry columns [0, this) of score_mask are 0 (fully visible); the rest carry cut / -inf
        )
        self.prior_c = prior_c  # (kv_a_last32 [1,1,32,512], gate_a_last32 [1,1,32,512])
        self.prior_i = prior_i  # (kv_a_last32 [1,1,32,128], gate_a_last32 [1,1,32,128])


class TtCSACompressor(TtHCACompressor):
    """Two-series compressor at width W (= ``head_dim`` argument): ``kv_proj``/``gate_proj`` are ``[2W, hidden]``,
    ``position_bias`` ``[rate, 2W]``. ``forward`` returns entries for the WHOLE chunk on every chip."""

    _SHARED_POOL_CONSTS: dict = {}  # (device, chunk, rate) -> the read-only pooling matrices (all but BIAS), DS4F-0300

    def __init__(self, device, *, position_bias, **kwargs):
        # the base class reshapes position_bias to [rate, head_dim]; ours is [rate, 2*head_dim] -- upload it below
        rate, two_w = position_bias.shape
        super().__init__(device, position_bias=torch.zeros(rate, two_w // 2), **kwargs)
        assert two_w == 2 * self.head_dim, (tuple(position_bias.shape), self.head_dim)
        self._bias_host = position_bias.detach().float()
        self.position_bias = None
        self.fp32 = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self._pool_consts = None

    @classmethod
    def from_reference(cls, device, reference, config, *, head_dim=None, **kwargs) -> "TtCSACompressor":
        """``reference`` is a DeepseekV4CSACompressor (W = head_dim) or a DeepseekV4Indexer (W = index_head_dim)."""
        return cls(
            device,
            kv_proj_weight=reference.kv_proj.weight,
            gate_proj_weight=reference.gate_proj.weight,
            position_bias=reference.position_bias,
            kv_norm_weight=reference.kv_norm.weight,
            head_dim=int(head_dim if head_dim is not None else reference.head_dim),
            compress_rate=config.compress_rates["compressed_sparse_attention"],
            rope_head_dim=config.qk_rope_head_dim,
            rotary_emb=reference.rotary_emb,
            rms_norm_eps=config.rms_norm_eps,
            **kwargs,
        )

    def _f32(self, x: torch.Tensor):
        return self._from_torch(x.float().contiguous(), dtype=ttnn.float32)

    def alloc_tables(self, max_seq_len: int, chunk_tokens: int, mask_width: int):
        super().alloc_tables(max_seq_len, chunk_tokens, mask_width)
        S, rate, W = int(chunk_tokens), self.compress_rate, self.head_dim
        n = S // rate
        # every chip holds every entry of the chunk: a replicated entry-rope index (base pushed per chunk)
        self._entry_index_full = (
            self._from_torch(
                torch.arange(n, dtype=torch.int32).view(1, n), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            ),
            self._scalar_buffer(ttnn.uint32, shape=(1, 1), layout=ttnn.ROW_MAJOR_LAYOUT),
        )
        T = S // C.TILE  # tiles of rows in the chunk; a rate-4 group never crosses a tile

        def tiled(mat, batch):  # one [32, 32] 0/1 matrix per tile, batched for ttnn.matmul over [1, batch, 32, W]
            return self._f32(mat.expand(batch, C.TILE, C.TILE).contiguous().view(1, batch, C.TILE, C.TILE))

        # DS4F-0300: every matrix here except BIAS is a pure function of (chunk, rate) and read-only (matmul operands), so ONE
        # copy per (device, chunk, rate) serves all 42 compressors (21 CSA layers x main + indexer); per layer they were
        # ~90 MB at an 8192 chunk (G alone [S/4, S] fp32 = 64 MB) = ~3.8 GB per chip -- the 1M runner's OOM at alloc_states.
        # BIAS is the layer's learned position bias, so it stays per instance. Built in alloc_states, before any capture.
        key = (id(self.device), S, rate)
        shared = TtCSACompressor._SHARED_POOL_CONSTS.get(key)
        if shared is None:
            shared = {
                "G": self._f32(C.group_sum_matrix(S, rate).view(1, 1, n, S)),
                "Sh": self._f32(C.shift_matrix(n).view(1, 1, n, n)),
                "Sel": self._f32(C.prior_select_matrix(rate).view(1, 1, C.TILE, C.TILE)),
                "P0": self._f32(C.first_window_matrix(n).view(1, 1, n, C.TILE)),
                "rows": S,
                "T": T,
                # per-group softmax max (DS4F-0272): within-tile shifts / selectors, batched per tile and for the 1-tile prior
                "P1": tiled(C.tile_shift_matrix(1), T),
                "P2": tiled(C.tile_shift_matrix(2), T),
                "Q": tiled(C.group_first_matrix(rate), T),
                "P1p": tiled(C.tile_shift_matrix(1), 1),
                "P2p": tiled(C.tile_shift_matrix(2), 1),
                "Qp": tiled(C.group_first_matrix(rate), 1),
                "P4": tiled(
                    C.tile_shift_matrix(rate), T
                ),  # rows r >= rate take row r - rate ... via the transpose below
                "P4T": tiled(C.tile_shift_matrix(rate).t(), T),
                "Rprev": tiled(C.prev_tile_matrix(rate), T),
                "Rnext": tiled(C.next_tile_matrix(rate), T),
                "B0": tiled(C.row0_broadcast_matrix(), 1),
            }
            TtCSACompressor._SHARED_POOL_CONSTS[key] = shared
        self._pool_consts = dict(shared)
        self._pool_consts["BIAS"] = self._f32(C.bias_rows(self._bias_host, S).view(1, 1, S, 2 * W))
        self._prior_index = {}

    def empty_prior(self, batch: int = 1):
        pk, pg = C.empty_prior(self.head_dim)
        return (self._f32(pk.view(1, 1, C.TILE, self.head_dim)), self._f32(pg.view(1, 1, C.TILE, self.head_dim)))

    def reset_prior(self, prior: tuple) -> None:
        """Refill a slot's persistent prior pair with the empty prior by device copies (no allocation, no host
        write): the constant empties are built once per compressor."""
        const = self.__dict__.get("_empty_prior_const")
        if const is None:
            const = self._empty_prior_const = self.empty_prior()
        for dst, src in zip(prior, const):
            ttnn.copy(src, dst)

    def _mm(self, a, b):
        return ttnn.matmul(a, b, dtype=ttnn.float32, memory_config=self.memory_config, compute_kernel_config=self.fp32)

    def _sp_gather(self, x):
        if self.sp_factor == 1:
            return x
        return ttnn.experimental.all_gather_async(
            x,
            dim=2,
            multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.sp_axis),
            barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.sp_axis),
            num_links=self.ccl_num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.ccl_topology,
            cluster_axis=self.sp_axis,
        )

    def _tp_all_reduce(self, x):
        if self.tp_factor == 1:
            return x
        x = ttnn.experimental.reduce_scatter_minimal_async(
            x,
            persistent_output_buffers=None,
            dim=3,
            multi_device_global_semaphore=self.tt_ccl.get_and_cycle_rs_semaphore_handles(cluster_axis=self.tp_axis),
            barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
            num_links=self.ccl_num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.ccl_topology,
            cluster_axis=self.tp_axis,
        )
        return ttnn.experimental.all_gather_async(
            x,
            dim=3,
            multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.tp_axis),
            barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
            num_links=self.ccl_num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.ccl_topology,
            cluster_axis=self.tp_axis,
        )

    def _last32(self, x, real_len: int):
        """Rows [real_len - 32, real_len) of a replicated [1,1,S,W] slab (start as a device tensor; 32-aligned)."""
        S = int(x.shape[2])
        assert real_len % C.TILE == 0 and C.TILE <= real_len <= S, real_len
        pair = self._prior_index.get(int(real_len))
        if pair is None:
            from models.demos.deepseek_v3_d_p.tt.v4.trace_island import any_captured

            def idx(vals):
                return self._from_torch(
                    torch.tensor(vals, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
                )

            pair = (idx([0, 0, real_len - C.TILE, 0]), idx([1, 1, real_len, x.shape[3]]))
            if not any_captured():  # DS4F-0271: a length first seen after a capture stays transient (see any_captured)
                self._prior_index[int(real_len)] = pair
        return ttnn.slice(x, pair[0], pair[1], slice_dim=2, num_devices=S // C.TILE)

    def _stabilised_exp(self, g_a, g_b, pg, K, S: int, W: int):
        """Softmax numerators with a PER-GROUP max (DS4F-0272). Entry j pools window j's b rows, window j-1's a rows
        (the prior's last window for j = 0); its constant M_j is the max over exactly those rows, so no member's exponent
        underflows. The previous code subtracted one per-channel max over the whole 5120-token chunk: softmax-invariant on
        paper, but every group more than ~87 below the chunk max had exp -> 0 in fp32 and the entry became 0/0 (layer 40
        on ordinary text at 41k tokens; the blaze ring and the torch reference, which take per-window softmaxes, are fine).

        All in fp32 TILE layout: the chunk is viewed as [1, T, 32, W] tiles; a rate-4 group never crosses a tile, so the
        group max is two within-tile shift-and-max steps + a group-first selector (0/1 matmuls, exact). The previous
        window's a-max needs one tile-granular shift (tile 0's predecessor is the prior block). Every exponent argument
        is clamped to <= 0: members have g - M <= 0 by construction, and the clamp stops the rows that are NOT members
        of the group they are shifted against (the last window's a rows, the unselected prior rows -- both multiplied
        by 0 downstream) from producing inf, which 0 * inf would turn into NaN."""
        T, tile = K["T"], C.TILE
        mm = self._mm

        def group_max(X, P1, P2, Q):  # every row -> the max of its rate-row group
            m1 = ttnn.maximum(X, mm(P1, X))
            m = ttnn.maximum(m1, mm(P2, m1))
            return mm(Q, m)

        Xb = ttnn.reshape(g_b, [1, T, tile, W])
        Xa = ttnn.reshape(g_a, [1, T, tile, W])
        mb = group_max(Xb, K["P1"], K["P2"], K["Q"])
        ma = group_max(Xa, K["P1"], K["P2"], K["Q"])
        mp = group_max(pg, K["P1p"], K["P2p"], K["Qp"])  # [1, 1, 32, W]; rows 28..31 = the prior's selected window
        prev_tiles = ttnn.concat(
            [mp, ttnn.slice(ma, [0, 0, 0, 0], [1, T - 1, tile, W])], dim=1
        )  # tile t-1 (t=0: prior)
        # a-max of the previous window at every row: rows >= rate from the same tile (row r - rate), rows < rate from the
        # previous tile's last group
        ma_prev = ttnn.add(mm(K["P4T"], ma), mm(K["Rprev"], prev_tiles))
        M_b = ttnn.maximum(mb, ma_prev)  # M_j on every row of window j
        # a rows of window i pool into entry i+1: M at row r + rate; the last group of each tile reads the next tile's
        # first group (the last tile: itself -- those rows are unused)
        next_tiles = ttnn.concat(
            [ttnn.slice(M_b, [0, 1, 0, 0], [1, T, tile, W]), ttnn.slice(M_b, [0, T - 1, 0, 0], [1, T, tile, W])], dim=1
        )
        M_a = ttnn.add(mm(K["P4"], M_b), mm(K["Rnext"], next_tiles))
        M_p = mm(K["B0"], ttnn.slice(M_b, [0, 0, 0, 0], [1, 1, tile, W]))  # entry 0's constant on every prior row
        lo = -3.0e38

        def stab(g, M):
            return ttnn.exp(ttnn.clamp(ttnn.subtract(g, M), lo, 0.0))

        E_b = ttnn.reshape(stab(Xb, M_b), [1, 1, S, W])
        E_a = ttnn.reshape(stab(Xa, M_a), [1, 1, S, W])
        E_p = stab(pg, M_p)
        return E_a, E_b, E_p

    def forward(
        self,
        hidden_states,
        seq_len_actual: int,
        first_window_position: int,
        prior: tuple,
        need_mask: bool = True,
        mask_width: int | None = None,
    ):
        """-> (entries bf16 [1, 1, S/rate, W] replicated on every chip, mask_block [1, 1, S_l, mask_width],
        new_prior). ``seq_len_actual`` is the chunk's real length (a multiple of 32 unless it is the final chunk,
        whose prior nobody reads)."""
        K = self._pool_consts
        assert K is not None, "alloc_tables first"
        W, rate = self.head_dim, self.compress_rate
        S_l = hidden_states.shape[2]
        kv = self._tp_all_reduce(ttnn.linear(hidden_states, self.wkv, memory_config=self.memory_config))
        gate = self._tp_all_reduce(ttnn.linear(hidden_states, self.wgate, memory_config=self.memory_config))
        kv = ttnn.typecast(self._sp_gather(kv), ttnn.float32)  # [1, 1, S, 2W]
        gate = ttnn.add(ttnn.typecast(self._sp_gather(gate), ttnn.float32), K["BIAS"])
        S = kv.shape[2]
        assert S == K["rows"], (S, K["rows"])
        kv_a, kv_b = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, S, W]), ttnn.slice(kv, [0, 0, 0, W], [1, 1, S, 2 * W])
        g_a, g_b = ttnn.slice(gate, [0, 0, 0, 0], [1, 1, S, W]), ttnn.slice(gate, [0, 0, 0, W], [1, 1, S, 2 * W])
        pk, pg = prior
        E_a, E_b, E_p = self._stabilised_exp(g_a, g_b, pg, K, S, W)
        den_b, num_b = self._mm(K["G"], E_b), self._mm(K["G"], ttnn.multiply(E_b, kv_b))
        den_a, num_a = self._mm(K["G"], E_a), self._mm(K["G"], ttnn.multiply(E_a, kv_a))
        den_a = ttnn.add(self._mm(K["Sh"], den_a), self._mm(K["P0"], self._mm(K["Sel"], E_p)))
        num_a = ttnn.add(self._mm(K["Sh"], num_a), self._mm(K["P0"], self._mm(K["Sel"], ttnn.multiply(E_p, pk))))
        entries = ttnn.div(ttnn.add(num_a, num_b), ttnn.add(den_a, den_b))  # [1, 1, n, W] fp32
        entries = ttnn.rms_norm(
            ttnn.typecast(entries, self.dtype), weight=self.kv_norm_weight, epsilon=self.rms_norm_eps
        )
        n = entries.shape[2]
        nope_dim = W - self.rope_head_dim
        nope = ttnn.slice(entries, [0, 0, 0, 0], [1, 1, n, nope_dim])
        rope = ttnn.slice(entries, [0, 0, 0, nope_dim], [1, 1, n, W])
        cos, sin = self._rope_gather(
            self._entry_rope, self._rope_index(self._entry_index_full, first_window_position // rate)
        )
        rope = ttnn.experimental.rotary_embedding_llama(rope, cos, sin, self.trans_mat, is_decode_mode=False)
        entries = ttnn.concat([nope, rope], dim=-1)
        # the next chunk's window 0 needs this chunk's last real window's Ca rows (kv and biased gate)
        # Only a chunk that another chunk follows needs to leave a prior, and such a chunk is tile-aligned (asserted by
        # TtCSA.forward on the next call); a ragged FINAL chunk keeps the old prior, which nobody reads.
        aligned = seq_len_actual % C.TILE == 0 and seq_len_actual >= C.TILE
        new_prior = (self._last32(kv_a, seq_len_actual), self._last32(g_a, seq_len_actual)) if aligned else prior
        mask_block = (
            self._mask_block(S_l, first_window_position, seq_len_actual, width=mask_width) if need_mask else None
        )
        return entries, mask_block, new_prior


class TtCSAIndexer(_TtHCABase):
    """Lightning indexer: keys = a rate-4 compressor at index_head_dim, queries from the shared q_a latent,
    scores = sum_h relu(q_h . k) * w_h (scaled), causal cut, top-k by threshold -> additive 0/-inf mask."""

    def __init__(
        self,
        device,
        *,
        compressor: TtCSACompressor,
        q_b_proj_weight: torch.Tensor,
        weights_proj_weight: torch.Tensor,
        n_heads: int,
        head_dim: int,
        rope_head_dim: int,
        topk: int,
        sp_axis: int = 0,
        tp_axis: int = 1,
        topology=ttnn.Topology.Linear,
        dtype=ttnn.bfloat16,
        weights_dtype=ttnn.bfloat8_b,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        weight_cache_path=None,
        cache_name_prefix=None,
    ):
        self.device, self.dtype, self.weights_dtype, self.memory_config = device, dtype, weights_dtype, memory_config
        self.weight_cache_path, self.cache_name_prefix = weight_cache_path, cache_name_prefix
        self.compressor = compressor
        self.n_heads, self.head_dim, self.rope_head_dim, self.topk = (
            int(n_heads),
            int(head_dim),
            int(rope_head_dim),
            int(topk),
        )
        self.is_mesh = hasattr(device, "shape")
        self.sp_axis, self.tp_axis = sp_axis, tp_axis
        self.sp_factor = device.shape[sp_axis] if self.is_mesh else 1
        self.tp_factor = device.shape[tp_axis] if self.is_mesh else 1
        self.ccl_topology = topology
        self.tt_ccl = compressor.tt_ccl
        self.ccl_num_links = compressor.ccl_num_links
        self.fp32 = compressor.fp32
        self.trans_mat = compressor.trans_mat
        self.wq_b = self._to_tt_linear_weight(q_b_proj_weight, tp_shard_dim=3, cache_name="wq_b")  # heads over TP
        self.w_proj = self._to_tt_linear_weight(weights_proj_weight, tp_shard_dim=2, cache_name="w_proj")  # TP partials
        # chip c picks its own heads out of the TP-replicated weights row: a one-hot [H, H] sharded on columns
        self.head_sel = self._from_torch(
            torch.eye(self.n_heads).view(1, 1, self.n_heads, self.n_heads), mesh_mapper=self._mesh_mapper(tp_dim=3)
        )
        self.scale = float(self.head_dim**-0.5 * self.n_heads**-0.5)
        self._gather_bufs = {}
        # Path A2 (fused indexer): every head resident on every chip -> the fused scorer emits the COMPLETE head-summed
        # logit row with no TP all-reduce and no materialised [H, S, cap] tensor. Replicated copies are built lazily.
        self._host_q_b_proj_weight, self._host_weights_proj_weight = q_b_proj_weight, weights_proj_weight
        self._wq_b_all = None
        self._w_proj_all = None
        self._cut_masks = {}

    @classmethod
    def from_reference(cls, device, reference, config, **kwargs) -> "TtCSAIndexer":
        """``reference`` is a DeepseekV4Indexer."""
        ckeys = ("sp_axis", "tp_axis", "topology", "dtype", "weights_dtype", "memory_config")
        comp = TtCSACompressor.from_reference(
            device, reference, config, head_dim=config.index_head_dim, **{k: kwargs[k] for k in ckeys if k in kwargs}
        )
        return cls(
            device,
            compressor=comp,
            q_b_proj_weight=reference.q_b_proj.weight,
            weights_proj_weight=reference.scorer.weights_proj.weight,
            n_heads=config.index_n_heads,
            head_dim=config.index_head_dim,
            rope_head_dim=config.qk_rope_head_dim,
            topk=config.index_topk,
            **kwargs,
        )

    def _tp_all_reduce_via_gather(self, t):
        """TP all-reduce of the per-chip partial scores as gather-then-sum (dim 1), on the tt_ccl-owned semaphores.
        DS4F-0255: this was ``high_bw_all_gather``, which allocates its own L1_SMALL semaphores per PROGRAM and never
        frees them; with the live extent every distinct score width (one per chunk index x layer) is a new program,
        and the 1152 B L1_SMALL bank ran out at 72 programs on the 43-layer 128k run. ``all_gather_async`` reuses the
        pre-allocated, cycled global semaphores, so the program count no longer costs L1."""
        if self.tp_factor == 1:
            return t
        g = ttnn.experimental.all_gather_async(
            t,
            dim=1,
            multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.tp_axis),
            barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.tp_axis),
            num_links=self.ccl_num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.ccl_topology,
            cluster_axis=self.tp_axis,
        )
        return ttnn.experimental.fast_reduce_nc(g, dims=[1], output=None, compute_kernel_config=self.fp32)

    def select(self, q_latent, hidden_states, cos, sin, keys, mask_block):
        """-> additive [1, 1, S_l, cap] mask: 0 on the top-k causally visible entries of each query, -inf else.
        ``keys`` is the index-key cache [1, 1, cap, Dh] (replicated), ``mask_block`` the causal 0/-inf block."""
        scores = self._scores(q_latent, hidden_states, cos, sin, keys, mask_block)
        cap = scores.shape[3]
        k = min(self.topk, cap)
        theta = ttnn.min(ttnn.topk(scores, k=k, dim=-1, largest=True, sorted=True)[0], dim=-1, keepdim=True)
        return ttnn.add(ttnn.log(ttnn.ge(scores, theta)), mask_block)

    def select_indices(self, q_latent, hidden_states, cos, sin, keys, mask_block):
        """-> [1, 1, S_l, topk] entry indices (uint32, TILE) of each query's top-k causally visible entries, for the
        sparse attention path. The caller guarantees every query sees >= topk entries (no -inf pick)."""
        scores = self._scores(q_latent, hidden_states, cos, sin, keys, mask_block)
        assert scores.shape[3] >= self.topk, (scores.shape, self.topk)
        idx = ttnn.topk(scores, k=self.topk, dim=-1, largest=True, sorted=True)[1]
        return idx if idx.dtype == ttnn.uint32 else ttnn.typecast(idx, ttnn.uint32)

    def select_indices_fused(
        self, q_latent, hidden_states, cos, sin, index_k, entry_count: int, n_new: int, n_new_max: int
    ):
        """-> [1, 1, S_l, topk] entry indices (uint32, ROW_MAJOR, sorted by score) via ``indexer_score_dsa`` +
        ``topk_large_indices``. ``index_k`` is the whole key cache [1, 1, cap, Dh] (no slice: the op scores the valid
        prefix ``kv_len``); ``entry_count`` entries precede this chunk (all visible), the chunk adds ``n_new`` (rate-4
        causal cut: entry w' of this chunk is visible to its query s once 4w'+3 <= s). The op's own token-causality is
        disabled by scoring ``Sq`` phantom columns past the valid prefix (chunk_start = kv_len - Sq), which the top-k
        never reads (``valid_length``)."""
        S_l = q_latent.shape[2]
        if self._wq_b_all is None:
            self._wq_b_all = self._to_tt_linear_weight(
                self._host_q_b_proj_weight, tp_shard_dim=None, cache_name="wq_b_all"
            )
        q = ttnn.linear(q_latent, self._wq_b_all, memory_config=self.memory_config)
        q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            q, num_heads=self.n_heads, num_kv_heads=0, transpose_k_heads=False, memory_config=self.memory_config
        )
        nope_dim = self.head_dim - self.rope_head_dim
        nope = ttnn.slice(q, [0, 0, 0, 0], [1, self.n_heads, S_l, nope_dim])
        rope = ttnn.slice(q, [0, 0, 0, nope_dim], [1, self.n_heads, S_l, self.head_dim])
        rope = ttnn.experimental.rotary_embedding_llama(rope, cos, sin, self.trans_mat, is_decode_mode=False)
        q = ttnn.concat([nope, rope], dim=-1)  # [1, H, S_l, Dh], every head
        if getattr(self, "q_act_quant", None) is not None:  # V4.1 (DS41F-0048): model.py fp4-quantises the index q
            q = self.q_act_quant(q)
        # hidden_states is TP-sharded on the model dim: the gate weights stay input-sharded partials + one tiny
        # all-reduce ([1, 1, S_l, H]); only wq_b (which consumes the replicated q latent) is replicated
        w = self.compressor._tp_all_reduce(ttnn.linear(hidden_states, self.w_proj, memory_config=self.memory_config))
        # [1, 1, S_l, H], scale pre-folded: main's indexer_score takes the gate weights in projection order (the pre-merge op
        # took [1, H, S_l, 1], hence the old permute; the merged op rejects that layout once the fused scorer runs, chunk >= 2)
        w = ttnn.multiply(w, self.scale)
        E = entry_count + n_new
        E_tiles = -(-E // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        # The op's token causality (key t visible to query s of SP device r iff t <= chunk_start + r*Sq + s) is defeated
        # by pointing chunk_start at the END of the real entries: every real entry t < E_tiles is visible to every query
        # on every device, and the sp*Sq phantom columns [E_tiles, kv_len) it masks are never read by the top-k
        # (valid_length = E). kv_len is tile- and k-chunk-aligned; the cache carries chunk + 64 rows of headroom for it.
        sp = self.sp_factor
        kv_len = -(-(E_tiles + sp * S_l) // 64) * 64
        cap = int(index_k.shape[2])
        assert (
            kv_len <= cap
        ), f"index cache {cap} rows cannot hold the {kv_len} the fused scorer needs (E={E}, sp*Sq={sp * S_l})"
        logits = ttnn.experimental.indexer_score_dsa(
            q,
            index_k,
            w,
            chunk_start_idx=E_tiles,
            kv_len=kv_len,
            program_config=ttnn.IndexerScoreProgramConfig(q_chunk_size=64, k_chunk_size=64, head_group_size=0),
            seq_shard_axes=[self.sp_axis] if self.is_mesh and sp > 1 else [],
        )  # [1, 1, S_l, cap] bf16 ROW_MAJOR, columns [0, kv_len) written
        if n_new > 0:
            # this chunk's entries: the rate-4 cut, a per-chip constant over the chunk's query rows
            mask = self._chunk_cut_mask(S_l, n_new_max)
            if n_new < n_new_max:
                mask = ttnn.slice(mask, [0, 0, 0, 0], [1, 1, S_l, n_new])
            seg = ttnn.slice(logits, [0, 0, 0, entry_count], [1, 1, S_l, E])
            seg = ttnn.add(seg, mask)
            ttnn.experimental.slice_write(
                seg, logits, start=[0, 0, 0, entry_count], end=[1, 1, S_l, E], step=[1, 1, 1, 1]
            )
        return ttnn.experimental.topk_large_indices(logits, k=self.topk, valid_length=E)

    def select_indices_static(self, q_latent, hidden_states, cos, sin, index_k, score_mask, kv_bucket=None):
        """Trace-safe variant of ``select_indices_fused``: every argument is chunk-invariant. The fused scorer runs over
        the WHOLE key cache (kv_len = the capacity's k-chunk multiple; the op's own token mask only touches the top sp*Sq
        headroom rows, never a live entry), the caller-maintained additive ``score_mask`` [1,1,S_l,cap] (TILE; 0 on the
        visible entries incl. this chunk's rate-4 cut, -inf beyond) is added, and the large top-k ranks the full width.
        ``kv_bucket`` (DS4F-0300 capacity buckets): score only the first kv_bucket columns -- the key-cache prefix and the
        mask prefix are sliced (the op's output width is its k length), the phantom columns move to [kv_bucket - sp*S_l,
        kv_bucket). Valid while the chunk's live columns (entries before it + its rate-4 cut) end at or before
        kv_bucket - sp*S_l; the caller picks the bucket.
        """
        S_l = q_latent.shape[2]
        if self._wq_b_all is None:
            self._wq_b_all = self._to_tt_linear_weight(
                self._host_q_b_proj_weight, tp_shard_dim=None, cache_name="wq_b_all"
            )
        q = ttnn.linear(q_latent, self._wq_b_all, memory_config=self.memory_config)
        q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            q, num_heads=self.n_heads, num_kv_heads=0, transpose_k_heads=False, memory_config=self.memory_config
        )
        nope_dim = self.head_dim - self.rope_head_dim
        nope = ttnn.slice(q, [0, 0, 0, 0], [1, self.n_heads, S_l, nope_dim])
        rope = ttnn.slice(q, [0, 0, 0, nope_dim], [1, self.n_heads, S_l, self.head_dim])
        rope = ttnn.experimental.rotary_embedding_llama(rope, cos, sin, self.trans_mat, is_decode_mode=False)
        q = ttnn.concat([nope, rope], dim=-1)
        if getattr(self, "q_act_quant", None) is not None:  # V4.1 (DS41F-0048)
            q = self.q_act_quant(q)
        w = self.compressor._tp_all_reduce(ttnn.linear(hidden_states, self.w_proj, memory_config=self.memory_config))
        w = ttnn.multiply(
            w, self.scale
        )  # [1, 1, S_l, H] projection order (main's indexer_score contract; see select_indices_fused)
        cap = int(index_k.shape[2])
        sp = self.sp_factor
        kv_len = (cap // 64) * 64
        keys, mask = index_k, score_mask
        if kv_bucket is not None and int(kv_bucket) < kv_len:
            kv_len = int(kv_bucket)
            assert kv_len % 64 == 0 and kv_len >= sp * S_l + self.topk, (kv_len, sp, S_l)
            keys = ttnn.slice(index_k, [0, 0, 0, 0], [1, 1, kv_len, int(index_k.shape[3])])
            mask = ttnn.slice(score_mask, [0, 0, 0, 0], [1, 1, S_l, kv_len])
        logits = ttnn.experimental.indexer_score_dsa(
            q,
            keys,
            w,
            chunk_start_idx=kv_len - sp * S_l,
            kv_len=kv_len,
            program_config=ttnn.IndexerScoreProgramConfig(q_chunk_size=64, k_chunk_size=64, head_group_size=0),
            seq_shard_axes=[self.sp_axis] if self.is_mesh and sp > 1 else [],
        )  # [1, 1, S_l, k length] bf16 ROW_MAJOR
        if keys is not index_k:
            ttnn.deallocate(keys)
        mask_rm = ttnn.to_layout(mask, ttnn.ROW_MAJOR_LAYOUT)
        if mask is not score_mask:
            ttnn.deallocate(mask)
        try:
            logits = ttnn.add(logits, mask_rm)
        except Exception:  # jw debug
            from loguru import logger as _lg
            _lg.error(f"[jw c0dbg] add: logits {tuple(logits.shape)} {logits.layout} {logits.dtype} mask_rm {tuple(mask_rm.shape)} "
                      f"{mask_rm.layout} score_mask {tuple(score_mask.shape)} index_k {tuple(index_k.shape)} kv_len {kv_len} "
                      f"kv_bucket {kv_bucket} S_l {S_l} sp {sp} topk {self.topk} q {tuple(q.shape)}")
            raise
        return ttnn.experimental.topk_large_indices(logits, k=self.topk, valid_length=kv_len)

    def _chunk_cut_mask_tile(self, seq_local: int, n_cols: int, cache: bool = True):
        """TILE twin of ``_chunk_cut_mask`` (for slice_write into the TILE score mask). ``cache=False`` builds a TRANSIENT
        copy the caller deallocates: a ragged final chunk's width is first seen after the islands were captured, and a
        persistent tensor allocated then can sit on a replay's intermediate addresses (DS4F-0262 class)."""
        key = ("tile", seq_local, n_cols)
        dev = self._cut_masks.get(key)
        if dev is None:
            S = seq_local * self.sp_factor
            rate = self.compressor.compress_rate  # V4 CSA: 4; V4.1 (DS41F-0067): 2
            rows = torch.arange(S).view(S, 1)
            cols = torch.arange(n_cols).view(1, n_cols)
            m = torch.where(rate * cols + (rate - 1) <= rows, 0.0, float("-inf")).view(1, 1, S, n_cols)
            dev = self._from_torch(m, mesh_mapper=self._mesh_mapper(sp_dim=2), dtype=ttnn.bfloat16)
            if cache:
                self._cut_masks[key] = dev
        return dev

    def _zeros_block_tile(self, seq_local: int, n_cols: int):
        key = ("zeros", seq_local, n_cols)
        dev = self._cut_masks.get(key)
        if dev is None:
            dev = self._cut_masks[key] = self._from_torch(torch.zeros(1, 1, seq_local, n_cols), dtype=ttnn.bfloat16)
        return dev

    def _chunk_cut_mask(self, seq_local: int, n_cols: int):
        """[1, 1, S_l, n_cols] bf16 ROW_MAJOR per SP chip: 0 where this chunk's entry w' (tokens 4w'..4w'+3) is visible to
        the chip's query row (global chunk row r*S_l + s >= 4w'+3), -inf elsewhere."""
        key = (seq_local, n_cols)
        dev = self._cut_masks.get(key)
        if dev is None:
            S = seq_local * self.sp_factor
            rate = self.compressor.compress_rate  # V4 CSA: 4; V4.1 (DS41F-0067): 2
            rows = torch.arange(S).view(S, 1)
            cols = torch.arange(n_cols).view(1, n_cols)
            m = torch.where(rate * cols + (rate - 1) <= rows, 0.0, float("-inf")).view(1, 1, S, n_cols)
            dev = self._cut_masks[key] = self._from_torch(
                m, mesh_mapper=self._mesh_mapper(sp_dim=2), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
            )
        return dev

    def _scores(self, q_latent, hidden_states, cos, sin, keys, mask_block):
        """Indexer scores [1, 1, S_l, cap]: sum_h relu(q_h . k) * w_h * scale, TP-reduced, + the causal block."""
        S_l = q_latent.shape[2]
        heads_local = self.n_heads // self.tp_factor
        q = ttnn.linear(q_latent, self.wq_b, memory_config=self.memory_config)
        q, _, _ = ttnn.experimental.nlp_create_qkv_heads(
            q, num_heads=heads_local, num_kv_heads=0, transpose_k_heads=False, memory_config=self.memory_config
        )
        nope_dim = self.head_dim - self.rope_head_dim
        nope = ttnn.slice(q, [0, 0, 0, 0], [1, heads_local, S_l, nope_dim])
        rope = ttnn.slice(q, [0, 0, 0, nope_dim], [1, heads_local, S_l, self.head_dim])
        rope = ttnn.experimental.rotary_embedding_llama(rope, cos, sin, self.trans_mat, is_decode_mode=False)
        q = ttnn.concat([nope, rope], dim=-1)  # [1, H_l, S_l, Dh]
        if getattr(self, "q_act_quant", None) is not None:  # V4.1 (DS41F-0048): model.py fp4-quantises the index q
            q = self.q_act_quant(q)
        cap = int(keys.shape[2])
        blk = int(os.environ.get("PREFILL_INDEXER_SCORE_COLS", "65536"))
        # only where memory needs it: blocking changes the matmul program config (N), hence the rounding (DS41F-0066 retraction,
        # MEASURED: a near-tie flip at 32k with 4096-col blocks). `cap` is the LIVE key width; 768k (~395k live) ran unblocked,
        # so every validated run (<= 768k) keeps the single matmul
        if cap <= int(os.environ.get("PREFILL_INDEXER_SCORE_BLOCK_ABOVE", "400000")):
            blk = 0
        if blk <= 0 or cap <= blk:
            scores = ttnn.relu(
                ttnn.matmul(q, keys, transpose_b=True, memory_config=self.memory_config)
            )  # [1, H_l, S_l, cap]
        w = ttnn.linear(hidden_states, self.w_proj, memory_config=self.memory_config)  # partial [1, 1, S_l, H]
        w = self.compressor._tp_all_reduce(w)
        w = ttnn.permute(
            ttnn.matmul(w, self.head_sel, memory_config=self.memory_config), (0, 3, 2, 1)
        )  # [1, H_l, S_l, 1]
        if blk <= 0 or cap <= blk:
            scores = ttnn.multiply(
                ttnn.sum(ttnn.multiply(scores, w), dim=1, keepdim=True), self.scale
            )  # [1, 1, S_l, cap]
            return ttnn.add(self._tp_all_reduce_via_gather(scores), mask_block)
        # DS41F-0066: the per-head scores [1, H_l, S_l, cap] (and their weighted copy) are ~4 GB each per chip at ~491k entries
        # (V4.1, ~1M positions) -> DRAM OOM. Score the key cache in column blocks instead: every output column depends only on its
        # own key row and every reduction (head_dim in the matmul, heads, TP) is per element, so the values are the same.
        assert blk % ttnn.TILE_SIZE == 0, blk
        dh = int(keys.shape[3])
        parts = []
        for c0 in range(0, cap, blk):
            c1 = min(cap, c0 + blk)
            k_blk = ttnn.slice(keys, [0, 0, c0, 0], [1, 1, c1, dh])
            s = ttnn.relu(ttnn.matmul(q, k_blk, transpose_b=True, memory_config=self.memory_config))
            ttnn.deallocate(k_blk)
            s = ttnn.multiply(ttnn.sum(ttnn.multiply(s, w), dim=1, keepdim=True), self.scale)  # [1, 1, S_l, c1 - c0]
            m_blk = ttnn.slice(mask_block, [0, 0, 0, c0], [1, 1, int(mask_block.shape[2]), c1])
            parts.append(ttnn.add(self._tp_all_reduce_via_gather(s), m_blk))
            ttnn.deallocate(s)
            ttnn.deallocate(m_blk)
        out = ttnn.concat(parts, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for t in parts:
            ttnn.deallocate(t)
        return out


class TtCSA(TtHCA):
    """CSA block = TtHCA's stems / window carry / sinks / dense SDPA / o-proj with the two-series compressor, the
    indexer's selection mask on the compressed columns, and tile-aligned entry writes (path B)."""

    def __init__(
        self,
        device,
        *,
        compressor: TtCSACompressor,
        indexer: TtCSAIndexer,
        live_extent: bool = True,
        sparse_path: bool | None = None,
        **kwargs,
    ):
        kwargs.setdefault("rope_layer_type", "compress")
        super().__init__(device, compressor=compressor, **kwargs)
        self.indexer = indexer
        self.live_extent = bool(live_extent)  # DS4F-0252: attention over the live entries, not the capacity
        # Live widths are rounded UP to a multiple of this many entries (DS4F-0255 follow-up): every distinct width is a
        # distinct set of programs (indexer matmul / top-k / masks, dense SDPA), so 26 chunk indices x 21 layers at 128k
        # is 546 program sets to compile and cache; 4096 entries (16k tokens) caps that at 9 widths for the price of
        # scoring/attending at most 4095 masked entries more per chunk. 0 = exact (tile) widths.
        self.live_quantum = int(os.environ.get("PREFILL_CSA_LIVE_QUANTUM", "4096"))
        # PATH A (plan section 3 / DS4F-0252): sparse_sdpa over [128 window rows | top-k entries] per query instead of
        # the dense masked SDPA over every live entry. Used once every query of a chunk sees >= topk entries (so no
        # sentinel is ever needed: the kernel wants sentinels as a contiguous tail); chunk 0 stays on path B.
        self.sparse_path = (
            os.environ.get("PREFILL_CSA_SPARSE", "0") == "1" if sparse_path is None else bool(sparse_path)
        )
        self._window_idx_dev = {}
        self._sink_col_dev = None
        self.last_path = None
        self.fused_indexer = os.environ.get("PREFILL_CSA_FUSED_INDEXER", "1") == "1"  # path A2 scorer (default on)

    @staticmethod
    def prepare_input(hidden, sp_factor: int, compress_rate: int = ttnn.TILE_SIZE):
        return TtHCA.prepare_input(hidden, sp_factor, ttnn.TILE_SIZE)

    @classmethod
    def from_reference(cls, device, reference, config, **kwargs) -> "TtCSA":
        """``reference`` is a DeepseekV4Attention of a compressed_sparse_attention layer."""
        ckeys = ("sp_axis", "tp_axis", "topology", "dtype", "weights_dtype", "memory_config")
        sub = {k: kwargs[k] for k in ckeys if k in kwargs}
        compressor = TtCSACompressor.from_reference(device, reference.compressor, config, **sub)
        indexer = TtCSAIndexer.from_reference(device, reference.compressor.indexer, config, **sub)
        return cls(
            device,
            compressor=compressor,
            indexer=indexer,
            q_a_proj_weight=reference.q_a_proj.weight,
            q_a_norm_weight=reference.q_a_norm.weight,
            q_b_proj_weight=reference.q_b_proj.weight,
            kv_proj_weight=reference.kv_proj.weight,
            kv_norm_weight=reference.kv_norm.weight,
            sinks=reference.sinks,
            o_a_proj_weight=reference.o_a_proj.weight,
            o_b_proj_weight=reference.o_b_proj.weight,
            rotary_emb=reference.compressor.rotary_emb,
            num_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            rope_head_dim=config.qk_rope_head_dim,
            sliding_window=config.sliding_window,
            o_groups=config.o_groups,
            rms_norm_eps=config.rms_norm_eps,
            **kwargs,
        )

    def alloc_state(
        self, max_seq_len: int, batch: int = 1, chunk_tokens: int | None = None, slot: int = 0
    ) -> TtCSAState:
        rate = self.compressor.compress_rate
        chunk = chunk_tokens or max_seq_len
        align = ttnn.TILE_SIZE * self.sp_factor
        assert (
            chunk % align == 0 and chunk % rate == 0
        ), f"chunk {chunk} must be a multiple of TILE * sp ({align}) and of {rate}"
        entries = -(-int(max_seq_len) // rate)
        # + one chunk's worth of entries: the final chunk writes its whole padded width (pad-derived entries are -inf-masked)
        # headroom past the entries: one chunk's entries (the final chunk writes its whole padded width) and, for the
        # fused indexer, Sq phantom columns + k-chunk alignment (path A2 scores kv_len = E + Sq rounded to 64)
        capacity = -(-entries // ttnn.TILE_SIZE) * ttnn.TILE_SIZE + max(chunk // rate, chunk + 64)
        capacity = -(-capacity // 128) * 128  # the slab's carry rows start at S + capacity: keep it 128-aligned
        self._build_carry_index(chunk)
        self._build_masks(chunk, capacity)
        self.compressor.alloc_tables(max_seq_len, chunk, capacity)
        self.indexer.compressor.alloc_tables(max_seq_len, chunk, capacity)
        self._slab_chunk_tokens = int(chunk)  # path A v2 slab geometry
        self._slab_cap = int(capacity)
        self._slab_rope = self._build_rope_table(_rope_table_tokens(max_seq_len, chunk), 1)
        self._slab_index = self._rope_index_base(chunk // self.sp_factor)
        # DS4F-0295 (PREFILL_CSA_COMPACT_DENSE=1): only the dense path B reads compressed_kv, and it runs only while the context
        # is under max(window, topk * rate) tokens = chunk 0 at chunk >= 2048; every later chunk takes path A (the slab + the
        # fused scorer over index_k). So hold chunk 0's live width -- its entries rounded up to the live quantum, which path B
        # slices every cache to -- plus one 128-row block, so that width stays STRICTLY below the cache (the slicing branch).
        dense_cap = capacity
        if self.sparse_path and os.environ.get("PREFILL_CSA_COMPACT_DENSE", "0") == "1":
            assert chunk >= max(self.sliding_window, self.indexer.topk * rate), (
                chunk,
                self.sliding_window,
                self.indexer.topk,
            )
            assert self.live_extent, "a compact dense cache needs live-extent slicing (DS4F-0252)"
            q = self.live_quantum if self.live_quantum > 0 else ttnn.TILE_SIZE
            live0 = -(-(-(-(chunk // rate) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE) // q) * q
            dense_cap = min(capacity, live0 + 128)
        self._dense_cap = int(dense_cap)
        state = TtCSAState(
            compressed_kv=self._from_torch(torch.zeros(batch, 1, dense_cap, self.head_dim)),
            index_k=self._from_torch(torch.zeros(batch, 1, capacity, self.indexer.head_dim)),
            sliding_carry=self._from_torch(torch.zeros(batch, 1, self.sliding_window, self.head_dim)),
            prior_c=self.compressor.empty_prior(batch),
            prior_i=self.indexer.compressor.empty_prior(batch),
            max_seq_len=max_seq_len,
        )
        state.slot = int(
            slot
        )  # the score mask is shared by every CSA layer of a slot (identical content), see _score_mask
        if self.sparse_path:
            # EVERY persistent buffer the sparse / traced path reads must exist BEFORE any trace is captured: a tensor
            # allocated after a capture can sit on addresses that capture's intermediates reuse, and the next replay
            # of THAT island (the block's mHC island A runs before the attention every chunk) overwrites it. DS4F-0262:
            # the score mask, the cut / zero blocks and the window indices were created at the attention warm-up, i.e.
            # after island A was captured -> garbage causal mask at every traced chunk (HCA KV export 0.9997 -> 0.98).
            self.precreate_constants(state, int(chunk) // self.sp_factor, int(chunk))
        return state

    def forward(self, hidden_states, seq_len_actual: int | None = None, *, state: TtCSAState, export=None):
        batch = hidden_states.shape[0]
        seq_pad_global = hidden_states.shape[2] * self.sp_factor
        rate = self.compressor.compress_rate
        real_len = seq_pad_global if seq_len_actual is None else int(seq_len_actual)
        assert batch == 1, f"CSA prefill expects batch 1, got {batch}"
        assert state.kv_actual + real_len <= state.max_seq_len, "context longer than the state was allocated for"
        # Non-final chunks must be tile-aligned (the entry write lands on a tile boundary and the carry / prior
        # slices take 32-aligned starts); only the final chunk may be ragged.
        assert (
            state.kv_actual % ttnn.TILE_SIZE == 0
        ), f"cannot append after a chunk with {state.kv_actual % 32} leftover tokens"
        n_new = real_len // rate
        fwp = state.entry_count * rate

        cos, sin = self._rope_gather(self._slab_rope, self._rope_index(self._slab_index, state.kv_actual))
        q, q_latent = self._q_stem(hidden_states, cos, sin, return_latent=True)
        sliding_kv = self._kv_stem(hidden_states, cos, sin)

        # DS4F-0300: the compressed-column mask block is read only by the materialised scorer / dense path (not by the fused
        # path A), and only up to the live extent -- so build it only when read, only that wide (a full-capacity block was
        # 1.1 GB per chip per call at 1M x chunk 8192); the indexer compressor's mask is never read
        use_sparse_pre = self.sparse_path and state.kv_actual >= max(self.sliding_window, self.indexer.topk * rate)
        want_mask = not (use_sparse_pre and self.fused_indexer)
        mask_w = None
        if want_mask and self.live_extent:
            mask_w = -(-(state.entry_count + n_new) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
            if self.live_quantum > 0:
                mask_w = -(-mask_w // self.live_quantum) * self.live_quantum
            mask_w = min(int(state.compressed_kv.shape[2]), mask_w)
        entries, mask_block, new_prior_c = self.compressor(
            hidden_states, real_len, fwp, state.prior_c, need_mask=want_mask, mask_width=mask_w
        )
        keys, _, new_prior_i = self.indexer.compressor(hidden_states, real_len, fwp, state.prior_i, need_mask=False)
        for persistent, new in zip(state.prior_c + state.prior_i, new_prior_c + new_prior_i):
            self._update_in_place(persistent, new)
        # the whole padded width is written (pad-derived entries are -inf-masked); tile-aligned, no tail tile
        assert state.entry_count % ttnn.TILE_SIZE == 0 and entries.shape[2] % ttnn.TILE_SIZE == 0
        if state.entry_count + entries.shape[2] <= state.compressed_kv.shape[2]:
            ttnn.kv_cache.fill_cache_for_user_(state.compressed_kv, entries, 0, update_idx=state.entry_count)
        else:  # DS4F-0295 compact dense cache: past chunk 0 path B never runs, so nothing reads these rows
            assert self._dense_cap < self._slab_cap and state.kv_actual >= max(
                self.sliding_window, self.indexer.topk * rate
            ), "compressed cache full"
        ttnn.kv_cache.fill_cache_for_user_(state.index_k, keys, 0, update_idx=state.entry_count)
        if self.sparse_path:
            # path A v2: the persistent row-major slab [carry 128 | chunk S | entries] the sparse gather reads. Its
            # entry region is appended every chunk (chunk 0 included, though it still runs path B) so the slab's shape
            # never changes -- the attention's programs then no longer depend on the chunk index.
            self._slab_write(state, entries, seq_pad_global + state.entry_count)

        # LIVE EXTENT (DS4F-0252): attend the entries written so far (this chunk's included), not the whole
        # allocated capacity -- the index keys, the compressor's causal block and the compressed rows are sliced
        # to cap_live (a tile multiple); the persistent mask follows inside _attention.
        cap = int(state.compressed_kv.shape[2])
        # every query of this chunk sees >= topk entries (and a full 128-token window) -> path A needs no sentinels
        use_sparse = self.sparse_path and state.kv_actual >= max(self.sliding_window, self.indexer.topk * rate)
        if not (use_sparse and self.fused_indexer):
            # LIVE EXTENT (DS4F-0252) for the materialised scorer / dense path: slice the caches to the live width
            if self.live_extent:
                cap_live = -(-(state.entry_count + n_new) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
                if self.live_quantum > 0:
                    cap_live = -(-cap_live // self.live_quantum) * self.live_quantum
                cap_live = min(cap, cap_live)
            else:
                cap_live = cap
            if cap_live < cap:
                keys_live = ttnn.slice(state.index_k, [0, 0, 0, 0], [1, 1, cap_live, self.indexer.head_dim])
                block_live = (
                    mask_block
                    if int(mask_block.shape[3]) == cap_live
                    else ttnn.slice(mask_block, [0, 0, 0, 0], [1, 1, mask_block.shape[2], cap_live])
                )
                comp_live = ttnn.slice(state.compressed_kv, [0, 0, 0, 0], [1, 1, cap_live, self.head_dim])
            else:
                keys_live, block_live, comp_live = state.index_k, mask_block, state.compressed_kv
        else:
            comp_live = state.compressed_kv  # path A2 reads the slab; the fused scorer reads the whole key cache
        if use_sparse:
            if self.fused_indexer:
                idx = self.indexer.select_indices_fused(
                    q_latent, hidden_states, cos, sin, state.index_k, state.entry_count, n_new, seq_pad_global // rate
                )
            else:
                idx = self.indexer.select_indices(q_latent, hidden_states, cos, sin, keys_live, block_live)
            self.debug_last_selection = None
            self.last_path = "A"
            attn, next_carry, slab = self._attention_sparse(
                q, sliding_kv, comp_live, idx, cos, sin, carry=state.sliding_carry, real_len=real_len, state=state
            )
        else:
            mask_sel = self.indexer.select(q_latent, hidden_states, cos, sin, keys_live, block_live)
            self.debug_last_selection = mask_sel  # tests compare the selected sets with the reference block bias
            self.last_path = "B"
            attn, next_carry, slab = self._attention(
                q,
                sliding_kv,
                comp_live,
                mask_sel,
                cos,
                sin,
                carry=state.sliding_carry,
                kv_actual=state.kv_actual,
                real_len=real_len,
            )
        if export is not None:
            self._export_csa(export, entries, keys, slab, state, real_len)
        # DS41F-0067: what a V4.1 Reuse layer reads from its source this chunk (path A: the top-k into this state's slab)
        self.published = dict(path=self.last_path, idx=idx if use_sparse else None, entry_count0=int(state.entry_count))
        state.entry_count += n_new
        state.kv_actual += real_len
        self._update_in_place(state.sliding_carry, next_carry)
        return self._o_proj(attn)

    # ---- export into the contract's unified caches (M5b) -------------------------------------------------------
    def _write_rm(self, cache, block_tile, batch_idx: int, row: int):
        """Write ``block_tile`` [1, 1, H, W] (TILE, module dtype) at unified row ``row`` of batch ``batch_idx`` of a
        bf16 ROW_MAJOR ND-sharded cache, identically on every chip. ``update_padded_kv_cache`` derives a per-chip
        offset from ``kv_actual_global`` and the chip's SP coordinate; with ``kv_actual_global = r * sp`` and
        ``r % piece == 0`` every chip lands on local row ``r`` (the writer kernel's slab arithmetic), so the block is
        cut into ``piece``-row pieces, the largest of 128 / 64 / 32 that divides both ``row`` and ``H`` (128 for the
        engine's 5120-token chunks: 1280 entries per chunk)."""
        H = int(block_tile.shape[2])
        assert row + H <= int(cache.shape[2]), f"unified cache too small: rows [{row}, {row + H}) into {cache.shape[2]}"
        piece = self._piece_rows(H, row, int(cache.shape[2]))
        self._write_rm_pieces(cache, self._rm_pieces(block_tile, piece, cache.dtype), batch_idx, row)

    @staticmethod
    def _piece_rows(H: int, row: int, cache_rows: int) -> int:
        """Rows per ``update_padded_kv_cache`` call for an H-row block at ``row``: the whole block when it is aligned
        (row % H == 0 and cache rows % H == 0: the chunk at slab row 0, an entries block at a multiple of its height,
        the carry at S + CAP), else the largest of 128 / 64 / 32 dividing both."""
        assert row % ttnn.TILE_SIZE == 0 and H % ttnn.TILE_SIZE == 0, (row, H)
        if row % H == 0 and cache_rows % H == 0:
            return H
        piece = 128
        while row % piece or H % piece:
            piece //= 2
        return piece

    def _rm_pieces(self, block_tile, piece: int, dtype) -> list:
        """The chunk-invariant half of a unified-cache write (device ops only, so an island can prepare them): typecast
        to the cache dtype, TILE -> ROW_MAJOR, cut into ``piece``-row pieces."""
        H, W = int(block_tile.shape[2]), int(block_tile.shape[3])
        assert H % piece == 0, (H, piece)
        src = block_tile if block_tile.dtype == dtype else ttnn.typecast(block_tile, dtype)
        rm = ttnn.to_layout(src, ttnn.ROW_MAJOR_LAYOUT)
        if H == piece:
            return [rm]
        return [ttnn.slice(rm, [0, 0, j * piece, 0], [1, 1, (j + 1) * piece, W]) for j in range(H // piece)]

    def _write_rm_pieces(self, cache, pieces: list, batch_idx: int, row: int) -> None:
        """The eager half: one ``update_padded_kv_cache`` per piece at rows ``row + j * piece`` of batch ``batch_idx``."""
        piece = int(pieces[0].shape[2])
        assert row % piece == 0 and int(cache.shape[2]) % piece == 0, (row, piece, cache.shape)
        for j, part in enumerate(pieces):
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                cache,
                part,
                slot_idx=int(batch_idx),
                layer_idx=0,
                num_layers=1,
                kv_actual_global=(row + j * piece) * self.sp_factor,
                cluster_axis=self.sp_axis,
            )

    # ---- PATH A3: the attention as two trace islands + eager glue (DS4F-0246: host-issue bound on the galaxy) --------
    # forward == prepare_chunk (eager scalar pushes) -> forward_pre (island) -> glue_chunk (eager: cache/slab/mask writes)
    #         -> forward_attn (island, all shapes chunk-invariant) -> epilogue_chunk (eager: exports, counters).
    def traceable(self) -> bool:
        # PREFILL_CSA_ISLANDS=0: keep the fused scorer but run the attention eagerly (A/B switch, DS4F-0262 attribution)
        return self.sparse_path and self.fused_indexer and os.environ.get("PREFILL_CSA_ISLANDS", "1") == "1"

    def trace_ready(self, state) -> bool:
        """The islands run the sparse path: only once the context holds a full window and top-k worth of entries."""
        rate = self.compressor.compress_rate
        return int(state.kv_actual) >= max(self.sliding_window, self.indexer.topk * rate)

    def precreate_constants(self, state, seq_local: int, real_len: int) -> None:
        """Allocate every lazily-built constant the eager glue / reset touches BEFORE any island is captured: a tensor
        allocated after a capture can sit on addresses the captured trace's intermediates reuse, and a replay then
        overwrites it (DS4F-0248 class). The zeros block (mask columns of the previous chunk), the rate-4 cut block, and
        the -inf reset constant are the ones the glue and reset_slot create on first use."""
        rate = self.compressor.compress_rate
        self._score_mask(state, seq_local)
        self.indexer._zeros_block_tile(seq_local, real_len // rate)
        self.indexer._chunk_cut_mask_tile(seq_local, real_len // rate)
        self.indexer._chunk_cut_mask(seq_local, real_len // rate)
        key = (id(self.device), tuple(state.score_mask.shape))
        if TtCSA._SHARED_NEG_INF.get(key) is None:
            TtCSA._SHARED_NEG_INF[key] = self._from_torch(torch.full(tuple(state.score_mask.shape), float("-inf")))
        if state.slab_rm is None:
            self._slab_alloc(state)
        self._window_indices(seq_local)
        heads_local = self.num_heads // self.tp_factor
        self._sink_column(self.tp_factor > 1 and heads_local % C.TILE != 0)
        self._h128_export()
        if self.indexer._wq_b_all is None:
            self.indexer._wq_b_all = self.indexer._to_tt_linear_weight(
                self.indexer._host_q_b_proj_weight, tp_shard_dim=None, cache_name="wq_b_all"
            )
        self.precreate_ring_consts(int(real_len))
        if _TRACED_CHUNK0:
            self._chunk0_perm(seq_local)
            self._sentinel_block(seq_local)
        self._entries_per_chunk = int(seq_local) * self.sp_factor // rate
        self._entry_row_mask(self._entries_per_chunk)

    # one per (device, rows): every CSA layer of the model masks the same rows of the same chunk, so the host writes it
    # once per chunk (SharedScalar semantics: ``value`` = the number of leading ones rows)
    _SHARED_ROW_MASK: dict = {}

    def _entry_row_mask(self, n_rows: int):
        """The persistent [1, 1, n_rows, 1] bf16 0/1 row mask island A2 multiplies the chunk's entries / keys by; ones for
        the real entries, zeros past them. Allocated before any capture (precreate_constants) -- DS4F-0262 class."""
        key = (id(self.device), int(n_rows))
        ent = TtCSA._SHARED_ROW_MASK.get(key)
        if ent is None:
            buf = self._from_torch(torch.ones(1, 1, int(n_rows), 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            ent = SharedScalar(buf)
            ent.value = int(n_rows)
            TtCSA._SHARED_ROW_MASK[key] = ent
        return ent.buf

    def _push_entry_row_mask(self, real_len: int) -> None:
        """Eager, before island A2 replays: ones for the ceil(real_len / rate) real entry rows of this chunk, zeros after
        (a ragged FINAL chunk on the islands, DS4F-0268); skipped when the buffer already holds that split."""
        n_rows = getattr(self, "_entries_per_chunk", None)
        if n_rows is None:
            return
        rate = self.compressor.compress_rate
        n_real = min(int(n_rows), -(-int(real_len) // rate))
        ent = TtCSA._SHARED_ROW_MASK[(id(self.device), int(n_rows))]
        if ent.value == n_real:
            return
        t = torch.zeros(1, 1, int(n_rows), 1)
        t[:, :, :n_real] = 1.0
        host = self._from_torch(t, dtype=ent.buf.dtype, layout=ent.buf.layout, on_device=False)
        ttnn.copy_host_to_device_tensor(host, ent.buf)
        ent.value = n_real

    def prepare_chunk(self, state, real_len: int) -> None:
        """Eager, before the islands replay: push this chunk's position scalars into the persistent buffers the traced
        ops read (value-cached -> no host write happens inside a capture that follows a matching prepare)."""
        rate = self.compressor.compress_rate
        self._push_entry_row_mask(int(real_len))
        self._push_scalar(self._slab_index[1], state.kv_actual)
        fwp = state.entry_count * rate
        self.compressor._push_scalar(self.compressor._entry_index_full[1], fwp // rate)
        self.indexer.compressor._push_scalar(self.indexer.compressor._entry_index_full[1], fwp // rate)

    def forward_pre(self, hidden_states, state, real_len: int, _t=None):
        """Island A1 (chunk-invariant shapes; reads the persistent scalar buffers): rope gather, q / kv stems, both
        compressors (priors updated in place), the SP gather of the chunk's K rows and the next carry slice.
        -> (q, q_latent, sliding_kv_gathered, next_carry, entries, keys, cos, sin), all persistent island outputs."""
        rate = self.compressor.compress_rate
        _t = _t or (
            lambda name: None
        )  # DS4F-0300 PREFILL_A1_OPTIME: per-step timer (eager only, never inside a capture)
        cos, sin = self._rope_gather(self._slab_rope, self._rope_index(self._slab_index, state.kv_actual))
        _t("rope")
        q, q_latent = self._q_stem(hidden_states, cos, sin, return_latent=True)
        _t("q_stem")
        sliding_kv = self._kv_stem(hidden_states, cos, sin)
        _t("kv_stem")
        fwp = state.entry_count * rate
        entries, _, new_prior_c = self.compressor(hidden_states, real_len, fwp, state.prior_c, need_mask=False)
        _t("compressor")
        keys, _, new_prior_i = self.indexer.compressor(hidden_states, real_len, fwp, state.prior_i, need_mask=False)
        _t("idx_compressor")
        for persistent, new in zip(state.prior_c + state.prior_i, new_prior_c + new_prior_i):
            self._update_in_place(persistent, new)
        _t("priors")
        if self.sp_factor > 1:
            sliding_kv = ttnn.experimental.all_gather_async(
                sliding_kv,
                dim=2,
                multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.sp_axis),
                barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.sp_axis),
                num_links=self.ccl_num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=self.tp_ccl_topology,
                cluster_axis=self.sp_axis,
            )
        _t("sp_gather")
        seq_len = hidden_states.shape[2] * self.sp_factor
        start, end = self._carry_index[self._carry_key(real_len)]
        next_carry = ttnn.slice(sliding_kv, start, end, slice_dim=2, num_devices=seq_len // self.sliding_window)
        # ROW_MAJOR bf16 copies for the slab (each lands in ONE update_padded_kv_cache in glue_chunk): the chunk's K rows,
        # this chunk's entries, the previous chunk's carry (state.sliding_carry is still the previous chunk's here)
        _t("carry_slice")
        kv_rm = self._rm_pieces(sliding_kv, int(sliding_kv.shape[2]), ttnn.bfloat16)[0]
        _t("kv_rm")
        entries_rm = self._rm_pieces(entries, int(entries.shape[2]), ttnn.bfloat16)[0]
        _t("entries_rm")
        carry_rm = self._rm_pieces(state.sliding_carry, self.sliding_window, ttnn.bfloat16)[0]
        _t("carry_rm")
        return q, q_latent, sliding_kv, next_carry, entries, keys, cos, sin, kv_rm, entries_rm, carry_rm

    def glue_chunk(self, state, outs, real_len: int, export=None) -> None:
        """Eager, between the islands: this chunk's entries / keys into the working caches, the slab rows the sparse
        gather reads (carry, chunk, entries), and the static scorer's mask: the previous chunk's cut block becomes 0,
        this chunk's [entry_count, E) columns get the rate-4 cut."""
        q, q_latent, sliding_kv_g, next_carry, entries, keys, cos, sin, kv_rm, entries_rm, carry_rm = outs
        rate = self.compressor.compress_rate
        n_new = real_len // rate
        seq_pad_global = sliding_kv_g.shape[2]
        S_l = q.shape[2]
        if (
            state.entry_count + entries.shape[2] <= state.compressed_kv.shape[2]
        ):  # DS4F-0295: compact dense cache ends here
            ttnn.kv_cache.fill_cache_for_user_(state.compressed_kv, entries, 0, update_idx=state.entry_count)
        ttnn.kv_cache.fill_cache_for_user_(state.index_k, keys, 0, update_idx=state.entry_count)
        self._slab_write_rm(state, entries_rm, seq_pad_global + state.entry_count)
        self._slab_write_rm(state, kv_rm, 0)
        self._slab_write_rm(state, carry_rm, seq_pad_global + self._slab_cap)
        mask = self._score_mask(state, S_l)
        if state.entry_count > state.mask_zeroed_upto:
            # every entry before this chunk is fully visible now (covers an eager chunk 0 that never touched the mask)
            c0, n = state.mask_zeroed_upto, state.entry_count - state.mask_zeroed_upto
            ttnn.experimental.slice_write(
                self.indexer._zeros_block_tile(S_l, n),
                mask,
                start=[0, 0, 0, c0],
                end=[1, 1, S_l, c0 + n],
                step=[1, 1, 1, 1],
            )
            state.mask_zeroed_upto = state.entry_count
        if n_new > 0:
            # tile-round the cut block's width (DS4F-0268): a ragged final chunk's n_new = real_len // 4 is arbitrary and every
            # distinct width compiled a new slice_write program (~3 s host, once per length); the extra columns belong to
            # entries past the real ones, whose tokens no real query can see, so the cut leaves them -inf anyway
            n_cut = min(-(-n_new // ttnn.TILE_SIZE) * ttnn.TILE_SIZE, int(entries.shape[2]))
            if _RAGGED_FULL_CUT:
                # DS4F-0300: the FULL-width cut for every chunk -- the captured constant (built before the islands), one
                # slice_write program for every tail length, no per-request host build + upload of a [S_l, n_cut] mask per
                # CSA layer. Same visibility for every real query: the cut shows entry j to row s only when 4j + 3 <= s, so
                # the columns past n_new (entries beyond the real tokens) stay hidden from rows < real_len; the slot's next
                # prompt re-initialises the mask (reset_slot copies the -inf constant).
                n_cut = int(entries.shape[2])
            full_width = n_cut == int(
                entries.shape[2]
            )  # the captured (full-chunk) width: its constant predates the islands
            cut = self.indexer._chunk_cut_mask_tile(S_l, n_cut, cache=full_width)
            ttnn.experimental.slice_write(
                cut,
                mask,
                start=[0, 0, 0, state.entry_count],
                end=[1, 1, S_l, state.entry_count + n_cut],
                step=[1, 1, 1, 1],
            )
            if not full_width:
                ttnn.deallocate(cut)

    # The additive score mask [1,1,S_l,cap] of a slot has the SAME content in every CSA layer (it is a function of the slot's
    # entry_count / n_new only), so one tensor per (device, slot, shape) serves all 21 layers: 99 MB instead of 2.1 GB per
    # slot at 128k with a 10,240 chunk (DRAM ran out at 32.2 of 32.6 GB per chip). Every layer's glue re-writes the same
    # columns each chunk (idempotent, 2 small writes) and every layer's reset copies the same -inf constant into it.
    _SHARED_SCORE_MASKS: dict = {}
    _SHARED_NEG_INF: dict = {}

    def _score_mask(self, state, S_l: int):
        if state.score_mask is None:
            cap = int(state.index_k.shape[2])
            key = (id(self.device), int(getattr(state, "slot", 0)), int(S_l), cap)
            mask = TtCSA._SHARED_SCORE_MASKS.get(key)
            if mask is None:
                mask = TtCSA._SHARED_SCORE_MASKS[key] = self._from_torch(torch.full((1, 1, S_l, cap), float("-inf")))
            state.score_mask = mask
            state.mask_zeroed_upto = 0
        return state.score_mask

    def reset_score_mask(self, state) -> None:
        """A new prompt in this slot: every entry column back to -inf (device copy from a constant, no host write)."""
        if state.score_mask is None:
            return
        key = (id(self.device), tuple(state.score_mask.shape))
        const = TtCSA._SHARED_NEG_INF.get(key)
        if const is None:
            const = TtCSA._SHARED_NEG_INF[key] = self._from_torch(
                torch.full(tuple(state.score_mask.shape), float("-inf"))
            )
        ttnn.copy(const, state.score_mask)
        state.mask_zeroed_upto = 0

    # DS4F-0300: chunk 0 replays a second A2 island (PREFILL_TRACED_CHUNK0=1) whose index rows are repacked per query
    supports_chunk0_island = True

    def _chunk0_perm(self, seq_local: int):
        """[1, 1, S_l, W + K] uint32 ROW_MAJOR per SP chip: the chunk-0 repacking of the sparse attention's index rows
        ``[window W | top-k K]`` into ``[valid window | valid top-k | sentinels]`` (sparse_sdpa reads sentinels only as a
        contiguous tail). At chunk 0 both counts are STATIC per global row s: the window holds min(W, s + 1) real keys (the
        LAST ones of the row: earlier slots point at the carry, i.e. the previous request) and the top-k min(K, (s + 1) // 4)
        valid entries (the cut shows entry j iff 4j + 3 <= s; topk_large_indices puts the -inf picks, as sentinels, after
        them). Index W + K = the sentinel block appended by _chunk0_pack. Rows with a full window and top-k: identity.
        """
        key = ("chunk0_perm", seq_local)
        dev = self.__dict__.setdefault("_chunk0_consts", {}).get(key)
        if dev is None:
            S = seq_local * self.sp_factor
            W, K = self.sliding_window, self.indexer.topk
            rate = self.compressor.compress_rate
            perm = torch.arange(W + K, dtype=torch.int64).view(1, -1).repeat(S, 1)
            for r in range(min(S, K * rate)):
                w, k = min(W, r + 1), min(K, (r + 1) // rate)
                row = list(range(W - w, W)) + list(range(W, W + k))
                perm[r] = torch.tensor(row + [W + K] * (W + K - len(row)), dtype=torch.int64)
            dev = self._chunk0_consts[key] = self._from_torch(
                perm.to(torch.int32).view(1, 1, S, W + K),
                mesh_mapper=self._mesh_mapper(sp_dim=2),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
        return dev

    def _sentinel_block(self, seq_local: int):
        """[1, 1, S_l, 32] uint32 ROW_MAJOR of sparse_sdpa's sentinel 0xFFFFFFFF (the gather source of the repacked tail)."""
        key = ("chunk0_sent", seq_local)
        dev = self.__dict__.setdefault("_chunk0_consts", {}).get(key)
        if dev is None:
            S = seq_local * self.sp_factor
            dev = self._chunk0_consts[key] = self._from_torch(
                torch.full((1, 1, S, ttnn.TILE_SIZE), -1, dtype=torch.int32),
                mesh_mapper=self._mesh_mapper(sp_dim=2),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
        return dev

    def _chunk0_pack(self, idx, seq_local: int):
        cat = ttnn.concat([idx, self._sentinel_block(seq_local)], dim=3)
        out = ttnn.gather(cat, 3, index=self._chunk0_perm(seq_local))
        ttnn.deallocate(cat)
        return out

    def capacity_buckets(self, state, seq_local: int) -> list:
        """DS4F-0300: the scorer widths (key-cache columns) of this slot's extra A2 islands, ascending, all below the full
        capacity: 16384 and the multiples of PREFILL_CSA_BUCKET_STEP, keeping those a traced chunk can use (>= the first
        traced chunk's need: topk entries + one chunk's entries + the sp*S_l phantom columns). Empty when disabled."""
        if not _CAP_BUCKETS:
            return []
        full = (int(state.index_k.shape[2]) // 64) * 64
        chunk = int(seq_local) * self.sp_factor
        lo = self.indexer.topk + chunk // self.compressor.compress_rate + chunk
        step = max(64, (_BUCKET_STEP // 64) * 64)
        cands = {16384} | set(range(step, full, step))
        return sorted(b for b in cands if lo <= b < full and b % 64 == 0)

    def bucket_need(self, state, chunk: int) -> int:
        """Scorer width a chunk of ``chunk`` (padded) tokens needs: every column the score mask may hold finite (the
        entries before the chunk + the chunk's full-width rate-4 cut) plus the scorer's sp*S_l = chunk phantom columns.
        """
        chunk = int(chunk)
        return int(state.entry_count) + chunk // self.compressor.compress_rate + chunk

    def forward_attn(
        self, hidden_states, outs, state, real_len: int, chunk0: bool = False, _t=None, kv_bucket: int | None = None
    ):
        """Island A2 (chunk-invariant): the static fused scorer + top-k over the whole key cache (or its first
        ``kv_bucket`` columns, DS4F-0300 capacity buckets), the sparse gather over the persistent slab, the TP head<->seq
        transposes, V's un-RoPE and the output projection -> y; plus the static halves of the export (H128-rotated index
        keys, the window ring rows, the pending-state block), so the eager epilogue is only writes.
        -> (y, k_rot, ring, pending_block)."""
        q, q_latent, sliding_kv_g, _nc, entries, keys, cos, sin = outs[:8]
        _t = _t or (lambda name: None)
        idx = self.indexer.select_indices_static(
            q_latent, hidden_states, cos, sin, state.index_k, state.score_mask, kv_bucket=kv_bucket
        )
        _t("scorer_topk")
        attn = self._sparse_core(q, idx, cos, sin, state.slab_rm, seq_len=sliding_kv_g.shape[2], chunk0=chunk0)
        _t("sparse_core")
        y = self._o_proj(attn)
        _t("o_proj")
        # export prep (contract dtypes from kv_contract): rotated index keys (bfp8 tiles), the unified rows as RM pieces
        # -- entries land at unified row 128 + entry_count, so their pieces are 128 rows (gcd of 128 + k*1280 and 1280);
        # the ring (rows [0, 128)) and the pending block (32 rows at row 0) are one piece each
        # DS4F-0271 / DS4F-0274: a ragged FINAL chunk on the islands (DS4F-0268) computes the padded chunk's entries / keys,
        # and the migration's row range hands the decode ring 128 index-key rows past the real entries. Zero them at the
        # source: one traced W-broadcast multiply per tensor by the per-row 0/1 mask prepare_chunk pushed for this chunk
        # (all ones on a full chunk). The eager alternative -- zero writes per 32-row piece per layer -- cost 10-12 s of
        # host issue per NEW ragged length (launch 17).
        mask = self._entry_row_mask(int(entries.shape[2]))
        assert int(keys.shape[2]) == int(entries.shape[2]), (keys.shape, entries.shape)
        entries = ttnn.multiply(entries, mask if mask.dtype == entries.dtype else ttnn.typecast(mask, entries.dtype))
        keys = ttnn.multiply(keys, mask if mask.dtype == keys.dtype else ttnn.typecast(mask, keys.dtype))
        k_rot = ttnn.matmul(keys, self._h128_export(), memory_config=self.memory_config)
        k_rot = self._rm_pieces_dtype_only(k_rot, self._contract_dtype("csa_index_k"))
        ent_pieces = self._rm_pieces(entries, self.sliding_window, self._contract_dtype("csa_unified"))
        ring = self._ring_rows(
            sliding_kv_g, state.sliding_carry, state.kv_actual, real_len
        )  # k_prev = 0 on full chunks
        ring_rm = self._rm_pieces(ring, self.sliding_window, self._contract_dtype("csa_unified"))[0]
        _t("export_prep")
        pblock = self._pending_block(state)
        pblock_rm = self._rm_pieces(pblock, int(pblock.shape[2]), self._contract_dtype("csa_pending"))[0]
        _t("pending")
        return (y, k_rot, ring_rm, pblock_rm, *ent_pieces)

    @staticmethod
    def _rm_pieces_dtype_only(t, dtype):
        return t if t.dtype == dtype else ttnn.typecast(t, dtype)

    @staticmethod
    def _contract_dtype(name: str):
        from models.demos.deepseek_v3_d_p.tt.v4 import kv_contract as kc

        return {"bf16_rm": ttnn.bfloat16, "bfp8_tile": ttnn.bfloat8_b, "bfp4_tile": ttnn.bfloat4_b}[
            kc.spec(name).dtype_tag
        ]

    def epilogue_chunk(self, state, outs, a2, export, real_len: int) -> None:
        """Eager, after the islands: the contract exports, all prepared in A2 -> 10 + 1 + 1 ``update_padded_kv_cache``
        and one ``fill_cache_for_user_`` per layer -- and the counters."""
        next_carry = outs[3]
        sliding_kv_g = outs[2]
        y, k_rot, ring_rm, pblock_rm = a2[:4]
        ent_pieces = list(a2[4:])
        rate = self.compressor.compress_rate
        full = int(real_len) == int(sliding_kv_g.shape[2])
        entries_total = int(sliding_kv_g.shape[2]) // rate  # entries the padded chunk wrote (1280 for a 5120 chunk)
        if export is not None:
            unified, index_k, batch_idx = export[:3]
            pending = export[3] if len(export) > 3 else None
            assert unified.dtype == ent_pieces[0].dtype and index_k.dtype == k_rot.dtype, (unified.dtype, index_k.dtype)
            # a ragged FINAL chunk on the traced path (DS4F-0268) still writes every entry / key piece of the padded
            # chunk: the rows past ceil(real_len / rate) sit beyond the migrated range (128 + ceil(S / 4) rows), are -inf
            # in the score mask (glue zeroes only the real columns) and are overwritten by the slot's next prompt
            self._write_rm_pieces(unified, ent_pieces, batch_idx, self.sliding_window + int(state.entry_count))
            ttnn.kv_cache.fill_cache_for_user_(index_k, k_rot, int(batch_idx), update_idx=int(state.entry_count))
            if full:
                self._write_rm_pieces(unified, [ring_rm], batch_idx, 0)
            else:
                # the captured ring is the padded chunk's last 128 rows; re-derive the real ones (transient constants)
                ring = self._ring_rows(
                    sliding_kv_g, state.sliding_carry, int(state.kv_actual), int(real_len), transient=True
                )
                ring_rm_real = self._rm_pieces(ring, self.sliding_window, self._contract_dtype("csa_unified"))[0]
                self._write_rm_pieces(unified, [ring_rm_real], batch_idx, 0)
                for t in (ring, ring_rm_real):
                    if t is not None:
                        ttnn.deallocate(t)
                # the padded chunk's entries / keys past the real ones are ZERO already: island A2 multiplies both by the
                # per-row mask prepare_chunk set for this chunk (DS4F-0271 / DS4F-0274), so no eager zero writes here
            if pending is not None and full and real_len % rate == 0:
                # a ragged chunk's pending block would be the padded chunk's; the decode ring does not consume csa_pending
                # for a final chunk (PREFILL_KV_TABLE_PENDING=0), so it is skipped rather than recomputed
                self._write_rm_pieces(pending, [pblock_rm], batch_idx, 0)
        state.entry_count += real_len // rate
        state.kv_actual += real_len
        # NOT _update_in_place: that deallocates its source, and next_carry is island A1's PERSISTENT output
        ttnn.copy(next_carry, state.sliding_carry)

    def _sparse_core(self, q, topk_idx, cos, sin, slab_rm, *, seq_len: int, chunk0: bool = False):
        """The chunk-invariant heart of path A: indices [window | top-k] -> TP head->seq transpose -> sparse_sdpa over
        the slab (fixed T) -> back -> V un-RoPE. Shared by the eager path (_attention_sparse) and island A2."""
        batch, seq_local = q.shape[0], q.shape[2]
        heads_local = self.num_heads // self.tp_factor
        ent = ttnn.typecast(topk_idx, ttnn.int32)
        ent = ttnn.add(ent, seq_len)  # entries start at slab row S
        ent = ttnn.typecast(ent, ttnn.uint32)
        if ent.layout != ttnn.ROW_MAJOR_LAYOUT:
            ent = ttnn.to_layout(ent, ttnn.ROW_MAJOR_LAYOUT)
        idx = ttnn.concat([self._window_indices(seq_local), ent], dim=3)  # [1, 1, S_l, 128 + topk]
        if chunk0:
            # chunk 0 (DS4F-0300): drop the window slots that point at the carry and the top-k slots past the row's valid
            # count (whose sentinel the + seq_len above turned into a real row index), as one static gather
            packed = self._chunk0_pack(idx, seq_local)
            ttnn.deallocate(idx)
            idx = packed
        transpose = self.tp_factor > 1 and heads_local % ttnn.TILE_SIZE != 0
        if transpose:
            q = ttnn.experimental.all_to_all_async_generic(
                q,
                in_dim=1,
                out_dim=2,
                num_links=((1 if self.ccl_num_links != 1 else 2) if getattr(self, "_jw_eager", False) else self.ccl_num_links),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cluster_axis=self.tp_axis,
            )
            idx = ttnn.mesh_partition(idx, dim=2, cluster_axis=self.tp_axis)
        q_rm = ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT)
        out = ttnn.transformer.sparse_sdpa(
            q_rm,
            slab_rm,
            idx,
            self.head_dim,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=self.scaling,
            k_chunk_size=128,
            cache_batch_idx=0,
            attention_sink=self._sink_column(transpose),
        )
        out = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
        if transpose:
            out = ttnn.experimental.all_to_all_async_generic(
                out,
                in_dim=2,
                out_dim=1,
                num_links=((1 if self.ccl_num_links != 1 else 2) if getattr(self, "_jw_eager", False) else self.ccl_num_links),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cluster_axis=self.tp_axis,
            )
        nope_dim = self.head_dim - self.rope_head_dim
        if _jw_prope_ok(out):  # jw: in-place un-RoPE on the rope tiles only (bit-identical)
            from models.demos.deepseek_v3_d_p.tt.v41.jw_prope import partial_rope_

            return partial_rope_(out, cos, ttnn.neg(sin), self.trans_mat)
        nope = ttnn.slice(out, [0, 0, 0, 0], [batch, heads_local, seq_local, nope_dim])
        rope = ttnn.slice(out, [0, 0, 0, nope_dim], [batch, heads_local, seq_local, self.head_dim])
        rope = ttnn.experimental.rotary_embedding_llama(rope, cos, ttnn.neg(sin), self.trans_mat, is_decode_mode=False)
        return ttnn.concat([nope, rope], dim=-1)

    # ---- PATH A: sparse attention over [window | top-k entries] ---------------------------------------------------
    def _window_indices(self, seq_local: int):
        """[1, 1, S_l, 128] uint32 ROW_MAJOR, per SP chip: slab rows of the 128 keys ending at each query. The slab is
        ``[chunk S | entries CAP | carry 128]``: chunk-local token t sits at row t, the previous chunk's token
        (chunk_start - 128 + j) at row S + CAP + j. SP chip r owns tokens r*S_l .. ."""
        dev = self._window_idx_dev.get(seq_local)
        if dev is None:
            S = seq_local * self.sp_factor
            carry_base = S + self._slab_cap
            t = (
                torch.arange(S, dtype=torch.int64).view(S, 1)
                - (self.sliding_window - 1)
                + torch.arange(self.sliding_window, dtype=torch.int64).view(1, -1)
            )  # token index of each window key, negative = in the carry
            win = torch.where(t >= 0, t, carry_base + t + self.sliding_window).to(torch.int32).view(1, 1, S, -1)
            dev = self._window_idx_dev[seq_local] = self._from_torch(
                win, mesh_mapper=self._mesh_mapper(sp_dim=2), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            )
        return dev

    def _slab_alloc(self, state):
        """The path A slab: bf16 ROW_MAJOR, ND-sharded over the DRAM banks exactly like the export caches (the same
        `update_padded_kv_cache` writer), rows = 128 carry + one chunk + the compressed capacity."""
        from models.demos.deepseek_v3_d_p.tt.v4 import kv_cache as kvc

        # layout [chunk S | entries CAP | carry 128]: the chunk lands in ONE write at row 0, an entries block in one
        # write at S + entry_count (both multiples of 1280), the carry at S + CAP; rows a multiple of S so the whole-chunk
        # write is legal (update_padded_kv_cache: cache rows % input rows == 0)
        S = self._slab_chunk_tokens
        rows = (
            S + int(self._slab_cap) + self.sliding_window
        )  # the full capacity (compressed_kv may be compact, DS4F-0295)
        rows = -(-rows // S) * S
        mesh_shape = tuple(self.device.shape) if self.is_mesh else (1, 1)
        state.slab_rm = kvc.alloc_rm_nd_cache(
            self.device, rows, self.head_dim, mesh_shape=mesh_shape, sp_axis=self.sp_axis, sp_factor=self.sp_factor
        )
        return state.slab_rm

    def _slab_write(self, state, block_tile, row: int):
        """Write ``block_tile`` [1,1,H,512] (TILE) at slab row ``row`` (identically on every chip)."""
        if state.slab_rm is None:
            self._slab_alloc(state)
        self._write_rm(state.slab_rm, block_tile, 0, row)

    def _slab_write_rm(self, state, rm_block, row: int):
        """Write an already ROW_MAJOR bf16 block (prepared inside an island) at slab row ``row`` in one call."""
        if state.slab_rm is None:
            self._slab_alloc(state)
        self._write_rm_pieces(state.slab_rm, [rm_block], 0, row)

    def _sink_column(self, all_heads: bool):
        """[1, 1, H, 32] bf16 TILE: each head's sink / scale in column 0 (sparse_sdpa's attention_sink contract). All
        heads replicated when the op runs on the head-gathered q, else this chip's TP shard of heads."""
        dev = self._sink_col_dev.get(all_heads) if isinstance(self._sink_col_dev, dict) else None
        if dev is None:
            if not isinstance(self._sink_col_dev, dict):
                self._sink_col_dev = {}
            col = (
                self._sinks_over_scale_host.view(1, 1, self.num_heads, 1).expand(1, 1, self.num_heads, 32).contiguous()
            )
            dev = self._sink_col_dev[all_heads] = self._from_torch(
                col, mesh_mapper=None if all_heads else self._mesh_mapper(tp_dim=2)
            )
        return dev

    def _attention_sparse(self, q, sliding_kv, compressed_kv, topk_idx, cos, sin, carry, real_len: int, state=None):
        """Path A. Same inputs as ``_attention`` but the indexer's top-k INDICES instead of its mask: builds the
        row-major slab ``[carry | chunk (SP-gathered) | live entries]``, per-query indices ``[window 128 | top-k]``
        (all valid, so no sentinels), transposes the TP sharding from heads to sequence around the op (sparse_sdpa
        wants H % 32 == 0), adds the sink, and undoes V's RoPE exactly like path B. Returns ``(attn, next_carry, slab)``.
        """
        batch, seq_local = q.shape[0], q.shape[2]
        seq_len = seq_local * self.sp_factor
        heads_local = self.num_heads // self.tp_factor
        if self.sp_factor > 1:
            sliding_kv = ttnn.experimental.all_gather_async(
                sliding_kv,
                dim=2,
                multi_device_global_semaphore=self.tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=self.sp_axis),
                barrier_semaphore=self.tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=self.sp_axis),
                num_links=self.ccl_num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=self.tp_ccl_topology,
                cluster_axis=self.sp_axis,
            )
        start, end = self._carry_index[self._carry_key(real_len)]
        next_carry = ttnn.slice(sliding_kv, start, end, slice_dim=2, num_devices=seq_len // self.sliding_window)

        # the slab, row-major for the gather kernel: rows [0,128) carry, [128, 128+S) this chunk, then the entries
        # (already appended by forward). Persistent + ND-sharded like the export caches; written in place with
        # update_padded_kv_cache, so only this chunk's 128 + S rows move here (v1 re-tilized the whole slab per chunk).
        self._slab_write(state, sliding_kv, 0)
        self._slab_write(state, carry, seq_len + self._slab_cap)
        kv_rm = state.slab_rm
        # indices: window rows (constant per chip) ++ entry rows (top-k + the slab offset of the entries)
        ent = ttnn.typecast(topk_idx, ttnn.int32)
        ent = ttnn.add(ent, seq_len)  # entries start at slab row S
        ent = ttnn.typecast(ent, ttnn.uint32)
        if ent.layout != ttnn.ROW_MAJOR_LAYOUT:
            ent = ttnn.to_layout(ent, ttnn.ROW_MAJOR_LAYOUT)
        idx = ttnn.concat([self._window_indices(seq_local), ent], dim=3)  # [1, 1, S_l, 128 + topk]
        # q: sparse_sdpa wants H % 32 == 0 per chip; at TP 4 the head shard is 16, so transpose the TP sharding from heads
        # to sequence with one all-to-all (mla.py _sparse_mla pattern: each chip sends its destination sequence quarter,
        # receives every head quarter), split the (TP-identical) indices the same way, and invert after the op.
        transpose = self.tp_factor > 1 and heads_local % ttnn.TILE_SIZE != 0
        if transpose:
            q = ttnn.experimental.all_to_all_async_generic(
                q,
                in_dim=1,
                out_dim=2,
                num_links=((1 if self.ccl_num_links != 1 else 2) if getattr(self, "_jw_eager", False) else self.ccl_num_links),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cluster_axis=self.tp_axis,
            )  # [1, H, S_l/tp, Dh]
            idx = ttnn.mesh_partition(idx, dim=2, cluster_axis=self.tp_axis)
        q_rm = ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT)
        out = ttnn.transformer.sparse_sdpa(
            q_rm,
            kv_rm,
            idx,
            self.head_dim,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=self.scaling,
            k_chunk_size=128,
            cache_batch_idx=0,  # the slab is an ND-sharded [1,1,T,512] cache; the op wants the slot named for that layout
            attention_sink=self._sink_column(transpose),
        )  # [1, H or H_l, rows, head_dim] ROW_MAJOR
        out = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
        if transpose:
            out = ttnn.experimental.all_to_all_async_generic(
                out,
                in_dim=2,
                out_dim=1,
                num_links=((1 if self.ccl_num_links != 1 else 2) if getattr(self, "_jw_eager", False) else self.ccl_num_links),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cluster_axis=self.tp_axis,
            )  # back to [1, H_l, S_l, Dh]
        nope_dim = self.head_dim - self.rope_head_dim
        if _jw_prope_ok(out):  # jw: in-place un-RoPE on the rope tiles only (bit-identical)
            from models.demos.deepseek_v3_d_p.tt.v41.jw_prope import partial_rope_

            return partial_rope_(out, cos, ttnn.neg(sin), self.trans_mat), next_carry, sliding_kv
        nope = ttnn.slice(out, [0, 0, 0, 0], [batch, heads_local, seq_local, nope_dim])
        rope = ttnn.slice(out, [0, 0, 0, nope_dim], [batch, heads_local, seq_local, self.head_dim])
        rope = ttnn.experimental.rotary_embedding_llama(rope, cos, ttnn.neg(sin), self.trans_mat, is_decode_mode=False)
        return ttnn.concat([nope, rope], dim=-1), next_carry, sliding_kv

    def _h128_export(self):
        """[1, 1, 128, 128] the contract's index-key rotation H128 / sqrt(128), built once, bf16 TILE, replicated."""
        m = self.__dict__.get("_h128_dev")
        if m is None:
            from models.demos.deepseek_v3_d_p.tt.v4 import kv_contract as kc

            r = kc.index_key_rotation()
            m = self._h128_dev = self._from_torch(r.view(1, 1, *r.shape))
        return m

    def _export_csa(self, export, entries, keys, slab, state, real_len):
        """``export = (csa_unified, csa_index_k, batch_idx[, csa_pending])``: this chunk's entries -> unified rows
        ``128 + entry_count ..`` (bf16 ROW_MAJOR), its index keys -> the key cache (bfp8 tiles) at ``entry_count``,
        the window ring -> unified rows [0, 128), and -- when the pending group is given -- the compressor overlap
        state the decode ring needs to emit its next entry (contract config 4, DS4F-0242)."""
        unified, index_k, batch_idx = export[:3]
        pending = export[3] if len(export) > 3 else None
        row = self.sliding_window + int(state.entry_count)
        self._write_rm(unified, entries, batch_idx, row)
        # The decode ring's indexer key cache holds k @ H128 / sqrt(128) (the Hadamard rotation its indexer applies to q and
        # k -- tt-blaze DS4F-0209; the rollout in tests/blaze/fused_ops/dsv4_hca_layer_stage/harness.py stores
        # `_c @ _H128.T / sqrt(128)`), so the EXPORTED rows are rotated here; the prefill's own working keys stay plain
        # (DS4F-0254).
        k = ttnn.matmul(keys, self._h128_export(), memory_config=self.memory_config)
        k = k if k.dtype == index_k.dtype else ttnn.typecast(k, index_k.dtype)
        ttnn.kv_cache.fill_cache_for_user_(index_k, k, int(batch_idx), update_idx=int(state.entry_count))
        ring = self._ring_rows(slab, state.sliding_carry, state.kv_actual, real_len)
        self._write_rm(unified, ring, batch_idx, 0)
        if pending is not None and real_len % self.compressor.compress_rate == 0:
            self._export_pending(pending, state, batch_idx)

    def _export_pending(self, pending, state, batch_idx):
        """Contract config 4 ``csa_pending`` (bf16 ROW_MAJOR, 32 rows x 1024): the compressor state the decode ring
        needs to close its NEXT window after a handover at position S (S % 4 == 0). Rows 0..3 = the Ca-series
        ``[kv_a | gate_a]`` of the last complete window's 4 tokens (S-4 .. S-1), i.e. the ``prior`` the prefill
        itself carries between chunks (its persistent last-32-token Ca rows, of which the last 4 are the window);
        rows 4..7 = the indexer compressor's Ca rows ``[kv_a (128) | gate_a (128) | 0 ...]``; rows 8..31 zero.
        The Cb half of a PARTIAL window (S % 4 != 0) is not covered -- the first handovers use S % 4 == 0."""
        self._write_rm(pending, self._pending_block(state), batch_idx, 0)

    def _pending_block(self, state):
        """The [1, 1, 32, 1024] bf16 TILE csa_pending block (rows 0..3 main Ca [kv | gate+ape], 4..7 indexer Ca) from the
        persistent priors -- chunk-invariant ops, so island A2 can prepare it."""
        rate = self.compressor.compress_rate
        rows = []
        for (pk, pg), width in ((state.prior_c, self.head_dim), (state.prior_i, self.indexer.head_dim)):
            k = ttnn.to_layout(ttnn.typecast(pk, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
            g = ttnn.to_layout(ttnn.typecast(pg, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
            k = ttnn.slice(k, [0, 0, C.TILE - rate, 0], [1, 1, C.TILE, width])
            g = ttnn.slice(g, [0, 0, C.TILE - rate, 0], [1, 1, C.TILE, width])
            row = ttnn.concat([k, g], dim=3)  # [1, 1, rate, 2 * width]
            if 2 * width < 2 * self.head_dim:
                row = ttnn.pad(row, [(0, 0), (0, 0), (0, 0), (0, 2 * self.head_dim - 2 * width)], 0.0)
            rows.append(row)
        block = ttnn.concat(rows, dim=2)  # [1, 1, 2*rate, 1024]
        return ttnn.pad(block, [(0, 0), (0, 0), (0, C.TILE - 2 * rate), (0, 0)], 0.0)  # [1, 1, 32, 1024]
