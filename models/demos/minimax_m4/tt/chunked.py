# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 chunked prefill (milestone 3, step 1): one layer run chunk by chunk into persistent per-slot caches.

Layout (the DSA serving path's, see reports/03_runner_plan.md):
  * block-cyclic SP: chip c owns the global cl-token blocks c, c+sp, ... (cl = C / sp). A chunk may start on any
    multiple of 128 (long_context.START_ALIGN): it is rotated over the blocks (chunk_layout.rotated_chunk_positions,
    the same mapping update_padded_kv_cache writes and the H2D tokens arrive in); a chunk-aligned start gives chip c
    positions start + c*cl + r;
  * latent cache  [users*layers, 1, max_seq/sp, 256]  fp8_e4m3 (or bf16) ROW_MAJOR, channel order [V192 | rope64];
  * key cache     [users*layers, 1, max_seq/(sp*4), 128] bfp8 TILE, the 4:1 pooled index keys (chunk_local cl/4);
  * both written per chip with update_padded_kv_cache, user-major slot = user * layers + layer.
Per chunk: indexed RoPE at absolute positions -> pooled keys written, key prefix gathered (slot slice + all_gather:
chip-major block-cyclic order) -> block scores (max over 16 heads, max over each block's 4 pooled keys) in physical
order, permuted to natural order -> causal/forced mask -> top-128 blocks -> natural token ids -> latent written,
latent prefix gathered -> sparse_sdpa with block-cyclic decoding -> O-proj + residual.

Prefix buckets (PERF_GAPS P12): the slot's key / latent prefix is read padded up to a bucket of `B` slabs (B >= the
populated slabs, default the next power of two, capped at max_seq / C), so every shape in the chunk forward depends
on the bucket, not the chunk index: at most log2(max_seq / C) + 1 program sets, all warmed by compile(). The padded
slabs hold zeros or stale rows of an earlier request in this slot (finite); they are never selected because the
causal mask gives -inf to every block past the row's own block, and sparse_sdpa reads only the selected tokens.
M4_PREFIX_BUCKETS = pow2 (default) | full (one bucket = max_seq) | exact (populated slabs only: a new program set per
chunk index, the old behaviour).

Slot reads (P12): M4_SLOT_GATHER = hbw (default) gathers the slot with high_bw_all_gather straight from the cache
(user id read on device, layer and prefix length runtime args: no program depends on the slot or the chunk index)
into a persistent worst-case buffer, then takes each chip's bucket rows with a zero-start slice; = slice keeps the
old slot slice + all_gather (one program per slot: ttnn.slice hashes its starts).

Per-chunk context (overheads #2/#3): positions, RoPE tables and the device row tensors are built once per chunk and
shared by the stage's layers; with M4_DEVICE_INDEXER=1 (default) the causal block mask and the block -> token expansion
run on device (tt/expand.py), so the chunk forward has no host round trip. Both are driven by the per-row positions
(chunk_positions), so rotated (128-aligned) starts need nothing extra. BRINGUP limit: the RoPE tables are still built on
host (once per chunk).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import torch

import ttnn
from models.demos.common.prefill.adapter import KvCaches
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_kvpe_cache
from models.demos.minimax_m4.reference.m4ref.model import rope_cos_sin

from .attention import FORCED, SENTINEL, M4PrefillAttention, rope_rows
from .long_context import populated_slabs
from .expand import apply_block_mask, block_row_consts, expand_blocks, token_offsets
from .layer import M4PrefillLayer
from .profiling import COARSE, zone


@dataclass
class M4Caches(KvCaches):
    """Engine-owned per-stage caches (one slot per (user, layer))."""

    latent: ttnn.Tensor
    keys: ttnn.Tensor
    num_users: int
    num_layers: int
    max_seq_len: int
    # Persistent high_bw_all_gather outputs (one per cache, worst-case [1,1,sp*rows,W], zeroed once) and the
    # 1-element device user-id tensors the gather reads its slot from (P12: no program depends on the slot).
    gather_bufs: dict = field(default_factory=dict, repr=False)
    user_ids: dict = field(default_factory=dict, repr=False)
    # Open index-group hand-off (runners/kv_chunk_table.py config 02): ROW_MAJOR bf16 [layers*users, 1, 1, 512]
    # interleaved, one 1 KiB page per (layer, slot), layer-major; replicated, only SP chip 0's copy is exported.
    # None = not migrated.
    pool_window: ttnn.Tensor | None = field(default=None, repr=False)

    @property
    def latent_format(self):
        return (
            ttnn.transformer.SparseKVFormat.FP8_E4M3
            if self.latent.dtype == ttnn.fp8_e4m3
            else ttnn.transformer.SparseKVFormat.BF16
        )


def allocate_m4_caches(
    mesh_device,
    cfg,
    *,
    num_users: int,
    num_layers: int,
    max_seq_len: int,
    latent_dtype=ttnn.fp8_e4m3,
    sp_axis: int = 0,
    pool_window: bool = False,
) -> M4Caches:
    shape = tuple(mesh_device.shape)
    latent = init_kvpe_cache(
        cfg.head_dim,
        mesh_device,
        max_seq_len,
        shape,
        sp_axis,
        num_layers,
        num_users=num_users,
        dtype=latent_dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        tp_axis=1 - sp_axis,
        bank_aligned=True,
    )
    keys = init_kvpe_cache(
        cfg.idx_dim,
        mesh_device,
        max_seq_len // cfg.pool_ratio,
        shape,
        sp_axis,
        num_layers,
        num_users=num_users,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        tp_axis=1 - sp_axis,
        bank_aligned=True,
    )
    caches = M4Caches(latent, keys, num_users, num_layers, max_seq_len)
    if pool_window:
        caches.pool_window = ttnn.from_torch(
            torch.zeros(num_users * num_layers, 1, 1, 4 * cfg.idx_dim, dtype=torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
    return caches


def open_group_select(pos: torch.Tensor, end: int, pool: int = 4) -> torch.Tensor:
    """[sp, cl] row positions of a chunk ending at `end` -> [sp, pool, cl] one-hot rows: S[c, i, j] = 1 iff chip c's
    row j holds position 4*(end // 4) + i < end, i.e. the open index group after the chunk (rows 0..k-1, k = end % 4).
    sum_c S[c] @ raw[c] is the group's raw keys with rows >= k zero (all zero when end % 4 == 0); the group lies on
    one chip (cl and starts are multiples of 4)."""
    first = end - end % pool
    want = first + torch.arange(pool)
    hit = (pos[:, None, :] == want[None, :, None]) & (want[None, :, None] < end)
    return hit.to(torch.float32)


def prefix_slabs(nslab: int, total: int, mode: str | None = None) -> int:
    """Slabs of slot prefix to read for a chunk whose prefix holds `nslab` populated slabs (see the module doc)."""
    mode = mode or os.environ.get("M4_PREFIX_BUCKETS", "pow2")
    assert 1 <= nslab <= total, f"populated slabs {nslab} outside [1, {total}]"
    if mode == "exact":
        return nslab
    if mode == "full":
        return total
    assert mode == "pow2", f"M4_PREFIX_BUCKETS={mode!r}: expected pow2 | full | exact"
    return min(total, 1 << (nslab - 1).bit_length())


def prefix_buckets(total: int, mode: str | None = None) -> list[int]:
    """Every distinct bucket a slot of `total` slabs can use: the shapes compile() must warm."""
    return sorted({prefix_slabs(n, total, mode) for n in range(1, total + 1)})


def device_indexer() -> bool:
    """M4_DEVICE_INDEXER=1 (default): causal block mask and block -> token expansion on device (tt/expand.py);
    0: the host bring-up path (host mask upload, D2H + torch expansion + H2D per layer)."""
    v = os.getenv("M4_DEVICE_INDEXER", "1")
    assert v in ("0", "1"), f"M4_DEVICE_INDEXER={v!r}: expected 0 or 1"
    return v == "1"


def tensor_meta() -> bool:
    """M4_TENSOR_META=1 (default): every per-chunk input (RoPE tables, row tensors, slot/start/end) is a persistent
    device tensor refreshed in place each chunk, and the KV writes / slot gathers take slot, start and end as device
    scalars (trace-safe: no per-chunk Python ints, no per-chunk allocations). 0: the per-chunk int / alloc path."""
    v = os.getenv("M4_TENSOR_META", "1")
    assert v in ("0", "1"), f"M4_TENSOR_META={v!r}: expected 0 or 1"
    return v == "1"


def fused_q_heads() -> bool:
    """M4_FUSED_Q_HEADS=1 (default): Q heads-major via nlp_create_qkv_heads (one op) instead of reshape + permute."""
    v = os.getenv("M4_FUSED_Q_HEADS", "1")
    assert v in ("0", "1"), f"M4_FUSED_Q_HEADS={v!r}: expected 0 or 1"
    return v == "1"


def idx_headmax() -> str:
    """M4_IDX_HEADMAX=fused (default): ttnn.experimental.indexer_score_msa(reduce_max=True, causal=False) -- one op,
    the per-head scores stay in L1 and the max is taken in DEST (0.85 vs 11.5 ms per chip at G 40960). Used for
    G >= M4_IDX_FUSED_MIN_G (default 0: every prefix length). Below ~10240 pooled keys ttnn.matmul picks a slightly
    more precise config than the op's bf16 DEST (mean |err| vs fp32 0.073 vs 0.080), but switching op on G makes the
    scores, and so the top-k, depend on the prefix bucket: a resumed turn then diverges from the one-pass cache from
    L1 on (gate 2, 2026-12-16; with 0 it is byte-exact at every rotated start). Set M4_IDX_FUSED_MIN_G=10240 to get
    the old short-prefix loop back; loop: per-head matmuls + a running
    ttnn.maximum (48 ops, no transposes); tree: one batched matmul [1,16,cl,G] + a halving tree of ttnn.maximum (13 ops,
    bit-exact with loop, but its slices copy the whole 16-head score: 42 vs 33 ms per dense layer at 128K C5120,
    2026-12-11); reduce: one matmul over all heads + ttnn.max(dim=1) (transpose + reduce + transpose)."""
    v = os.getenv("M4_IDX_HEADMAX", "fused")
    assert v in ("fused", "tree", "loop", "reduce"), f"M4_IDX_HEADMAX={v!r}: expected fused, tree, loop or reduce"
    return v


# Exact one-hot selection of fp32 raw keys (write_pool_window): HiFi4, fp32 DEST.
_FP32_ACC = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)
_CONSTS: dict = {}  # (id(mesh), name, size) -> replicated device constant, shared by every layer
_INPUTS: dict = {}  # (id(mesh), name) -> persistent per-chunk input (tensor_meta path), rewritten in place


def _upload(mesh, name: str, t: torch.Tensor, dtype, layout, mapper):
    """Host tensor -> device. tensor_meta: one persistent tensor per name, rewritten in place each call (a fixed
    address, so a captured trace reads the new values); otherwise a fresh device tensor."""
    if not tensor_meta():
        return ttnn.from_torch(
            t, device=mesh, dtype=dtype, layout=layout, mesh_mapper=mapper, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    host = ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=mapper)
    key = (id(mesh), name)
    dst = _INPUTS.get(key)
    if dst is None or tuple(dst.shape) != tuple(host.shape):
        dst = _INPUTS[key] = ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    else:
        ttnn.copy_host_to_device_tensor(host, dst)
    return dst


def pool_reorder() -> bool:
    """M4_IDX_POOL_REORDER=1 (default): reorder the gathered pooled keys to (k, slab, chip, block) before scoring, so
    the 4-key block max-pool is 4 contiguous slices already in natural block order (no strided slices, no permute;
    ~6.2 -> ~2.0 ms score + pool per layer at 128K, bit-identical). 0: the strided-slice + permute path."""
    return os.getenv("M4_IDX_POOL_REORDER", "1") != "0"


def key_order(mesh, sp: int, nslab: int, bpc: int, kpb: int):
    """Replicated uint32 [1, G]: source row of each reordered key row. Gathered row ((chip*nslab + slab)*bpc + block)*kpb
    + k moves to ((k*nslab + slab)*sp + chip)*bpc + block."""
    ch, sl, bl, kk = torch.meshgrid(
        torch.arange(sp), torch.arange(nslab), torch.arange(bpc), torch.arange(kpb), indexing="ij"
    )
    dst = (((kk * nslab + sl) * sp + ch) * bpc + bl).flatten()
    src = torch.empty_like(dst)
    src[dst] = torch.arange(dst.numel())
    return ttnn.from_torch(
        src.to(torch.int32).reshape(1, -1),
        device=mesh,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _const(mesh, name: str, size: int, make):
    key = (id(mesh), name, size)
    if key not in _CONSTS:
        _CONSTS[key] = make()
    return _CONSTS[key]


def _zeros_like_rows(cache, rows: int):
    """Replicated DRAM zeros [1, 1, rows, W] in the cache's dtype / layout (fp8 via a bf16 typecast)."""
    shape = [1, 1, rows, cache.shape[-1]]
    dev = cache.device()
    if cache.dtype == ttnn.fp8_e4m3:
        z = ttnn.zeros(
            shape, dtype=ttnn.bfloat16, layout=cache.layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        return ttnn.typecast(z, ttnn.fp8_e4m3)
    return ttnn.zeros(shape, dtype=cache.dtype, layout=cache.layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


class M4ChunkedAttention(M4PrefillAttention):
    def chunk_positions(self, start: int, chunk: int) -> torch.Tensor:
        """[sp, cl] absolute positions of each chip's rows. Any 128-aligned start: the chunk is rotated over the
        block-cyclic layout (chip c owns the cl-token blocks c, c+sp, ...), exactly as update_padded_kv_cache writes
        it and as the H2D tokens arrive (chunk_layout.rotated_chunk_positions); chunk-aligned starts reduce to
        start + c*cl + r."""
        from models.demos.common.prefill.chunk_layout import rotated_chunk_positions

        from .long_context import check_start

        check_start(start)
        return torch.tensor(rotated_chunk_positions(start, self.sp, chunk // self.sp), dtype=torch.long)

    def chunk_tables(self, pos: torch.Tensor):
        c, (sp, cl) = self.cfg, pos.shape
        flat = pos.reshape(-1)
        cs = lambda a, n: rope_rows(a).reshape(sp, 1, n, -1)  # noqa: E731
        cos, sin = rope_cos_sin(c, c.rotary_dim, flat)
        icos, isin = rope_cos_sin(c, c.idx_rotary_dim, flat)
        acos, asin = rope_cos_sin(c, c.idx_rotary_dim, pos[:, :: c.pool_ratio].reshape(-1))
        ga = cl // c.pool_ratio
        return {
            "cos": self._input_rows("cos", cs(cos, cl)),
            "sin": self._input_rows("sin", cs(sin, cl)),
            "icos": self._input_rows("icos", cs(icos, cl)),
            "isin": self._input_rows("isin", cs(isin, cl)),
            "acos": self._input_rows("acos", cs(acos, ga)),
            "asin": self._input_rows("asin", cs(asin, ga)),
        }

    def chunk_mask(self, pos: torch.Tensor, nb: int):
        """Additive block mask in natural block order for each chip's rows (as score_mask, absolute positions)."""
        c, (sp, cl) = self.cfg, pos.shape
        p = pos.reshape(-1)
        cur = p // c.block
        b = torch.arange(nb)
        m = torch.full((p.shape[0], nb), -math.inf)
        m[(b[None] >= 1) & (b[None] < cur[:, None])] = 0.0
        m[:, 0] = FORCED
        m[torch.arange(p.shape[0]), cur] = FORCED
        return self._shard_rows(m.reshape(sp, 1, cl, nb))

    def _input_rows(self, name: str, t: torch.Tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        """[sp, ...] host rows -> SP-sharded device input `name` (persistent and rewritten in place, tensor_meta)."""
        dims = (0, None) if self.sp_axis == 0 else (None, 0)
        return _upload(
            self.mesh,
            name,
            t.contiguous(),
            dtype,
            layout,
            ttnn.ShardTensor2dMesh(self.mesh, self.mesh.shape, dims=dims),
        )

    def _input_scalar(self, name: str, value: int, shape=(1, 1, 1, 1)):
        """Replicated uint32 device scalar `name` (ROW_MAJOR), for the tensor-metadata KV write / gather."""
        return _upload(
            self.mesh,
            name,
            torch.full(shape, int(value), dtype=torch.int32),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def chunk_context(
        self,
        start: int,
        chunk: int,
        slot: int | None = None,
        end: int | None = None,
        pool_users: int | None = None,
        pool_layers: tuple[int, int] | None = None,
    ) -> dict:
        """Per-chunk inputs every layer of the stage shares, built once per chunk (runtime.prefill_chunk): row
        positions, the RoPE tables and, on the device indexer path, each row's position and own block on device.
        tensor_meta (and slot/end given): also the slot / start / end device scalars of the KV writes and gathers,
        all in persistent tensors rewritten in place (trace inputs)."""
        pos = self.chunk_positions(start, chunk)
        ctx = {"pos": pos, "tab": self.chunk_tables(pos)}
        if device_indexer():
            f32 = lambda p: p.reshape(self.sp, 1, -1, 1).to(torch.float32)  # noqa: E731
            ctx["row_pos"] = self._input_rows("row_pos", f32(pos), ttnn.float32)
            ctx["cur"] = self._input_rows(
                "cur", f32(torch.div(pos, self.cfg.block, rounding_mode="floor")), ttnn.float32
            )
        if tensor_meta() and slot is not None and end is not None:
            r = self.cfg.pool_ratio
            ctx["meta"] = {
                "slot": self._input_scalar("slot", slot),
                "slot_g": self._input_scalar("slot_g", slot, shape=(1,)),
                "start": self._input_scalar("start", start),
                "end": self._input_scalar("end", end),
                "kstart": self._input_scalar("kstart", start // r),
                "kend": self._input_scalar("kend", -(-end // r)),
            }
        if pool_users is not None and slot is not None and end is not None:  # open index-group window (config 02)
            # The hand-off is len - 1 tokens: this chunk's window is the open group after end - 1 (the final chunk's
            # write is the one decode reads; see runners/kv_chunk_table.py "02").
            sel = open_group_select(pos, end - 1, self.cfg.pool_ratio)  # [sp, 4, cl]
            ctx["grp_sel"] = self._input_rows(
                "grp_sel", sel.reshape(self.sp, 1, self.cfg.pool_ratio, -1), ttnn.bfloat16
            )
            hot = torch.zeros(1, 1, pool_users, 1)
            hot[0, 0, slot, 0] = 1.0
            ctx["slot_hot"] = _upload(self.mesh, "slot_hot", hot, ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                      ttnn.ReplicateTensorToMesh(self.mesh))
            ctx["slot_cold"] = _upload(self.mesh, "slot_cold", 1.0 - hot, ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                       ttnn.ReplicateTensorToMesh(self.mesh))
            # Row-3 stamp v2 (decode's reports/1m/pool_state/stamp.py, t4 12-16): magic, k, P = end - 1, model layer
            # id; no token ids. One packed stamp window per layer of this stage: [1, 1, n_layers, 512].
            from .runners.kv_chunk_table import stamp_window

            first, n = pool_layers
            st = torch.stack([stamp_window(end - 1, first + l) for l in range(n)]).reshape(1, 1, n, -1)
            ctx["pool_stamp"] = _upload(self.mesh, "pool_stamp", st, ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                        ttnn.ReplicateTensorToMesh(self.mesh))
        return ctx

    def write_pool_window(self, raw, caches: M4Caches, ctx: dict, layer_slot: int):
        """In-layer (before this layer's ack) export of the open index group's raw keys into caches.pool_window
        row (layer_slot, slot), decode's byte order, rows >= k zero. raw: [1,1,cl,128] fp32 per chip (pooled_keys).
        The group sits on one chip: select its rows (one-hot matmul), sum over the SP ring (exact: one non-zero
        term; selected in BF16), permute to [shard][face][row][16], then rewrite this layer's U slot pages with the slot's page
        replaced (old * cold + window * hot: exact for 0/1 masks); row 3 carries decode's stamp v2. Trace-safe:
        per-chunk inputs are persistent."""
        c, U = self.cfg, caches.num_users
        # BF16 first, then select: a matmul feeds fp32 operands through 19-bit (tf32) source registers, so selecting
        # in fp32 double-rounds (tf32, then bf16) and misses RNE by 1 ulp on ~6% of values (c09u08 12-16). A bf16
        # one-hot matmul has one non-zero term per output: exact.
        raw_b = ttnn.typecast(raw, ttnn.bfloat16)
        part = ttnn.matmul(ctx["grp_sel"], raw_b, dtype=ttnn.bfloat16, compute_kernel_config=_FP32_ACC)  # [1,1,4,128]
        if getattr(self, "pool_tap", None) is not None:  # test only: the device fp32 -> bf16 cast (RNE check)
            self.pool_tap.append(raw_b)
        else:
            ttnn.deallocate(raw_b)
        allp = ttnn.all_gather(
            part, dim=1, cluster_axis=self.sp_axis, num_links=self.num_links, topology=ttnn.Topology.Linear
        )  # [1,sp,4,128]
        win = ttnn.sum(allp, dim=1, keepdim=True)  # [1,1,4,128]: one non-zero term per element (exact)
        if getattr(self, "pool_tap", None) is not None:  # test only: the selected window before the permute
            self.pool_tap.append(win)  # pool_tap = [raw_b, win]
        win = ttnn.reshape(ttnn.to_layout(win, ttnn.ROW_MAJOR_LAYOUT), (c.pool_ratio, 4, 2, 16))
        win = ttnn.reshape(ttnn.permute(win, (1, 2, 0, 3)), (1, 1, 1, c.pool_ratio * c.idx_dim))  # decode order
        win = ttnn.to_layout(win, ttnn.TILE_LAYOUT)
        buf, w = caches.pool_window, caches.pool_window.shape[-1]
        stamp = ttnn.slice(ctx["pool_stamp"], [0, 0, layer_slot, 0], [1, 1, layer_slot + 1, w])
        win = ttnn.add(win, stamp)  # row 3 of the data window is always zero (k <= 3): exact
        lo, hi = layer_slot * U, (layer_slot + 1) * U
        old = ttnn.to_layout(ttnn.reshape(ttnn.slice(buf, [lo, 0, 0, 0], [hi, 1, 1, w]), (1, 1, U, w)), ttnn.TILE_LAYOUT)
        new = ttnn.add(ttnn.multiply(old, ctx["slot_cold"]), ttnn.multiply(win, ctx["slot_hot"]))  # [1,1,U,512]
        new = ttnn.reshape(ttnn.to_layout(new, ttnn.ROW_MAJOR_LAYOUT), (U, 1, 1, w))
        ttnn.experimental.slice_write(new, buf, [lo, 0, 0, 0], [hi, 1, 1, w], [1, 1, 1, 1])

    def host_block_ids(self, block_ids) -> torch.Tensor:
        """Device top-k block ids [1,1,cl,K] per chip -> host [C, K] int64 natural ids (0xFFFFFFFF sentinels)."""
        ids = (
            ttnn.to_torch(
                block_ids,
                mesh_composer=ttnn.ConcatMesh2dToTensor(
                    self.mesh, self.mesh.shape, dims=(0, 1) if self.sp_axis == 0 else (1, 0)
                ),
            ).to(torch.int64)
            & 0xFFFFFFFF
        )
        return ids.reshape(-1, self.cfg.topk_blocks)

    def _slot_prefix(self, caches: M4Caches, kind: str, user: int, layer_slot: int, rows_per_chip: int, meta=None):
        """Slot (user, layer_slot)'s first rows_per_chip rows on every chip, gathered: [1,1,sp*rows,W] chip-major."""
        cache = getattr(caches, kind)
        w, cap, sp = cache.shape[-1], cache.shape[2], self.sp
        if os.getenv("M4_SLOT_GATHER", "hbw") == "slice":
            slot = user * caches.num_layers + layer_slot
            part = ttnn.slice(cache, [slot, 0, 0, 0], [slot + 1, 1, rows_per_chip, w])
            return ttnn.all_gather(
                part, dim=2, cluster_axis=self.sp_axis, num_links=self.num_links, topology=ttnn.Topology.Linear
            )
        buf = caches.gather_bufs.get(kind)
        if buf is None:
            buf = caches.gather_bufs[kind] = _zeros_like_rows(cache, sp * cap)
        uid = meta["slot_g"] if meta is not None else caches.user_ids.get(user)
        if uid is None:
            uid = caches.user_ids[user] = ttnn.from_torch(
                torch.tensor([user], dtype=torch.int32),
                device=self.mesh,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        g = ttnn.experimental.high_bw_all_gather(
            cache,
            dim=2,
            output_tensor=buf,
            cluster_axis=self.sp_axis,
            num_links=self.num_links,
            input_batch_index_tensor=uid,
            batch_slot_num_layers=caches.num_layers,
            batch_slot_layer_idx=layer_slot,
            gathered_dim_size=sp * rows_per_chip,
        )  # [1,1,sp*cap,W]: chip r's rows at r*cap, valid [0, rows_per_chip)
        if rows_per_chip == cap:
            return g
        g = ttnn.slice(ttnn.reshape(g, (1, sp, cap, w)), [0, 0, 0, 0], [1, sp, rows_per_chip, w])
        return ttnn.reshape(g, (1, 1, sp * rows_per_chip, w))

    def forward_chunk(
        self, x, src, caches: M4Caches, *, user: int, layer_slot: int, start: int, end: int, ctx: dict | None = None
    ):
        """x, src [1,1,cl,H] per chip (block-cyclic rows of the chunk [start, start + C)); end = start + real tokens.
        Writes this chunk's latent rows and pooled keys into slot (user, layer_slot) and returns the pre-FFN rows
        and the device top-k block ids [1,1,cl,128] per chip (natural order; host_block_ids() for checks).
        ctx: chunk_context(start, C), shared by the stage's layers (built here when None). Zones: tt/profiling.py."""
        c, sp = self.cfg, self.sp
        cl = x.shape[2]
        C = cl * sp
        if ctx is None:
            with zone("chunk_context"):
                ctx = self.chunk_context(start, C, slot=user, end=end)
        pos, tab = ctx["pos"], ctx["tab"]
        meta = ctx.get("meta")
        dev = "cur" in ctx
        assert caches.max_seq_len % C == 0, f"max_seq_len {caches.max_seq_len} must be whole {C}-token chunks"
        nslab = prefix_slabs(populated_slabs(start, C), caches.max_seq_len // C)  # bucketed: shapes depend on it only
        L = caches.num_layers

        # --- indexer: write this chunk's pooled keys, gather the slot's key prefix, score, select.
        with zone("idx_keys"):
            keys, raw = self.pooled_keys(x, tab)  # [1,1,cl/4,128] bf16
        if caches.pool_window is not None and "grp_sel" in ctx:
            with zone("pool_window"):
                self.write_pool_window(raw, caches, ctx, layer_slot)
            if getattr(self, "raw_tap", None) is not None:  # test only (test_m4_pool_window_export)
                self.raw_tap.append(raw)
        with zone("kv_write_keys"):
            kq = ttnn.typecast(keys, ttnn.bfloat8_b)
            if meta is not None:  # tensor overload: slot / start / end are device scalars (trace-safe)
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    caches.keys,
                    kq,
                    meta["slot"],
                    meta["kstart"],
                    layer_idx=layer_slot,
                    num_layers=L,
                    cluster_axis=self.sp_axis,
                    valid_global=meta["kend"],
                    tp_axis=1 - self.sp_axis,
                )
            else:
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    caches.keys,
                    kq,
                    slot_idx=user,
                    layer_idx=layer_slot,
                    num_layers=L,
                    kv_actual_global=start // c.pool_ratio,
                    cluster_axis=self.sp_axis,
                    valid_global=-(-end // c.pool_ratio),
                    tp_axis=1 - self.sp_axis,
                )
        with zone("gather_keys"):
            kp = self._slot_prefix(caches, "keys", user, layer_slot, nslab * cl // c.pool_ratio, meta)  # [1,1,G,128]
        g = kp.shape[2]
        kpb = c.block // c.pool_ratio
        nb = g // kpb  # = bucket tokens / 16
        if pool_reorder():  # keys (chip, slab, block, k) -> (k, slab, chip, block): pool = 4 contiguous slices
            with zone("idx_key_order"):
                order = _const(self.mesh, "key_order", g, lambda: key_order(self.mesh, sp, nslab, cl // c.block, kpb))
                w = ttnn.to_layout(ttnn.typecast(kp, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
                kp = ttnn.embedding(
                    order, ttnn.reshape(w, (g, c.idx_dim)), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16
                )
                kp = ttnn.reshape(kp, (1, 1, g, c.idx_dim))
        with zone("idx_query"):
            q = ttnn.linear(src, self.wq_idx, dtype=ttnn.bfloat16)  # [1,1,cl,2048]
            q = ttnn.permute(ttnn.reshape(q, (1, cl, c.idx_heads, c.idx_dim)), (0, 2, 1, 3))  # [1,16,cl,128]
            q = ttnn.multiply(ttnn.rms_norm(q, epsilon=self.eps), self.idx_q_gain)
            q = self._rope_lead(q, tab["icos"], tab["isin"])
        with zone("idx_score"):
            mode = idx_headmax()
            if mode == "fused" and g < int(os.getenv("M4_IDX_FUSED_MIN_G", "0")):
                mode = "loop"  # opt-in only (default 0): bucket-dependent scores, see idx_headmax
            if mode == "fused":  # [1,1,cl,G] bf16 row-major (the block pool's to_layout is then a no-op)
                scores = ttnn.experimental.indexer_score_msa(
                    q,
                    kp,
                    num_groups=1,
                    chunk_start_idx=0,
                    program_config=ttnn.IndexerScoreProgramConfig(q_chunk_size=64, k_chunk_size=128, head_group_size=0),
                    reduce_max=True,
                    causal=False,
                )
            elif mode == "tree" and c.idx_heads & (c.idx_heads - 1) == 0:  # max over heads: halve the head dim
                scores = ttnn.matmul(q, kp, transpose_b=True)  # [1,16,cl,G]
                n = c.idx_heads
                while n > 1:
                    n //= 2
                    lo = ttnn.slice(scores, [0, 0, 0, 0], [1, n, cl, g])
                    hi = ttnn.slice(scores, [0, n, 0, 0], [1, 2 * n, cl, g])
                    ttnn.deallocate(scores)
                    scores = ttnn.maximum(lo, hi)
                    ttnn.deallocate(lo)
                    ttnn.deallocate(hi)
            elif mode in ("tree", "loop"):  # max over heads as a running elementwise max of per-head scores [1,1,cl,G]
                # (ttnn.max over dim 1 is transpose + reduce + transpose: ~50 ms per layer at 128K, C5120)
                scores = None
                for h in range(c.idx_heads):
                    qh = ttnn.slice(q, [0, h, 0, 0], [1, h + 1, cl, c.idx_dim])
                    sh = ttnn.matmul(qh, kp, transpose_b=True)
                    scores = sh if scores is None else ttnn.maximum(scores, sh)
            else:
                scores = ttnn.matmul(ttnn.reshape(q, (1, 1, c.idx_heads * cl, c.idx_dim)), kp, transpose_b=True)
                scores = ttnn.max(ttnn.reshape(scores, (1, c.idx_heads, cl, g)), dim=1, keepdim=True)  # [1,1,cl,G]
            if not pool_reorder():
                scores = ttnn.multiply(scores, c.idx_dim**-0.5)
        with zone("idx_blockpool"):
            if pool_reorder():  # natural block order already; scale after the max (monotone rounding: bit-identical)
                blocks = ttnn.slice(scores, [0, 0, 0, 0], [1, 1, cl, nb])
                for i in range(1, kpb):
                    blocks = ttnn.maximum(blocks, ttnn.slice(scores, [0, 0, 0, i * nb], [1, 1, cl, (i + 1) * nb]))
                blocks = ttnn.to_layout(ttnn.multiply(blocks, c.idx_dim**-0.5), ttnn.TILE_LAYOUT)
            else:
                rm = ttnn.to_layout(scores, ttnn.ROW_MAJOR_LAYOUT)
                blocks = ttnn.slice(rm, [0, 0, 0, 0], [1, 1, cl, g], [1, 1, 1, kpb])
                for i in range(1, kpb):
                    blocks = ttnn.maximum(blocks, ttnn.slice(rm, [0, 0, 0, i], [1, 1, cl, g], [1, 1, 1, kpb]))
                bpc = cl // c.block  # blocks per chip per slab
                # physical order [chip][slab][block] -> natural [slab][chip][block]
                blocks = ttnn.reshape(blocks, (cl, sp, nslab, bpc))
                blocks = ttnn.reshape(ttnn.permute(blocks, (0, 2, 1, 3)), (1, 1, cl, nb))
                blocks = ttnn.to_layout(blocks, ttnn.TILE_LAYOUT)
        with zone("mask"):  # device: compare against each row's own block; host path: [C, nb] mask upload
            if dev:
                barange, forced0 = _const(self.mesh, "block_rows", nb, lambda: block_row_consts(self.mesh, nb))
                blocks = apply_block_mask(blocks, ctx["cur"], barange, forced0)
            else:
                blocks = ttnn.add(blocks, self.chunk_mask(pos, nb))
        with zone("topk"):
            block_ids = ttnn.experimental.topk_large_indices(
                ttnn.to_layout(blocks, ttnn.ROW_MAJOR_LAYOUT), k=c.topk_blocks
            )
            if getattr(self, "topk_tap", None) is not None:  # probe only (test_m4_bucket_topk_probe)
                self.topk_tap.append((blocks, block_ids))
        with zone("expand"):  # device (tt/expand.py); host path: D2H block ids, torch expand/clamp/sort, H2D
            if dev:
                offs = _const(
                    self.mesh,
                    "tok_offsets",
                    c.topk_blocks * c.block,
                    lambda: token_offsets(self.mesh, c.topk_blocks, c.block),
                )
                tok_ids = expand_blocks(block_ids, ctx["row_pos"], offs, c.block)
            else:
                tok_ids, _ = self._expand_chunk(block_ids, pos)

        # --- attention: write this chunk's latent rows, gather the slot's latent prefix, sparse attention.
        with zone("q_kv_proj"):
            xn = ttnn.rms_norm(x, epsilon=self.eps)
            qa = ttnn.linear(xn, self.wq, dtype=ttnn.bfloat16)
            kv = ttnn.linear(xn, self.wkv, dtype=ttnn.bfloat16)  # [1,1,cl,256]
            if fused_q_heads():  # one head-split op (the tied K/V output, from kv, is unused): ~0.3 vs ~4.7 ms
                qa = ttnn.experimental.nlp_create_qkv_heads(
                    qa, kv, num_heads=c.n_heads, num_kv_heads=1, transpose_k_heads=False, kv_tied=True
                )[
                    0
                ]  # [1,128,cl,256], bit-exact with the reshape + permute
            else:
                qa = ttnn.permute(ttnn.reshape(qa, (1, cl, c.n_heads, c.head_dim)), (0, 2, 1, 3))  # [1,128,cl,256]
            qa = ttnn.rms_norm(qa, weight=self.q_gain, epsilon=self.eps)
            qa = self._rope(qa, tab["cos"], tab["sin"], self.rot, c.rotary_dim)
            kv = ttnn.rms_norm(kv, weight=self.kv_gain, epsilon=self.eps)
            kv = ttnn.to_layout(self._rope(kv, tab["cos"], tab["sin"], self.rot, c.rotary_dim), ttnn.ROW_MAJOR_LAYOUT)
            if caches.latent.dtype != ttnn.bfloat16:
                kv = ttnn.typecast(kv, caches.latent.dtype)
        with zone("kv_write_latent"):
            if meta is not None:
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    caches.latent,
                    kv,
                    meta["slot"],
                    meta["start"],
                    layer_idx=layer_slot,
                    num_layers=L,
                    cluster_axis=self.sp_axis,
                    valid_global=meta["end"],
                    tp_axis=1 - self.sp_axis,
                )
            else:
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    caches.latent,
                    kv,
                    slot_idx=user,
                    layer_idx=layer_slot,
                    num_layers=L,
                    kv_actual_global=start,
                    cluster_axis=self.sp_axis,
                    valid_global=end,
                    tp_axis=1 - self.sp_axis,
                )
        with zone("gather_latent"):
            kv_prefix = self._slot_prefix(caches, "latent", user, layer_slot, nslab * cl, meta)  # [1,1,bucket tok,256]
        with zone("sparse_sdpa"):
            out = ttnn.transformer.sparse_sdpa(
                ttnn.to_layout(qa, ttnn.ROW_MAJOR_LAYOUT),
                kv_prefix,
                tok_ids,
                v_dim=c.v_head_dim,
                kv_format=caches.latent_format,
                scale=c.head_dim**-0.5,
                k_chunk_size=128,
                block_cyclic_sp_axis=self.sp_axis,
                block_cyclic_chunk_local=cl,
                block_cyclic_cache_tp_sharded=True,
            )  # [1,128,cl,192]
        with zone("o_proj"):
            out = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
            out = ttnn.reshape(ttnn.permute(out, (0, 2, 1, 3)), (1, 1, cl, c.n_heads * c.v_head_dim))
            pre_ffn = ttnn.add(ttnn.linear(out, self.wo, dtype=ttnn.bfloat16), x)
        return {"pre_ffn": pre_ffn, "block_ids": block_ids}

    def _expand_chunk(self, block_ids, pos: torch.Tensor):
        """BRINGUP (host): natural block ids -> natural token ids (causal: tok <= p), sentinels to the tail."""
        c, (sp, cl) = self.cfg, pos.shape
        ids = (
            ttnn.to_torch(
                block_ids,
                mesh_composer=ttnn.ConcatMesh2dToTensor(
                    self.mesh, self.mesh.shape, dims=(0, 1) if self.sp_axis == 0 else (1, 0)
                ),
            ).to(torch.int64)
            & 0xFFFFFFFF
        )
        ids = ids.reshape(sp * cl, c.topk_blocks)
        valid = ids != SENTINEL
        tok = ids[..., None] * c.block + torch.arange(c.block)
        ok = valid[..., None] & (tok <= pos.reshape(-1)[:, None, None])
        tok = torch.where(ok, tok, torch.full_like(tok, SENTINEL)).reshape(sp * cl, -1).sort(dim=-1).values
        dev = self._shard_rows(
            tok.reshape(sp, 1, cl, -1).to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        return dev, ids


class M4ChunkedLayer(M4PrefillLayer):
    """M4PrefillLayer with chunked attention; the FFN is chunk-local (EP sized for seq_len_per_chip = C / sp)."""

    def __init__(self, mesh_device, cfg, weights, layer, *, seq_len_per_chip, **kw):
        super().__init__(mesh_device, cfg, weights, layer, seq_len_per_chip=seq_len_per_chip, **kw)
        a = self.attn
        a.__class__ = M4ChunkedAttention  # same weights and state; adds the chunked forward

    def forward_chunk(
        self, x, src, caches: M4Caches, *, user: int, layer_slot: int, start: int, end: int, ctx: dict | None = None
    ):
        with zone("attn", COARSE):
            a = self.attn.forward_chunk(x, src, caches, user=user, layer_slot=layer_slot, start=start, end=end, ctx=ctx)
        with zone("ffn_moe" if self.cfg.is_moe(self.layer) else "ffn_dense", COARSE):
            h = a["pre_ffn"]
            n = self.ffn_input(h)
            a["out"] = ttnn.add(self.ffn(n), h)
        return a
