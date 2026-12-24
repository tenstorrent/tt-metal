# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 window attention (reference/ds41_ref.py:_attention for a ratio-0 layer; inference Attention) on the
SP x TP mesh, and the served window-KV cache it reads and writes (serving_contract.md "KV cache", "Attention and
cache writes"; plan.md "Attention and cache writes").

    attn_out [S, H] = fp8_linear(grouped_wo_a(fp8_qdq(unrope(softmax_sink(q . window) window))), wo_b)
    q = rope(fp8_linear(q_resid, wq_b)) [S, 64 heads x 512]; window of position p = KV rows [p - 127, p]
    (the released code's fp8 act quant-dequant of the matmul inputs: GEMM_INPUTS (FIX.7, owner 2026-10-28) feeds
    wq_b, wo_a and wo_b bfloat8_b, the device's own 8-bit format; bf16 = the path before FIX.7)

Layout per chip (r, c) (mesh axis 0 = SP rows, axis 1 = TP columns, both read from mesh.shape): the inputs are
row-split, TP-replicated (q_resid [1, 1, S/SP, 1280] fp32, kv [1, 1, S/SP, 512] bf16; row r = positions
[start + r S/SP, ...)); the output is the hidden split [1, 1, S/SP, H/TP] fp32 (tt/layout.py).

Chain (one path on every box; nothing on the host per chunk except picking load-time tables by integers):
    window KV      all_gather over axis 0 -> [S, 512] bf16 (every chip, natural order); rows at or past actual_end
                   zeroed (iota < end - start, load-time iota); ROW_MAJOR
    cache write    each SP row's rows in the server's order (ttnn.embedding with the load-time index row of
                   (start mod S) / 32), then ttnn.bringup.update_padded_kv_cache(kv_actual_global=
                   start, valid_global=end, tp_axis=1): positions [start, end) land at the owner chip, TP-dedup, the
                   last record's pad rows written as zeros
    window carry   positions [start - 128, start) read back from the served cache: the same local rows sliced on every
                   chip, gathered over the mesh, the owner's block kept (one or two pieces; zeros before position 0)
    table          [carry 128 | chunk S] rows x 512, ROW_MAJOR, replicated; the RoPE tail de-interleaved ([even |
                   odd], as q's). WINDOW_KV_FORMAT=bfp8_blocks (DS41-150, the default): the same rows (as stored) as
                   bfloat8_b blocks of 32 rows, rounded to nearest even (ttnn.bringup.ckv_bfp4 blocks=True; the chunk
                   from its tiles, the carry tiled), one buffer every layer writes in turn (WindowTables.window_blocks),
                   read by the sdpa fork's kv_format ROW_BFP8; the served cache stays bf16
    q              bf16 cast -> ttnn.linear wq_b (the chip's heads, each head's rope rows de-interleaved,
                   ATTN_FIDELITY + fp32 acc, fp32 out) -> heads [1, H/TP, S/SP, 512] -> RoPE (fp32 SFPU,
                   tt/rope.rope_heads) -> x 512^-0.5 (the softmax scale folded into q: the op's scale is then 1, exact;
                   K-27) -> bf16 -> all_to_all head -> seq over axis 1 (sparse_sdpa needs H % 32 == 0: 16 heads per
                   chip on 4x4; done whenever TP > 1, one path everywhere) -> [1, 64, S/(SP TP), 512]
    attention      stock ttnn.transformer.sparse_sdpa(attention_sink = sink / 1, scale 1) at its normal settings
                   (bf16 running state; fp32 DEST per FP32_ACC; P.13, F137): per query the 128 window rows
                   (load-time index list: row d + 1 + j of the table, a sentinel tail for positions < 0), bf16 output
                   -> all_to_all back
    output         inverse RoPE + re-interleave -> bf16 -> heads concatenated per group ->
                   grouped wo_a (the chip's whole groups, one batched matmul) -> bf16 -> wo_b (K-split: the chip's
                   groups) -> the sum over TP (tt/ccl.py:sum_cols, CCL_IMPL) -> the chip's hidden slice
    ATTN_GLUE=on   (P.15) q: nlp_create_q_heads_split -> RoPE on the 64-column tail -> x scale writing bf16 -> tail
                   interleaved by a PairPerm matmul (tt/rope.py): window layers too read the table as stored
                   (INTERLEAVED); output: bf16 nope kept, the tail de-interleaved by PairPerm (fp32 out), inverse RoPE
                   writing bf16 [re | ro] (wo_a's input rows permuted at load), nlp_concat_heads after wo_a,
                   the bf16 reduce-scatter result returned as is (tt/residual.py casts where it needs fp32)
    ROPE_IMPL=on   (P.17, default) q: x 512^-0.5 folded into the input's bf16 cast -> wq_b (checkpoint order) writing
                   bf16 -> nlp_create_q_heads_split -> ONE stock rotary_embedding_indexed with the nope prepended;
                   output: ONE stock rotary op with the transposed trans-mat on the bf16 tail in place; wo_a in
                   checkpoint order (tt/rope.rope_stock)
    ATTN_SP32_PROJ=on (P.9, default; with ROPE_IMPL=on) every projection on the chip's own S/(SP TP) query rows (the
                   rows sparse_sdpa reads, query_offsets) with full, replicated weights: q_resid mesh_partition over
                   axis 1 -> wq_b (all heads) -> [1, H, S/(SP TP), 512] directly (no head -> seq all_to_all); RoPE /
                   inverse RoPE with the chip's cos / sin rows (RopeTable.rows(tp_split=True)); wo_a all groups, wo_b
                   full -> [S/(SP TP), H] bf16 -> ONE all_to_all over axis 1 (split H, concat rows) -> [S/SP, H/TP]
                   (no seq -> head all_to_all, no TP reduce-scatter of a wo_b partial)
    ATTN_SP32=on   (P.10, default) q_resid / kv arrive as the chip's own S/(SP TP) rows (tt/model.py): no q_resid
                   mesh_partition; the window KV is gathered over TP (the SP row's block in order), then over SP

The served cache (TtWindowCache): position g on mesh row (g / W) % SP, column ((g mod W) / (W / TP)), local row
(g / S) (W / TP) + g mod (W / TP) (W = S / SP; update_padded_kv_cache's sp x tp linearized block-cyclic order),
bf16 ROW_MAJOR, one ND shard [1, 1, 32, 512] per 32-token record round-robin over the DRAM banks (tt/served.py, as
init_kvpe_cache); a (slot, layer) slab of the serving engine's 0_window_kv tensor when served (tt/runners).
"""

from __future__ import annotations

import os

import torch
from ttnn.bringup.grouped_matmul_ttnn import max_row_split as gmm_max_row_split
from ttnn.bringup.grouped_matmul_ttnn import supported as gmm_supported

import ttnn

from . import weight_source  # (pone Ph3)
from . import ccl, host_alloc, lean
from . import mm_configs as mm
from .ccl import dealloc
from .common import (
    DRAM,
    SP_AXIS,
    TP_AXIS,
    act_dtype,
    attn_compute_config,
    bf16_activations,
    cast,
    dense_dtype,
    gemm_dtype,
    gemm_input,
    sum_cols,
)
from .cores import from_torch, max_grid, sub_cores, sub_cores_tiled, to_rm
from .pf2_flags import on as pf2_on
from .rope import RopeTable, deinterleave_perm, deinterleave_tail, glue, rope_chain, rope_chains, rope_heads, rope_stock
from .served import CacheSlab, DeviceScalars, alloc_served
from .settings import settings

WINDOW = 128  # sliding window (cfg.window); the table's carry region
_ZERO_HEADS = {}  # pone Ph3 (DENSE_SRC=rel7): (id(mesh), rows, lead) -> (mesh, the shared load-time zero block)
# WINDOW_KV_FORMAT=bfp8_blocks: one page per 32 consecutive window rows (ttnn.bringup.ckv_bfp4 blocks=True, 512 wide):
# [32 x 32 shared exponents | a copy 32 B on, at 1056 | 32 x 512 sign-magnitude bytes at 2112]
WINDOW_BLOCK_BYTES = 18496


def lowbit_host() -> bool:
    """LOWBIT_HOST=on (P.12): the window blocks' carry and chunk in one compact ckv_bfp4 call (``_put_blocks``)."""
    return settings.get("LOWBIT_HOST") == "on"


def pack_before_gather() -> bool:
    """CKV_PACK_BEFORE_GATHER=on (P.11): each chip packs its own rows before the all_gather over SP (``WindowTables``
    ``packed`` buffers; tt/compressor.TtCompressor._write_packed, TtWindowAttention._window_packed)."""
    return settings.get("CKV_PACK_BEFORE_GATHER") == "on"


ROW_BFP4_BYTES = 320  # a bfloat4_b row record (ttnn.bringup.ckv_bfp4; tt/compressor.BFP4_ROW_BYTES)


def window_bfp8() -> bool:
    """WINDOW_KV_FORMAT=bfp8_blocks (DS41-150): the window region as bfloat8_b blocks of 32 rows (``WindowTables``)."""
    return settings.get("WINDOW_KV_FORMAT") == "bfp8_blocks"


def window_region() -> bool:
    """WINDOW_KV_FORMAT=bfp8_tiles (P.18) or bf16_tiles (P.26): each chip's own window region [carry 128 | its q_rows
    rows] (``TtWindowAttention.region``), the carry by one neighbour send (tt/window_send.py)."""
    return settings.get("WINDOW_KV_FORMAT") in ("bfp8_tiles", "bf16_tiles")


def region_bf16() -> bool:
    """WINDOW_KV_FORMAT=bf16_tiles (P.26, owner 2026-11-01): the per-chip region kept in bfloat16, no rounding step:
    [1, 1, 128 + q_rows, 512] bf16 ROW_MAJOR (one page a row), the carry sent as 128 row pages, read by sparse_sdpa as
    bf16 rows."""
    return settings.get("WINDOW_KV_FORMAT") == "bf16_tiles"


def region_geometry() -> tuple[int, int, int]:
    """(pages a region row block of 32 rows has, bytes a page, pages of the 128-row carry) of the per-chip region:
    bfp8_tiles one 32-row block page; bf16_tiles one row a page."""
    if region_bf16():
        return 32, 512 * 2, WINDOW
    return 1, WINDOW_BLOCK_BYTES, WINDOW // 32


SENTINEL = -1  # uploaded as int32 -1, read through uint32: 0xFFFFFFFF, sparse_sdpa's "no key"
SDPA_K_CHUNK = 128


def _mapper(mesh, dims):
    return ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=dims)


def _upload(mesh, t, dtype, layout, dims=None):
    return from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=DRAM,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh) if dims is None else _mapper(mesh, dims),
    )


class WindowGeometry:
    """Chunk and mesh numbers the window path depends on (from mesh.shape and the serving chunk)."""

    def __init__(self, mesh, chunk: int):
        self.sp, self.tp = mesh.shape[SP_AXIS], mesh.shape[TP_AXIS]
        self.n = self.sp * self.tp
        self.chunk = chunk
        assert chunk % (32 * self.n) == 0, f"chunk {chunk} does not split into tiles over {self.n} chips"
        self.w = chunk // self.sp  # tokens per SP row per chunk (the server's W)
        self.stripe = self.w // self.tp  # tokens per chip per W block (the cache's TP-dedup stripe)
        self.q_rows = self.stripe  # query rows per chip after the head -> seq reshard (== W when TP == 1)

    def cache_rows(self, max_seq: int) -> int:
        """Local rows per chip for positions [0, max_seq) (whole chunk periods)."""
        return -(-max_seq // self.chunk) * self.stripe

    def server_rows(self, start: int) -> torch.Tensor:
        """[SP, W] natural chunk offsets d (position start + d) of each SP row's rows in the server's order
        (serving_contract.md "Input": row (g / W) % SP, positions ascending)."""
        s, w, sp = self.chunk, self.w, self.sp
        intra, c_start = start % w, (start // w) % sp
        j = torch.arange(w)
        out = []
        for r in range(sp):
            k = (r - c_start) % sp
            out.append(torch.where(j < w - intra, j, s - w + j) if k == 0 else k * w - intra + j)
        return torch.stack(out)

    def query_offsets(self) -> torch.Tensor:
        """[SP, TP, q_rows] natural chunk offsets of the queries each chip holds after the reshard."""
        d = torch.arange(self.chunk).view(self.sp, self.w)
        return d.view(self.sp, self.tp, self.q_rows)

    @staticmethod
    def start_class(start: int) -> int:
        """The index table a chunk uses: the carry is whole from position 128 on."""
        return min(start, WINDOW)


class WindowTables:
    """Load-time tables shared by every window layer of a model (they depend only on the chunk and the mesh):
    the server-order row index per (start mod S) / 32, the attention index lists per start class (0, 32, 64, 96,
    >= 128), the chunk-row iota for the pad mask, and a zero carry."""

    def __init__(self, mesh, chunk: int):
        g = self.geo = WindowGeometry(mesh, chunk)
        self.mesh = mesh
        # server order: [SP, 1, S / 32, W] -> chip row r holds its [S / 32, W] table (replicated over TP)
        srv = torch.stack([g.server_rows(32 * k) for k in range(chunk // 32)], dim=1)  # [SP, S/32, W]
        self.srv = _upload(mesh, srv.unsqueeze(1).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, (0, None))
        # attention index lists: query d reads table rows d + 1 + j (positions start + d - 127 + j); rows of
        # positions < 0 (start < 128) dropped, the valid ones first, a sentinel tail
        self.index = self.index_lists(0)
        self.iota = _upload(
            mesh, torch.arange(chunk, dtype=torch.float32).view(1, 1, chunk, 1), ttnn.float32, ttnn.TILE_LAYOUT
        )
        self.zero_carry = _upload(mesh, torch.zeros(1, 1, WINDOW, 512), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        # pone F-S10 (ring_carry_fixed_on): the carry rows' ids into the gathered ring (written per call, h2d) and the zero block the
        # ids of rows below lo point at; load time (before rel7's first capture), persistent
        self.carry_ids = _upload(mesh, torch.zeros(1, WINDOW, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        self.carry_zero = _upload(mesh, torch.zeros(32, 512), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        self.carry_fixed_warm = False
        self.carry_ids_cur = None  # (the ids the table holds: h2d only when they change)
        self._scalars = {}
        self._rings = {}  # WINDOW_KV_KEEP=none (P.32): {layer: the working WindowRing every slot's cache shares}
        self._snap_buf = None  # WINDOW_KV_KEEP=snapshot128 (P.42): the snapshot gather's load-time output
        self._snap_send = None  # CHEAP_CCL=on (P.65): the snapshot's prepared broadcast (tt/snapshot_send.py)
        # GLUE_FOLD=on (P.19): the server-order index row of the latest start, sliced once for every cache write of
        # the chunk (window caches, compressed caches); the device scalars memoized likewise (tt/served.DeviceScalars)
        self.fold = settings.get("GLUE_FOLD") == "on"
        self._srv_row = None  # (k, [1, 1, 1, W] uint32)
        self._blocks = None  # WINDOW_KV_FORMAT=bfp8_blocks: the window region every layer writes in turn
        # CKV_PACK_BEFORE_GATHER=on (P.11), load time (agent rule 5; allocated here, not mid-forward, DS41-146): per SP
        # row block size n (W: window rows, compressed rows at ratio 1; W / 2: ratio 2) the chunk-relative row index
        # of the SP row's own rows (the pad mask) and the packed buffers, {(kind, n): (local, gathered)}: "rows" =
        # bfloat4_b row records (compressed KV), "blocks" = bfloat8_b window blocks of 32 rows
        self._sp_iota, self._packed, self._carry = {}, {}, None
        # WINDOW_KV_FORMAT=bfp8_tiles (P.18), load time: the region index lists, the chip's own rows' pad-mask iota,
        # the SP row's iota for the served write's mask (``mask_local``) and the neighbour send
        self.region_index, self._chip_iota, self.send = None, None, None
        # the window path of this geometry: WINDOW_KV_FORMAT, except that a chip with fewer than 128 own rows (the
        # decoder tail's 32 on 8x4, DECODER_SKIP=replay128, P.31) cannot take its carry from one neighbour: bfp8_tiles
        # then runs as bfp8_blocks (the same bfloat8_b window rows, the region replicated), bf16_tiles as bf16 (P.38: the
        # replicated bf16 rows; a compressed layer reads them from ``window_rows`` as the sdpa fork's kv_window, its
        # KV source's table being history only, tt/compressor.history_only)
        fmt = settings.get("WINDOW_KV_FORMAT")
        self.window_rows = None
        if fmt in ("bfp8_tiles", "bf16_tiles") and g.q_rows < WINDOW:
            if fmt == "bf16_tiles":
                self.window_rows = ttnn.zeros(  # (load time, DS41-146)
                    [1, 1, WINDOW + chunk, 512],
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh,
                    memory_config=DRAM,
                )
            fmt = "bfp8_blocks" if fmt == "bfp8_tiles" else "bf16"
        self.fmt = fmt
        self.region_on, self.blocks_on = fmt in ("bfp8_tiles", "bf16_tiles"), fmt == "bfp8_blocks"
        if self.region_on:
            assert (
                g.q_rows >= WINDOW and g.q_rows % 32 == 0
            ), f"WINDOW_KV_FORMAT=bfp8_tiles: {g.q_rows} query rows a chip; the carry must be the previous chip's"
            self.region_index = self.region_lists()
            d = g.query_offsets().unsqueeze(-1).to(torch.float32)  # [SP, TP, q_rows, 1]
            self._chip_iota = _upload(mesh, d, ttnn.float32, ttnn.TILE_LAYOUT, (0, 1))
            if g.sp > 1 and g.w % 32 == 0:
                ids = torch.arange(g.sp * g.w, dtype=torch.float32).view(g.sp, 1, g.w, 1)
                self._sp_iota[g.w] = _upload(mesh, ids, ttnn.float32, ttnn.TILE_LAYOUT, (0, None))
            if g.n > 1:
                from .window_send import WindowSend

                per, page, carry = region_geometry()
                self.send = WindowSend(mesh, self.region_pages() * per, page, carry)
        if pack_before_gather() and g.sp > 1:
            ns = sorted({n for n in (g.w, g.w // 2) if n % 32 == 0 and g.w % n == 0})
            for n in ns:
                ids = torch.arange(g.sp * n, dtype=torch.float32).view(g.sp, 1, n, 1)
                self._sp_iota[n] = _upload(mesh, ids, ttnn.float32, ttnn.TILE_LAYOUT, (0, None))
            if settings.get("CKV_FORMAT") == "bfp4_rows":
                for n in ns:
                    self._packed[("rows", n)] = self._pair(n, ROW_BFP4_BYTES)
            if self.blocks_on:
                self._packed[("blocks", g.w)] = self._pair(g.w // 32, WINDOW_BLOCK_BYTES)
                # the carry read from the served cache (TtWindowCache.carry_owner): each chip's 4 carry blocks, over
                # TP, over the mesh (chip-linear r TP + c)
                c = WINDOW // 32
                self._carry = [
                    ttnn.zeros(
                        [1, 1, k * c, WINDOW_BLOCK_BYTES],
                        dtype=ttnn.uint8,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=mesh,
                        memory_config=DRAM,
                    )
                    for k in (1, g.tp, g.n)
                ]

    def _pair(self, pages: int, width: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """(local [1, 1, pages, width], gathered [1, 1, SP pages, width]) uint8 ROW_MAJOR (load time)."""
        return tuple(
            ttnn.zeros(
                [1, 1, k * pages, width],
                dtype=ttnn.uint8,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=DRAM,
            )
            for k in (1, self.geo.sp)
        )

    def packs(self, kind: str, n: int, start: int) -> bool:
        """CKV_PACK_BEFORE_GATHER=on (P.11) applies: the buffers exist and the start is chunk-aligned (the server's
        order of each SP row is then its own block: the served write is local)."""
        return start % self.geo.chunk == 0 and (kind, n) in self._packed and pack_before_gather()

    def mask_local(self, t: ttnn.Tensor, valid: int) -> ttnn.Tensor:
        """t [1, 1, n, w] bf16 TILE, the SP row's own block of chunk rows (row r n + i on SP row r): rows at or past
        ``valid`` zeroed (exact), as ``iota``'s mask does on the gathered rows. Returns ``t`` when every row is valid
        (the caller frees what it got only when it is not ``t``)."""
        n = t.shape[-2]
        if valid >= n * self.geo.sp:
            return t
        keep = ttnn.lt(
            self._sp_iota[n], float(valid), dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(t)
        )  # (FIX.36: capped, rule 18)
        out = ttnn.multiply(t, keep, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(t))
        dealloc(keep)
        return out

    def packed(self, kind: str, n: int) -> ttnn.Tensor:
        """The local packed buffer of (kind, n) (the caller packs its rows into it at row 0)."""
        return self._packed[(kind, n)][0]

    def gather_packed(self, kind: str, n: int) -> ttnn.Tensor:
        """The local packed buffer gathered over SP (natural order) into the load-time output; the caller frees the
        result only when it is not that output (``is_kept``)."""
        local, out = self._packed[(kind, n)]
        res = ccl.all_gather(local, 2, SP_AXIS, out=out)
        # (the fabric gather returns a new wrapper of ``out``'s buffer: hand back ``out`` itself, never freed)
        return out if res.buffer_address() == out.buffer_address() else res

    def is_kept(self, t: ttnn.Tensor) -> bool:
        return any(t is pair[1] for pair in self._packed.values())

    def carry_local(self) -> ttnn.Tensor | None:
        """The local carry block buffer [1, 1, 4, WINDOW_BLOCK_BYTES] (None: not built)."""
        return self._carry[0] if self._carry is not None else None

    def gather_carry(self) -> ttnn.Tensor:
        """Every chip's packed carry blocks, chip-linear [1, 1, 4 N, WINDOW_BLOCK_BYTES] (load-time outputs, never
        freed: the caller slices its owner's 4 blocks)."""
        local, tp_out, all_out = self._carry
        t = local
        if self.geo.tp > 1:
            t = ccl.all_gather(t, 2, TP_AXIS, out=tp_out)
        res = ccl.all_gather(t, 2, SP_AXIS, out=all_out)
        if t is not local and t.buffer_address() != tp_out.buffer_address():
            dealloc(t)
        assert res.buffer_address() == all_out.buffer_address(), "gather_carry: the fabric gather (CCL_IMPL) is off"
        return all_out

    def window_blocks(self) -> ttnn.Tensor:
        """WINDOW_KV_FORMAT=bfp8_blocks: the window region [carry 128 | chunk S] as bfloat8_b blocks of 32 rows,
        [1, 1, (128 + S) / 32, WINDOW_BLOCK_BYTES] uint8 ROW_MAJOR, replicated; allocated once, each layer writes
        its rows and runs its attention before the next (one queue)."""
        if self._blocks is None:
            self._blocks = ttnn.zeros(
                [1, 1, (WINDOW + self.geo.chunk) // 32, WINDOW_BLOCK_BYTES],
                dtype=ttnn.uint8,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=DRAM,
            )
        return self._blocks

    def put_window_rows(self, carry: ttnn.Tensor, kv_rm: ttnn.Tensor) -> ttnn.Tensor:
        """WINDOW_KV_FORMAT=bf16_tiles where a chip owns < 128 rows (P.38): [carry 128 | chunk S] bf16 ROW_MAJOR rows
        (replicated, not consumed) into ``window_rows``, which is returned (a compressed layer's kv_window)."""
        w = self.window_rows
        assert carry.shape[-2] == WINDOW and kv_rm.shape[-2] == self.geo.chunk, (carry.shape, kv_rm.shape)
        for rows, row0 in ((carry, 0), (kv_rm, WINDOW)):
            n = rows.shape[-2]
            ttnn.bringup.slice_write(rows, w, [0, 0, row0, 0], [1, 1, row0 + n, 512], [1, 1, 1, 1], max_grid=max_grid())
        return w

    def region_pages(self) -> int:
        """WINDOW_KV_FORMAT=bfp8_tiles: pages (32-row blocks) of a chip's window region [carry 128 | q_rows]."""
        return (WINDOW + self.geo.q_rows) // 32

    def region_lists(self) -> dict:
        """WINDOW_KV_FORMAT=bfp8_tiles: ``index_lists`` in each chip's own region (load time): region row 0 is
        position start + d0 - 128 (d0 the chip's first query offset), so query d reads region rows d - d0 + 1 + j;
        positions < 0 dropped (chip 0 at starts < 128), the valid ids first, a sentinel tail. {class: [SP, TP, q_rows,
        128] uint32 ROW_MAJOR, chip (r, c) its own}."""
        d = self.geo.query_offsets().unsqueeze(-1)  # [SP, TP, q, 1]
        d0 = d[:, :, :1]
        j = torch.arange(WINDOW)
        out = {}
        for cls in range(0, WINDOW + 1, 32):
            lo = torch.clamp(d + 1, min=WINDOW - cls)
            n = d + WINDOW - lo + 1
            ids = torch.where(j < n, lo - d0 + j, torch.full_like(lo + j, SENTINEL))
            assert int(ids.max()) < self.region_pages() * 32, int(ids.max())
            out[cls] = _upload(self.mesh, ids.to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, (0, 1))
        return out

    def write_carry_ids(self, ids: torch.Tensor) -> bool:
        """F-S10's persistent carry id table <- ``ids`` (int64 [WINDOW], ring_carry_ids) when it holds others (h2d); -> whether it wrote.
        Never inside a P trace capture (the host half of a traced chunk writes them before it: trace B step 3)."""
        key = tuple(int(v) for v in ids)
        if key == self.carry_ids_cur:
            return False
        # (tail, trace B step 3: a capture would bake this h2d; the traced chunk's host half must have written them)
        if _capturing():
            raise RuntimeError(
                "F-S10 carry ids not prepared: a P trace capture needs other ring-carry ids than the table holds (the host half of a "
                "traced ring-carry chunk writes them before the capture / replay: runners/adapter._prewrite_carry_ids)"
            )
        host = from_torch(
            ids.to(torch.int32).reshape(1, WINDOW), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )  # fmt: skip
        ttnn.copy_host_to_device_tensor(host, self.carry_ids)
        self.carry_ids_cur = key
        return True

    def mask_chip(self, t: ttnn.Tensor, valid: int) -> ttnn.Tensor:
        """WINDOW_KV_FORMAT=bfp8_tiles: t [1, 1, q_rows, w] bf16 TILE, the chip's own rows: rows at or past chunk
        offset ``valid`` zeroed (exact). Returns ``t`` when every row is valid."""
        if valid >= self.geo.chunk:
            return t
        from . import chunk_scalars

        vt = chunk_scalars.valid_rows_f32(
            self.mesh, 1, valid
        )  # (trace B: the threshold as device data; None: the host float)
        keep = ttnn.lt(
            self._chip_iota,
            float(valid) if vt is None else vt,
            dtype=ttnn.bfloat16,
            memory_config=DRAM,
            sub_core_grids=sub_cores(t),
        )  # (FIX.36: capped, rule 18)
        out = ttnn.multiply(t, keep, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(t))
        dealloc(keep)
        return out

    def index_lists(self, base: int) -> dict:
        """The window index lists per start class with the window region at table row ``base`` (load time): query d
        reads rows base + d + 1 + j; positions < 0 dropped, the valid ids first, a sentinel tail. {class: [SP, TP,
        q_rows, 128] uint32 ROW_MAJOR, chip (r, c) its own query rows}."""
        d = self.geo.query_offsets().unsqueeze(-1)  # [SP, TP, q, 1]
        j = torch.arange(WINDOW)
        out = {}
        for cls in range(0, WINDOW + 1, 32):
            lo = torch.clamp(d + 1, min=WINDOW - cls)
            n = d + WINDOW - lo + 1
            ids = torch.where(j < n, base + lo + j, torch.full_like(lo + j, SENTINEL))
            out[cls] = _upload(self.mesh, ids.to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, (0, 1))
        return out

    def snapshot_gather_buf(self) -> tuple:
        """WINDOW_KV_KEEP=snapshot128 (P.42): the outputs of the snapshot's ring gathers, bf16 ROW_MAJOR, allocated once
        at load time (the first snapshot cache) and shared by every layer and slot: [1, 1, TP x 192, 512] (over TP) and
        [1, 1, N x 192, 512] (then over SP: every chip's ring, chip-linear); None for an axis of size 1. Reused by
        every call: under CCL_IMPL=fabric the gather's ready fence keeps a chip from writing a peer's buffer before the
        peer started that gather (so after its previous slices of it), sound with each axis on its own semaphore pair
        (tt/ccl._sems, DS41-216)."""
        if self._snap_buf is None:
            g = self.geo
            alloc = lambda rows: ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, rows, 512]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM
            )
            # (the TP gather's output, then the SP gather's: chip-linear r TP + c, chip q's ring at rows q 192)
            self._snap_buf = (alloc(g.tp * RING) if g.tp > 1 else None, alloc(g.n * RING) if g.sp > 1 else None)
        return self._snap_buf

    def snapshot_send(self):
        """CHEAP_CCL=on (P.65): the window snapshot's one-program broadcast (tt/snapshot_send.SnapshotSend), made at
        load time (the first snapshot cache); None on one chip or under CHEAP_CCL=legacy."""
        if self.geo.n < 2 or not cheap_snapshot():
            return None
        if self._snap_send is None:
            from .snapshot_send import SnapshotSend, share_across_sizes, shared_instance

            # (DSV41_RFP2_FINAL_SIZES: one SnapshotSend a mesh for every P size's window tables: its 4 L1_SMALL semaphores once)
            self._snap_send = (
                shared_instance("snap", self.mesh, 0, lambda: SnapshotSend(self.mesh))
                if share_across_sizes()
                else SnapshotSend(self.mesh)
            )
        return self._snap_send

    def shared_ring(self, layer: int) -> "WindowRing":
        """WINDOW_KV_KEEP=none (P.32): layer's working ring (made at the first slot's state, then shared): what the
        running request's next chunk reads; no slot keeps window rows of its own."""
        if layer not in self._rings:
            self._rings[layer] = WindowRing(self.mesh)
        return self._rings[layer]

    def scalars(self, step: int, n: int) -> DeviceScalars:
        """Load-time device values 0, step, .., (n - 1) step (tt/served.DeviceScalars), shared by every cache."""
        if (step, n) not in self._scalars:
            self._scalars[(step, n)] = DeviceScalars(self.mesh, [step * k for k in range(n)], memo=self.fold)
        return self._scalars[(step, n)]

    def srv_row(self, k: int) -> ttnn.Tensor:
        """Row k of the server-order index table, [1, 1, 1, W] uint32 ROW_MAJOR (positions (32 k) mod S on). The
        caller releases it with ``release_srv`` (GLUE_FOLD=on keeps the latest row for the chunk's other writes)."""
        hit = self._srv_row
        if hit is not None and hit[0] == k:
            return hit[1]
        from .page_copy import on as pos_dynamic
        from .page_copy import pages_of

        if pos_dynamic():  # MB.2: row k's page copied (k a runtime value)
            idx = pages_of(self.srv, k, 1, [1, 1, 1, self.geo.w])
        else:
            idx = ttnn.slice(
                self.srv,
                [0, 0, k, 0],
                [1, 1, k + 1, self.geo.w],
                memory_config=DRAM,
                sub_core_grids=sub_cores(self.srv),
            )
        if self.fold:
            if hit is not None:
                dealloc(hit[1])
            self._srv_row = (k, idx)
        return idx

    def release_srv(self, idx: ttnn.Tensor) -> None:
        if self._srv_row is None or idx is not self._srv_row[1]:
            dealloc(idx)

    def end_chunk(self) -> None:
        """pone D1 / D2 (TRACE_SAFE=on): the DeviceScalars memos and the kept srv_row go at the chunk's end."""
        for sc in self._scalars.values():
            sc.clear_memo()
        if self._srv_row is not None:
            if self._srv_row[1].is_allocated():
                dealloc(self._srv_row[1])
            self._srv_row = None


RING = WINDOW + 64  # WINDOW_KV_KEEP=ring (P.32): rows kept a layer, the window + the server's kv_block_size
SNAP = WINDOW  # WINDOW_KV_KEEP=snapshot128 (P.42): rows of the served window snapshot a layer (position p at p % 128)


def cheap_snapshot() -> bool:
    """CHEAP_CCL (P.65): on = the window snapshot as one prepared fabric broadcast (tt/snapshot_send.py)."""
    return settings.get("CHEAP_CCL") == "on"


def _ring_pieces_ind(mesh, g, pieces):
    """pone perf-trace: the fused window write's ring pieces as kern's Ind values of P's words "ring_pieces"
    (tt/chunk_scalars.ring_pieces of the chunk context), or None (direct)"""
    from . import chunk_scalars

    vals = [int(v) for p in pieces for v in p]
    vals += [0] * (3 * chunk_scalars.RING_PIECES - len(vals))
    iv = chunk_scalars.indirect_values(
        mesh, f"ring_pieces@{g.q_rows}", lambda c, q=g.q_rows, n=g.n: chunk_scalars.ring_pieces(c, q, n), vals
    )  # (named per q_rows: each chunk size of a multi-size P, PONE_P_SIZES, has its own words in the one table)
    return None if iv is None else [tuple(iv[3 * j : 3 * j + 3]) for j in range(chunk_scalars.RING_PIECES)]


def ring_rep_trace_on() -> bool:
    """pone trace B, the 1024 lane (tail 12-04, post-rel8 item 4; PONE_P_TRACE_RING_REP=1, default off until its device check): below
    128 query rows a chip (the window's replicated "bf16" format, the 1024 lane on 32 chips) a partial chunk's ring write
    (TtWindowCache.write: ring rows by the chunk's end) as page copies whose offsets are P's words "ring_rep@<rows>", and _window_rows'
    pad mask by the device threshold (chunk_scalars.valid_rows_f32 under END_MASK); book_own_write then models that write, so the
    chunk's host book is replayable at another end (the capture's ring rows and mask no longer baked)"""
    return os.environ.get("PONE_P_TRACE_RING_REP", "0") == "1"


RING_REP_WORDS = 6  # (the replicated write's ring pieces: at most two (the wrap) x (source row, ring row, rows))


def shared_rep_words() -> bool:
    """DSV41_RFP2_FINAL_SIZES set (a third P size, default off): the replicated-format sizes (below 128 query rows a chip: the 1024 lane,
    3072) share ONE set of P's named words for the ring_rep pieces and the snapshot codes, filled from the running chunk's own size
    (chunk_scalars ctx["chunk"]): P's named range (words 8-31) holds exactly carry_slots 2 + ring_pieces@160 12 + snap_codes@160 2 +
    snap_codes@32 2 + ring_rep@1024 6 = 24, so a per-size ring_rep@3072 / snap_codes@96 did not fit, the 3072 ring write went direct and
    every 3072 partial final's host book was refused (sz_b8 [M]: "rep_direct ('direct', 'ind')", all 3072 finals eager). One chunk runs
    at a time and begin_chunk refills the words for it, so the shared words hold the running size's values. Off: per-size names.
    """
    return bool(os.environ.get("DSV41_RFP2_FINAL_SIZES", "").strip())


def ring_rep_words(rows: int):
    """(name, value function) of the replicated ring write's words for a chunk of ``rows``"""
    from . import chunk_scalars

    if shared_rep_words():
        return "ring_rep", lambda c: chunk_scalars.ring_rep(c, int(c["chunk"]))
    return f"ring_rep@{int(rows)}", lambda c, r=int(rows): chunk_scalars.ring_rep(c, r)


def snap_codes_words(q_rows: int, kv_block: int, own: bool):
    """(name, value function) of the snapshot send's codes: per q_rows; with shared_rep_words one name for every replicated-format size
    (its codes do not depend on q_rows: every block local, 0xFE)"""
    from . import chunk_scalars

    if shared_rep_words() and not own:
        return "snap_codes@rep", lambda c, q=int(q_rows), b=int(kv_block): chunk_scalars.snap_codes(c, q, b, False)
    return f"snap_codes@{int(q_rows)}", lambda c, q=int(q_rows), b=int(kv_block), o=bool(own): chunk_scalars.snap_codes(
        c, q, b, o
    )


def _ring_rep_ind(mesh, rows: int, pieces):
    """the replicated ring write's pieces [(source row, ring row, rows)] (WindowRing.plan of TtWindowCache.write's span) as kern's Ind
    values of P's words "ring_rep@<rows>" (chunk_scalars.ring_rep), two pieces (the second (0, 0, 0) when there is no wrap: a page
    copy of 0 pages moves nothing), or None (direct: off, no chunk context, the words do not hold these pieces, or no room left)
    """
    from . import chunk_scalars

    vals = [int(v) for p in pieces for v in p]
    if len(vals) > RING_REP_WORDS:
        return None
    vals += [0] * (RING_REP_WORDS - len(vals))
    name, fn = ring_rep_words(rows)
    try:
        iv = chunk_scalars.indirect_values(mesh, name, fn, vals)
    except ValueError:  # (P's named words full: the write stays direct, its book refused: the chunk runs eager)
        return None
    return None if iv is None else [tuple(iv[3 * j : 3 * j + 3]) for j in range(RING_REP_WORDS // 3)]


def _capturing() -> bool:
    from .p_trace_set import capturing

    return capturing()


def ring_carry_trace_on() -> bool:
    """pone perf-trace trace B step 3 (audit_trace.md §15.4; PONE_P_TRACE_RING_CARRY=1, default off until its device check): a P trace
    capture of a chunk that reads its window carry from the ring takes F-S10's fixed-shape read too (its programs exist: every eager
    carry read builds them); its only per-chunk value, the carry ids, is device data the host half writes before each capture / replay
    (runners/adapter: TtWindowCache.carry_ids_at + WindowTables.write_carry_ids)"""
    return os.environ.get("PONE_P_TRACE_RING_CARRY", "0") == "1"


def ring_carry_fixed_on() -> bool:
    """pone F-S10 (wire pb6: _ring_carry's ring slices / owner-run slices / concat, offsets by position and owner chip, built at serve
    time after rel7's capture): DS41_RING_CARRY_FIXED=1 (default) = the direct carry read as ONE fixed-shape program set (ring_carry_ids)
    """
    return os.environ.get("DS41_RING_CARRY_FIXED", "1") == "1"


def _carry_rows_vec(ring, start: int, lo: int, chips: int, default: int) -> torch.Tensor:
    """The ring_carry_ids / store_api.ring_select_ids loop over the WINDOW carry rows as tensor ops: row i (position p = start - WINDOW + i)
    -> owner x RING + p % RING (owner None: 0), ``default`` for p < max(0, lo). Same values, same asserts."""
    own = torch.tensor([0 if o is None else int(o) for o in ring.own], dtype=torch.long)
    nb = int(own.numel())
    lo = max(0, int(lo))
    p = start - WINDOW + torch.arange(WINDOW, dtype=torch.long)
    keep = p >= lo
    c = own[torch.div(p.clamp(min=0), 32, rounding_mode="floor") % nb]
    assert bool(((c >= 0) & (c < chips))[keep].all()), (c[keep].tolist(), chips)
    return torch.where(keep, c * RING + p.clamp(min=0) % RING, torch.full_like(p, default))


def ring_carry_ids(ring, start: int, lo: int, chips: int) -> torch.Tensor:
    """int64 [WINDOW] (host): for carry row i (position p = start - WINDOW + i) the row of the mesh-gathered ring plus one zero block
    ([chips x RING + 32, width], chip-linear) holding p: owner x RING + p % RING (a block every chip holds, owner None: chip 0's copy, as
    _ring_carry's owner runs take it), the first zero row chips x RING for p < max(0, lo) (the old path's leading zeros).
    """
    if pf2_on("DSV41_PF2_CARRY_IDS"):
        return _carry_rows_vec(ring, int(start), int(lo), int(chips), int(chips) * RING)
    out = torch.full((WINDOW,), int(chips) * RING, dtype=torch.long)
    lo = max(0, int(lo))
    for i in range(WINDOW):
        p = int(start) - WINDOW + i
        if p < lo:
            continue
        o = ring.own[(p // 32) % ring.BLOCKS]
        c = 0 if o is None else int(o)
        assert 0 <= c < chips, (c, chips)
        out[i] = c * RING + p % RING
    return out


def _ring_carry_ind(mesh, ring, start: int, n: int, width: int):
    """pone perf-trace (PONE_P_IND_FABRIC): the carry's ring rows [start - 128, start) as two 64-row page copies whose
    ring rows are P's words "carry_slots" (tt/chunk_scalars.carry_slots), into a new [1, 1, 128, width] bf16 ROW_MAJOR
    tensor (the caller's ``local``); the direct path's slices depend on start mod 192 (one or two slices, their offsets:
    a graph bucket). None (direct): off, a partial carry, a start not 64-aligned, no chunk context at ``start``.
    Its own bring-up switch, PONE_P_IND_CARRY=1 (with PONE_P_IND_FABRIC=1), until its device gate."""
    import os

    from . import chunk_scalars

    if (
        os.environ.get("PONE_P_IND_CARRY", "0") != "1"
        or int(n) != WINDOW
        or int(start) % 64
        or tuple(ring.t.shape)[-2:] != (RING, width)
    ):
        return None
    iv = chunk_scalars.indirect_values(
        mesh, "carry_slots", chunk_scalars.carry_slots, chunk_scalars.carry_slots({"start": start})
    )
    if iv is None:
        return None
    from .page_copy import page_copy

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, WINDOW, width]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, DRAM
    )
    page_copy(ring.t, out, iv[0], 0, WINDOW // 2)
    page_copy(ring.t, out, iv[1], WINDOW // 2, WINDOW // 2)
    return out


def _snap_codes_ind(mesh, g, send, blocks):
    """pone perf-trace: the snapshot send's (rrp, cp) as kern's Ind values of P's words "snap_codes"
    (tt/chunk_scalars.snap_codes), or None (direct)"""
    from . import chunk_scalars

    if not hasattr(send, "call_ind"):
        return None
    kv = int(settings.get("KV_BLOCK_SIZE"))
    own = g.q_rows >= WINDOW  # (below it the window is the replicated "bf16" format: every chip's ring holds the rows)
    name, fn = snap_codes_words(
        g.q_rows, kv, own
    )  # (per q_rows, as ring_pieces; shared across replicated sizes with DSV41_RFP2_FINAL_SIZES)
    return chunk_scalars.indirect_values(mesh, name, fn, list(send.packed(blocks)))


def window_keep() -> str:
    """WINDOW_KV_KEEP (P.32, P.42): snapshot128 | full | ring | none."""
    return settings.get("WINDOW_KV_KEEP")


def snapshot_cap(end: int, block: int | None = None) -> int:
    """Decode's cap of a chunk ending at ``end`` = the engine's actual_end (P.42; P.49, DS41-219). Decode's cap is
    reusable_prefix_cap(kv_block, prompt_len) = (prompt_len - 1) // kv_block x kv_block (tt-d-gen 48b79127fb1
    prefix_indexer.hpp:78-81), and under PD_DISAGG the engine hands prefill actual_end = prompt_compute_end =
    prompt_len - 1 (types.hpp:101-110; prefill_writer.cpp:125-131 ends the last chunk there), so cap = end // kv_block
    x kv_block: the last kv_block boundary at or below ``end`` (KV_BLOCK_SIZE). A one-token prompt (actual_end 1,
    types.hpp:109) gives 0 both ways. A non-last chunk ends on a block (cold starts, a multiple of the block size per
    chunk), so its cap is its end. (P.42 used (end - 1) // kv_block x kv_block, 64 positions early when prompt_len % 64
    == 1.)"""
    b = int(settings.get("KV_BLOCK_SIZE")) if block is None else int(block)
    return int(end) // b * b if end > 0 else 0


def decoder_skip_stop(prompt_len: int, block: int | None = None) -> int:
    """DECODER_SKIP=decode (P.51, Kartik's cut): where tt-d-gen stops prefill for a prompt of ``prompt_len`` tokens,
    P = (N - 128) // kv_block x kv_block (exclusive; N 5002 -> P 4864): the engine's actual_end of the request's last
    chunk, and decode's cap of it (snapshot_cap(P) == P). Decode runs [P, N) through all 40 layers itself."""
    b = int(settings.get("KV_BLOCK_SIZE")) if block is None else int(block)
    return max(0, (int(prompt_len) - WINDOW) // b * b)


def prefill_end(end: int) -> int:
    """PREFILL_END (P.49): where the serving runtime stops computing a chunk the engine ends at ``end``: cap =
    snapshot_cap(end) (decode's cap; positions at or past it are pad), end = ``end`` (P.42's path)."""
    return snapshot_cap(end) if settings.get("PREFILL_END") == "cap" else int(end)


def ring_cores() -> tuple:
    """WINDOW_RING_CORES (P.32): (max_grid CoreCoord, sub_core_grids CoreRangeSet) of one row of that many cores, the
    grid of the ring's small copies (<= 192 rows of 1 KiB a chip): a dispatch's host cost on 32 chips is its per-core
    runtime args (DS41-145); a row of cores is inside every box's grid and the Galaxy cap."""
    n = int(settings.get("WINDOW_RING_CORES"))
    return ttnn.CoreCoord(n, 1), ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(n - 1, 0))})


class WindowRing:
    """WINDOW_KV_KEEP=ring | none (P.32): the last RING (192) window rows of one layer, [1, 1, 192, 512] bf16 ROW_MAJOR
    on every chip (load time, written in place): position p at row p mod 192, in 32-row blocks. Who holds a block is
    host bookkeeping: ``pos[j]`` the first position of block j (None: none), ``vend[j]`` the end of its valid rows (the
    rows past a chunk's actual end are the pad's zeros), ``own[j]`` the chip (chip-linear r TP + c) whose ring holds
    it, None = every chip. A write from a chip's own rows (``TtWindowCache.write_own``) leaves the other chips' copies
    of those rows stale (they wrote their own rows there, same op): a read of an owned block gathers it from the owner.
    ``writer``: the cache that wrote it last (WINDOW_KV_KEEP=none: one ring a layer shared by the model's slots), ``end``
    the last write's actual end."""

    BLOCKS = RING // 32

    def __init__(self, mesh, width: int = 512):
        self.mesh, self.width = mesh, width
        self.t = ttnn.zeros(
            [1, 1, RING, width], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM
        )
        self.grid, self.cores = ring_cores()
        self.reset()

    def reset(self) -> None:
        self.pos, self.vend, self.own = [None] * self.BLOCKS, [0] * self.BLOCKS, [None] * self.BLOCKS
        self.end, self.writer = None, None

    @property
    def nbytes(self) -> int:
        """Bytes a chip."""
        return RING * self.width * 2

    def holds(self, p0: int, p1: int) -> bool:
        """Every row of positions [p0, p1) (p0 32-aligned) is in the ring."""
        for p in range(p0, p1, 32):
            j = (p // 32) % self.BLOCKS
            if self.pos[j] != p or self.vend[j] < min(p + 32, p1):
                return False
        return True

    def put(self, src: ttnn.Tensor, row0: int, p0: int, n: int, valid: int, owner: int | None) -> None:
        """src [1, 1, R, 512] bf16 ROW_MAJOR (every chip the same op, not consumed): its rows [row0, row0 + n) are
        positions [p0, p0 + n) (32-aligned), valid below ``valid`` (zeros past it) -> ring rows p mod 192 (one or two
        pieces: the wrap), held by ``owner``."""
        self.copy(src, self.plan(row0, p0, n, valid, owner))

    def copy(self, src: ttnn.Tensor, pieces) -> None:
        """``put``'s device half: the pieces [(source row, ring row, rows)] of ``plan`` copied (slice + slice_write)"""
        rows = int(src.shape[-2])
        for r, slot, take in pieces:
            whole = r == 0 and take == rows  # (a full-range slice returns src's own buffer, K-1)
            piece = (
                src
                if whole
                else ttnn.slice(
                    src, [0, 0, r, 0], [1, 1, r + take, self.width], memory_config=DRAM, sub_core_grids=self.cores
                )
            )
            ttnn.bringup.slice_write(
                piece, self.t, [0, 0, slot, 0], [1, 1, slot + take, self.width], [1, 1, 1, 1], max_grid=self.grid
            )
            if not whole:
                dealloc(piece)

    def copy_ind(self, src: ttnn.Tensor, pieces) -> None:
        """PONE_P_TRACE_RING_REP: the pieces as page copies whose (source row, ring row, rows) are kern's Ind values (one page a row of
        512 bf16 on both sides: ROW_MAJOR interleaved); a piece of 0 rows moves nothing"""
        from .page_copy import page_copy

        for r, slot, take in pieces:
            page_copy(src, self.t, r, slot, take)

    # pone F-S10: (rows, width, grid) whose put() slices are built (process-wide; every layer's ring shares them)
    _WARMED = set()

    @staticmethod
    def slice_pieces(rows: int) -> list[tuple[int, int]]:
        """Every (source row r, rows take) ``put`` can slice out of a [.., rows, width] source: r and take multiples of 32,
        take >= 32, r + take <= rows, not the whole source (which put copies without a slice): put's pieces come from plan,
        whose rows / positions are 32-aligned (asserted there)."""
        return [
            (r, take)
            for r in range(0, rows, 32)
            for take in range(32, rows - r + 1, 32)
            if not (r == 0 and take == rows)
        ]

    @staticmethod
    def write_pieces(rows: int) -> list[tuple[int, int]]:
        """Every (ring slot, rows take) ``put`` can slice_write from a [.., rows, width] source: slot a multiple of 32 below RING, take a
        multiple of 32 with take <= rows and slot + take <= RING (plan cuts at the wrap)"""
        return [(slot, take) for slot in range(0, RING, 32) for take in range(32, min(int(rows), RING - slot) + 1, 32)]

    def warm_slices(self, rows: int) -> int:
        """pone F-S10 (wire pb5: slice @ put, bounds by ring slot / chip piece, built at a resumed chunk's start after rel7's
        capture): build every ``slice_pieces(rows)`` slice of a [1, 1, rows, width] source once per process, at load
        time (before rel7's first capture). A small finite set (14 at P's 160 own rows a chip). -> slices built now."""
        key = (int(rows), int(self.width), str(self.cores))
        if key in WindowRing._WARMED:
            return 0
        src = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, int(rows), self.width]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM
        )
        n = 0
        for r, take in self.slice_pieces(int(rows)):
            piece = ttnn.slice(
                src, [0, 0, r, 0], [1, 1, r + take, self.width], memory_config=DRAM, sub_core_grids=self.cores
            )
            dealloc(piece)
            n += 1
        # (sched g4b_b8_44f: put's slice_write into the ring is keyed by its piece's rows and the ring bounds too: every (slot, take) a
        #  32-aligned piece of <= rows rows can have, into a scratch ring)
        scratch = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, RING, self.width]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM
        )
        for slot, take in self.write_pieces(int(rows)):
            piece = (
                src
                if take == int(rows)
                else ttnn.slice(
                    src, [0, 0, 0, 0], [1, 1, take, self.width], memory_config=DRAM, sub_core_grids=self.cores
                )
            )
            ttnn.bringup.slice_write(
                piece, scratch, [0, 0, slot, 0], [1, 1, slot + take, self.width], [1, 1, 1, 1], max_grid=self.grid
            )
            if piece is not src:
                dealloc(piece)
            n += 1
        dealloc(scratch)
        dealloc(src)
        WindowRing._WARMED.add(key)
        return n

    def plan(self, row0: int, p0: int, n: int, valid: int, owner: int | None) -> list[tuple[int, int, int]]:
        """Host only: ``put``'s bookkeeping, and its pieces [(source row, ring row, rows)] (one or two: the wrap) for
        the caller to copy (``put``, or ATTN_FUSE=on's fused window write, tt/window_send.WindowSend.fused)."""
        assert p0 % 32 == 0 and n % 32 == 0 and row0 % 32 == 0, (p0, n, row0)
        pieces = []
        p, r = p0, row0
        while p < p0 + n:
            slot = p % RING
            take = min(RING - slot, p0 + n - p)
            pieces.append((r, slot, take))
            for q in range(p, p + take, 32):
                j = (q // 32) % self.BLOCKS
                self.pos[j], self.vend[j], self.own[j] = q, max(q, min(q + 32, valid)), owner
            p += take
            r += take
        return pieces

    def host_rows(self) -> list[torch.Tensor]:
        """Every chip's ring [192, 512] (chip-linear), host."""
        return [ttnn.to_torch(t).reshape(RING, self.width) for t in ttnn.get_device_tensors(self.t)]

    def free(self) -> None:
        if self.t is not None and self.t.is_allocated():
            dealloc(self.t)
        self.t = None


class TtWindowCache:
    """The served 0_window_kv cache of one layer and slot: a slab [1, 1, rows, 512] bf16 ROW_MAJOR per chip of a
    served-cache tensor (tt/served.py: ND-sharded one 32-token record per shard, round-robin over the DRAM banks),
    TP-dedup (update_padded_kv_cache's sp x tp order, module docstring). ``slab``: a (slot, layer) of the serving
    engine's cache (tt/runners/kv_contract.py); None = a tensor of its own (the ladder). ``write`` and ``carry`` run
    per chunk on the device; the ``*_host`` methods are the harness / serving boundary."""

    WIDTH = 512

    def __init__(
        self,
        mesh,
        tables: WindowTables,
        max_seq: int,
        slab: CacheSlab | None = None,
        keep: str | None = None,
        ring: WindowRing | None = None,
    ):
        """``keep`` (WINDOW_KV_KEEP, P.32; None: the setting): full = the served slab of every position; ring = a
        WindowRing of this cache's own (no slab); none = ``ring``, the model's working ring of this layer shared by
        its slots (WindowTables.shared_ring; a ring of its own when not given); snapshot128 (P.42) = a ring of its own
        as ``ring`` plus the served snapshot ``snap`` (``slab``: the engine's (slot, layer) of the 0_window_kv snapshot
        tensor, [.., 1, 128, 512]; None = an own one, the ladder), written by ``write_snapshot``."""
        self.mesh, self.tables, self.geo = mesh, tables, tables.geo
        g = self.geo
        self.rows = g.cache_rows(max_seq)
        self.max_seq = self.rows * g.n
        self.tp_axis = TP_AXIS if g.tp > 1 else None
        self.keep = keep = keep or window_keep()
        assert keep in ("full", "ring", "none", "snapshot128"), keep
        # WINDOW_KV_KEEP=ring | none (P.32): the ring (``ring_owned``: freed with this cache), the carry it took before
        # this chunk's write overwrote it ((start, [1, 1, 128, 512]) handed to ``carry``), and whether this cache ever
        # held a row (a slot that never did starts its window at its first chunk: TtDS41Model.begin_chunk), and where
        # that first chunk started (``origin``, DS41-208: a chunk at or before it restarts the slot's window there)
        self.ring, self.ring_owned, self._pending, self.history = None, False, None, False
        self.origin = None
        # WINDOW_KV_KEEP=snapshot128 (P.42): the served snapshot (CacheSlab of 128 rows) and the cap it was last written
        # at (host bookkeeping, None: never)
        self.snap, self.snap_cap, self.snap_missing = None, None, None
        # snapshot128: the pulled-back last chunk's carry, kept apart (``pin``, a WindowRing holding only positions
        # [pin_at - 128, pin_at), pin_at = max_seq - chunk: the one start the server sends whose carry the ring of 192
        # cannot hold, prefill_writer.cpp:63-67); None: not kept
        self.pin, self.pin_at = None, None
        if keep == "full":
            if slab is None:
                slab = CacheSlab(alloc_served(mesh, self.WIDTH, self.rows, 32, 1, dedup=True), owned=True)
            assert (slab.rows, slab.width) == (self.rows, self.WIDTH), (slab.rows, slab.width, self.rows)
        elif keep == "snapshot128":
            if slab is None:
                slab = CacheSlab(alloc_served(mesh, self.WIDTH, SNAP, 32, 1, dedup=False), owned=True)
            assert (slab.rows, slab.width) == (SNAP, self.WIDTH), (slab.rows, slab.width)
            self.snap, slab = slab, None
            self.ring_owned, self.ring = True, WindowRing(mesh, self.WIDTH)
            if tables.snapshot_send() is None:  # (load time: CHEAP_CCL=on gathers nothing, P.65)
                tables.snapshot_gather_buf()
            if self.max_seq - g.chunk > 0:
                self.pin, self.pin_at = WindowRing(mesh, self.WIDTH), self.max_seq - g.chunk
        else:
            assert slab is None, f"WINDOW_KV_KEEP={keep}: no served 0_window_kv slab (the engine's is every position)"
            self.ring_owned = keep == "ring" or ring is None
            self.ring = WindowRing(mesh, self.WIDTH) if self.ring_owned else ring
        self.slab = slab
        if self.ring is not None and os.environ.get("DS41_RING_WARM_SLICES", "1") == "1":
            # (pone F-S10: write_own's / the pin's put slices of the chip's own rows, every bound, before rel7's capture)
            self.ring.warm_slices(g.q_rows)
        if self.ring is not None:  # (pone F-S10: the fixed-shape carry read's programs, once per geometry)
            self.warm_ring_carry()
        # GLUE_FOLD=on (P.19): the previous chunk's kv rows (next start, [1, 1, S, 512] bf16 ROW_MAJOR) when it was
        # whole: the next chunk's carry is their last 128 rows (one slice instead of the cache read). Dropped by any
        # other write (another start, a host load) and by free().
        self._tail = None
        # (PONE_P_TRACE_RING_REP: how the last chunk wrote the ring: "ind" / "direct" by write()'s replicated path, None by write_own;
        #  and _window_rows' pad mask: "ind" (device threshold), "host" (a host float), "none" (a whole chunk, no mask))
        self.rep_write, self.rep_mask, self.rep_pin = None, None, None
        # pone D5 (TRACE_SAFE=on): the kept tail's last 128 rows, copied at the chunk's end into this persistent buffer
        # (allocated here, before rel7's first capture) so no chunk allocation outlives the chunk and the next chunk's
        # carry is still one copy, not a cache gather
        self._keep_buf = None
        from .settings import settings as _settings

        if _settings.get("TRACE_SAFE") == "on":
            self._keep_buf = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, WINDOW, self.WIDTH]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, DRAM
            )
        # CKV_PACK_BEFORE_GATHER=on (P.11): the previous chunk's last 128 rows as its 4 bfloat8_b window blocks (next
        # start, [1, 1, 4, WINDOW_BLOCK_BYTES] uint8) when it was whole: the next chunk's carry blocks as they are
        self._tail_blocks = None
        # (allocated here, at load time, and written in place: a buffer allocated mid-forward and kept shifts the
        # later steps' addresses, DS41-146)
        self._tail_buf = None
        # WINDOW_KV_FORMAT=bfp8_tiles (P.18): the kept tail (load time; written by the last chip only): the carry of
        # chip 0's region, [1, 1, 4, WINDOW_BLOCK_BYTES] uint8, and the start it is the carry of (None: not valid)
        self.rtail, self.rtail_end = None, None
        # DECODER_SKIP=exact (P.30): positions [lo, hi) whose rows this layer skipped (never computed; the cache holds
        # zeros or another request's rows there), None = none. A chunk whose carry [start - 128, start) touches them
        # masks its whole carry (``carry_class`` 0: the window index lists of position 0) and reads no carry rows
        self.missing = None
        # DECODER_SKIP=replay128 (P.31): a chunk start whose window is truncated there (a replay of a cached prefix's
        # last tokens, the decoder tail): its carry masked as ``missing`` would (start class 0), None = none
        self.cut = None
        if tables.region_on:
            _, page, carry = region_geometry()  # (bf16_tiles, P.26: [1, 1, 128, 512] bf16 rows)
            bf = region_bf16()
            self.rtail = ttnn.zeros(
                [1, 1, carry, page // 2 if bf else page],
                dtype=ttnn.bfloat16 if bf else ttnn.uint8,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=DRAM,
            )
        if tables.carry_local() is not None:
            self._tail_buf = ttnn.zeros(
                [1, 1, WINDOW // 32, WINDOW_BLOCK_BYTES],
                dtype=ttnn.uint8,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=DRAM,
            )

    def keep_blocks(self, gathered: ttnn.Tensor, start: int, end: int) -> None:
        """``gathered``: the chunk's window blocks [1, 1, S / 32, WINDOW_BLOCK_BYTES]; when the chunk is whole, its last
        4 blocks (positions [end - 128, end)) are copied into the load-time tail buffer as the next chunk's carry."""
        self._drop_tail()
        if end == start + self.geo.chunk and self._tail_buf is not None:
            nb, c = gathered.shape[-2], WINDOW // 32
            ttnn.slice(
                gathered,
                [0, 0, nb - c, 0],
                [1, 1, nb, WINDOW_BLOCK_BYTES],
                memory_config=DRAM,
                output_tensor=self._tail_buf,
                sub_core_grids=sub_cores(gathered),
            )
            self._tail_blocks = (end, self._tail_buf)

    # ------------------------------------------------------------------ DECODER_SKIP=exact (P.30)
    def skip(self, start: int, end: int) -> None:
        """This layer did not run positions [start, end) (host only, no device work): they join ``missing`` (one
        interval: a skip not adjoining the last one replaces it) and the kept tail is dropped."""
        m = self.missing
        self.missing = (m[0], int(end)) if m is not None and m[1] == start else (int(start), int(end))
        self._drop_tail()

    def computed(self, start: int, end: int) -> None:
        """This layer wrote positions [start, end): ``missing`` trimmed (host only)."""
        m = self.missing
        if m is None or end <= m[0] or start >= m[1]:
            return
        if start <= m[0] and end >= m[1]:
            self.missing = None
        elif start <= m[0]:
            self.missing = (int(end), m[1])
        elif end >= m[1]:
            self.missing = (m[0], int(start))
        # (a hole inside: ``missing`` stays the whole interval, conservative)

    def truncate(self, start: int | None) -> None:
        """DECODER_SKIP=replay128 (P.31): the next chunk at ``start`` reads no carry (its window truncated there; host
        only, the kept tail dropped); None: no truncation."""
        self.cut = None if start is None else int(start)
        if start is not None:
            self._drop_tail()

    def carry_masked(self, start: int) -> bool:
        """True when a position of the carry [start - 128, start) was skipped (or the window is truncated at
        ``start``, P.31): the chunk reads no carry row."""
        if self.cut is not None and self.cut == start:
            return True
        m = self.missing
        return m is not None and m[0] < start and m[1] > start - WINDOW

    def carry_class(self, start: int) -> int:
        """The window index lists' start class of a chunk at ``start``: WindowGeometry.start_class, or 0 (every carry
        row masked, as at position 0) when ``carry_masked``."""
        return 0 if self.carry_masked(start) else self.geo.start_class(start)

    def carry_blocks(self, start: int) -> ttnn.Tensor | None:
        """The kept carry blocks of positions [start - 128, start), or None (not kept: read the rows, ``carry``)."""
        tail = self._tail_blocks
        if tail is not None and tail[0] == start and start >= WINDOW and not self.carry_masked(start):
            return tail[1]
        return None

    def carry_owner(self, start: int) -> tuple[int, int] | None:
        """(owner chip q (chip-linear), its local row) when the carry rows [start - 128, start) are 128 rows of ONE
        owner stripe (``carry``'s single-piece case), else None. WINDOW_KV_KEEP=ring | none: None (no served slab)."""
        g = self.geo
        if self.ring is not None or start < WINDOW or self.carry_masked(start):
            return None
        s_idx, u = divmod(start - WINDOW, g.stripe)
        if g.stripe - u < WINDOW:
            return None
        return s_idx % g.n, (s_idx // g.n) * g.stripe + u

    def write_local(self, rows_rm: ttnn.Tensor, start: int, end: int) -> None:
        """CKV_PACK_BEFORE_GATHER=on (P.11): rows_rm [1, 1, W, 512] bf16 ROW_MAJOR = the SP row's own block of the
        chunk, rows at or past end zero; start % S == 0, so the server's order of SP row r is its own block (the
        index row srv_row(0) is the identity): ``write`` without the gathered rows and the embedding."""
        g = self.geo
        assert start % g.chunk == 0 and start < end <= start + g.chunk and end <= self.max_seq, (start, end)
        assert rows_rm.shape[-2] == g.w, (rows_rm.shape, g.w)
        if self._tail_blocks is not None and self._tail_blocks[0] != start:
            self._drop_tail()
        if self._tail is not None:  # (a bf16 tail is never this path's carry)
            self._drop_tail()
        if self.ring is not None:  # WINDOW_KV_KEEP=ring | none (P.32): the last 192 rows, owner = their SP row
            lo, hi = self._ring_span(start, end)
            self._before_ring_write(start)
            for r in range(g.sp):
                a, b = max(lo - start, r * g.w), min(hi - start, (r + 1) * g.w)
                if a < b:
                    self.ring.put(rows_rm, a - r * g.w, start + a, b - a, end, r * g.tp)
                self._pin_put(rows_rm, 0, start + r * g.w, g.w, end, r * g.tp)
            self._after_ring_write(end)
            return
        ttnn.bringup.update_padded_kv_cache(
            self.slab.tensor,
            rows_rm,
            slot_idx=self.slab.slot,
            layer_idx=self.slab.row,
            num_layers=self.slab.layers,
            kv_actual_global=start,
            cluster_axis=SP_AXIS,
            valid_global=end,
            tp_axis=self.tp_axis,
            max_grid=max_grid(),
        )

    def keep_rows(self, kv_rm: ttnn.Tensor, start: int, end: int) -> None:
        """Takes ``kv_rm`` (the chunk's rows just written, natural order): kept as the next chunk's carry source
        when the chunk is whole, else freed."""
        self._drop_tail()
        if end == start + self.geo.chunk:
            self._tail = (end, kv_rm)
        else:
            dealloc(kv_rm)

    def steady(self, start: int | None) -> None:
        """FIX.16 (owner 2026-10-31, framework F236 ``steady_state``): timing only. ``start``: the next run at
        ``start`` takes the path of a chunk that follows a whole previous chunk ending at ``start``: the kept carry
        is marked as that chunk's tail, in the load-time buffers it would be in (bfp8_tiles: ``rtail``; P.11 pack
        path: ``_tail_buf``; GLUE_FOLD bf16 rows: the kept rows, when present). The carry's VALUES are whatever
        those buffers hold (the last run's tail, not positions [start - 128, start)). None: the normal path (every
        kept tail dropped, the carry read from the served cache)."""
        if start is None or start < WINDOW:
            self._drop_tail()
            return
        if self.rtail is not None:  # WINDOW_KV_FORMAT=bfp8_tiles: the last chip's send writes it every chunk
            self.rtail_end = start
        if self._tail_buf is not None and self.tables.blocks_on:  # (keep_blocks' buffer: every whole chunk writes it)
            self._tail_blocks = (start, self._tail_buf)
        if self._tail is not None:  # (GLUE_FOLD, bf16 table: rows of the forward's own; re-keyed, never allocated)
            self._tail = (start, self._tail[1])

    def end_chunk(self) -> None:
        """pone D5 (TRACE_SAFE=on): the kept tail rows (GLUE_FOLD: the next chunk's carry source, [1, 1, S, 512] allocated
        in the chunk) are reduced to their last 128 rows in the persistent ``_keep_buf`` (one page copy) and freed; a
        pending carry goes. Without the buffer the tail is dropped (the next chunk reads its carry from the cache: the
        same rows). Either way nothing allocated in the chunk outlives it."""
        tr = self._tail
        if tr is not None and self._keep_buf is not None and tr[1] is not self._keep_buf and tr[1].is_allocated():
            from .page_copy import page_copy

            s_rows = int(tr[1].shape[-2])
            page_copy(tr[1], self._keep_buf, s_rows - WINDOW, 0, WINDOW)
            dealloc(tr[1])
            self._tail = (tr[0], self._keep_buf)
        elif tr is not None and tr[1] is not self._keep_buf:
            self._drop_tail()
        self._free_pending()

    def _drop_tail(self) -> None:
        self._tail_blocks = None  # (its buffer is the cache's own, kept)
        self.rtail_end = None  # (likewise)
        if self._tail is not None:
            if self._tail[1] is not self._keep_buf and self._tail[1].is_allocated():  # (pone D5: the keep buffer stays)
                dealloc(self._tail[1])
            self._tail = None

    # ------------------------------------------------------------------ per chunk (device)
    def write(self, kv_rm: ttnn.Tensor, start: int, end: int) -> None:
        """kv_rm [1, 1, S, 512] bf16 ROW_MAJOR, natural chunk order, replicated, rows at or past end zero: positions
        [start, end) into the cache (the last record's pad rows as zeros)."""
        g = self.geo
        assert start % 32 == 0 and start < end <= start + g.chunk and end <= self.max_seq, (start, end, self.max_seq)
        k = (start % g.chunk) // 32
        if self._tail is not None and self._tail[0] != start:  # another start may overwrite the kept rows' positions
            self._drop_tail()
        if self._tail_blocks is not None:  # (P.11: kept blocks are never this path's carry)
            self._drop_tail()
        if self.ring is not None:  # WINDOW_KV_KEEP=ring | none (P.32): the chunk's last 192 rows, every chip
            lo, hi = self._ring_span(start, end)
            self._before_ring_write(start)
            if ring_rep_trace_on():  # (the 1024 lane's trace B: the ring rows by P's words; book_own_write models it)
                pieces = self.ring.plan(lo - start, lo, hi - lo, end, None)
                ind = _ring_rep_ind(self.mesh, g.chunk, pieces)
                if ind is not None:
                    self.ring.copy_ind(kv_rm, ind)
                else:
                    self.ring.copy(kv_rm, pieces)
                self.rep_write = "ind" if ind is not None else "direct"
            else:
                self.ring.put(kv_rm, lo - start, lo, hi - lo, end, None)
                self.rep_write = "direct"
            if self._pin_ind_ready(start, end, False):  # (PONE_P_TRACE_PIN: the pin's copies indirect, tt/pin_ind.py)
                self._pin_plan(start, g.chunk, end, None)
                self._pin_copy_ind(kv_rm, False)
                self.rep_pin = "ind"
            else:
                self._pin_put(kv_rm, 0, start, g.chunk, end, None)
                self.rep_pin = "direct" if self._pin_span(start, g.chunk, end) else "none"
            self._after_ring_write(end)
            return
        idx = self.tables.srv_row(k)
        rows = ttnn.bringup.embedding(
            ttnn.reshape(idx, [1, g.w], sub_core_grids=sub_cores(idx)),
            ttnn.reshape(kv_rm, [g.chunk, self.WIDTH], sub_core_grids=sub_cores(kv_rm)),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=DRAM,
            max_grid=max_grid(),
        )
        self.tables.release_srv(idx)
        slab = ttnn.reshape(rows, [1, 1, g.w, self.WIDTH], sub_core_grids=sub_cores(rows))
        ttnn.bringup.update_padded_kv_cache(
            self.slab.tensor,
            slab,
            slot_idx=self.slab.slot,
            layer_idx=self.slab.row,
            num_layers=self.slab.layers,
            kv_actual_global=start,
            cluster_axis=SP_AXIS,
            valid_global=end,
            tp_axis=self.tp_axis,
            max_grid=max_grid(),
        )
        dealloc(rows)

    # ------------------------------------------------------------------ WINDOW_KV_KEEP=ring | none (P.32)
    def write_own(self, own_rm: ttnn.Tensor, start: int, end: int, defer: bool = False) -> list | None:
        """WINDOW_KV_KEEP=ring | none: own_rm [1, 1, q_rows, 512] bf16 ROW_MAJOR, each chip its own rows of the chunk
        (chip-linear q: chunk offsets [q q_rows, (q + 1) q_rows), WindowGeometry.query_offsets), rows at or past end
        zero: the chunk's last 192 rows into the ring, each block held by the chip whose rows they are (no gather).
        ``defer`` (ATTN_FUSE=on, P.64): the ring pieces [(own_rm row, ring row, rows)] are returned for the caller to
        copy in its fused window write (WindowSend.fused, after the carry is taken here); the pin's pieces are still
        copied here."""
        g = self.geo
        assert self.ring is not None and start % 32 == 0 and start < end <= start + g.chunk, (start, end)
        assert own_rm.shape[-2] == g.q_rows, (own_rm.shape, g.q_rows)
        lo, hi = self._ring_span(start, end)
        self._before_ring_write(start)
        self.rep_write = None  # (an own-rows write: book_own_write's per-chip branch)
        q_rows = g.q_rows
        pieces = []
        pin = True
        if lean.ON[0]:  # LEAN_PY=on (P.66): no per-chip _pin_put call when the chunk's rows miss the pin's span
            pin = self.pin is not None and max(start, self.pin_at - WINDOW, 0) < min(
                start + g.n * q_rows, self.pin_at, -(-int(end) // 32) * 32
            )
        pin_ind = self._pin_ind_ready(start, end, True)  # (PONE_P_TRACE_PIN: the pin's copies indirect, tt/pin_ind.py)
        for q in range(g.n):
            a, b = max(lo - start, q * q_rows), min(hi - start, (q + 1) * q_rows)
            if a < b:
                if defer:
                    pieces += self.ring.plan(a - q * q_rows, start + a, b - a, end, q)
                else:
                    self.ring.put(own_rm, a - q * q_rows, start + a, b - a, end, q)
            if pin_ind:
                self._pin_plan(start + q * q_rows, q_rows, end, q)  # (host bookkeeping only, _pin_put's plan call)
            elif pin:
                self._pin_put(own_rm, 0, start + q * q_rows, q_rows, end, q)
        if pin_ind:
            self._pin_copy_ind(own_rm, True)
        self._after_ring_write(end)
        return pieces if defer else None

    # ---- pone perf-trace trace B (audit_trace.md §15.3): a partial chunk's host bookkeeping, recomputed at a replay's own end
    def book_own_write(self, start: int, end: int) -> list:
        """write_own's host bookkeeping for a chunk [start, end), no device work: the ring's plan calls and the pin's (as _pin_put
        makes them, row0 0), then _after_ring_write(end). Idempotent for the same (start, end). -> the plan calls made
        [(ring attr, args)] (runners/adapter._HostBook compares them with the ones its capture recorded)."""
        g = self.geo
        lo, hi = self._ring_span(start, end)
        calls = []
        if ring_rep_trace_on() and getattr(self, "rep_write", None) is not None:
            # (PONE_P_TRACE_RING_REP: this cache writes through write()'s replicated path (a cache always writes by one method): its
            #  bookkeeping, as write() / _pin_put make it. Called at a capture's end (_HostBook._check_partial: the attributes are the
            #  captured chunk's) and at each replay (apply: only the bookkeeping counts, the attributes may be a later chunk's))
            args = (lo - start, lo, hi - lo, end, None)
            self.ring.plan(*args)
            calls.append(("ring", args))
            if self.pin is not None:  # (as _pin_put(kv_rm, 0, start, chunk, end, None) makes it)
                pa = max(start, self.pin_at - WINDOW, 0)
                pb = min(start + g.chunk, self.pin_at, -(-int(end) // 32) * 32)
                if pa < pb:
                    args = (pa - start, pa, pb - pa, end, None)
                    self.pin.plan(*args)
                    calls.append(("pin", args))
            if (
                not self.rep_book_ok()
            ):  # (the chunk's ring rows or mask were direct values: never equal to the capture's calls)
                calls.append(("rep_direct", (getattr(self, "rep_write", None), getattr(self, "rep_mask", None))))
            self._after_ring_write(end)
            return calls
        for q in range(g.n):
            a, b = max(lo - start, q * g.q_rows), min(hi - start, (q + 1) * g.q_rows)
            if a < b:
                args = (a - q * g.q_rows, start + a, b - a, end, q)
                self.ring.plan(*args)
                calls.append(("ring", args))
            if self.pin is not None:
                p0 = start + q * g.q_rows
                pa = max(p0, self.pin_at - WINDOW, 0)
                pb = min(p0 + g.q_rows, self.pin_at, -(-int(end) // 32) * 32)
                if pa < pb:
                    args = (pa - p0, pa, pb - pa, end, q)
                    self.pin.plan(*args)
                    calls.append(("pin", args))
        self._after_ring_write(end)
        return calls

    def rep_book_ok(self) -> bool:
        """PONE_P_TRACE_RING_REP: the last write was write()'s replicated one with its ring rows by P's words (rep_write "ind") and its
        pad mask by the device threshold or none (rep_mask "ind" / "none", set by _window_rows). Otherwise book_own_write adds a
        ("rep_direct", ..) call no capture records, so a capture of such a chunk is refused (its rows / mask were baked).
        """
        return (
            ring_rep_trace_on()
            and getattr(self, "rep_write", None) == "ind"
            and getattr(self, "rep_mask", None) in ("ind", "none")
            and getattr(self, "rep_pin", "none")
            in ("ind", "none")  # (the pin's rows: none written, or PONE_P_TRACE_PIN's indirect copies)
        )

    def carry_ids_at(self, start: int) -> torch.Tensor:
        """trace B step 3: the carry ids F-S10's fixed read takes for a chunk at ``start`` (ring_carry_ids of the ring the carry comes
        from, lo 0): what the host half writes before a traced ring-carry chunk"""
        g = self.geo
        ring = self._carry_ring(start)
        chips = int(g.tp) * int(g.sp)
        if os.environ.get("DSV41_PH_PREP", "0") != "1":
            return ring_carry_ids(ring, start, 0, chips)
        # (lane rf-phost DSV41_PH_PREP: a pure function of the ring's block owners, start mod RING (or start itself below WINDOW, where
        #  rows below 0 take the zero row) and the chip count; cached per ring: the same tensor values as computing it)
        s = int(start)
        key = (s % RING if s >= WINDOW else -1 - s, tuple(ring.own), chips)
        cache = ring.__dict__.setdefault("_ph_carry_ids", {})
        out = cache.get(key)
        if out is None:
            out = ring_carry_ids(ring, s, 0, chips)
            if len(cache) >= 256:
                cache.clear()
            cache[key] = out
        return out.clone()

    def book_snapshot(self, end: int) -> None:
        """write_snapshot's host state (snap_missing, snap_cap) after a chunk ending at ``end`` (src = this cache), no device work"""
        cap = snapshot_cap(end)
        lo = cap
        while lo > max(0, cap - SNAP) and self.history and self.ring.holds(lo - 32, lo):
            lo -= 32
        self.snap_missing = (max(0, cap - SNAP), lo) if lo > max(0, cap - SNAP) else None
        self.snap_cap = cap

    def _pin_put(self, src: ttnn.Tensor, row0: int, p0: int, n: int, valid: int, owner: int | None) -> None:
        """snapshot128: rows [row0, row0 + n) of ``src`` are positions [p0, p0 + n) (valid below ``valid``); the part in
        [pin_at - 128, pin_at) (and below ceil32(valid)) into the pin, held by ``owner``."""
        if self.pin is None:
            return
        a = max(p0, self.pin_at - WINDOW, 0)
        b = min(p0 + n, self.pin_at, -(-int(valid) // 32) * 32)
        if a < b:
            self._pin_direct = True  # (pone perf-trace, PONE_P_TRACE_PIN: a capture that copies the pin at host offsets is not replayable)
            self.pin.put(src, row0 + a - p0, a, b - a, valid, owner)

    # ---- pone perf-trace (post-rel8 item 2): the pin's copies indirect (tt/pin_ind.py, PONE_P_TRACE_PIN=1; default off)
    def _pin_ind_ready(self, start: int, end: int, owned: bool) -> bool:
        """the chunk writes the pin and the host half wrote this chunk's pin table (its pieces == this cache's own): copy indirectly"""
        from . import pin_ind

        if not pin_ind.on() or self.pin is None or not pin_ind.writes(start, end, self.pin_at, self.geo.chunk):
            return False
        g = self.geo
        tab = pin_ind.PinTable._BY.get(id(self.mesh))
        if tab is None or tab.cur is None:
            return False
        base = pin_ind.OWN_BASE if owned else pin_ind.REP_BASE
        want = pin_ind.flat(pin_ind.pieces(start, end, self.pin_at, g.q_rows, g.n, owned))
        return tab.cur[base : base + 3 * pin_ind.PIECES] == want

    def _pin_span(self, p0: int, n: int, valid: int) -> bool:
        """does a write of rows [p0, p0 + n) (valid below ``valid``) put rows into the pin (as _pin_put / _pin_plan decide)"""
        if self.pin is None:
            return False
        return max(p0, self.pin_at - WINDOW, 0) < min(p0 + n, self.pin_at, -(-int(valid) // 32) * 32)

    def _pin_plan(self, p0: int, n: int, valid: int, owner: int | None) -> None:
        """_pin_put's host bookkeeping (the pin's plan call), no device work"""
        a = max(p0, self.pin_at - WINDOW, 0)
        b = min(p0 + n, self.pin_at, -(-int(valid) // 32) * 32)
        if a < b:
            self.pin.plan(a - p0, a, b - a, valid, owner)

    def _pin_copy_ind(self, src: ttnn.Tensor, owned: bool) -> None:
        from . import pin_ind

        pin_ind.PinTable._BY[id(self.mesh)].copy(src, self.pin.t, pin_ind.OWN_BASE if owned else pin_ind.REP_BASE)
        self._pin_kind = "own" if owned else "rep"

    def book_pin_write(self, start: int, end: int) -> None:
        """the pin's host bookkeeping of a chunk [start, end) written by the indirect path (``_pin_kind``), at THIS pin position, no
        device work (runners/adapter._HostBook.apply after a replay under PONE_P_TRACE_PIN: the capture's pin calls are not shifted)
        """
        g = self.geo
        if self.pin is None:
            return
        if getattr(self, "_pin_kind", "own") == "rep":
            self._pin_plan(int(start), g.chunk, end, None)
        else:
            for q in range(g.n):
                self._pin_plan(int(start) + q * g.q_rows, g.q_rows, end, q)

    def _carry_ring(self, start: int) -> "WindowRing":
        """The ring a carry ending at ``start`` is read from: the pin for the pulled-back start when the ring does not
        hold it and the pin does (snapshot128), else the ring."""
        p0 = start - min(WINDOW, start)
        if (
            self.pin is not None
            and start == self.pin_at
            and not self.ring.holds(p0, start)
            and self.pin.holds(p0, start)
        ):
            return self.pin
        return self.ring

    @staticmethod
    def _ring_span(start: int, end: int) -> tuple[int, int]:
        """The positions a chunk [start, end) writes into the ring: its last whole blocks, [max(start, b - 192), b),
        b = ceil32(end) (the pad rows of the last block as zeros: the rows a follow-up at align_down(end, 64) carries,
        [align_down(end, 64) - 128, align_down(end, 64)), all lie in [b - 192, end))."""
        b = -(-int(end) // 32) * 32
        return max(int(start), b - RING), b

    def _kept(self, start: int) -> bool:
        """A kept tail is this chunk's carry (the paths read it, not the cache): bfp8_tiles' ``rtail``, P.11's carry
        blocks, GLUE_FOLD's rows (each only when it is the tail of a whole chunk ending at ``start``)."""
        if self.rtail is not None and self.rtail_end == start:
            return True
        if start < WINDOW:
            return False
        tb, tr = self._tail_blocks, self._tail
        return (tb is not None and tb[0] == start) or (tr is not None and tr[0] == start)

    def _before_ring_write(self, start: int) -> None:
        """The chunk's write comes before its carry read in every path (``_window_rows`` / ``_window_packed`` /
        ``_window_region``), and its rows may overwrite the carry's (positions 192 apart share a ring row): the carry
        is taken first (``_pending``, what ``carry`` hands out) when the chunk will read it from the ring."""
        self._free_pending()
        if start > 0 and not self.carry_masked(start) and not self._kept(start):
            self._pending = (start, self._ring_carry(start))

    def _after_ring_write(self, end: int) -> None:
        self.ring.end, self.ring.writer, self.history = int(end), self, True

    def _free_pending(self) -> None:
        if self._pending is not None:
            t = self._pending[1]
            if t is not self.tables.zero_carry and t.is_allocated():
                dealloc(t)
            self._pending = None

    def carry_ready(self, start: int) -> bool:
        """Host only (TtDS41Model.begin_chunk, before the chunk): the carry of a chunk at ``start`` needs no row this
        cache does not keep: position 0, a carry masked by DECODER_SKIP's skipped rows (``missing``; a truncation is
        the caller's decision, not counted), a kept tail, or (ring) the ring holding [start - 128, start); none: only the
        chunk right after this cache's own last write (the running request)."""
        if start <= 0 or self.keep == "full":
            return True
        m = self.missing
        if m is not None and m[0] < start and m[1] > start - WINDOW:
            return True
        if self._kept(start):
            return True
        ring = self._carry_ring(start)
        if self.keep == "none" and (ring.writer is not self or ring.end != start):
            return False
        return self.history and ring.holds(start - min(WINDOW, start), start)

    def _ring_carry(self, start: int, lo: int = 0) -> ttnn.Tensor:
        """The carry [start - 128, start) from the ring ([1, 1, 128, 512] bf16 ROW_MAJOR, replicated; zeros before
        position ``lo`` (default 0; P.42's snapshot: below the rows the ring holds)): the ring rows in order on every
        chip; blocks held by one chip gathered from it (the same local rows of every chip gathered over the mesh, the
        owner's kept). Refuses rows the ring does not hold."""
        g, ring = self.geo, self._carry_ring(start)
        n = min(WINDOW, start - max(0, int(lo)))
        p0 = start - n
        if not ring.holds(p0, start) or (self.keep == "none" and ring.writer is not self):
            raise ValueError(
                f"WINDOW_KV_KEEP={self.keep}: the window carry [{p0}, {start}) is not kept (ring of positions "
                f"{[p for p in ring.pos if p is not None]}, last write ending at {ring.end}); begin_chunk truncates the "
                "window at such a start under DECODER_SKIP=exact / replay128 and refuses it under off"
            )
        if ring_carry_fixed_on() and (not _capturing() or ring_carry_trace_on()):
            # (pone F-S10: every carry read outside a P trace capture takes the fixed-shape path: the direct read AND the gather-run
            #  path behind the page copies (sched g4b_b8_44f: its owner-run slices / concat at an eager resume chunk's write_own and at
            #  APC's halo taps). A capture keeps the path below: its offsets are baked into the trace per key.)
            return self._ring_carry_fixed(ring, start, lo)
        local = _ring_carry_ind(
            self.mesh, ring, start, n, self.WIDTH
        )  # pone perf-trace (PONE_P_IND_FABRIC): None = direct
        pieces, p = [], (start if local is not None else p0)
        while p < start:  # (the ring rows in position order: one or two slices, the wrap)
            slot = p % RING
            take = min(RING - slot, start - p)
            pieces.append(
                ttnn.slice(
                    ring.t,
                    [0, 0, slot, 0],
                    [1, 1, slot + take, self.WIDTH],
                    memory_config=DRAM,
                    sub_core_grids=sub_cores(),
                )
            )
            p += take
        if local is None:
            local = (
                pieces[0]
                if len(pieces) == 1
                else ttnn.concat(pieces, dim=2, memory_config=DRAM, sub_core_grids=sub_cores())
            )
        if len(pieces) > 1:
            for t in pieces:
                dealloc(t)
        owners = [ring.own[(q // 32) % ring.BLOCKS] for q in range(p0, start, 32)]
        out = local
        if any(o is not None for o in owners):
            tl = ttnn.to_layout(local, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(local))
            dealloc(local)
            gat = self._gather_all(tl)  # [1, 1, N n, 512], chip-linear
            if gat is not tl:
                dealloc(tl)
            runs, k = [], 0
            while k < len(owners):  # runs of blocks held by the same chip (None: every chip, chip 0's copy)
                e = k
                while e + 1 < len(owners) and owners[e + 1] == owners[k]:
                    e += 1
                q = owners[k] or 0
                runs.append(
                    ttnn.slice(
                        gat,
                        [0, 0, q * n + 32 * k, 0],
                        [1, 1, q * n + 32 * (e + 1), self.WIDTH],
                        memory_config=DRAM,
                        sub_core_grids=sub_cores(gat),
                    )
                )
                k = e + 1
            dealloc(gat)
            mine = (
                runs[0] if len(runs) == 1 else ttnn.concat(runs, dim=2, memory_config=DRAM, sub_core_grids=sub_cores())
            )
            if len(runs) > 1:
                for t in runs:
                    dealloc(t)
            out = to_rm(mine, memory_config=DRAM)
            dealloc(mine)
        if n == WINDOW:
            return out
        zeros = ttnn.slice(
            self.tables.zero_carry,
            [0, 0, 0, 0],
            [1, 1, WINDOW - n, 512],
            sub_core_grids=sub_cores(self.tables.zero_carry),
        )
        res = ttnn.concat([zeros, out], dim=2, memory_config=DRAM, sub_core_grids=sub_cores())
        dealloc(zeros)
        dealloc(out)
        return res

    def _ring_carry_fixed(self, ring: "WindowRing", start: int, lo: int, warm: bool = False) -> ttnn.Tensor:
        """pone F-S10: _ring_carry's direct case in ONE fixed-shape program set: the 192-row ring tilized, gathered over the mesh (TP then
        SP, chip-linear), untilized, a zero block appended, the 128 carry rows picked by one embedding through the persistent id table
        (ring_carry_ids, h2d per call; ``warm``: ids 0, builds the programs, output junk). The same rows as the slices / owner runs /
        concat it replaces (bf16 moved, never computed): bit-exact. -> [1, 1, 128, 512] bf16 ROW_MAJOR (the caller frees it).
        """
        g, tb = self.geo, self.tables
        chips = int(g.tp) * int(g.sp)
        ids = torch.zeros(WINDOW, dtype=torch.long) if warm else ring_carry_ids(ring, start, lo, chips)
        tb.write_carry_ids(
            ids
        )  # (h2d only when they change; a traced chunk's were written before its capture / replay)
        tl = ttnn.to_layout(ring.t, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(ring.t))
        gat = self._gather_all(tl)  # [1, 1, chips x 192, 512] TILE, chip-linear
        rm = to_rm(gat, memory_config=DRAM)
        table = ttnn.reshape(rm, [chips * RING, self.WIDTH], sub_core_grids=sub_cores(rm))
        full = ttnn.concat([table, tb.carry_zero], dim=0, memory_config=DRAM, sub_core_grids=sub_cores())
        rows = ttnn.bringup.embedding(
            tb.carry_ids,
            full,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=DRAM,
            max_grid=max_grid(),
        )  # [1, 128, 512]
        out = ttnn.reshape(rows, [1, 1, WINDOW, self.WIDTH], sub_core_grids=sub_cores(rows))
        seen = {out.buffer_address(), ring.t.buffer_address(), tb.carry_zero.buffer_address()}
        for t in (tl, gat, rm, table, full, rows):  # (each distinct buffer once; a reshape / layout no-op may alias)
            if t.is_allocated() and t.buffer_address() not in seen:
                seen.add(t.buffer_address())
                dealloc(t)
        return out

    def warm_ring_carry(self) -> bool:
        """pone F-S10: build _ring_carry_fixed's programs once per WindowTables (every layer and slot of the geometry shares them), at
        load time before rel7's first capture"""
        if self.ring is None or self.tables.carry_fixed_warm or not ring_carry_fixed_on():
            return False
        dealloc(self._ring_carry_fixed(self.ring, WINDOW, 0, warm=True))
        self.tables.carry_fixed_warm = True
        return True

    def served_bytes(self) -> int:
        """Window KV bytes a chip this slot keeps (WINDOW_KV_KEEP: full the served slab, ring its ring, none 0: the
        shared working ring is the model's, not the slot's; snapshot128 its ring + the served 128-row snapshot)."""
        if self.keep == "full":
            return self.rows * self.WIDTH * 2
        snap = SNAP * self.WIDTH * 2 if self.snap is not None else 0
        pin = self.pin.nbytes if self.pin is not None else 0
        return (self.ring.nbytes if self.ring_owned else 0) + snap + pin

    # ------------------------------------------------------------------ WINDOW_KV_KEEP=snapshot128 (P.42)
    def write_snapshot(self, end: int, src: "TtWindowCache | None" = None, collect: list | None = None) -> None:
        """The served snapshot after a chunk ending at ``end`` (device ops only; after the layer's window write, before
        its ack): position p at row p % 128 for p in [cap - 128, cap), cap = snapshot_cap(end), read from the ring
        (``_snapshot_rows``: blocks held by one chip gathered from it, so every chip holds the same bytes); rows of no
        position < cap (cap < 128) zero; rows of p >= cap never written. One stock-path write of the 128 rows
        (ttnn.bringup.update_padded_kv_cache, start 0: every chip the same rows; slice_write takes no sharded output),
        on the ring's small grid (WINDOW_RING_CORES). Rows the ring does not hold (a window truncated
        at a replay start, DECODER_SKIP=replay128 / exact) are zero (noted in ``snap_missing``).
        ``src`` (P.43, SKIP_TAIL_START=cap): the cache whose ring holds the rows, when not this one: DECODER_SKIP=
        replay128's decoder tail (the tail state's window cache of this layer, written by the tail's chunk; its ring
        is the tail model's working ring, the same [1, 1, 192, 512] shape); this cache's gather buffers and slab."""
        src = self if src is None else src
        assert src.ring is not None, "write_snapshot: the source cache keeps no ring"
        assert src is self or src.keep != "none" or src.ring.writer is src, "the tail ring was written by another cache"
        cap = snapshot_cap(end)
        lo = cap
        while lo > max(0, cap - SNAP) and src.history and src.ring.holds(lo - 32, lo):
            lo -= 32
        self.snap_missing = (max(0, cap - SNAP), lo) if lo > max(0, cap - SNAP) else None
        send = self.tables.snapshot_send()
        if send is not None:  # CHEAP_CCL=on (P.65): one prepared program, the owner's rows only (tt/snapshot_send.py)
            ring = src.ring
            blocks = []
            for k0 in range(0, SNAP, 32):
                p = cap - SNAP + ((k0 - cap) % SNAP)  # (as _snapshot_rows: the position at snapshot rows [k0, k0 + 32))
                if p < lo:
                    blocks.append(("zero", 0))
                else:
                    o = ring.own[(p // 32) % ring.BLOCKS]
                    blocks.append(("local" if o is None else int(o), p % RING))
            snap = self.snap
            iv = _snap_codes_ind(
                self.mesh, self.geo, send, blocks
            )  # pone perf-trace (PONE_P_IND_FABRIC): None = direct
            if (
                collect is not None
            ):  # (rf-pstep2 DSV41_RFP2_SNAP_ML: the model sends every layer's snapshot in one call after its last layer)
                collect.append((send, ring.t, snap.tensor, snap.batch * snap.rows, blocks, iv))
            elif iv is not None:
                send.call_ind(ring.t, snap.tensor, snap.batch * snap.rows, iv[0], iv[1])
            else:
                send(ring.t, snap.tensor, snap.batch * snap.rows, blocks)
            self.snap_cap = cap
            return
        rows = self._snapshot_rows(cap, lo, src.ring) if lo < cap else self.tables.zero_carry
        # every chip writes the same 128 rows at local row 0 of its (slot, layer) slab: kv_actual_global 0 is the
        # uniform per-device offset 0 on every SP row (and TP column: no tp_axis); the input is replicated
        snap = self.snap
        ttnn.bringup.update_padded_kv_cache(
            snap.tensor,
            rows,
            slot_idx=snap.slot,
            layer_idx=snap.row,
            num_layers=snap.layers,
            kv_actual_global=0,
            cluster_axis=SP_AXIS,
            max_grid=self.ring.grid,
        )
        if rows is not self.tables.zero_carry:
            dealloc(rows)
        self.snap_cap = cap

    def _snapshot_rows(self, cap: int, lo: int, ring: "WindowRing | None" = None) -> ttnn.Tensor:
        """[1, 1, 128, 512] bf16 ROW_MAJOR, replicated, in SNAPSHOT order: row k = position p with p % 128 == k for p in
        [lo, cap) (lo 32-aligned, the ring holds [lo, cap)), zeros elsewhere. Read from the ring (position p at ring row
        p % 192); when a block is held by one chip (``write_own``), every chip's whole ring gathered over the mesh in
        the model's all_gathers (tt/ccl.all_gather, TP then SP) into the load-time buffers
        (``WindowTables.snapshot_gather_buf``; chip q's ring
        at rows [q 192, (q + 1) 192)), the owner's rows taken. The 32-row pieces sliced straight into snapshot row order
        (contiguous ones merged) and concatenated: no rotation, no layout change, no intermediate before the gather.
        Small ops on the ring's grid (WINDOW_RING_CORES). ``ring``: the ring read (default this cache's; P.43: the
        decoder tail's)."""
        ring = self.ring if ring is None else ring
        cores = ring.cores
        owners = {q: ring.own[(q // 32) % ring.BLOCKS] for q in range(lo, cap, 32)}
        src, stride = ring.t, 0  # (position p of owner q: src row q stride + p % 192)
        temps = []
        if any(o is not None for o in owners.values()):
            # (the model's gathers (CCL_IMPL), TP then SP, into the load-time outputs; under fabric each axis on its
            # own semaphore pair (tt/ccl._sems, DS41-216: one pair for both axes left wrong rows on whole TP columns).
            # A gather that takes no output (CCL_IMPL=stock) returns a tensor of its own, freed below.)
            tp_out, sp_out = self.tables.snapshot_gather_buf()
            src, stride = ring.t, RING
            for out, axis in ((tp_out, TP_AXIS), (sp_out, SP_AXIS)):
                if out is not None:
                    got = ccl.all_gather(src, 2, axis, out=out)
                    if got.buffer_address() != out.buffer_address():
                        temps.append(got)
                        src = got
                    else:
                        src = out
        runs = []  # (src row, rows) or (None, rows) for zeros, in snapshot row order
        for k0 in range(0, SNAP, 32):
            p = cap - SNAP + ((k0 - cap) % SNAP)  # the position of [cap - 128, cap) at snapshot rows [k0, k0 + 32)
            piece = (None, 32) if p < lo else ((owners[p] or 0) * stride + p % RING, 32)
            last = runs[-1] if runs else None
            if last is not None and piece[0] is None and last[0] is None:
                runs[-1] = (None, last[1] + 32)
            elif last is not None and None not in (piece[0], last[0]) and last[0] + last[1] == piece[0]:
                runs[-1] = (last[0], last[1] + 32)
            else:
                runs.append(piece)
        parts = []
        for r0, m in runs:  # (never a full-range slice: the sources have >= 192 rows, K-1)
            if r0 is None:
                z = self.tables.zero_carry
                parts.append(ttnn.slice(z, [0, 0, 0, 0], [1, 1, m, self.WIDTH], sub_core_grids=sub_cores(z)))
            else:
                parts.append(
                    ttnn.slice(src, [0, 0, r0, 0], [1, 1, r0 + m, self.WIDTH], memory_config=DRAM, sub_core_grids=cores)
                )
        if len(parts) == 1:
            out = parts[0]
        else:
            out = ttnn.concat(parts, dim=2, memory_config=DRAM, sub_core_grids=cores)
            for t in parts:
                dealloc(t)
        for t in temps:
            dealloc(t)
        return out

    def snapshot_host(self) -> torch.Tensor:
        """The served snapshot [128, 512] bf16 of every chip (chip-linear list), host (tests)."""
        return self.snap.host_rows()

    def _ring_natural(self, p0: int, p1: int) -> torch.Tensor:
        """Host: positions [p0, p1) of the ring (each block from its owner's copy), zeros where it holds none."""
        out = torch.zeros(max(0, p1 - p0), self.WIDTH, dtype=torch.bfloat16)
        ring = self.ring
        if p1 <= p0 or ring.writer is not self and self.keep == "none" or not self.history:
            return out
        shards = ring.host_rows()
        for j in range(ring.BLOCKS):
            q = ring.pos[j]
            if q is None:
                continue
            lo, hi = max(q, p0), min(ring.vend[j], p1)
            if lo < hi:
                src = shards[ring.own[j] or 0]
                out[lo - p0 : hi - p0] = src[q % RING + lo - q : q % RING + hi - q]
        return out

    def _gather_all(self, t: ttnn.Tensor) -> ttnn.Tensor:
        """[1, 1, n, 512] TILE per chip -> [1, 1, N n, 512] on every chip, chip-linear order r TP + c."""
        out = t
        if self.geo.tp > 1:
            out = ccl.all_gather(out, 2, TP_AXIS)
        if self.geo.sp > 1:
            nxt = ccl.all_gather(out, 2, SP_AXIS)
            if out is not t:
                dealloc(out)
            out = nxt
        return out

    def carry(self, start: int) -> ttnn.Tensor:
        """The window rows of positions [start - 128, start) ([1, 1, 128, 512] bf16 ROW_MAJOR, replicated; rows of
        positions < 0 are zero) read from the cache: per owner stripe (one or two when the stripe is >= 128 tokens,
        more on a narrower one), the same local rows sliced on every chip, gathered over the mesh, the owner's block
        kept."""
        g = self.geo
        n = min(WINDOW, start)
        if n == 0 or self.carry_masked(start):  # (DECODER_SKIP=exact: skipped rows are never read; masked anyway)
            return self.tables.zero_carry
        pend = self._pending  # WINDOW_KV_KEEP=ring | none (P.32): taken before this chunk's write
        if pend is not None and pend[0] == start:
            self._pending = None
            return pend[1]
        tail = self._tail
        if tail is not None and tail[0] == start and n == WINDOW and tail[1] is self._keep_buf:
            return ttnn.clone(self._keep_buf, memory_config=DRAM)  # (pone D5: the caller frees what it gets)
        if tail is not None and tail[0] == start and n == WINDOW:  # GLUE_FOLD=on: the previous chunk's last rows
            s = tail[1].shape[-2]
            return ttnn.slice(
                tail[1], [0, 0, s - WINDOW, 0], [1, 1, s, self.WIDTH], memory_config=DRAM, sub_core_grids=sub_cores()
            )
        if self.ring is not None:  # (no write of this chunk came first: the ring as it is)
            return self._ring_carry(start)
        pieces = (
            []
            if n == WINDOW
            else [
                ttnn.slice(
                    self.tables.zero_carry,
                    [0, 0, 0, 0],
                    [1, 1, WINDOW - n, 512],
                    sub_core_grids=sub_cores(self.tables.zero_carry),
                )
            ]
        )
        p = start - n
        while p < start:
            s_idx, u = divmod(p, g.stripe)
            take = min(g.stripe - u, start - p)
            q, b = s_idx % g.n, s_idx // g.n
            loc = b * g.stripe + u
            sl = self.slab.slice_rows(loc, loc + take)
            tl = ttnn.to_layout(sl, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(sl))
            dealloc(sl)
            gat = self._gather_all(tl)
            if gat is not tl:
                dealloc(tl)
            mine = ttnn.slice(
                gat,
                [0, 0, q * take, 0],
                [1, 1, (q + 1) * take, self.WIDTH],
                memory_config=DRAM,
                sub_core_grids=sub_cores(gat),
            )
            dealloc(gat)
            pieces.append(to_rm(mine, memory_config=DRAM))
            dealloc(mine)
            p += take
        if len(pieces) == 1:
            return pieces[0]
        out = ttnn.concat(pieces, dim=2, memory_config=DRAM, sub_core_grids=sub_cores(pieces))
        for t in pieces:
            if t is not self.tables.zero_carry:
                dealloc(t)
        return out

    # ------------------------------------------------------------------ harness / serving boundary (host)
    def load_host(self, rows: torch.Tensor, p0: int) -> None:
        """Write host rows [n, 512] at positions [p0, p0 + n) (p0 % 32 == 0) through the device write path."""
        g = self.geo
        assert p0 % 32 == 0, p0
        self._drop_tail()
        self.computed(p0, p0 + rows.shape[0])  # (host rows of those positions: they exist)
        n = rows.shape[0]
        if self.ring is not None:  # WINDOW_KV_KEEP=ring | none (P.32): the ring = the rows' last <= 192 positions
            self._free_pending()
            self.origin = None  # (a loaded prefix: its rows existed before p0)
            ring = self.ring
            if self.pin is not None:  # (snapshot128: a loaded prefix brings no pulled-back carry)
                self.pin.reset()
            lo, hi = self._ring_span(p0, p0 + n)
            host = torch.zeros(RING, self.WIDTH)
            ring.reset()
            for q in range(lo, hi, 32):
                m = max(0, min(32, p0 + n - q))
                host[q % RING : q % RING + m] = rows[q - p0 : q - p0 + m].float()
                j = (q // 32) % ring.BLOCKS
                ring.pos[j], ring.vend[j] = q, q + m
            up = _upload(self.mesh, host.view(1, 1, RING, self.WIDTH), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.bringup.slice_write(
                up, ring.t, [0, 0, 0, 0], [1, 1, RING, self.WIDTH], [1, 1, 1, 1], max_grid=max_grid()
            )
            dealloc(up)
            self._after_ring_write(p0 + n)
            return
        for a in range(0, n, g.chunk):
            m = min(g.chunk, n - a)
            nat = torch.zeros(g.chunk, self.WIDTH)
            nat[:m] = rows[a : a + m].float()
            srv = nat[g.server_rows(p0 + a)].reshape(g.sp, 1, g.w, self.WIDTH)
            slab = _upload(self.mesh, srv, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (0, None))
            ttnn.bringup.update_padded_kv_cache(
                self.slab.tensor,
                slab,
                slot_idx=self.slab.slot,
                layer_idx=self.slab.row,
                num_layers=self.slab.layers,
                kv_actual_global=p0 + a,
                cluster_axis=SP_AXIS,
                valid_global=p0 + a + m,
                tp_axis=self.tp_axis,
                max_grid=max_grid(),
            )
            dealloc(slab)

    def load_ring_device(self, h: int, write) -> None:
        """pone ST-3: the carry of positions [h - 128, h) (h % 32 == 0) loaded on the device by ``write(ring_t)`` (rel7's
        p_views.RingCarryLoader.load: the store's ring rows into this cache's ring, rows p % 192, every chip), with the same
        bookkeeping as ``load_host`` of those rows (WINDOW_KV_KEEP ring / none / snapshot128): the ring holds exactly those
        positions (every chip), the slot has history, no pulled-back carry, so ``carry_ready(h)`` and _window_policy take it.
        """
        assert self.ring is not None, "load_ring_device: the window cache keeps no ring (WINDOW_KV_KEEP=full)"
        h = int(h)
        assert h % 32 == 0, h
        p0 = max(0, h - WINDOW)
        self._drop_tail()
        self.computed(p0, h)
        self._free_pending()
        self.origin = None  # (a loaded prefix: its rows existed before p0)
        ring = self.ring
        if self.pin is not None:
            self.pin.reset()
        lo, hi = self._ring_span(p0, h)
        ring.reset()
        for q in range(lo, hi, 32):
            j = (q // 32) % ring.BLOCKS
            ring.pos[j], ring.vend[j] = q, min(q + 32, h)
        write(ring.t)
        self._after_ring_write(h)

    def to_host(self, length: int) -> torch.Tensor:
        """Natural-order rows of positions [0, ceil32(length)) as host bf16 [ceil32(length), 512] (WINDOW_KV_KEEP=ring |
        none: the ring's rows, zeros at every position it does not hold)."""
        g = self.geo
        if self.ring is not None:
            return self._ring_natural(0, -(-length // 32) * 32)
        shards = self.slab.host_rows()
        blocks = self.rows // g.stripe
        stacked = torch.stack([s.view(blocks, g.stripe, self.WIDTH) for s in shards], dim=1)  # [blocks, N, stripe]
        nat = stacked.reshape(blocks * g.n * g.stripe, self.WIDTH)
        return nat[: -(-length // 32) * 32].to(torch.bfloat16)

    def ring_host(self, length: int, window: int = WINDOW) -> torch.Tensor:
        """The reference's window_kv state: the ring [window, 512], slot p % window = position p of the last window
        positions before ``length`` (zeros elsewhere)."""
        ring = torch.zeros(window, self.WIDTH)
        if length and self.ring is not None:  # (WINDOW_KV_KEEP=ring | none: from the ring alone)
            p0 = max(0, length - window)
            ring[torch.arange(p0, length) % window] = self._ring_natural(p0, length).float()
        elif length:
            nat = self.to_host(length).float()
            pos = torch.arange(max(0, length - window), length)
            ring[pos % window] = nat[pos]
        return ring

    def load_ring(self, ring: torch.Tensor, length: int, window: int = WINDOW) -> None:
        """Load the reference's ring view of positions [length - window, length) into the cache."""
        n = min(window, length)
        if n == 0:
            return
        p0 = length - n
        assert p0 % 32 == 0, f"prefix length {length}: the ring's first position {p0} is not 32-aligned"
        pos = torch.arange(p0, length)
        self.load_host(ring.float()[pos % window], p0)

    def free(self) -> None:
        """Frees the tensor only when it is the cache's own (never the engine's)."""
        self._drop_tail()
        if self._keep_buf is not None and self._keep_buf.is_allocated():
            dealloc(self._keep_buf)
        self._keep_buf = None
        self.missing = None
        if self._tail_buf is not None and self._tail_buf.is_allocated():
            dealloc(self._tail_buf)
        self._tail_buf = None
        if self.rtail is not None and self.rtail.is_allocated():
            dealloc(self.rtail)
        self.rtail = None
        self._free_pending()
        if self.ring is not None:  # WINDOW_KV_KEEP=ring | none (P.32): its own ring, or the model's left to it
            if self.ring_owned:
                self.ring.free()
            elif self.ring.writer is self:
                self.ring.reset()
            self.history, self.origin = False, None
            if self.snap is not None:  # (snapshot128, P.42: the own snapshot; never the engine's)
                self.snap.free()
                self.snap_cap = None
            if self.pin is not None:
                self.pin.free()
            return
        self.slab.free()


_TP_GMM_FIT = {}  # pone Ph3: (id(mesh), x shape, w shape, dtypes, grid, bw, depth) -> (mesh, (bw, depth) | None)


def _tp_gmm_fit(mesh, x, w, ydt, grid, bw: int, depth: int, rows: int = 1):
    """pone Ph3 (DENSE_SRC=rel7's TP path, tt/gmm_fit.py): the (block_w, depth) of the wo_a grouped_matmul whose CBs fit the allocator's
    free CB room (P's mm_configs._l1_view l1_cb_free: up to the lowest occupied L1 address, rel7's top-of-L1 buffers included) less
    TP_GMM_L1_MARGIN; None -> the stock matmul. Decided at the first call (every persistent L1 buffer exists by then: allocation rule)
    and kept per mesh / shape; PONE_TP_GMM_L1_BUDGET (bytes) overrides the measured room. ``rows``: the grouped_matmul's row_split (a
    core holds ceil(M / 32 / rows) row tiles)."""
    import os

    from . import gmm_fit

    gx = (
        grid.x
        if hasattr(grid, "x")
        else (tuple(grid)[0] if grid is not None else mesh.compute_with_storage_grid_size().x)
    )
    key = (
        id(mesh),
        tuple(x.shape),
        tuple(w.shape),
        str(x.dtype),
        str(w.dtype),
        str(ydt),
        int(gx),
        int(bw),
        int(depth),
        int(rows),
    )
    hit = _TP_GMM_FIT.get(key)
    if hit is not None and hit[0] is mesh:
        return hit[1]
    env = os.environ.get("PONE_TP_GMM_L1_BUDGET")
    budget = int(env) if env else int(mm._l1_view(mesh)["l1_cb_free"]) - TP_GMM_L1_MARGIN
    fit = gmm_fit.choose(
        -(-int(x.shape[-2]) // (32 * int(rows))) * 32,
        int(x.shape[-1]),
        int(w.shape[-1]),
        gx,
        ttnn.tile_size(x.dtype),
        ttnn.tile_size(w.dtype),
        ttnn.tile_size(ydt),
        budget,
        bw,
        depth,
    )
    _TP_GMM_FIT[key] = (mesh, fit)
    if (
        os.environ.get("DSV41_RFP_LOG") == "1"
    ):  # (which wo_a program the TP layers run at this B's L1: one line a shape)
        print(
            f"RFP tp_gmm_fit x {tuple(x.shape)} rows {rows} grid x {gx} budget {budget} bw0 {bw} depth0 {depth} -> {fit}",
            flush=True,
        )
    return fit


TP_GMM_L1_MARGIN = 64 * 1024  # (the CB room left to other per-call L1: semaphores, the op's own small buffers)


class TtWindowAttention:
    """attention of one window-only layer. ``__call__(q_resid, kv, start, end, cache)``: q_resid [1, 1, S/SP, 1280]
    fp32 and kv [1, 1, S/SP, 512] bf16 (row-split, TP-replicated, natural blocks of positions [start, start + S)),
    end = actual_end -> attn_out [1, 1, S/SP, H/TP] fp32 (hidden split); writes the chunk's window rows into ``cache``.
    Does not consume its inputs."""

    rope_sites = (None, None)  # FORK_OUT_BUFFERS=on (P.16): the q / output rope's load-time outputs (host_alloc)

    INTERLEAVED = False  # q / table rope tail order in the sparse_sdpa (False: [even | odd], the table transformed)

    def __init__(self, mesh, cfg, w: dict, rope: RopeTable, tables: WindowTables):
        self.mesh, self.cfg, self.rope, self.tables, self.geo = mesh, cfg, rope, tables, tables.geo
        g = self.geo
        self.heads, self.d, self.rd = cfg.n_heads, cfg.head_dim, cfg.rope_dim
        self.groups, self.rank = cfg.o_groups, cfg.o_lora_rank
        assert cfg.window == WINDOW and self.d == TtWindowCache.WIDTH, (cfg.window, self.d)
        assert self.heads % g.tp == 0 and self.groups % g.tp == 0, (self.heads, self.groups, g.tp)
        self.h_l, self.g_l = self.heads // g.tp, self.groups // g.tp
        # ATTN_SP32_PROJ=on (P.9): the projections on the chip's own query rows with every head / group (module
        # docstring); built on ROPE_IMPL=on's stock rope path (off there: the path before P.9)
        # pone Ph3 (DENSE_SRC=rel7, tt/weight_source.py): rel7's resident TP column shards -> this layer's TP path
        self.ext = w.get("rel7")
        self.sp32 = settings.get("ATTN_SP32_PROJ") == "on" and rope.stock and self.ext is None
        if self.sp32:
            self.h_l, self.g_l = self.heads, self.groups
        # OWN_ROWS=on (P.23, tt/model.py sets it): attn_out stays the chip's own rows [1, 1, S/(SP TP), H] (the
        # residual's layout then): no exit all_to_all
        self.keep_rows = False

        def wdim(d):  # sp32: every weight replicated
            return None if self.sp32 else d

        self.hpg = self.heads // self.groups  # heads per wo_a group
        self.ckc = attn_compute_config(mesh)  # wq_b, sparse_sdpa, wo_a, wo_b: ATTN_FIDELITY (P.7)
        self.scale = self.d**-0.5
        # NORM_GEMM_DTYPE=on (P.21, tt/model.py): q_resid arrives as wq_b's bfloat8_b input with the scale folded in
        self.q_prescaled = False
        assert self.heads % 32 == 0, f"sparse_sdpa needs a multiple of 32 heads per chip ({self.heads} after reshard)"
        self.o_sum = settings.get("ATTN_O_SUM")
        self.fold = settings.get("GLUE_FOLD") == "on"  # P.19: window-path glue (_table)
        # ATTN_GLUE=on (P.15): q through nlp_create_q_heads_split, its tail interleaved by a PairPerm matmul after the
        # bf16 cast, so the window layers too read the table in its stored (interleaved) order; the output
        # de-interleaved by PairPerm on the bf16 sdpa output, kept bf16 (the inverse rope writes bf16, wo_a's input
        # rows permuted at load to [nope | re | ro]: no re-interleave), nlp_concat_heads after wo_a
        self.glue = glue()
        # ROPE_IMPL=on (P.17): q / output through one stock rotary op each (tt/rope.rope_stock), every weight in
        # checkpoint order, the table read as stored (interleaved)
        self.stock = rope.stock
        if self.glue:
            assert self.stock or rope.pairs is not None, "ATTN_GLUE=on: the RopeTable was built without its PairPerm"
            self.pairs = rope.pairs
            self.INTERLEAVED = True  # the table as stored (no per-chunk transform of the window rows)
        # WINDOW_KV_FORMAT=bfp8_blocks (DS41-150): the window region as bfloat8_b blocks, rows as stored
        self.win8 = tables.blocks_on  # (P.31: the tables' path, WINDOW_KV_FORMAT but where a chip owns < 128 rows)
        assert not self.win8 or self.INTERLEAVED, "WINDOW_KV_FORMAT=bfp8_blocks reads the rows as stored (ATTN_GLUE=on)"
        # WINDOW_KV_FORMAT=bfp8_tiles (P.18): this layer's own window region on every chip (load time, per layer: a
        # sender writes a receiver's region of the same layer only, tt/window_send.py), rows as stored
        self.region = None
        if tables.region_on:
            assert self.INTERLEAVED, "WINDOW_KV_FORMAT=bfp8_tiles reads the rows as stored (ATTN_GLUE=on)"
            assert tables.send is not None, "WINDOW_KV_FORMAT=bfp8_tiles needs a mesh of more than one chip"
            bf = region_bf16()  # (bf16_tiles, P.26: the region's rows as bf16, one row a page)
            self.region = ttnn.zeros(
                [1, 1, tables.region_pages() * 32, 512] if bf else [1, 1, tables.region_pages(), WINDOW_BLOCK_BYTES],
                dtype=ttnn.bfloat16 if bf else ttnn.uint8,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=DRAM,
            )
        self.lead, self.zero_head = 0, None
        if self.ext is not None:
            self._bind_rel7(mesh, self.ext)
        else:
            self._own_weights(mesh, w, wdim)
        # the sink in sparse_sdpa's units (it multiplies by the op's scale, 1 here): every head on every chip
        sink = w["attn_sink"].float().reshape(1, 1, 1, self.heads)
        from . import weight_share as WS
        from .common import _LOADING

        self.sink = WS.shared(
            mesh,
            WS.key(_LOADING["layer"], "attn.sink", sink.shape),
            lambda: _upload(mesh, sink, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        )

    def _bind_rel7(self, mesh, ext: dict) -> None:
        """pone Ph3 (DENSE_SRC=rel7): bind rel7's resident shards (never freed by P): wq_b [1, 1, q_lora, H/TP 512],
        wo_a [1, 1, lead + hpg 512, rank] (``lead`` zero rows first: rel7's kv "head" slot), wo_b [1, 1, rank, hidden].
        The TP path on an own-rows model (OWN_ROWS): q_resid gathered over TP in ``_q``, ``lead`` zero columns put in
        front of wo_a's input in ``_out_proj`` (a load-time zero block), the wo_b partials reduce-scattered by row
        blocks in ``_out_wo`` (the chip's own rows)."""
        g = self.geo
        assert self.stock and self.glue, "DENSE_SRC=rel7: P's TP path is built on ROPE_IMPL=on and ATTN_GLUE=on"
        assert self.g_l == 1, f"DENSE_SRC=rel7: one wo_a group a chip (groups {self.groups}, TP {g.tp})"
        self.wq_b, self.wo_a, self.wo_b = ext["wq_b"], ext["wo_a"], ext["wo_b"]
        self.lead = int(ext["lead"])
        q_cols = self.h_l * self.d
        assert int(self.wq_b.shape[-1]) == q_cols, (tuple(self.wq_b.shape), q_cols)
        assert int(self.wo_a.shape[-2]) == self.lead + self.hpg * self.d, (tuple(self.wo_a.shape), self.lead)
        assert int(self.wo_a.shape[-1]) == self.rank and int(self.wo_b.shape[-2]) == self.rank, (
            tuple(self.wo_a.shape),
            tuple(self.wo_b.shape),
        )
        self.hidden = int(self.wo_b.shape[-1])
        if (
            self.lead
        ):  # (load time: the zero block wo_a's leading rows read; bf16 zeros, exact in any GEMM dtype; one per
            # mesh and shape, shared by every rel7 layer: read only, never freed)
            key = (id(mesh), g.chunk // g.sp, self.lead)
            z = _ZERO_HEADS.get(key)
            if z is None or z[0] is not mesh:
                t = ttnn.zeros(
                    [1, 1, g.chunk // g.sp, self.lead],
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=DRAM,
                )
                ccl.pin(mesh, t)  # (persistent: dealloc skips it)
                z = _ZERO_HEADS[key] = (mesh, t)
            self.zero_head = z[1]

    def _own_weights(self, mesh, w: dict, wdim) -> None:
        perm = torch.arange(self.d) if self.stock else deinterleave_perm(self.d, self.rd)
        # wq_b [heads * 512, q_lora] -> each head's rope rows de-interleaved -> [q_lora, heads * 512], columns split
        # over TP (chip c: heads [c H/TP, (c+1) H/TP)); bf16 exact (e4m3 x 2^k)
        wq_b = w["wq_b"].float().view(self.heads, self.d, -1)[:, perm].reshape(self.heads * self.d, -1)
        assert torch.equal(wq_b.bfloat16().float(), wq_b), "wq_b must be bf16-exact"
        wq_b_t = wq_b.t().reshape(1, 1, -1, self.heads * self.d).contiguous()
        # DENSE_WEIGHTS (P.13): bf16 (exact fp8 values) or bfloat8_b (the checkpoint's 8-bit width)
        from . import weight_share as WS
        from .common import _LOADING

        L = _LOADING["layer"]  # (pone M1: sibling models of other chunk sizes reuse these tensors, tt/weight_share.py)
        self.wq_b = WS.shared(
            mesh,
            WS.key(L, "attn.wq_b", wq_b_t.shape, wdim((None, 3))),
            lambda: _upload(mesh, wq_b_t, dense_dtype(wq_b_t, "attn.wq_b"), ttnn.TILE_LAYOUT, wdim((None, 3))),
        )
        # wo_a [groups * rank, hpg * 512] -> [1, groups, hpg * 512, rank], groups split over TP; bf16-exact
        wo_a = w["wo_a"].float().view(self.groups, self.rank, -1)
        assert torch.equal(wo_a.bfloat16().float(), wo_a), "wo_a must be bf16-exact"
        if (
            self.glue and not self.stock
        ):  # each head's input columns in the order the bf16 output writes: [nope | re | ro]
            wo_a = wo_a.view(self.groups, self.rank, self.hpg, self.d)[..., perm].reshape(self.groups, self.rank, -1)
        wo_a_t = wo_a.transpose(1, 2).unsqueeze(0).contiguous()
        self.wo_a = WS.shared(
            mesh,
            WS.key(L, "attn.wo_a", wo_a_t.shape, wdim((None, 1))),
            lambda: _upload(mesh, wo_a_t, dense_dtype(wo_a_t, "attn.wo_a"), ttnn.TILE_LAYOUT, wdim((None, 1))),
        )
        # wo_b [H, groups * rank] -> [groups * rank, H], K (the chip's groups) split over TP
        wo_b = w["wo_b"].float()
        assert torch.equal(wo_b.bfloat16().float(), wo_b), "wo_b must be bf16-exact"
        wo_b_t = wo_b.t().reshape(1, 1, -1, wo_b.shape[0]).contiguous()
        self.wo_b = WS.shared(
            mesh,
            WS.key(L, "attn.wo_b", wo_b_t.shape, wdim((None, 2))),
            lambda: _upload(mesh, wo_b_t, dense_dtype(wo_b_t, "attn.wo_b"), ttnn.TILE_LAYOUT, wdim((None, 2))),
        )
        self.hidden = wo_b.shape[0]

    # ------------------------------------------------------------------ parts
    def _reshard(self, t, in_dim, out_dim):
        if self.geo.tp == 1:
            return t
        return ttnn.experimental.all_to_all_async_generic(
            t, in_dim=in_dim, out_dim=out_dim, num_links=2, memory_config=DRAM, cluster_axis=TP_AXIS
        )

    def _rope_rows(self, start: int, length: int):
        """cos / sin of the chunk's positions as the projections read them: the chip row's S/SP rows, or the chip's
        own S/(SP TP) query rows under ATTN_SP32_PROJ=on (P.9). Release with ``self.rope.free``."""
        return self.rope.rows(start, length, tp_split=self.sp32 and self.geo.tp > 1)

    def _window_rows(self, kv: ttnn.Tensor, start: int, end: int, cache: TtWindowCache, blocks: bool = False):
        """Writes the chunk's rows into the cache; returns (carry [1, 1, 128, 512], kv_rm [1, 1, S, 512]) bf16
        ROW_MAJOR, replicated, natural order (rope tail as stored). Release both with ``_release_window``.
        ``blocks`` (WINDOW_KV_FORMAT=bfp8_blocks): also writes [carry | chunk] into the window blocks."""
        g = self.geo
        full = kv
        if g.tp > 1 and kv.shape[-2] == g.q_rows:
            # ATTN_SP32=on (P.10): kv of the chip's own rows: over TP first (the SP row's block in order), then SP
            full = ccl.all_gather(kv, 2, TP_AXIS)  # [1, 1, S/SP, 512] bf16
        if g.sp > 1:
            nxt = ccl.all_gather(full, 2, SP_AXIS)  # [1, 1, S, 512] bf16
            if full is not kv:
                dealloc(full)
            full = nxt
        if self.fold and end - start == g.chunk:  # GLUE_FOLD=on (P.19): no pad rows, the mask would multiply by 1
            masked = full
            cache.rep_mask = "none"
        else:
            vt = None
            if (
                ring_rep_trace_on()
            ):  # (the 1024 lane's trace B: the threshold as device data, as mask_chip; None: the host float)
                from . import chunk_scalars

                vt = chunk_scalars.valid_rows_f32(self.mesh, 1, end - start)
            cache.rep_mask = "ind" if vt is not None else "host"
            keep = ttnn.lt(  # (FIX.36: capped, rule 18)
                self.tables.iota,
                float(end - start) if vt is None else vt,
                dtype=ttnn.bfloat16,
                memory_config=DRAM,
                sub_core_grids=sub_cores(full),
            )
            masked = ttnn.multiply(
                full, keep, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(full)
            )  # pad rows -> 0 (exact)
            dealloc(keep)
            if full is not kv:
                dealloc(full)
        kv_rm = to_rm(masked, memory_config=DRAM)
        one = blocks and lowbit_host()  # LOWBIT_HOST=on (P.12): [carry | chunk] in one call below
        if blocks and not one:
            self._put_blocks(masked, WINDOW)
        if masked is not kv and not one:
            dealloc(masked)
        cache.write(kv_rm, start, end)
        carry = cache.carry(start)
        if blocks:
            ct = ttnn.to_layout(carry, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(carry))
            if one:
                self._put_blocks(masked, 0, prefix=ct)
                if masked is not kv:
                    dealloc(masked)
            else:
                self._put_blocks(ct, 0)
            dealloc(ct)
        return carry, kv_rm

    def _packs(self, start: int) -> bool:
        """CKV_PACK_BEFORE_GATHER=on (P.11) for this chunk's window blocks (WINDOW_KV_FORMAT=bfp8_blocks)."""
        return self.win8 and self.tables.packs("blocks", self.geo.w, start)

    def _window_packed(self, kv: ttnn.Tensor, start: int, end: int, cache: TtWindowCache) -> None:
        """CKV_PACK_BEFORE_GATHER=on (P.11; WINDOW_KV_FORMAT=bfp8_blocks, start % S == 0): ``_window_rows(blocks=True)``
        with each SP row packing its own rows: kv gathered over TP (bf16, the SP row's block [W, 512]) -> pad rows
        zeroed -> the served cache written locally (bf16 rows, ``write_local``) -> the block's W / 32 bfloat8_b blocks
        (ckv_bfp4 compact into the load-time local buffer) -> all_gather of the blocks over SP -> slice_write into the
        window blocks' chunk region; the carry region from the previous chunk's kept last 4 blocks, else from the
        carry rows packed (``carry``). The same records as ``_window_rows`` (gap bytes aside, DS41-144). Does not
        consume ``kv``."""
        g, tables = self.geo, self.tables
        prepared = settings.get("CKV_BFP4_PREPARED") == "on"
        full = kv
        if g.tp > 1 and kv.shape[-2] == g.q_rows:  # ATTN_SP32=on (P.10): the chip's own rows -> the SP row's block
            full = ccl.all_gather(kv, 2, TP_AXIS, site="attn.kv_tp")  # [1, 1, W, 512] bf16
        masked = tables.mask_local(full, end - start)
        if masked is not full and full is not kv:
            dealloc(full)
        rm = to_rm(masked, memory_config=DRAM)
        cache.write_local(rm, start, end)
        dealloc(rm)
        ttnn.bringup.ckv_bfp4(
            masked,
            tables.packed("blocks", g.w),
            0,
            dtype=ttnn.bfloat8_b,
            blocks=True,
            memory_config=DRAM,
            prepared=prepared,
            compact=True,
            max_grid=max_grid(),
        )
        if masked is not kv:
            dealloc(masked)
        gat = tables.gather_packed("blocks", g.w)  # [1, 1, S / 32, WINDOW_BLOCK_BYTES]
        blocks = tables.window_blocks()
        c, nb = WINDOW // 32, gat.shape[-2]
        ttnn.bringup.slice_write(
            gat, blocks, [0, 0, c, 0], [1, 1, c + nb, WINDOW_BLOCK_BYTES], [1, 1, 1, 1], max_grid=max_grid()
        )
        tail = cache.carry_blocks(start)
        owner = cache.carry_owner(start) if tail is None and tables.carry_local() is not None else None
        if tail is not None:
            ttnn.bringup.slice_write(
                tail, blocks, [0, 0, 0, 0], [1, 1, c, WINDOW_BLOCK_BYTES], [1, 1, 1, 1], max_grid=max_grid()
            )
        elif owner is not None and ccl.fabric():
            # the carry from the served cache, packed before its gather: every chip packs the same local rows (the
            # owner's are the carry), the 4 blocks gathered over the mesh, the owner's kept (``carry``'s bf16 path)
            q, loc = owner
            rm16 = ttnn.ROW_MAJOR_LAYOUT
            sl = cache.slab.slice_rows(  # (HOST_ALLOC=on, P.15: into a load-time output)
                loc,
                loc + WINDOW,
                host_alloc.out(self.mesh, "attn.carry_rows", [1, 1, WINDOW, 512], ttnn.bfloat16, rm16),
            )
            tl = ttnn.to_layout(sl, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(sl))
            dealloc(sl)
            ttnn.bringup.ckv_bfp4(
                tl,
                tables.carry_local(),
                0,
                dtype=ttnn.bfloat8_b,
                blocks=True,
                memory_config=DRAM,
                prepared=prepared,
                compact=True,
                max_grid=max_grid(),
            )
            dealloc(tl)
            every = tables.gather_carry()
            mo = host_alloc.out(self.mesh, "attn.carry_mine", [1, 1, c, WINDOW_BLOCK_BYTES], ttnn.uint8, rm16)
            lo, hi = [0, 0, q * c, 0], [1, 1, (q + 1) * c, WINDOW_BLOCK_BYTES]
            if mo is None:
                mine = ttnn.slice(every, lo, hi, memory_config=DRAM, sub_core_grids=sub_cores(every))
            else:  # (HOST_ALLOC=on, P.15: the owner's 4 blocks into a load-time output)
                ttnn.slice(every, lo, hi, memory_config=DRAM, output_tensor=mo, sub_core_grids=sub_cores(every))
                mine = mo
            ttnn.bringup.slice_write(
                mine, blocks, [0, 0, 0, 0], [1, 1, c, WINDOW_BLOCK_BYTES], [1, 1, 1, 1], max_grid=max_grid()
            )
            dealloc(mine)
        else:
            carry = cache.carry(start)
            ct = ttnn.to_layout(carry, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(carry))
            if carry is not tables.zero_carry:
                dealloc(carry)
            ttnn.bringup.ckv_bfp4(
                ct,
                blocks,
                0,
                dtype=ttnn.bfloat8_b,
                blocks=True,
                memory_config=DRAM,
                prepared=prepared,
                compact=True,
                max_grid=max_grid(),
            )
            dealloc(ct)
        cache.keep_blocks(gat, start, end)  # the next chunk's carry: this chunk's last 4 blocks (whole chunks)
        if not tables.is_kept(gat):
            dealloc(gat)

    def _window_region(self, kv: ttnn.Tensor, start: int, end: int, cache: TtWindowCache) -> None:
        """WINDOW_KV_FORMAT=bfp8_tiles (P.18): the chunk's window rows into the served cache (unchanged: kv gathered
        over TP, the SP row's block written locally at chunk-aligned starts; else gathered over the mesh and written
        in the server's order) and into this layer's per-chip region ``region`` [carry 128 | own q_rows] (bfloat8_b
        blocks of 32 rows, nearest even, as bfp8_blocks): the chip's own rows rounded at row 128 (ckv_bfp4), the
        carry by ONE neighbour send (tt/window_send.py): chip q's last 128 rows -> chip q + 1, the last chip's kept
        tail (``cache.rtail``: positions [start - 128, start)) -> chip 0. The kept tail is this layer's previous
        chunk when it ended at ``start`` (whole chunks); else the carry rows are read from the served cache into it:
        on the owner chip alone when the owner is the last chip (every chunk-aligned start: the previous chunk's last
        stripe), else gathered over the mesh (``carry``). Does not consume ``kv``."""
        g, tables = self.geo, self.tables
        prepared = settings.get("CKV_BFP4_PREPARED") == "on"
        own = kv
        if g.tp > 1 and kv.shape[-2] != g.q_rows:  # (ATTN_SP32=off: the SP row's block, TP-replicated)
            own = ttnn.mesh_partition(kv, dim=2, cluster_axis=TP_AXIS, memory_config=DRAM)
        # 1. the served cache, as before (its TP gather and write); WINDOW_KV_KEEP=ring | none (P.32): no served cache,
        # the ring takes each chip's own rows below (no gather)
        if cache.ring is not None:
            pass
        elif start % g.chunk == 0 and g.w in tables._sp_iota:
            full = kv
            if g.tp > 1 and kv.shape[-2] == g.q_rows:
                full = ccl.all_gather(kv, 2, TP_AXIS, site="attn.kv_tp")  # [1, 1, W, 512] bf16
            masked = tables.mask_local(full, end - start)
            if masked is not full and full is not kv:
                dealloc(full)
            rm = to_rm(masked, memory_config=DRAM)
            if masked is not kv:
                dealloc(masked)
            cache.write_local(rm, start, end)
            dealloc(rm)
        else:  # (prefix hits at other starts: every chip needs other rows of the chunk)
            full = kv
            if g.tp > 1 and kv.shape[-2] == g.q_rows:
                full = ccl.all_gather(kv, 2, TP_AXIS)
            if g.sp > 1:
                nxt = ccl.all_gather(full, 2, SP_AXIS)
                if full is not kv:
                    dealloc(full)
                full = nxt
            keep = ttnn.lt(  # (FIX.36: capped, rule 18)
                tables.iota, float(end - start), dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(full)
            )
            masked = ttnn.multiply(full, keep, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(full))
            dealloc(keep)
            if full is not kv:
                dealloc(full)
            kv_rm = to_rm(masked, memory_config=DRAM)
            dealloc(masked)
            cache.write(kv_rm, start, end)
            dealloc(kv_rm)
        # 2. the chip's own rows -> region rows [128, 128 + q_rows) (pad rows zero, as the served rows)
        om = tables.mask_chip(own, end - start)
        bf = self.region.dtype == ttnn.bfloat16
        # ATTN_FUSE=on (P.64): the region write, the ring pieces and the neighbour send in one prepared program (step 4)
        fused = None
        if cache.ring is not None:  # (P.32: the chip's own bf16 rows into the ring, before the carry is read: the
            # ring takes the carry first when the write would overwrite it, TtWindowCache._before_ring_write)
            if bf:
                orm = to_rm(om, memory_config=DRAM)
            else:  # (the ring's rows alone: untilized on its small grid, WINDOW_RING_CORES)
                end_ix = [int(d) - 1 for d in om.shape]
                orm = ttnn.untilize_with_unpadding(
                    om, output_tensor_end=end_ix, memory_config=DRAM, sub_core_grids=cache.ring.cores
                )
            if bf and tables.send is not None and settings.get("ATTN_FUSE") == "on":
                fused = (orm, cache.write_own(orm, start, end, defer=True))
            else:
                cache.write_own(orm, start, end)
                if bf:
                    self._put_rows(orm, self.region, WINDOW)
                dealloc(orm)
        elif bf:  # WINDOW_KV_FORMAT=bf16_tiles (P.26): the bf16 rows as they are (no rounding step)
            orm = to_rm(om, memory_config=DRAM)
            self._put_rows(orm, self.region, WINDOW)
            dealloc(orm)
        if not bf:
            ttnn.bringup.ckv_bfp4(
                om,
                self.region,
                WINDOW,
                dtype=ttnn.bfloat8_b,
                blocks=True,
                memory_config=DRAM,
                prepared=prepared,
                compact=True,
                max_grid=max_grid(),
            )
        if om is not own:
            dealloc(om)
        if own is not kv:
            dealloc(own)
        # 3. chip 0's carry: the kept tail, or the served rows packed into it (start 0: no carry is read)
        ct = None
        if cache.rtail_end != start and start > 0 and not cache.carry_masked(start):  # (P.30: a masked carry unread)
            owner = cache.carry_owner(start)
            if owner is not None and owner[0] == g.n - 1:
                loc = owner[1]
                rm16 = ttnn.ROW_MAJOR_LAYOUT
                sl = cache.slab.slice_rows(  # (HOST_ALLOC=on, P.15: into a load-time output)
                    loc,
                    loc + WINDOW,
                    host_alloc.out(self.mesh, "attn.carry_rows", [1, 1, WINDOW, 512], ttnn.bfloat16, rm16),
                )
                if bf:  # (bf16_tiles: the rows into the kept tail as they are)
                    self._put_rows(sl, cache.rtail, 0)
                else:
                    ct = ttnn.to_layout(sl, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(sl))
                dealloc(sl)
            else:
                carry = cache.carry(start)
                if bf:
                    self._put_rows(carry, cache.rtail, 0)
                else:
                    ct = ttnn.to_layout(carry, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(carry))
                if carry is not tables.zero_carry:
                    dealloc(carry)
        if ct is not None:
            ttnn.bringup.ckv_bfp4(
                ct,
                cache.rtail,
                0,
                dtype=ttnn.bfloat8_b,
                blocks=True,
                memory_config=DRAM,
                prepared=prepared,
                compact=True,
                max_grid=max_grid(),
            )
            dealloc(ct)
        # 4. the neighbour send; the last chip keeps its own last rows: the next chunk's carry when this one is whole
        if fused is not None:  # ATTN_FUSE=on (P.64): + the region rows and the ring pieces, from the untilized rows
            orm, pieces = fused
            iv = _ring_pieces_ind(self.mesh, g, pieces)  # pone perf-trace (PONE_P_IND_FABRIC): None = direct
            if iv is not None:
                tables.send.fused_ind(self.region, cache.rtail, orm, cache.ring.t, iv)
            else:
                tables.send.fused(self.region, cache.rtail, orm, cache.ring.t, pieces)
            dealloc(orm)
        else:
            tables.send(self.region, cache.rtail)
        cache.rtail_end = end if end == start + g.chunk else None

    @staticmethod
    def _put_rows(rows_rm: ttnn.Tensor, dst: ttnn.Tensor, row0: int) -> None:
        """WINDOW_KV_FORMAT=bf16_tiles (P.26): bf16 ROW_MAJOR rows [1, 1, n, 512] (not consumed) at row0 of ``dst`` (the
        region or the kept tail, bf16 ROW_MAJOR), as they are."""
        n, w = int(rows_rm.shape[-2]), int(rows_rm.shape[-1])
        ttnn.bringup.slice_write(rows_rm, dst, [0, 0, row0, 0], [1, 1, row0 + n, w], [1, 1, 1, 1], max_grid=max_grid())

    def _put_blocks(self, rows_tile: ttnn.Tensor, row0: int, prefix: ttnn.Tensor | None = None) -> None:
        """WINDOW_KV_FORMAT=bfp8_blocks: bf16 TILE rows (replicated, not consumed) at row0 of the window blocks,
        rounded to nearest even onto the bfloat8_b grid. ``prefix`` (LOWBIT_HOST=on, P.12): the carry's TILE rows,
        written first in the same call ([carry | chunk] at row0 0), the fork's compact program (no per-core runtime
        args; row0 is always 0 here, so one prepared program)."""
        prepared = settings.get("CKV_BFP4_PREPARED") == "on"  # P.7: the program built once, row0 patched
        extra = dict(prefix=prefix, compact=True) if prefix is not None else {}
        ttnn.bringup.ckv_bfp4(
            rows_tile,
            self.tables.window_blocks(),
            row0,
            dtype=ttnn.bfloat8_b,
            blocks=True,
            memory_config=DRAM,
            prepared=prepared,
            **extra,
            max_grid=max_grid(),
        )

    def _release_window(self, carry, kv_rm, cache: TtWindowCache, start: int, end: int) -> None:
        if carry is not self.tables.zero_carry:
            dealloc(carry)
        if self.fold:  # GLUE_FOLD=on (P.19): the rows stay as the next chunk's carry source
            cache.keep_rows(kv_rm, start, end)
        else:
            dealloc(kv_rm)

    def _table(self, kv: ttnn.Tensor, start: int, end: int, cache: TtWindowCache) -> ttnn.Tensor:
        """Writes the chunk's rows into the cache; returns the sparse table [1, 1, 128 + S, 512] bf16 ROW_MAJOR
        (carry | chunk), rope tail de-interleaved (as stored, the reference's interleaved order, when
        ``INTERLEAVED``: q is then interleaved too)."""
        carry, kv_rm = self._window_rows(kv, start, end, cache)
        table = ttnn.concat([carry, kv_rm], dim=2, memory_config=DRAM, sub_core_grids=sub_cores())
        self._release_window(carry, kv_rm, cache, start, end)
        if self.INTERLEAVED:
            return table
        # the rope tail [interleaved pairs] -> [even | odd] (q's order): ROW_MAJOR transpose, exact
        rows, half, r0 = table.shape[2], self.rd // 2, self.d - self.rd
        tail = ttnn.slice(
            table, [0, 0, 0, r0], [1, 1, rows, self.d], memory_config=DRAM, sub_core_grids=sub_cores(table)
        )
        tt = ttnn.transpose(
            ttnn.reshape(tail, [1, rows, half, 2], sub_core_grids=sub_cores(tail)), -2, -1, memory_config=DRAM
        )
        dealloc(tail)
        nope = ttnn.slice(table, [0, 0, 0, 0], [1, 1, rows, r0], memory_config=DRAM, sub_core_grids=sub_cores(table))
        dealloc(table)
        out = ttnn.concat(
            [nope, ttnn.reshape(tt, [1, 1, rows, self.rd], sub_core_grids=sub_cores(tt))],
            dim=-1,
            memory_config=DRAM,
            sub_core_grids=sub_cores(),
        )
        dealloc(nope)
        dealloc(tt)
        return out

    def _q_heads(self, q_resid: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
        """q_resid -> scaled, roped q of the chip's heads [1, H/TP, S/SP, 512] fp32 (rope tail [even | odd])."""
        rows = q_resid.shape[-2]
        xq = gemm_input(q_resid)  # GEMM_INPUTS (FIX.7)
        qf = mm.linear(
            xq, self.wq_b, site="attn.wq_b", dtype=ttnn.float32, compute_kernel_config=self.ckc, memory_config=DRAM
        )
        if xq is not q_resid:
            dealloc(xq)
        q4 = ttnn.transpose(
            ttnn.reshape(qf, [1, rows, self.h_l, self.d], sub_core_grids=sub_cores(qf)), 1, 2, memory_config=DRAM
        )
        dealloc(qf)
        qr = rope_heads(q4, cos, sin, interleave=self.INTERLEAVED)  # the table's order
        dealloc(q4)
        qs = ttnn.multiply(qr, self.scale, dtype=ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores(qr))
        dealloc(qr)
        return qs

    def _q_glue(self, q_resid: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
        """ATTN_GLUE=on: q_resid -> scaled, roped q of the chip's heads [1, H/TP, S/SP, 512] bf16, the rope tail
        interleaved (the table's stored order). The values of ``_q_heads`` + the bf16 cast, bit for bit: the heads
        split by nlp_create_q_heads_split (a data move), RoPE on the [.., 64] tail only, the scale's multiply writing
        bf16 (= ttnn.typecast's RNE), the interleave a PairPerm matmul on the bf16 tail."""
        xq = gemm_input(q_resid)  # GEMM_INPUTS (FIX.7)
        qf = mm.linear(
            xq, self.wq_b, site="attn.wq_b", dtype=ttnn.float32, compute_kernel_config=self.ckc, memory_config=DRAM
        )
        if xq is not q_resid:
            dealloc(xq)
        qn, qr = ttnn.bringup.nlp_create_q_heads_split(
            qf, num_heads=self.h_l, split_head_dim=self.d - self.rd, memory_config=DRAM, max_grid=max_grid()
        )
        dealloc(qf)
        rot = rope_heads(qr, cos, sin)  # [re | ro] fp32
        dealloc(qr)
        tb = ttnn.multiply(rot, self.scale, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(rot))
        dealloc(rot)
        nb = ttnn.multiply(qn, self.scale, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(qn))
        dealloc(qn)
        ti = self.pairs(tb, self.pairs.to_inter)
        dealloc(tb)
        q = ttnn.concat([nb, ti], dim=-1, memory_config=DRAM, sub_core_grids=sub_cores())
        dealloc(nb)
        dealloc(ti)
        return q

    def _q_proj(self, q_resid: ttnn.Tensor) -> ttnn.Tensor:
        """ROPE_IMPL=on (P.17): q_resid -> wq_b's bf16 output [1, 1, rows, H/TP 512] (every head of a chip's rows under
        ATTN_SP32_PROJ): the softmax scale 512^-0.5 folded into the bf16 cast of the input (one rounding, as the cast
        was), wq_b writing bf16."""
        # GEMM_INPUTS (FIX.7): the scale's multiply writes wq_b's input in bfloat8_b (the reference's fp8 act quant)
        # HOST_ALLOC=on (P.15): xq and qb written into load-time outputs (tt/host_alloc.py), when their spec has one
        if self.q_prescaled and q_resid.dtype == gemm_dtype():
            # NORM_GEMM_DTYPE=on (P.21): q_norm wrote q_resid x 512^-0.5 as wq_b's bfloat8_b input (one rounding)
            xo = xq = q_resid
        else:
            xo = host_alloc.out(self.mesh, "attn.xq", q_resid.shape, gemm_dtype())
        if xo is None:
            xq = ttnn.multiply(
                q_resid, self.scale, dtype=gemm_dtype(), memory_config=DRAM, sub_core_grids=sub_cores(q_resid)
            )
        elif xo is not q_resid:  # (the object itself: the op hands back a new wrapper of its buffer, DS41-149)
            ttnn.multiply(
                q_resid,
                self.scale,
                dtype=gemm_dtype(),
                memory_config=DRAM,
                output_tensor=xo,
                sub_core_grids=sub_cores(q_resid),
            )
            xq = xo
        qb = mm.linear(
            xq,
            self.wq_b,
            site="attn.wq_b",
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.ckc,
            memory_config=DRAM,
            out=host_alloc.mm_out(self.mesh, "attn.qb", xq, self.wq_b, ttnn.bfloat16),
        )
        if xq is not q_resid:  # (the step's input: the block frees it)
            dealloc(xq)
        return qb

    def _q_stock(self, q_resid: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
        """ROPE_IMPL=on (P.17): q_resid -> scaled, roped q of the chip's heads [1, H/TP, S/SP, 512] bf16, checkpoint
        (interleaved) order: wq_b (``_q_proj``), the heads split by nlp_create_q_heads_split, ONE stock rotary op on
        the [.., 64] tails with the nope prepended (tt/rope.rope_stock)."""
        qb = self._q_proj(q_resid)
        qn, qr = ttnn.bringup.nlp_create_q_heads_split(
            qb, num_heads=self.h_l, split_head_dim=self.d - self.rd, memory_config=DRAM, max_grid=max_grid()
        )
        dealloc(qb)
        q = rope_stock(
            qr, cos, sin, self.rope.trans, prefix=qn, site=self.rope_sites[0], mesh=self.mesh
        )  # (FORK_OUT_BUFFERS)
        dealloc(qr)
        dealloc(qn)
        return q

    def _q(self, q_resid: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
        """q_resid -> scaled, roped q heads [1, H, S/(SP TP), 512] bf16 ROW_MAJOR (after the reshard)."""
        if self.sp32:  # ATTN_SP32_PROJ=on (P.9): the chip's own rows, every head: no reshard
            xr = q_resid
            # (ATTN_SP32=on, P.10: q_resid is already the chip's own rows)
            if self.geo.tp > 1 and q_resid.shape[-2] != self.geo.q_rows:
                xr = ttnn.mesh_partition(q_resid, dim=2, cluster_axis=TP_AXIS, memory_config=DRAM)
            if rope_chains():
                # ROPE_CHAINS=on (P.22): ONE fork call reads each head straight from wq_b's output (tile columns
                # 16 h .. 16 h + 15), ropes its tail and writes sparse_sdpa's ROW_MAJOR q (no split, no untilize)
                qb = self._q_proj(xr)
                if xr is not q_resid:
                    dealloc(xr)
                q_rm = rope_chain(
                    qb,
                    cos,
                    sin,
                    self.rope.trans,
                    self.d - self.rd,
                    input_heads=self.h_l,
                    output_layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                dealloc(qb)
                return q_rm
            qb = self._q_stock(xr, cos, sin)
            if xr is not q_resid:
                dealloc(xr)
            q_rm = to_rm(qb, memory_config=DRAM)
            dealloc(qb)
            return q_rm
        if self.glue:
            xr = q_resid
            if self.ext is not None and self.geo.tp > 1 and q_resid.shape[-2] == self.geo.q_rows:
                # pone Ph3 (DENSE_SRC=rel7) on an own-rows model (ATTN_SP32): the SP row's rows for the TP
                # projection, gathered over TP in column order (= the SP block's natural order; a data move)
                xr = ccl.all_gather(q_resid, 2, TP_AXIS)
            if self.ext is not None and self.stock and rope_chains() and settings.get("TP_Q_CHAIN") == "on":
                # pone T-tp (TP_Q_CHAIN): ONE chain call reads the chip's heads in place from wq_b's output and ropes
                # them, TILE out (= nlp_create_q_heads_split + rope_stock bit for bit, the fork's chain test)
                qp = self._q_proj(xr)
                qb = rope_chain(qp, cos, sin, self.rope.trans, self.d - self.rd, input_heads=self.h_l)
                dealloc(qp)
            else:
                qb = self._q_stock(xr, cos, sin) if self.stock else self._q_glue(xr, cos, sin)
            if xr is not q_resid:
                dealloc(xr)
            qa = self._reshard(qb, in_dim=1, out_dim=2)
            if qa is not qb:
                dealloc(qb)
            q_rm = to_rm(qa, memory_config=DRAM)
            dealloc(qa)
            return q_rm
        qs = self._q_heads(q_resid, cos, sin)
        qb = ttnn.typecast(qs, ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores_tiled(qs))
        dealloc(qs)
        qa = self._reshard(qb, in_dim=1, out_dim=2)
        if qa is not qb:
            dealloc(qb)
        q_rm = to_rm(qa, memory_config=DRAM)
        dealloc(qa)
        return q_rm

    def _sdpa(self, q_rm, table, index, window=None):
        if window is None and table.dtype == ttnn.uint8:  # WINDOW_KV_FORMAT=bfp8_blocks, a window-only layer
            return ttnn.bringup.sparse_sdpa(
                q_rm,
                table,
                index,
                self.d,
                kv_format=ttnn.bringup.SparseKVFormat.ROW_BFP8,
                scale=1.0,
                k_chunk_size=SDPA_K_CHUNK,
                compute_kernel_config=self.ckc,
                attention_sink=self.sink,
                max_grid=max_grid(),
            )
        if window is not None and table.dtype == ttnn.bfloat16:  # CKV_FORMAT=bf16 + WINDOW_KV_FORMAT=bf16_tiles (P.38):
            # the bf16 history table + the bf16 window rows (the per-chip region, or WindowTables.window_rows), the
            # sdpa fork's BF16 kv_window (KV_WINDOW: [window | top-k] lists, each with its own sentinel tail)
            return ttnn.bringup.sparse_sdpa(
                q_rm,
                table,
                index,
                self.d,
                kv_format=ttnn.bringup.SparseKVFormat.BF16,
                scale=1.0,
                k_chunk_size=SDPA_K_CHUNK,
                compute_kernel_config=self.ckc,
                attention_sink=self.sink,
                kv_window=window,
                max_grid=max_grid(),
            )
        if window is not None and table.dtype == ttnn.fp8_e4m3:  # pone D2 (PONE_KV_FP8 view): raw fp8 history rows
            # (rel7's pool format) + the bf16 window, the sdpa fork's KV_WINDOW_FP8 (fp8 tilized to bf16 exactly)
            return ttnn.bringup.sparse_sdpa(
                q_rm,
                table,
                index,
                self.d,
                kv_format=ttnn.bringup.SparseKVFormat.FP8_E4M3,
                scale=1.0,
                k_chunk_size=SDPA_K_CHUNK,
                compute_kernel_config=self.ckc,
                attention_sink=self.sink,
                kv_window=window,
                max_grid=max_grid(),
            )
        if window is not None:  # CKV_FORMAT=bfp4_rows: bfloat4_b row records + the window, bf16 rows or bfloat8_b
            # blocks (WINDOW_KV_FORMAT) (sdpa fork ROW_BFP4)
            return ttnn.bringup.sparse_sdpa(
                q_rm,
                table,
                index,
                self.d,
                kv_format=ttnn.bringup.SparseKVFormat.ROW_BFP4,
                scale=1.0,
                k_chunk_size=SDPA_K_CHUNK,
                compute_kernel_config=self.ckc,
                attention_sink=self.sink,
                kv_window=window,
                max_grid=max_grid(),
            )
        if table is self.region or self.tables.window_rows is not None:  # WINDOW_KV_FORMAT=bf16_tiles (P.26): the bf16
            # region rows (P.38: or, where a chip owns < 128 rows, the replicated bf16 row table); the fork for
            # max_grid (rule 18: the source's program with every fork option off, its cores inside the cap)
            return ttnn.bringup.sparse_sdpa(
                q_rm,
                table,
                index,
                self.d,
                kv_format=ttnn.bringup.SparseKVFormat.BF16,
                scale=1.0,
                k_chunk_size=SDPA_K_CHUNK,
                compute_kernel_config=self.ckc,
                attention_sink=self.sink,
                max_grid=max_grid(),
            )
        return ttnn.transformer.sparse_sdpa(
            q_rm,
            table,
            index,
            self.d,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=1.0,
            k_chunk_size=SDPA_K_CHUNK,
            compute_kernel_config=self.ckc,
            attention_sink=self.sink,
        )

    def _out(self, o_rm: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
        """sparse_sdpa output [1, H, S/(SP TP), 512] bf16 ROW_MAJOR -> attn_out [1, 1, S/SP, H/TP] (fp32; bf16 under
        ATTN_GLUE=on with CCL_IMPL=fabric_bf16)."""
        if self.sp32 and rope_chains():
            # ROPE_CHAINS=on (P.22): ONE fork call reads sparse_sdpa's ROW_MAJOR output, applies the inverse rope and
            # writes wo_a's input: the heads of a wo_a group side by side, in its GEMM dtype (bfloat8_b packed as
            # ttnn.typecast packs it; no to_layout, nlp_concat_heads or typecast)
            rows = o_rm.shape[2]
            odt = gemm_dtype()
            out = host_alloc.out(self.mesh, "attn.oa", [1, self.g_l, rows, self.hpg * self.d], odt)  # (HOST_ALLOC)
            oa = rope_chain(
                o_rm,
                cos,
                sin,
                self.rope.trans_inv,
                self.d - self.rd,
                out=out,
                output_dtype=odt,
                group_heads=self.hpg,
            )
            return self._out_wo(oa, rows)
        if self.ext is not None and self.geo.tp > 1 and rope_chains() and settings.get("TP_OUT_CHAIN") != "off":
            return self._out_chain_tp(o_rm, cos, sin)
        ot = ttnn.to_layout(o_rm, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(o_rm))
        if self.sp32:  # ATTN_SP32_PROJ=on (P.9): every head of the chip's rows stays here
            oq = rope_stock(
                ot, cos, sin, self.rope.trans_inv, site=self.rope_sites[1], mesh=self.mesh
            )  # (FORK_OUT_BUFFERS)
            dealloc(ot)
            return self._out_proj(oq, oq.shape[2])
        oh = self._reshard(ot, in_dim=2, out_dim=1)  # [1, H/TP, S/SP, 512]
        if oh is not ot:
            dealloc(ot)
        if self.stock:  # ROPE_IMPL=on (P.17): the inverse rope on the bf16 tail in place, one stock op
            oq = rope_stock(oh, cos, sin, self.rope.trans_inv)
            dealloc(oh)
            return self._out_proj(oq, oq.shape[2])
        if self.glue:
            return self._out_glue(oh, cos, sin)
        of = ttnn.typecast(oh, ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores_tiled(oh))
        dealloc(oh)
        return self._out_heads(of, cos, sin)

    def _out_chain_tp(self, o_rm: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
        """pone T-tp (TP_OUT_CHAIN, DENSE_SRC=rel7 on an own-rows model): sparse_sdpa's output of the chip's own rows,
        every head [1, H, S/(SP TP), 512] ROW_MAJOR -> sp32's ONE chain call (tilize, inverse rope on the own rows'
        cos / sin, the heads of each wo_a group side by side, TP_OUT_CHAIN's dtype) -> [1, G, S/(SP TP), hpg 512] ->
        ONE all_to_all over TP (group g to mesh column g; rows concatenated in column order = the SP block's order)
        -> wo_a's input [1, 1, S/SP, hpg 512] -> wo_a / wo_b as ``_out_wo``. Replaces to_layout -> reshard ->
        rope_stock -> nlp_concat_heads -> typecast (the same values: the fork's chain is bit-identical to them; bfp8
        halves the reshard's bytes)."""
        bfp8 = settings.get("TP_OUT_CHAIN") == "bfp8"
        odt = gemm_dtype() if bfp8 else ttnn.bfloat16
        # (cos / sin are the SP block's rows here: the chip's own rows are mesh column c's block of them)
        co = ttnn.mesh_partition(cos, dim=2, cluster_axis=TP_AXIS, memory_config=DRAM)
        so = ttnn.mesh_partition(sin, dim=2, cluster_axis=TP_AXIS, memory_config=DRAM)
        og = rope_chain(o_rm, co, so, self.rope.trans_inv, self.d - self.rd, output_dtype=odt, group_heads=self.hpg)
        dealloc(co)
        dealloc(so)
        # (all_to_all_async_generic: in_dim = the dim concatenated, out_dim = the dim split, as _q's head -> rows reshard; g1tp_a's
        # in_dim=1 / out_dim=2 concatenated the groups and split the rows: [1, 64, 20, ..], refused)
        oa = self._reshard(og, in_dim=2, out_dim=1)  # [1, G/TP = 1, S/SP, hpg 512]
        if oa is not og:
            dealloc(og)
        rows = int(oa.shape[2])
        if self.zero_head is not None and not self._wo_a_k0():
            zh = self._zero_head_as(oa.dtype)
            oz = ttnn.concat([zh, oa], dim=-1, memory_config=DRAM, sub_core_grids=sub_cores())
            dealloc(oa)
            oa = oz
        if oa.dtype != gemm_dtype():
            oq = gemm_input(oa, host_alloc.out(self.mesh, "attn.oa", oa.shape, gemm_dtype()))
            if oq is not oa:
                dealloc(oa)
            oa = oq
        return self._out_wo(oa, rows)

    def _wo_a_k0(self) -> int:
        """pone T-tp (TP_WO_A_K0): the zero rows wo_a's grouped_matmul skips in place of the zero head (rel7's ``lead``),
        0 = the zero head concatenated (off, own weights)."""
        return self.lead if (self.zero_head is not None and settings.get("TP_WO_A_K0") == "on") else 0

    def _zero_head_as(self, dtype) -> ttnn.Tensor:
        """The zero head in ``dtype`` (the bf16 one from the load; another dtype made once per mesh and shape at the
        first call, pinned, shared by every rel7 layer: zeros in any tile format)."""
        if dtype == self.zero_head.dtype:
            return self.zero_head
        key = (id(self.mesh), int(self.zero_head.shape[-2]), self.lead, str(dtype))
        z = _ZERO_HEADS.get(key)
        if z is None or z[0] is not self.mesh:
            t = ttnn.zeros(
                [1, 1, int(self.zero_head.shape[-2]), self.lead],
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=DRAM,
            )
            ccl.pin(self.mesh, t)
            z = _ZERO_HEADS[key] = (self.mesh, t)
        return z[1]

    def _out_glue(self, oh: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
        """ATTN_GLUE=on: the bf16 attention output of the chip's heads [1, H/TP, S/SP, 512] (consumed) -> attn_out.
        Only the [.., 64] rope tail leaves bf16: de-interleaved by a PairPerm matmul writing fp32 (exact), inverse
        RoPE in fp32 whose last ops write bf16 in [re | ro] order, which wo_a's permuted rows read."""
        b, h, rows, width = oh.shape
        r0 = width - self.rd
        nope = ttnn.slice(oh, [0, 0, 0, 0], [b, h, rows, r0], memory_config=DRAM, sub_core_grids=sub_cores(oh))
        tail = ttnn.slice(oh, [0, 0, 0, r0], [b, h, rows, width], memory_config=DRAM, sub_core_grids=sub_cores(oh))
        dealloc(oh)
        if self.INTERLEAVED:
            tf = self.pairs(tail, self.pairs.to_de, dtype=ttnn.float32)
        else:
            tf = ttnn.typecast(tail, ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores_tiled(tail))
        dealloc(tail)
        tr = rope_heads(tf, cos, sin, inverse=True, dtype=ttnn.bfloat16)
        dealloc(tf)
        oq = ttnn.concat([nope, tr], dim=-1, memory_config=DRAM, sub_core_grids=sub_cores())
        dealloc(nope)
        dealloc(tr)
        return self._out_proj(oq, rows)

    def _out_heads(self, of: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor) -> ttnn.Tensor:
        """attention output of the chip's heads [1, H/TP, S/SP, 512] fp32 (rope tail [even | odd]; consumed) ->
        attn_out [1, 1, S/SP, H/TP] fp32."""
        rows = of.shape[2]
        if self.INTERLEAVED:  # the table's (and so the output's) tail is interleaved: [even | odd] for the rope
            od = deinterleave_tail(of, self.rd // 2)
            dealloc(of)
            of = od
        ou = rope_heads(of, cos, sin, inverse=True, interleave=True)  # the reference's order again
        dealloc(of)
        oq = cast(ou, ttnn.bfloat16)
        dealloc(ou)
        return self._out_proj(oq, rows)

    def _out_proj(self, oq: ttnn.Tensor, rows: int) -> ttnn.Tensor:
        """The bf16 output heads [1, H/TP, S/SP, 512] (consumed) -> grouped wo_a -> bf16 -> wo_b -> the
        sum over TP: attn_out [1, 1, S/SP, H/TP] (fp32; bf16 under ATTN_GLUE=on with CCL_IMPL=fabric_bf16)."""
        # heads of one wo_a group side by side: [G/TP, hpg, S/SP, 512] -> [1, G/TP, S/SP, hpg * 512]
        og = ttnn.bringup.nlp_concat_heads(
            ttnn.reshape(oq, [self.g_l, self.hpg, rows, self.d], sub_core_grids=sub_cores(oq)),
            memory_config=DRAM,
            max_grid=max_grid(),
        )
        dealloc(oq)
        og = ttnn.reshape(og, [1, self.g_l, rows, self.hpg * self.d], sub_core_grids=sub_cores(og))
        # pone Ph3 (DENSE_SRC=rel7): rel7's wo_a reads ``lead`` zero columns first (TP_WO_A_K0: skipped in the weight instead)
        if self.zero_head is not None and not self._wo_a_k0():
            assert self.g_l == 1 and int(self.zero_head.shape[-2]) == rows, (
                self.g_l,
                tuple(self.zero_head.shape),
                rows,
            )
            oz = ttnn.concat([self.zero_head, og], dim=-1, memory_config=DRAM, sub_core_grids=sub_cores())
            dealloc(og)
            og = oz
        # GEMM_INPUTS (FIX.7): wo_a reads bfloat8_b, the reference's fp8 q-dq of the attention output before wo_a
        oa = gemm_input(og, host_alloc.out(self.mesh, "attn.oa", og.shape, gemm_dtype()))  # (HOST_ALLOC, P.15)
        if oa is not og:
            dealloc(og)
        return self._out_wo(oa, rows)

    def _out_wo(self, oa: ttnn.Tensor, rows: int) -> ttnn.Tensor:
        """wo_a's input [1, G/TP, S/SP, hpg 512] in its GEMM dtype (consumed) -> wo_a -> wo_b -> attn_out (as
        ``_out_proj``)."""
        # BF16_ACTIVATIONS=on (P.20): wo_a writes bf16 (the GPU code's bf16 einsum), no cast after it; GEMM_INPUTS=bfp8
        # (FIX.7): it writes wo_b's input as bfloat8_b (the reference's fp8 act quant of wo_b's input) directly
        ydt = gemm_dtype() if (self.glue and bf16_activations()) else ttnn.float32
        out = host_alloc.mm_out(self.mesh, "attn.wo_a", oa, self.wo_a, ydt)
        grid = max_grid()
        k0 = self._wo_a_k0()  # (pone T-tp: wo_a's zero rows skipped in place, no zero head in oa)
        wshape = self.wo_a.shape if not k0 else [1, 1, int(self.wo_a.shape[-2]) - k0, int(self.wo_a.shape[-1])]
        bw, depth, rt = mm.gmm_knobs(oa.shape, wshape)  # (MB.9: GMM160 under MM_TUNED160=on)
        # DSV41_RFP_WO_ROWS=1: a group's rows over every grid row it can take (rel7's TP layers: 1 group of the SP block's rows on
        # one grid row = 11 cores otherwise), the weight half on the writer RISC; the same output bits. DSV41_RFP_WO_BW: its K block
        rows_on = os.environ.get("DSV41_RFP_WO_ROWS") == "1"
        rs = gmm_max_row_split(oa.shape, self.mesh, grid) if rows_on else 1
        if rs > 1 and os.environ.get("DSV41_RFP_WO_BW"):
            bw = int(os.environ["DSV41_RFP_WO_BW"])
        use_gmm = True
        # (DSV41_RFP_WO_ROWS: at most DSV41_RFP_WO_STOCK_MAX rows (256: the 1024 lane) the TP layers take the stock zero-head concat + 2D matmul,
        # faster there than the row split (37 vs 51 us a call, one chip) and the same output bits)
        if (
            rows_on
            and self.ext is not None
            and int(oa.shape[-2]) <= int(os.environ.get("DSV41_RFP_WO_STOCK_MAX", "256"))
        ):
            use_gmm = False
        if (
            use_gmm and self.ext is not None
        ):  # pone Ph3 (DENSE_SRC=rel7): M = the SP block -> fit the CBs into the L1 the allocator leaves
            fit = _tp_gmm_fit(self.mesh, oa, self.wo_a, ydt, grid, bw, depth, rs)
            use_gmm = fit is not None
            if fit is not None:
                bw, depth = fit
        if (
            use_gmm
            and settings.get("ATTN_ROOFLINE")
            and gmm_supported(
                tuple(oa.shape), tuple(self.wo_a.shape), oa.dtype, self.wo_a.dtype, ydt, self.mesh, grid, bw, k0, rs
            )
        ):
            # ATTN_ROOFLINE (P.81): one grid row a group, each core its own weight columns (ttnn.bringup.grouped_matmul)
            y = ttnn.bringup.grouped_matmul(
                oa,
                self.wo_a,
                dtype=ydt,
                compute_kernel_config=self.ckc,
                output_tensor=out,
                max_grid=grid,
                block_w=bw,
                depth=depth,
                rt=rt,
                w_k0=k0,
                row_split=rs,
                wsplit=rs > 1,
            )
        else:
            if k0:  # (the stock matmul has no row offset: the zero head after all)
                oz = ttnn.concat(
                    [self._zero_head_as(oa.dtype), oa], dim=-1, memory_config=DRAM, sub_core_grids=sub_cores()
                )
                dealloc(oa)
                oa = oz
            y = mm.matmul(
                oa,
                self.wo_a,
                site="attn.wo_a",
                dtype=ydt,
                compute_kernel_config=self.ckc,
                memory_config=DRAM,
                out=out,
            )
        dealloc(oa)
        # [1, G/TP, S/SP, rank] -> [1, 1, S/SP, G/TP * rank] (the chip's K range of wo_b, group-major)
        if self.glue:
            # ATTN_GLUE=on: nlp_concat_heads (a data move) in place of G/TP slices + concat, on the bf16 cast
            yb = gemm_input(y)
            if yb is not y:
                dealloc(y)
            yq = ttnn.bringup.nlp_concat_heads(yb, memory_config=DRAM, max_grid=max_grid())
            dealloc(yb)
        else:
            parts = [
                ttnn.slice(
                    y, [0, k, 0, 0], [1, k + 1, rows, self.rank], memory_config=DRAM, sub_core_grids=sub_cores(y)
                )
                for k in range(self.g_l)
            ]
            dealloc(y)
            yt = (
                ttnn.concat(parts, dim=-1, memory_config=DRAM, sub_core_grids=sub_cores(parts))
                if len(parts) > 1
                else parts[0]
            )
            if len(parts) > 1:
                for t in parts:
                    dealloc(t)
            yq = gemm_input(yt)
            if yq is not yt:
                dealloc(yt)
        if self.sp32:
            # ATTN_SP32_PROJ=on (P.9): the whole sum over K here: wo_b writes the GPU code's bf16 output of the chip's
            # rows [1, 1, S/(SP TP), H]; ONE all_to_all over TP (split H, concat rows) -> [1, 1, S/SP, H/TP]
            # LEAN_PY=on (P.66, OWN_ROWS): the attention output into one load-time buffer for every layer (read by this
            # layer's attn_residual only, which the next layer's wo_b is queued after; the block's free skips it)
            zo = (
                host_alloc.mm_out(self.mesh, "attn.wo_b_out", yq, self.wo_b, act_dtype())
                if self.keep_rows and lean.ON[0]
                else None
            )
            z = mm.linear(
                yq,
                self.wo_b,
                site="attn.wo_b",
                dtype=act_dtype(),
                compute_kernel_config=self.ckc,
                memory_config=DRAM,
                out=zo,
            )
            dealloc(yq)
            if self.keep_rows:  # OWN_ROWS=on (P.23): the residual rests on these rows
                return z
            out = self._reshard(z, in_dim=2, out_dim=3)  # concat rows (in_dim), split H (out_dim)
            if out is not z:
                dealloc(z)
            return out
        # CCL_IMPL=fabric_bf16 (P.6): the partial written in bf16 for the bf16 reduce-scatter (tt/ccl.py:partial_dtype)
        zdt = ccl.partial_dtype(self.mesh) if self.o_sum == "gather_add" else ttnn.float32
        z = mm.linear(yq, self.wo_b, site="attn.wo_b", dtype=zdt, compute_kernel_config=self.ckc, memory_config=DRAM)
        dealloc(yq)
        if self.geo.tp == 1:
            return z
        if self.keep_rows:  # pone Ph3 (DENSE_SRC=rel7) on an own-rows model (OWN_ROWS): the partials summed over TP by
            # row blocks -> the chip's own rows [1, 1, S/(SP TP), H] (mesh column c: rows [c S/(SP TP), ..) of its SP
            # block, cols_to_rows' split), in the residual's dtype
            out = ccl.sum_rows(self.mesh, z)
            if out is None:  # (the fork does not fit: the TP sum, then the chip's row block)
                full = ccl.tp_sum(self.mesh, z)
                out = ttnn.mesh_partition(full, dim=2, cluster_axis=TP_AXIS, memory_config=DRAM)
                dealloc(full)
            dealloc(z)
            if out.dtype != act_dtype():
                oc = ttnn.typecast(out, act_dtype(), memory_config=DRAM, sub_core_grids=sub_cores_tiled(out))
                dealloc(out)
                out = oc
            return out
        if self.o_sum == "reduce_scatter":
            out = ttnn.reduce_scatter(z, dim=3, cluster_axis=TP_AXIS, memory_config=DRAM)
        else:
            # ATTN_GLUE=on: the bf16 reduce-scatter's result as is (tt/residual.py casts only where it needs fp32)
            out = sum_cols(self.mesh, z, fp32=not self.glue)
        dealloc(z)
        return out

    def chunk_of(self, rows: int) -> int:
        """The chunk's token count from the rows of q_resid a chip holds: S/SP (row-split, TP-replicated) or the
        chip's own S/(SP TP) (ATTN_SP32=on, P.10)."""
        g = self.geo
        return rows * g.sp * (g.tp if rows == g.q_rows else 1)

    def __call__(self, q_resid, kv, start: int, end: int | None, cache: TtWindowCache) -> ttnn.Tensor:
        g = self.geo
        s = self.chunk_of(q_resid.shape[-2])
        assert s == g.chunk, f"chunk of {s} rows; the window tables were built for {g.chunk}"
        end = start + s if end is None else int(end)
        cos, sin = self._rope_rows(start, s)
        cls = cache.carry_class(start)  # (DECODER_SKIP=exact, P.30: 0 when the carry rows were skipped)
        index = self.tables.index[cls]
        if self.region is not None:  # WINDOW_KV_FORMAT=bfp8_tiles (P.18): the chip's own region, ROW_BFP8 (bf16_tiles,
            # P.26: bf16 rows)
            self._window_region(kv, start, end, cache)
            table, index = self.region, self.tables.region_index[cls]
        elif self.win8:  # WINDOW_KV_FORMAT=bfp8_blocks: the window blocks, read as kv_format ROW_BFP8
            if self._packs(start):  # CKV_PACK_BEFORE_GATHER=on (P.11)
                self._window_packed(kv, start, end, cache)
            else:
                carry, kv_rm = self._window_rows(kv, start, end, cache, blocks=True)
                self._release_window(carry, kv_rm, cache, start, end)
            table = self.tables.window_blocks()
        else:
            table = self._table(kv, start, end, cache)
        q_rm = self._q(q_resid, cos, sin)
        o = self._sdpa(q_rm, table, index)
        dealloc(q_rm)
        if not self.win8 and table is not self.region:
            dealloc(table)
        out = self._out(o, cos, sin)
        dealloc(o)
        self.rope.free(cos, sin)  # INDEXER_GLUE=on: the chunk's memoized rows stay
        return out


def attention_weights(ck, layer: int) -> dict:
    p = f"layers.{layer}.attn."
    ext = weight_source.dense(layer)  # pone Ph3 (DENSE_SRC=rel7): rel7's resident shards, no checkpoint read of them
    if ext is not None:
        return {"rel7": ext, "attn_sink": ck.weight(p + "attn_sink", torch.float32)}
    return {
        "wq_b": ck.weight(p + "wq_b.weight", torch.float32),
        "wo_a": ck.weight(p + "wo_a.weight", torch.float32),
        "wo_b": ck.weight(p + "wo_b.weight", torch.float32),
        "attn_sink": ck.weight(p + "attn_sink", torch.float32),
    }


def build_attention(mesh, ck, cfg, layer: int, max_seq: int, chunk: int, rope=None, tables=None):
    """The window attention of a ratio-0 layer (its own rope table and window tables unless shared ones are given)."""
    from .kv import rope_freqs

    assert not cfg.ratio(layer), f"layer {layer} has compress ratio {cfg.ratio(layer)}: not a window-only layer"
    rope = rope or RopeTable(mesh, rope_freqs(cfg, layer), max_seq)
    tables = tables or WindowTables(mesh, chunk)
    return TtWindowAttention(mesh, cfg, attention_weights(ck, layer), rope, tables)
