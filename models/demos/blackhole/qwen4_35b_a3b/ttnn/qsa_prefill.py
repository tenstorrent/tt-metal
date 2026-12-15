# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA PREFILL core for ONE chip of the TP2 x DP2 layout (B2-QSA, prefill build step 1, component C2), STOCK ttnn ops only.

Chip = (pair p, kv head h): the user's 8 q heads (head_dim 256, partial RoPE 64, sigmoid gate), ONE kv head, the 4-head indexer. ``QsaPrefill`` shares
the decode chain's state tensors (``QsaChipStock.kv / idx / ring``, the zero-centred gammas) and writes them DIRECTLY in the decode layout:
  * ``kv``   [1,U,ctx,512] bf16 RM, row u*ctx + p = [V | K roped] of position p of user slot u           (``ttnn.experimental.slice_write``)
  * ``idx``  [U,1,block_rows,128] bf16 TILE, row b of slot u = pooled -> zero-centred rms_norm -> RoPE(4b) index key of the COMPLETE block b
  * ``ring`` [1,U,32,128] bf16 TILE, tile row s of slot u = the raw index key of the latest position < T with position % 4 == s
With ``QWEN4_PAGED_IDX`` (``chain.pidx``) ``idx`` is the paged pool ``[pages,1,32,128]`` addressed by the KV page id instead: the chunk blocks go in through ``paged_fill_cache`` and the score reads a dense
staging slab gathered from the lane's pages (``QsaPrefill._write_blocks_paged`` / ``_idx_stage``); flag off none of that code runs.
(``update_padded_kv_cache`` on the flat views for the two TILE caches: 32-row aligned starts, so the unaligned head of a chunk is re-written from
the cache itself.)  The chunk (positions ``p0 .. p0 + T - 1``) may start anywhere: the previous chunk's state IS this chunk's initial state (K/V rows,
compressed blocks, the ring that carries the raw keys of the open block).

Attention regimes (``qsa_selected_token_mask`` / the decode chain): query position p sees ``(p + 1) // 4`` complete blocks; while that is <= 512 (budget
2048 / ratio 4), i.e. p + 1 <= 2051, every visible token is selected -> plain causal SDPA; no index query / score / top-k is needed (the index KEYS are
still written). ``forward`` raises beyond ``DENSE_CTX`` = 2051 unless ``sparse`` is enabled (``forward_sparse``, see its docstring).
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_ids, kv_pool
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows as kqr
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices, paged_idx
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_rows as rw
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import DTYPES, dm
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import DRAM, TILE, _rope, _u32, sparse_kv_format

L1_LAST: list = [None]  # D-631 diagnostic: (tag, allocated B/bank, largest free block) at the latest pre-indexer probe
_L1_MIN: list = [None]
_L1_DUMPS: list = [0]


def _l1_probe(mesh, tag: str) -> None:
    """D-631: the indexer's static CBs end at 174016 and any L1 buffer at the region bottom kills the engine.  Record the L1 allocator state before the call; an allocation above the lowest one
    seen (the persistent decode L1) is logged and, twice per process, dumped (QWEN4_L1_DUMP_DIR) so the live buffer is named while it is still alive.
    """
    try:
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        a, big = v.total_bytes_allocated_per_bank, v.largest_contiguous_bytes_free_per_bank
        L1_LAST[0] = (tag, a, big)
        if _L1_MIN[0] is None or a < _L1_MIN[0]:
            _L1_MIN[0] = a
        if a > _L1_MIN[0]:
            print(
                f"[qwen4] L1 ANOMALY before indexer {tag}: allocated {a} B/bank (base {_L1_MIN[0]}), largest free block {big}",
                flush=True,
            )
            if _L1_DUMPS[0] < 2:
                _L1_DUMPS[0] += 1
                ttnn.dump_device_memory_state(
                    mesh, f"{os.environ.get('QWEN4_L1_DUMP_DIR', '/tmp')}/l1pre_{int(time.time())}_{_L1_DUMPS[0]}_"
                )
    except Exception as e:  # diagnostic only
        print(f"[qwen4] L1 probe failed: {e}", flush=True)


DENSE_CTX = 2051  # last context length whose selection is "everything"
MASK_NEG = -1.0e9
BIG = float(2**30)  # exactly representable in bf16
BLK_COLS = 4096  # block-mask width: valid block ids < 4096 (ctx <= 16384); the sentinel 0xFFFFFFFF & 4095 lands on the unused column 4095
W2_MAX_TP = 4096  # kv_quant_rows_plan.MAX_TP: rows per W2 call
ROWS_ENV = "QWEN4_PF_QSA_ROWS"  # P4: 1 = the sparse regime attends through ``sparse_sdpa`` index ROWS (ttnn/qsa_rows.py) instead of the composite mask (default 0 = the shipped composite)
ROWS_SUB_ENV = "QWEN4_PF_ROWS_SUB"  # rows per score / top-k / sparse_sdpa call of the rows path (multiple of 32; default qsa_rows.choose_sub_rows)


def rows_enabled() -> bool:
    return os.environ.get(ROWS_ENV, "0") == "1"


def engine_sdpa_chunk() -> int:
    """The SDPA chunk of the engine's QSA layers (``QWEN4_PF_SDPA_CHUNK``, 64 at the shipped launch): the one source of ``sp4_dev`` and of the admission replay (``chunk_violation``), so both plan the same padded chunk."""
    return int(os.environ.get("QWEN4_PF_SDPA_CHUNK", "256"))


def rows_kwargs(keep_prep: bool) -> dict:
    """``QsaPrefill`` kwargs of the P4 rows path from the environment ({} = off, the shipped composite): ``QWEN4_PF_QSA_ROWS=1`` [+ ``QWEN4_PF_ROWS_SUB``].  The rows tables are request-bound (the lane's pages): they are freed
    with every chunk, so ``QWEN4_SP4_KEEP_PREP=1`` (tables kept across requests) is refused."""
    if not rows_enabled():
        return {}
    if keep_prep:
        raise ValueError(
            f"{ROWS_ENV}=1 with QWEN4_SP4_KEEP_PREP=1: the rows tables are request-bound and cannot be kept across requests"
        )
    sub = int(os.environ.get(ROWS_SUB_ENV, "0") or 0)
    if sub and (sub % TILE or sub < TILE):
        raise ValueError(f"{ROWS_SUB_ENV}={sub} must be a multiple of {TILE}")
    return {"rows": True, **({"sub_rows": sub} if sub else {})}


def rows_sub_rows(tp: int, block_rows: int, sub: int | None = None) -> int:
    """Rows per score / top-k / sparse_sdpa call of the rows path: the constructor value, else ``QWEN4_PF_ROWS_SUB``, else the score-budget choice (``qsa_rows.choose_sub_rows``)."""
    return sub or int(os.environ.get(ROWS_SUB_ENV, "0") or 0) or rw.choose_sub_rows(tp, block_rows)


def _dram(x):
    """``apply_partial_rope_prefill`` leaves its result in L1 up to S = 2048; the 256-row SDPA chunks need that L1 for their circular buffers."""
    if x.memory_config().buffer_type == ttnn.BufferType.DRAM:
        return x
    y = ttnn.to_memory_config(x, DRAM)
    ttnn.deallocate(x)
    return y


def plan_pieces(cache_rows: int, rows: int) -> list[tuple[int, int]]:
    """(offset, size) pieces of a ``rows``-row slab (multiple of 32) for ``update_padded_kv_cache``, which requires the written chunk to divide the
    cache rows: the fewest power-of-two (x 32 rows) pieces that divide ``cache_rows``, largest first."""
    sizes = [TILE << k for k in range(12) if cache_rows % (TILE << k) == 0][::-1]
    out, off = [], 0
    while off < rows:
        size = next(z for z in sizes if z <= rows - off)
        out.append((off, size))
        off += size
    return out


def blend_rows(new, old, mask):
    """``new * own + old * keep`` with the per-device 0/1 row constants ``mask = (own, keep)`` ([1,1,1,D] TILE, own = 1 - keep): a device whose ``own`` is 0
    gets ``old`` back bit for bit (x * 1 + y * 0 is exact for finite x, y), the others get ``new``."""
    own, keep = mask
    a = ttnn.multiply(new, own, memory_config=DRAM)
    b = ttnn.multiply(old, keep, memory_config=DRAM)
    out = ttnn.add(a, b, memory_config=DRAM)
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    return out


def update_rows(cache, slab, start: int, mask=None):
    """``update_padded_kv_cache`` of a TILE ``slab`` [1,1,R,D] (R % 32 == 0) at row ``start`` (32-aligned) of the flat cache [1,1,N,D].  ``mask`` (``own, keep``
    row constants, see ``blend_rows``): devices with own = 0 write back the rows they already hold (the QSA pool of a lane lives on ONE pair of a 1x4 mesh).
    """
    r = slab.shape[2]
    if mask is not None:
        old = ttnn.slice(cache, (0, 0, start, 0), (1, 1, start + r, slab.shape[3]), memory_config=DRAM)
        slab = blend_rows(slab, old, mask)
        ttnn.deallocate(old)
    for off, size in plan_pieces(cache.shape[2], r):
        piece = (
            slab
            if (off == 0 and size == r)
            else ttnn.slice(slab, (0, 0, off, 0), (1, 1, off + size, slab.shape[3]), memory_config=DRAM)
        )
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(cache, piece, 0, 0, 1, start + off, 0)
        if piece is not slab:
            ttnn.deallocate(piece)


def ring_sources(n: int, ratio: int = 4) -> list[tuple[str, int]]:
    """Where ring slot s takes its raw key from after a chunk: rows of R = [open-block head | chunk rows] are positions 4 * (p0 // 4) + i (n = len(R));
    slot s = the latest row i < n with i % 4 == s, or (n < 4, s >= n) the previous ring row s."""
    out = []
    for slot in range(ratio):
        if n >= ratio:
            out.append(("r", n - ratio + ((slot - n) % ratio)))
        elif slot < n:
            out.append(("r", slot))
        else:
            out.append(("old", slot))
    return out


def sparse_mask_inputs(p0: int, tp: int, lk: int, ratio: int = 4):
    """Host side of the sparse additive mask for queries p0 .. p0 + tp - 1 over lk key tokens: ``cb`` [tp] = complete blocks visible to each query (block cb
    holds its tail tokens and is always selected), ``cmb`` [tp, lk] = -BIG where the key is visible, -2 BIG where it is in the future. The device adds
    BIG at every selected block (expanded to its tokens): selected & visible -> 0, anything else <= -BIG."""
    pq = p0 + torch.arange(tp)
    kj = torch.arange(lk).reshape(1, -1)
    return (pq + 1) // ratio, torch.where(kj <= pq.reshape(-1, 1), -BIG, -2 * BIG)


def _ceil(x: int, m: int) -> int:
    return -(-x // m) * m


def sparse_kvl(p0: int, t: int, ratio: int = 4) -> int:
    """Compressed rows the sparse chunk's ``indexer_score_dsa`` / ``topk_large_indices`` run over: the complete blocks through the chunk's last token, rounded to a tile, but at least one row past
    the tile-aligned ``chunk_start`` (D-348: the op refuses ``chunk_start >= kv_len * ratio``, which a chunk of < 4 tokens at p0 % 128 == 0 hit: it finishes no block, n = 4097 .. 4099).  The extra rows are
    causal -inf columns for every real query row (key j is visible iff j < (position + 1) // ratio), so the selection of the real rows is unchanged.
    """
    return _ceil(max((p0 + t) // ratio, (p0 - p0 % TILE) // ratio + 1), TILE)


def chunk_violation(
    p0: int,
    t: int,
    ctx: int,
    ratio: int = 4,
    topk: int = 512,
    rows: bool | None = None,
    sdpa_chunk: int | None = None,
    *,
    page_aligned: bool | None = None,
) -> str | None:
    """Host replay of every device-op precondition a QSA prefill chunk (positions p0 .. p0 + t - 1, pool of ``ctx`` rows) can break, as the C++ validations state them (None = the chunk is fine):
    ``prepare`` (pool bound, block-mask width, >= topk compressed rows) and, in the sparse regime, ``indexer_score_dsa`` (chunk_start tile-aligned, chunk_start < T * ratio, 0 < kv_len <= T, kv_len tile-aligned,
    chunk_start < kv_len * ratio: indexer_score_device_operation.cpp ``validate_chunk_start`` / ``validate_runtime_values``) and ``topk_large_indices`` (k % 16 == 0, 0 < valid_length <= row width).
    A violation is a TT_FATAL on the device (the whole EngineCore dies), so the server asks this before it touches a lane (``adapter.prefill_admissible``).
    ``rows`` (P4, None = ``QWEN4_PF_QSA_ROWS``): the rows path has no block mask, so no 12-bit block-id bound; it needs a 32-aligned chunk start (``qsa_rows.rows_violation``); ``sdpa_chunk`` None = the engine's (``engine_sdpa_chunk``).
    ``page_aligned`` (IDX, ``QWEN4_PAGED_IDX``; None = ``paged_idx.enabled()``): the paged index writes whole 128-token pages (``paged_fill_cache``), so a chunk must start on a page boundary.
    """
    if p0 + t > ctx - 1:
        return f"chunk positions {p0}..{p0 + t - 1} exceed the pool (ctx {ctx})"
    if (paged_idx.enabled() if page_aligned is None else page_aligned) and p0 % paged_idx.PAGE:
        return f"paged index: chunk start {p0} is not a multiple of {paged_idx.PAGE} (one index page = 32 compressed blocks)"
    if p0 + t <= DENSE_CTX:
        if p0 > 0 and os.environ.get("QWEN4_KV_FMT", "bf16") == "e4m3":
            # D-633: the dense regime attends over the lane's history through ``_read_history`` (``ttnn.embedding`` over a bf16 pool); the e4m3 pool has no reader (R1 kv_gather_rows is not built) and the chunk raises
            # NotImplementedError, which kills the engine (the tip record's first AgentX run: a 739-token prompt resumed at 640)
            return (
                f"dense chunk at p0 {p0} (+{t}) must read its history from the fp8_e4m3 pool: no reader is built (R1)"
            )
        return None  # dense regime: no indexer / topk
    block_rows = ctx // ratio + TILE  # T of the index cache (QsaShape.block_rows)
    if rows_enabled() if rows is None else rows:
        why = rw.rows_violation(p0, t, ctx)
        if why:
            return why
        if topk % 16 or topk > block_rows:
            return f"topk_large_indices k {topk}: multiple of 16 and <= the row width {block_rows} required"
        sdpa_chunk = engine_sdpa_chunk() if sdpa_chunk is None else sdpa_chunk
        tp = _ceil(t, sdpa_chunk) if t > sdpa_chunk else _ceil(t, TILE)
        sub = rows_sub_rows(tp, block_rows)
        if sub % TILE or sub < TILE:
            return f"rows path: sub-block rows {sub} must be a multiple of {TILE}"
        return rw.plan_violation(
            p0, tp, sub, ctx
        )  # every sparse sub-block starts at position >= 2048 (>= 512 complete blocks); the rest is the padded chunk against the pool end
    if block_rows >= BLK_COLS:
        return f"sparse regime: {block_rows} compressed rows do not fit the {BLK_COLS}-column block mask"
    kvl, start = sparse_kvl(p0, t, ratio), p0 - p0 % TILE
    if topk % 16 or topk > block_rows:
        return f"topk_large_indices k {topk}: multiple of 16 and <= the row width {block_rows} required"
    if kvl < topk:
        return f"sparse regime needs >= {topk} compressed rows, got {kvl}"
    if not 0 < kvl <= block_rows or kvl % TILE:
        return f"indexer_score kv_len {kvl} must be a tile multiple in (0, T={block_rows}]"
    if start >= block_rows * ratio:
        return f"indexer_score chunk_start {start} at or past the query capacity {block_rows * ratio}"
    if start >= kvl * ratio:
        return f"indexer_score chunk_start {start} at or past kv_len {kvl} * ratio {ratio}: nothing would be scored"
    return None


class PrepStore:
    """The position-only tables of the sparse prefill (``QsaPrefill.prepare``) and the per-``lk`` expander matrices.  They depend on (p0, t) and the pool shape only, never on the layer:
    the 10 QSA layers of one device view share ONE store (built once per chunk instead of 10 times) and ``Sp4Ops.end_chunk`` frees it when the chunk is done (P0, D-441).  A
    ``QsaPrefill`` built without a store owns a private one (tests / benches: the old behaviour)."""

    def __init__(self):
        self.prep: dict = {}
        self.expm: dict = {}
        self.rows: dict = (
            {}
        )  # P4: per-chunk tables of the rows path, keyed (p0, t, user, id(row map)): they depend on the REQUEST's pages, so they never outlive the chunk (KEEP_PREP is refused with rows)
        self.rows_builds = self.rows_hits = 0
        self.sig = self.cos = self.sin = None
        self.builds = (
            self.hits
        ) = 0  # prepare() misses / hits since the last reset (``Sp4Ops.end_chunk`` logs and resets them: one build + (layers - 1) hits per chunk = shared)

    def claim(self, sig, cos, sin):
        """Layers may only share tables they would build identically: the first layer fixes (sig, cos, sin), later ones must match (a wrong shared table is silent corruption, so it is a hard error)."""
        if self.sig is None:
            self.sig, self.cos, self.sin = sig, cos, sin
        elif (
            sig != self.sig
            or not (cos is self.cos or torch.equal(cos, self.cos))
            or not (sin is self.sin or torch.equal(sin, self.sin))
        ):
            raise ValueError(
                f"QsaPrefill layers sharing one PrepStore differ: {sig} vs {self.sig} (or their RoPE tables)"
            )


def sparse_table_bytes(p0: int, t: int, *, ctx: int, sdpa_chunk: int = 256, ratio: int = 4, topk: int = 512,
                       blk_cols: int = BLK_COLS, expand: str = "matmul", seen_lk=()) -> dict:  # fmt: skip
    """Bytes per chip of the device tables ``prepare`` (+ ``_expander``) keeps for the chunk (p0, t) in the SPARSE regime (p0 + t > DENSE_CTX), by name; the replicated mesh tensors are
    counted once per chip.  ``seen_lk``: expander widths already resident (the expander is keyed by lk, built on first use; ``expand='repeat'`` has none).  Mirrors ``prepare``: tile-padded
    bf16 (2 B) cmb [tp, lk], cos/sin rows and gate_w [sq, 4 -> 32], row-major zeros [tp, blk_cols] and src [tp, topk + 1], u32 cbcol [tp, 1], the 0/1 expander [lk/ratio, lk] bf16 (logical sizes, no DRAM page alignment: < 1 % more).
    """
    tp = _ceil(t, sdpa_chunk) if t > sdpa_chunk else _ceil(t, TILE)
    lk = min(_ceil(p0 + t, sdpa_chunk), ctx)
    rope = 64
    sq = _ceil(p0 % TILE + tp, TILE)
    nbp = _ceil(max((p0 % ratio + t) // ratio, 1), TILE)
    out = {
        "cmb": tp * _ceil(lk, TILE) * 2,
        "zeros": tp * blk_cols * 2,
        "src": tp * (topk + 1) * 2,
        "cbcol": tp * 4,
        "rope": 2 * tp * rope * 2 + 2 * sq * rope * 2 + 2 * nbp * rope * 2,
        "gate_w": sq * TILE * 2,
    }
    if expand == "matmul" and lk not in seen_lk:
        out["expander"] = _ceil(lk // ratio, TILE) * _ceil(lk, TILE) * 2
    return out


class QsaPrefill:
    rows, sub_rows = False, None  # P4 class defaults (the instance values are set by ``__init__``)

    def __init__(
        self,
        dev,
        chain,
        w,
        cos_tab: torch.Tensor,
        sin_tab: torch.Tensor,
        *,
        wdtype="bf8",
        sdpa_fid="HiFi2",
        sdpa_approx=True,
        sdpa_chunk=256,
        mask_chunks=(256, 128),
        write="slice_write",
        sparse=True,
        idx_pc=None,
        mm_fp32=True,
        mm_cfg="auto",
        expand="matmul",
        glue="nlp",
        store: PrepStore | None = None,
        rows: bool = False,
        sub_rows: int | None = None,
    ):
        """``chain`` = the QsaChipStock whose pool this prefill fills; ``w`` = the chip's QsaWeights shard (same host weights the chain was built from);
        cos_tab / sin_tab [positions, rope] bf16 (the chain's StepInputs tables)."""
        self.dev, self.chain, self.s = dev, chain, chain.s
        self.cos, self.sin = cos_tab, sin_tab
        self.eps = chain.eps
        s = self.s
        # pool row width: 512 = [V | K]; the K-split chain (QWEN4_QSA_KSPLIT, F-QSA a) keeps [V | ones(32) | K] = 544 (bf16; 576 in the fp8_e4m3 pool: + 32 pad): the prefill writes the ones block too.
        # Every width / offset is the chain's ``KvLayout`` (P2): K is at ``layout.k_col``, NOT at ``kv_cols - head_dim`` (320 at 576: K[32:256] + the pad), the ones block is ``layout.ones_cols`` (NOT ``kv_cols - 2 hd``: 64 at 576).
        self.layout = chain.layout
        kv_pool.check_ready(self.layout, "prefill")
        self.kv_cols = chain.kv_cols
        self.ones_cols = self.layout.ones_cols
        self.write = write
        d = w.dims
        self.dims = d
        self.glue = glue
        qd_ = d.query_heads * d.head_dim
        if (
            glue == "nlp"
        ):  # columns [q heads | k | v | gate | index_q | raw index key]: nlp_create_qkv_heads reads the first 2560 as a fused qkv
            qg = w.qg.T.reshape(-1, d.query_heads, 2 * d.head_dim)
            wm = torch.cat(
                [
                    qg[:, :, : d.head_dim].reshape(-1, qd_),
                    w.k.T,
                    w.v.T,
                    qg[:, :, d.head_dim :].reshape(-1, qd_),
                    w.index_qk.T,
                ],
                dim=1,
            )
        else:
            wm = torch.cat([w.index_qk.T, w.qg.T, w.k.T, w.v.T], dim=1)  # [2048, 640 + 4096 + 256 + 256]
        assert wm.shape[1] == s.proj_width
        mk = lambda t: ttnn.from_torch(
            t.reshape(1, 1, *t.shape).bfloat16(),
            dtype=DTYPES[wdtype],
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=DRAM,
        )
        self.w_proj, self.w_out = mk(wm.float()), mk(w.out.T.float())
        fid = {"bf8": "HiFi2", "bf16": "HiFi4", "bf4": "LoFi"}.get(wdtype, "HiFi2")
        self.ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, fid),
            math_approx_mode=False,
            fp32_dest_acc_en=mm_fp32,
            packer_l1_acc=False,
        )
        # projection / out-proj matmuls: "auto" = ttnn.linear default program config (any M); "prefill" = decode_matmul.prefill_matmul_program_config on <= 2048-row
        # slices of the chunk (that 2D config does not fit L1 at M >= 4096 for N >= 3136)
        self.mm_cfg, self.mm_rows, self._mm_pc = mm_cfg, 2048, {}
        # block -> token expansion of the selection mask: "repeat" = repeat_interleave on the row-major mask, "matmul" = bf16 matmul by a constant 0/1 matrix
        self._store = (
            store if store is not None else PrepStore()
        )  # shared by the layers of a device view (P0) or private
        self.expand, self._expm = expand, self._store.expm
        self.ckc_norm = chain.ckc
        self.ckc_exp = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.ckc_sdpa = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, sdpa_fid),
            math_approx_mode=sdpa_approx,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        self.sdpa_chunk = sdpa_chunk
        self.sparse = sparse  # True: contexts beyond DENSE_CTX run the top-512-block selection (indexer_score_dsa + topk + scatter mask)
        # P4: True = the sparse regime attends through sparse_sdpa index ROWS (no [tp, lk] composite tables, no 12-bit block ids, no history read-back); ``sub_rows`` = rows per score / top-k / sdpa call (None: qsa_rows.choose_sub_rows)
        if sub_rows is not None and (sub_rows % TILE or sub_rows < TILE):
            raise ValueError(f"sub_rows {sub_rows} must be a multiple of {TILE}")
        self.rows, self.sub_rows = bool(rows) and bool(sparse), sub_rows
        if self.layout.fmt == "e4m3" and sparse and not self.rows:
            raise ValueError(
                f"the fp8_e4m3 pool's sparse prefill reads the pool through ``sparse_sdpa`` rows: set {ROWS_ENV}=1"
            )
        self._store.claim(self._sig(), cos_tab, sin_tab)
        self.idx_kw = (
            {}
            if idx_pc is None
            else dict(
                program_config=ttnn.IndexerScoreProgramConfig(
                    q_chunk_size=idx_pc[0], k_chunk_size=idx_pc[1], head_group_size=idx_pc[2]
                )
            )
        )
        self.ckc_idx = chain.ckc_idx
        self.rowmaps = None  # None | [``kv_rows.PagedRows`` per DP pair] of a paged pool
        # IDX: ``self.pidx`` (a read-only property below, ``getattr(chain, 'pidx')``): the ``paged_idx.PagedIdx`` of the decode chain, None = the static index slab
        self.rm = None  # ``kv_rows.PagedRows`` of the OWNER pair for this request (``Sp4Ops.mixer`` sets it around ``forward``): the pool is paged (flat [1,1,rows,kv_cols]); None = the static slab [1,U,ctx,kv_cols]
        self.write_mask = None  # None (default: every device writes) | {row width: (own, keep)} per-device 0/1 [1,1,1,width] TILE rows: pool writes of devices with own = 0 are no-ops
        self.own_flags = None  # None | one 0/1 flag per mesh device (``Sp4Ops.mixer`` sets it with ``rm``): the fp8_e4m3 pool's W2 writer routes a non-owner device's rows to the scratch page through its ids
        self.op_times = None  # dict -> block_mask per-op us (bench only)
        self.tap: tuple = ()  # names copied to host (self.dbg) before they are freed: "smask" (sparse additive mask)
        self.dbg: dict = {}
        self.mask_chunks = (
            mask_chunks  # (q, k) chunk of the masked (chunk > 0) SDPA: the mask CBs do not fit L1 at 256 / 256
        )
        self.grid = dev.compute_with_storage_grid_size()
        self.ring_flat = ttnn.experimental.view(
            chain.ring, (1, 1, int(chain.ring.shape[1]) * TILE, s.idx_dim)
        )  # K2 (ring_pos): 16 snapshot groups of ``users`` tile sets; otherwise users
        self._prep: dict = self._store.prep
        self.t: dict = {}

    def _sig(self) -> tuple:
        """Everything ``prepare`` reads besides (p0, t, vision) and the RoPE rows: layers may share a ``PrepStore`` only if this is equal (``dev`` included: tables are device tensors of one mesh)."""
        s = self.s
        return (
            s.ctx,
            s.ratio,
            s.topk,
            s.block_rows,
            s.idx_heads,
            s.idx_dim,
            self.sdpa_chunk,
            self.expand,
            self.sparse,
            self.rows,
            self.sub_rows,
            id(self.dev),
        )

    # ------------------------------------------------------------------ host-built per-chunk constants
    def _pad_rows(self, t: int) -> int:
        """Rows of the padded chunk: the SDPA chunk multiple once T reaches it, else the next tile."""
        return _ceil(t, self.sdpa_chunk) if t > self.sdpa_chunk else _ceil(t, TILE)

    def prepare(self, p0: int, t: int, sparse_blocks: bool = False, vision=None):
        """Host tensors of one chunk (positions p0..p0+t-1), uploaded once and cached by (p0, t).  ``vision`` (``vision.VisionPrompt``, an image request): the RoPE rows are the 3-D rows of the prompt
        tokens (``vision.rope_rows``: image tokens by (t, h, w), text after an image at index - S), cached per request under ``(p0, t, id(vision))`` and freed with it (``free_prepared(vision_only=True)``).
        """
        key = (p0, t) if vision is None else (p0, t, id(vision))
        if key in self._prep:
            self._store.hits += 1
            return self._prep[key]
        self._store.builds += 1
        s = self.s
        tp = self._pad_rows(t)
        if p0 + t > s.ctx - 1:
            raise ValueError(f"chunk positions {p0}..{p0 + t - 1} exceed the pool (ctx {s.ctx}, row ctx-1 stays zero)")
        pos = torch.arange(p0, p0 + tp).clamp(max=len(self.cos) - 1)
        bf = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=DRAM)

        def up(x):
            return ttnn.from_torch(x.bfloat16(), **bf)

        rows = (
            (lambda idx: (self.cos[idx], self.sin[idx])) if vision is None else self._vision_rows(vision)
        )  # (cos, sin) rows of prompt token indices
        c, sn = rows(pos)
        prep = dict(
            tp=tp,
            cos=up(c.reshape(1, 1, tp, -1)),
            sin=up(sn.reshape(1, 1, tp, -1)),
        )
        m = p0 % s.ratio
        n = m + t  # raw index-key rows from the chunk's first open block start
        nb = n // s.ratio  # complete blocks that this chunk finishes (incl. the one it continues)
        b0 = p0 // s.ratio
        nbp = _ceil(max(nb, 1), TILE)
        starts = (b0 + torch.arange(nbp)) * s.ratio
        starts = starts.clamp(max=len(self.cos) - 1)
        c, sn = rows(starts)
        prep.update(
            m=m,
            n=n,
            nb=nb,
            b0=b0,
            nbp=nbp,
            cosb=up(c.reshape(1, 1, nbp, -1)),
            sinb=up(sn.reshape(1, 1, nbp, -1)),
        )
        sparse_mode = self.sparse and p0 + t > DENSE_CTX
        if (
            sparse_mode and self.rows
        ):  # P4: no composite tables at all; the index rows are built per sub-block from the top-k ids (``_rows_tables`` holds the request's tail / dense tables)
            why = rw.rows_violation(
                p0, t, s.ctx, int(self.chain.kv_flat.shape[-2])
            )  # the flat pool [1, 1, rows, kv_cols]: its page ids must be f32-exact
            if why:
                raise ValueError(why)
            prep["rows"] = True
            sparse_mode = False
        if (
            p0 > 0 and not sparse_mode and not prep.get("rows")
        ):  # rectangular mask over the history keys (causal: key j visible to query i iff j <= p0 + i)
            lk = self.kv_rows(p0, t)
            qi = torch.arange(tp).reshape(-1, 1) + p0
            kj = torch.arange(lk).reshape(1, -1)
            mask = torch.where(kj <= qi, 0.0, MASK_NEG)
            prep.update(lk=lk, mask=up(mask.reshape(1, 1, tp, lk)))
        if sparse_mode:
            lk = self.kv_rows(p0, t)
            cb, cmb = sparse_mask_inputs(p0, tp, lk, s.ratio)  # the padded query rows continue the sequence
            if s.block_rows >= BLK_COLS:
                raise ValueError(
                    f"sparse regime: {s.block_rows} compressed rows do not fit the {BLK_COLS}-column block mask"
                )
            kvl = sparse_kvl(p0, t, s.ratio)
            if kvl < s.topk:
                raise ValueError(f"sparse regime needs >= {s.topk} compressed rows, got {kvl}")
            rm = dict(dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=DRAM)
            # indexer_score_dsa wants a tile-aligned chunk_start: the index queries start at p0 rounded down to 32, the r0 leading rows are zero padding
            r0 = p0 % TILE
            sq = _ceil(r0 + tp, TILE)
            pos_i = (p0 - r0 + torch.arange(sq)).clamp(max=len(self.cos) - 1)
            c, sn = rows(pos_i)
            prep.update(
                r0=r0,
                sq=sq,
                cos_i=up(c.reshape(1, 1, sq, -1)),
                sin_i=up(sn.reshape(1, 1, sq, -1)),
                lk=lk,
                kvl=kvl,
                cmb=up(cmb.reshape(1, 1, tp, lk)),
                cbcol=ttnn.from_torch(
                    cb.reshape(1, 1, tp, 1).to(torch.int64).to(torch.uint32),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.dev,
                    memory_config=DRAM,
                ),
                zeros=ttnn.from_torch(torch.zeros(1, 1, tp, BLK_COLS).bfloat16(), **rm),
                src=ttnn.from_torch(torch.full((1, 1, tp, s.topk + 1), BIG).bfloat16(), **rm),
                gate_w=up(torch.full((1, 1, sq, s.idx_heads), s.idx_dim**-0.5)),
            )
        self._prep[key] = prep
        return prep

    def _vision_rows(self, vision):
        from models.demos.blackhole.qwen4_35b_a3b import vision as vis

        return lambda idx: vis.rope_rows(self.cos, self.sin, idx, vision)

    def kv_rows(self, p0: int, t: int) -> int:
        """History rows read back for the chunk's attention: through the last chunk row, rounded to the SDPA chunk (capped at the pool slot)."""
        return min(_ceil(p0 + t, self.sdpa_chunk), self.s.ctx)

    def _check_rm(self):
        """P1 audit R2 C1: the prefill's row map and the decode chain's pool layout must agree.  A paged chain (``s.rm.paged``) with ``rm`` unset (``LayerPF`` built without ``rowmaps``) would take the static branch and
        ``slice_write`` the chunk over rows [p0, p0 + t) of the flat pool = the park / zero / draft pages, shape-valid and silent; a static chain with a paged ``rm`` would write rows no decode round reads.
        """
        if (self.rm is not None) != bool(self.s.rm.paged):
            raise RuntimeError(
                f"QsaPrefill: the prefill row map is {'set' if self.rm is not None else 'unset'} but the chain's pool is {'paged' if self.s.rm.paged else 'the static slab'} (qp.rowmaps / qp.rm wiring)"
            )

    def _write_kv(self, r, ch, user, p0, t, wd):
        """Write the ``t`` RM rows ``r`` [1,1,t,wd] of positions p0.. to the pool; returns the tensor the caller frees (the static blend replaces ``r``).
        Static slab: one ``slice_write`` at (user, p0).  Paged (``self.rm``): the owner-flag blend (when set) runs once over the whole chunk against ONE row gather of the old rows (``_gather_rows``: ids are runtime values), then one
        ``slice_write`` per 128-row page piece at the physical row (``kv_rows.PagedRows.segments``; chunks start on page boundaries, only the last piece of a prompt is partial).  A non-owner pair's chips read back the rows they
        hold and write them again.  No op's program-cache key holds a page id: the distinct programs are the piece slices (j, n) and slice_write n (both <= 128 rows) and the gather per chunk length.
        """
        self._check_rm()
        tile, rm, mc = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, DRAM
        if self.rm is None:
            if self.write_mask is not None:
                old = ttnn.slice(ch.kv, (0, user, p0, 0), (1, user + 1, p0 + t, wd), memory_config=mc)
                new_t = blend_rows(
                    ttnn.to_layout(r, tile, memory_config=mc),
                    ttnn.to_layout(old, tile, memory_config=mc),
                    self.write_mask[wd],
                )
                ttnn.deallocate(old)
                ttnn.deallocate(r)
                r = ttnn.to_layout(new_t, rm, memory_config=mc)
                ttnn.deallocate(new_t)
            ttnn.experimental.slice_write(r, ch.kv, [0, user, p0, 0], [1, user + 1, p0 + t, wd], [1, 1, 1, 1])
            return r
        if self.write_mask is not None:
            # owner-flag blend over the WHOLE chunk in logical order: the old rows come from ONE row gather (ids = the physical rows, a runtime tensor), so no op's program-cache key depends on a page id
            # (a ``ttnn.slice`` of the pool at a physical row keys the program on that row: one program + DRAM binaries per page, and persist_guard reports the repeat as a leak)
            old = self._gather_rows(ch.kv, self.rm.rows(user, p0 + np.arange(t)), wd)
            new_t = blend_rows(
                ttnn.to_layout(r, tile, memory_config=mc),
                ttnn.to_layout(old, tile, memory_config=mc),
                self.write_mask[wd],
            )
            ttnn.deallocate(old)
            ttnn.deallocate(r)
            r = ttnn.to_layout(new_t, rm, memory_config=mc)
            ttnn.deallocate(new_t)
        for j, n, row in self.rm.segments(user, p0, t):
            piece = (
                r if n == t else ttnn.slice(r, (0, 0, j, 0), (1, 1, j + n, wd), memory_config=mc)
            )  # keyed by (j, n): page-position inside the chunk, never a page id
            ttnn.experimental.slice_write(
                piece, ch.kv, [0, 0, row, 0], [1, 1, row + n, wd], [1, 1, 1, 1]
            )  # the row is a runtime arg (only the last-dim start is in the key)
            if piece is not r:
                ttnn.deallocate(piece)
        return r

    def _kv_write_w2(self, T, ch, user, p0, t, tp):
        """fp8_e4m3 pool: W2 ``kv_quant_rows`` quantizes the chunk's [V | K] bf16 rows straight into the paged pool (the kernel adds the ones block / pad of a K-split row).  Ownership is in the per-device ids
        (a non-owner device writes the scratch page): no old-row gather, no blend.  The ids are a per-chunk upload (prefill is not traced).
        """
        self._check_rm()
        if self.rm is None:
            raise NotImplementedError("the fp8_e4m3 pool is paged only: a static slab has no W2 id builder")
        mc, rm = DRAM, ttnn.ROW_MAJOR_LAYOUT
        src = ttnn.concat([T["v"], T["kr"]], dim=3, memory_config=mc)
        src_rm = ttnn.to_layout(src, rm, memory_config=mc)
        ttnn.deallocate(src)
        pd = mesh_slices.PerDevice(self.dev)
        own = self.own_flags if self.own_flags is not None else [1] * pd.n
        ids = kv_ids.write_ids(self.rm, own, user, p0, t, tp, int(ch.kv_flat.shape[-2]))
        for j in range(
            0, tp, W2_MAX_TP
        ):  # the W2 writer takes at most W2_MAX_TP rows per call: a wider chunk is written piece by piece (the same program as a 4096 chunk)
            n = min(W2_MAX_TP, tp - j)
            t_piece = min(t - j, n)
            if t_piece <= 0:  # a piece of pad only: nothing to write
                break
            pages = np.zeros((pd.n, 1, -(-n // 256), 256), dtype=np.int64)  # the tail stays row 0: a VALID id
            for d, v in enumerate(ids):
                pages[d].reshape(-1)[:n] = v[j : j + n]
            ids_t = pd.upload(
                [torch.from_numpy(pages[d]).reshape(1, 1, -1, 256) for d in range(pd.n)], ttnn.uint32, rm, mc
            )
            piece = src_rm if n == tp else ttnn.slice(src_rm, (0, 0, j, 0), (1, 1, j + n, 512), memory_config=mc)
            kqr.kv_quant_rows(piece, ids_t, ch.kv_flat, t_real=t_piece)
            ttnn.deallocate(ids_t)
            if piece is not src_rm:
                ttnn.deallocate(piece)
        ttnn.deallocate(src_rm)

    def _gather_rows(self, pool, rows, wd):
        """[1,1,len(rows),wd] RM = pool rows ``rows`` (``ttnn.embedding``, UINT32 ids over the flat bf16 pool): the program depends on len(rows) only."""
        ids = ttnn.from_torch(
            torch.from_numpy(np.asarray(rows).astype(np.int64)).reshape(1, -1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.dev,
            memory_config=DRAM,
        )
        out = ttnn.embedding(ids, pool, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        ttnn.deallocate(ids)
        return ttnn.reshape(out, (1, 1, len(rows), wd))

    def _read_history(self, ch, user, lk):
        """The first ``lk`` pool rows of the lane as [1,1,lk,kv_cols] RM: a slice of the slab, or (paged) a row gather of the flat pool (``ttnn.embedding``: ids = ``PagedRows.read_rows``, bf16 weights = the pool)."""
        self._check_rm()
        if self.layout.fmt == "e4m3":
            raise NotImplementedError(
                f"history read of {lk} rows from the fp8_e4m3 pool: ``ttnn.embedding`` / slice-to-tile need a bf16 pool (R1 kv_gather_rows is not built); the sparse regime must run the rows path ({ROWS_ENV}=1) and a dense chunk with p0 > 0 is refused"
            )
        if self.rm is None:
            return ttnn.slice(ch.kv, (0, user, 0, 0), (1, user + 1, lk, self.kv_cols), memory_config=DRAM)
        return self._gather_rows(ch.kv, self.rm.read_rows(user, np.arange(lk)), self.kv_cols)

    def free_rows(self):
        """The rows path's per-chunk tables (request-bound: pages, user): freed with every chunk (``Sp4Ops.end_chunk``) and every ``free_prepared``, vision or not."""
        for key in list(self._store.rows):
            for v in self._store.rows.pop(key).values():
                if isinstance(v, ttnn.Tensor):
                    ttnn.deallocate(v)

    def free_prepared(self, vision_only: bool = False):
        """Free the lazily created per-(p0, t) tables and the per-key expander matrices (both are persistent device tensors created at the first use of a new chunk shape).
        ``vision_only``: only the request-specific tables of an image request (key of length 3)."""
        for key in [k for k in self._prep if not vision_only or len(k) == 3]:
            for v in self._prep.pop(key).values():
                if isinstance(v, ttnn.Tensor):
                    ttnn.deallocate(v)
        if (
            self.rows
        ):  # the rows path's tables exist only with rows=True (a bare instance of the vision tests has no store)
            self.free_rows()
        if not vision_only:
            for v in self._expm.values():
                ttnn.deallocate(v)
            self._expm.clear()

    def _mm(self, x, w, k, n):
        """[1,1,M,K] TILE x weight [K,N] -> [1,1,M,N] bf16 TILE DRAM."""
        if self.mm_cfg == "auto":
            return ttnn.linear(x, w, dtype=ttnn.bfloat16, compute_kernel_config=self.ckc, memory_config=DRAM)
        m = x.shape[2]
        step = min(m, self.mm_rows)
        outs = []
        for r in range(0, m, step):
            e = min(r + step, m)
            xs = x if (r == 0 and e == m) else ttnn.slice(x, (0, 0, r, 0), (1, 1, e, k), memory_config=DRAM)
            key = (e - r, k, n)
            if key not in self._mm_pc:
                self._mm_pc[key] = dm.prefill_matmul_program_config(self.dev, e - r, k, n)
            outs.append(
                ttnn.matmul(
                    xs,
                    w,
                    program_config=self._mm_pc[key],
                    dtype=ttnn.bfloat16,
                    compute_kernel_config=self.ckc,
                    memory_config=DRAM,
                )
            )
            if xs is not x:
                ttnn.deallocate(xs)
        if len(outs) == 1:
            return outs[0]
        y = ttnn.concat(outs, dim=2, memory_config=DRAM)
        for o in outs:
            ttnn.deallocate(o)
        return y

    def _expander(self, lk):
        """[cols, lk] bf16 TILE 0/1 matrix, E[c, 4c + j] = 1: (block mask) @ E repeats every block column 4 times."""
        if lk not in self._expm:
            cols = lk // self.s.ratio
            e = torch.zeros(cols, lk)
            idx = torch.arange(cols)
            for j in range(self.s.ratio):
                e[idx, self.s.ratio * idx + j] = 1.0
            self._expm[lk] = ttnn.from_torch(
                e.reshape(1, 1, cols, lk).bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.dev,
                memory_config=DRAM,
            )
        return self._expm[lk]

    # ------------------------------------------------------------------ the chunk
    def upload(self, x: torch.Tensor, p0: int):
        """x [T, hidden] bf16 -> device [1,1,Tp,hidden] TILE (zero padded rows)."""
        t = x.shape[0]
        tp = self._pad_rows(t)
        xp = torch.zeros(1, 1, tp, x.shape[1], dtype=torch.bfloat16)
        xp[0, 0, :t] = x.bfloat16()
        return ttnn.from_torch(xp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=DRAM)

    def _free(self, *names):
        for n in names:
            x = self.t.pop(n, None)
            if x is not None:
                ttnn.deallocate(x)

    def forward(self, x_dev, user: int, p0: int, t: int, sparse_ok: bool = False, vision=None):
        """Prefill one chunk of ``t`` tokens (``x_dev`` = ``upload`` result) for pool slot ``user`` at positions p0..p0+t-1. Returns the layer output
        ``[1,1,Tp,hidden]`` (rows >= t are padding). Writes kv / idx / ring of that slot only.  ``vision``: an image request (3-D RoPE rows, see ``prepare``).
        """
        if p0 + t > DENSE_CTX and not (self.sparse or sparse_ok):
            raise NotImplementedError(
                f"QsaPrefill dense regime only: context {p0 + t} > {DENSE_CTX} (top-512-block selection starts to drop tokens); "
                "build QsaPrefill(sparse=True) for the indexer_score_dsa + topk + scatter-mask path (sparse_ok=True times the dense ops only)"
            )
        for name, fn in self.steps(x_dev, user, p0, t, vision):
            fn()
        out = self.t.pop("out")
        self._free(*list(self.t))
        return out

    def steps(self, x_dev, user: int, p0: int, t: int, vision=None):
        s, T = self.s, self.t
        pr = self.prepare(p0, t, vision=vision)
        sparse_mode = "kvl" in pr
        rows_mode = bool(pr.get("rows"))  # P4: sparse_sdpa index rows (``rows_attention``) instead of the composite
        tp, m, n, nb, b0, nbp = pr["tp"], pr["m"], pr["n"], pr["nb"], pr["b0"], pr["nbp"]
        rm, tile = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        qh, hd, idm, ih = s.q_heads, s.head_dim, s.idx_dim, s.idx_heads
        qd = qh * hd
        o_ik, o_qg, o_k, o_v = ih * idm, (ih + 1) * idm, (ih + 1) * idm + 2 * qd, (ih + 1) * idm + 2 * qd + hd
        ch = self.chain

        def sl(x, a, b):
            return ttnn.slice(x, (0, 0, 0, a), (1, 1, tp, b), memory_config=DRAM)

        def proj():
            T["y"] = self._mm(x_dev, self.w_proj, s.hidden, s.proj_width)

        def qkv():
            y = T["y"]
            if self.glue == "nlp":
                qkv_ = sl(y, 0, qd + 2 * hd)
                T["q8"], T["k"], T["v"] = ttnn.experimental.nlp_create_qkv_heads(
                    qkv_, num_heads=qh, num_kv_heads=1, transpose_k_heads=False, memory_config=DRAM
                )
                ttnn.deallocate(qkv_)
                T["gate"] = sl(y, qd + 2 * hd, 2 * qd + 2 * hd)
                T["rk"] = sl(y, 2 * qd + 2 * hd + ih * idm, 2 * qd + 2 * hd + (ih + 1) * idm)
                if sparse_mode or rows_mode:
                    T["iq"] = sl(y, 2 * qd + 2 * hd, 2 * qd + 2 * hd + ih * idm)
                self._free("y")
                return
            qg = ttnn.to_layout(sl(y, o_qg, o_k), rm, memory_config=DRAM)
            g = ttnn.reshape(qg, (1, tp, qh, 2 * hd))
            q = ttnn.slice(g, (0, 0, 0, 0), (1, tp, qh, hd), memory_config=DRAM)
            gt = ttnn.slice(g, (0, 0, 0, hd), (1, tp, qh, 2 * hd), memory_config=DRAM)
            q = ttnn.permute(q, (0, 2, 1, 3), memory_config=DRAM)
            T["q8"] = ttnn.to_layout(q, tile, memory_config=DRAM)
            T["gate"] = ttnn.to_layout(ttnn.reshape(gt, (1, 1, tp, qd)), tile, memory_config=DRAM)
            T["k"], T["v"], T["rk"] = sl(y, o_k, o_v), sl(y, o_v, o_v + hd), sl(y, o_ik, o_qg)
            if sparse_mode or rows_mode:
                T["iq"] = sl(y, 0, o_ik)
            for x in (qg, q, gt):
                ttnn.deallocate(x)
            self._free("y")

        def qk_norm_rope():
            n_ = ttnn.rms_norm(
                T["q8"], epsilon=self.eps, weight=ch.g_q, memory_config=DRAM, compute_kernel_config=self.ckc_norm
            )
            T["q8r"] = _dram(_rope(n_, pr["cos"], pr["sin"], qh, s.rope))
            ttnn.deallocate(n_)
            n_ = ttnn.rms_norm(
                T["k"], epsilon=self.eps, weight=ch.g_k, memory_config=DRAM, compute_kernel_config=self.ckc_norm
            )
            T["kr"] = _dram(_rope(n_, pr["cos"], pr["sin"], 1, s.rope))
            ttnn.deallocate(n_)
            self._free("q8", "k")

        def kv_write():
            if self.layout.fmt == "e4m3":
                return self._kv_write_w2(T, ch, user, p0, t, tp)
            wd = self.kv_cols
            parts = [T["v"], T["kr"]]
            if self.ones_cols:  # K-split pool row [V | 1 | K]
                parts.insert(
                    1,
                    ttnn.ones(
                        (1, 1, tp, self.ones_cols),
                        dtype=ttnn.bfloat16,
                        layout=tile,
                        device=self.dev,
                        memory_config=DRAM,
                    ),
                )
            packed = ttnn.concat(parts, dim=3, memory_config=DRAM)
            if self.ones_cols:
                ttnn.deallocate(parts[1])
            r = ttnn.to_layout(packed, rm, memory_config=DRAM)
            if tp != t:
                r = ttnn.slice(r, (0, 0, 0, 0), (1, 1, t, wd), memory_config=DRAM)
            r = self._write_kv(r, ch, user, p0, t, wd)
            ttnn.deallocate(packed)
            ttnn.deallocate(r)

        def attention():
            q = T["q8r"]
            pc = None
            if tp % self.sdpa_chunk == 0:
                pc = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=(self.grid.x, self.grid.y),
                    q_chunk_size=self.sdpa_chunk,
                    k_chunk_size=self.sdpa_chunk,
                    exp_approx_mode=True,
                )
            if p0 == 0 and not sparse_mode:
                T["att"] = ttnn.transformer.scaled_dot_product_attention(
                    q,
                    T["kr"],
                    T["v"],
                    is_causal=True,
                    scale=hd**-0.5,
                    program_config=pc,
                    compute_kernel_config=self.ckc_sdpa,
                )
            else:
                lk = pr["lk"]
                kv = self._read_history(ch, user, lk)
                kv = ttnn.to_layout(kv, tile, memory_config=DRAM)
                v = ttnn.slice(kv, (0, 0, 0, 0), (1, 1, lk, hd), memory_config=DRAM)
                k = ttnn.slice(kv, (0, 0, 0, self.layout.k_col), (1, 1, lk, self.layout.k_col + hd), memory_config=DRAM)
                qc, kc = self.mask_chunks
                pc2 = (
                    ttnn.SDPAProgramConfig(
                        compute_with_storage_grid_size=(self.grid.x, self.grid.y),
                        q_chunk_size=qc,
                        k_chunk_size=kc,
                        exp_approx_mode=True,
                    )
                    if tp % qc == 0 and lk % kc == 0
                    else None
                )
                T["att"] = ttnn.transformer.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=T["smask"] if sparse_mode else pr["mask"],
                    is_causal=False,
                    scale=hd**-0.5,
                    program_config=pc2,
                    compute_kernel_config=self.ckc_sdpa,
                )
                for x in (kv, k, v):
                    ttnn.deallocate(x)
            if "smask" in self.tap and "smask" in T:
                self.dbg["smask"] = ttnn.to_torch(T["smask"])
            self._free("q8r", "kr", "v", "smask")

        def gate_mul():
            if self.glue == "nlp":
                flat = ttnn.experimental.nlp_concat_heads(T["att"], memory_config=DRAM)  # [1,Tp,2048]... [1,1,Tp,2048]
                T["flat"] = ttnn.multiply(
                    flat, T["gate"], input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID], memory_config=DRAM
                )
                ttnn.deallocate(flat)
                self._free("att", "gate")
                return
            a = ttnn.permute(T["att"], (0, 2, 1, 3), memory_config=DRAM)  # [1,Tp,8,256]
            a = ttnn.reshape(a, (1, 1, tp, qd))
            g = ttnn.sigmoid(T["gate"], memory_config=DRAM)
            T["flat"] = ttnn.multiply(ttnn.to_layout(a, tile, memory_config=DRAM), g, memory_config=DRAM)
            for x in (a, g):
                ttnn.deallocate(x)
            self._free("att", "gate")

        def out_proj():
            T["out"] = self._mm(T["flat"], self.w_out, qd, s.hidden)
            self._free("flat")

        def index_q():
            """Index queries of the chunk: 4 heads x 128, zero-centred rms_norm, RoPE at the token position (as the decode chain's index_q); ``r0`` zero rows
            in front put row 0 on a 32-aligned position."""
            r = ttnn.to_layout(T["iq"], rm, memory_config=DRAM)
            sq_ = pr.get(
                "sq", tp
            )  # rows chunk: r0 = 0 (32-aligned chunk start), sq = tp, the index queries sit at the chunk's own positions
            if sq_ != tp:
                r = ttnn.pad(r, [(0, 0), (0, 0), (pr["r0"], sq_ - tp - pr["r0"]), (0, 0)], 0.0, memory_config=DRAM)
            r = ttnn.reshape(r, (1, sq_, ih, idm))
            r = ttnn.permute(r, (0, 2, 1, 3), memory_config=DRAM)
            q4 = ttnn.to_layout(r, tile, memory_config=DRAM)
            n_ = ttnn.rms_norm(
                q4, epsilon=self.eps, weight=ch.g_iq, memory_config=DRAM, compute_kernel_config=self.ckc_norm
            )
            T["iqr"] = _rope(n_, pr.get("cos_i", pr["cos"]), pr.get("sin_i", pr["sin"]), ih, s.rope)
            for x in (r, q4, n_):
                ttnn.deallocate(x)
            self._free("iq")

        def score():
            """Causal compressed-key scores of every query over the user's idx rows (index_state wrote the chunk's own blocks first)."""
            key, slot = ch.idx, user
            if self.pidx is not None:  # IDX: the lane's pages gathered into a dense [1,1,kvl,128] slab, no slot index
                key, slot = self._idx_stage(user, pr["kvl"]), None
            T["sc"] = ttnn.experimental.indexer_score_dsa(
                T["iqr"],
                key,
                pr["gate_w"],
                chunk_start_idx=p0 - pr["r0"],
                key_compression_ratio=s.ratio,
                kv_len=pr["kvl"],
                cache_batch_idx=slot,
                compute_kernel_config=self.ckc_idx,
                **self.idx_kw,
            )  # [1,1,Sq,block_rows] bf16 RM, future columns -inf, only [0, kvl) written (paged: [1,1,Sq,kvl])
            if key is not ch.idx:
                ttnn.deallocate(key)
            self._free("iqr")

        def topk():
            if self.pidx is not None:  # IDX: THE top-k seam, the op decode and the hit restore run
                ids = paged_idx.topk(T["sc"], s.topk, valid_length=pr["kvl"])
            else:
                ids = ttnn.experimental.topk_large_indices(
                    T["sc"], k=s.topk, valid_length=pr["kvl"]
                )  # u32 RM [1,1,Sq,512], -inf picks = 0xFFFFFFFF
            self._free("sc")
            if pr["sq"] != tp:
                ids2 = ttnn.slice(ids, (0, 0, pr["r0"], 0), (1, 1, pr["r0"] + tp, s.topk), memory_config=DRAM)
                ttnn.deallocate(ids)
                ids = ids2
            T["ids"] = ids

        def block_mask():
            """top-512 block ids (+ each query's open block, which holds its tail tokens) -> additive token mask [1,1,Tp,Lk]."""
            tm = self.op_times  # name -> us (filled when not None: sync around every op, for the breakdown only)

            def stamp(name):
                if tm is not None:
                    ttnn.synchronize_device(self.dev)
                    now = time.perf_counter()
                    tm[name] = tm.get(name, 0.0) + (now - stamp.t) * 1e6
                    stamp.t = now

            stamp.t = time.perf_counter()
            ids = ttnn.bitwise_and(T["ids"], BLK_COLS - 1, memory_config=DRAM)  # sentinel -> the unused column 4095
            self._free("ids")
            stamp("and")
            ids = ttnn.concat([ids, pr["cbcol"]], dim=3, memory_config=DRAM)
            stamp("concat")
            bm = ttnn.scatter(pr["zeros"], 3, ids, pr["src"], memory_config=DRAM)  # BIG at the selected blocks
            ttnn.deallocate(ids)
            stamp("scatter")
            bm = ttnn.slice(bm, (0, 0, 0, 0), (1, 1, tp, pr["lk"] // s.ratio), memory_config=DRAM)
            stamp("slice")
            if self.expand == "matmul":  # block -> its 4 tokens: BIG * 1 is exact, one nonzero per output
                bt = ttnn.to_layout(bm, tile, memory_config=DRAM)
                ttnn.deallocate(bm)
                stamp("tilize")
                bm = ttnn.matmul(
                    bt,
                    self._expander(pr["lk"]),
                    dtype=ttnn.bfloat16,
                    compute_kernel_config=self.ckc_exp,
                    memory_config=DRAM,
                )
                ttnn.deallocate(bt)
                stamp("expand_mm")
            else:
                bm = ttnn.repeat_interleave(bm, s.ratio, 3, memory_config=DRAM)  # block -> its 4 tokens
                stamp("repeat")
                bm = ttnn.to_layout(bm, tile, memory_config=DRAM)
                stamp("tilize")
            T["smask"] = ttnn.add(bm, pr["cmb"], memory_config=DRAM, fast_and_approximate_mode=False)
            ttnn.deallocate(bm)
            stamp("add")

        def index_state():
            """Index blocks + ring from the raw keys (chunk rows) and the ring head (the open block's earlier keys of the previous chunk)."""
            tmp = []

            def keep(x):
                tmp.append(x)
                return x

            def row_slice(x, a, b):
                return keep(ttnn.slice(x, (0, 0, a, 0), (1, 1, b, idm), memory_config=DRAM))

            def ring_index(
                pos,
            ):  # K2 (ring_pos): the ring after position ``pos`` lives in snapshot group pos & 15; otherwise the user's one ring
                return ch.ring_index(user, pos) if getattr(ch, "ring_pos", False) else user

            def ring_of_user():
                return keep(
                    ttnn.to_layout(
                        ttnn.slice(
                            ch.ring,
                            (0, ring_index(p0 - 1), 0, 0),
                            (1, ring_index(p0 - 1) + 1, TILE, idm),
                            memory_config=DRAM,
                        ),
                        rm,
                        memory_config=DRAM,
                    )
                )

            rk = keep(ttnn.to_layout(T["rk"], rm, memory_config=DRAM))
            rk = row_slice(rk, 0, t)
            old_ring = None
            if m:
                old_ring = ring_of_user()
                r = keep(ttnn.concat([row_slice(old_ring, 0, m), rk], dim=2, memory_config=DRAM))
            else:
                r = rk
            if (
                nb
            ):  # complete blocks: mean of 4 raw keys (fp32 acc, like the decode ring sum) -> zero-centred rms_norm -> RoPE at the block start
                grp = row_slice(r, 0, nb * s.ratio)
                grp = keep(ttnn.reshape(grp, (1, nb, s.ratio, idm)))
                grp = keep(ttnn.to_layout(grp, tile, memory_config=DRAM))
                pooled = keep(
                    ttnn.sum(
                        grp,
                        dim=2,
                        keepdim=True,
                        memory_config=DRAM,
                        compute_kernel_config=ch.ckc,
                        scalar=1.0 / s.ratio,
                    )
                )  # [1,nb,1,128]
                nrm = keep(
                    ttnn.rms_norm(
                        pooled,
                        epsilon=self.eps,
                        weight=ch.g_ik,
                        memory_config=DRAM,
                        compute_kernel_config=self.ckc_norm,
                    )
                )
                blk = keep(ttnn.to_layout(nrm, rm, memory_config=DRAM))
                blk = keep(ttnn.reshape(blk, (1, 1, nb, idm)))
                if nbp != nb:
                    blk = keep(ttnn.pad(blk, [(0, 0), (0, 0), (0, nbp - nb), (0, 0)], 0.0, memory_config=DRAM))
                blk = keep(ttnn.to_layout(blk, tile, memory_config=DRAM))
                blk = keep(_rope(blk, pr["cosb"], pr["sinb"], 1, s.rope))  # [1,1,nbp,128]
                self._write_blocks(blk, user, b0, nb)
            # ring: slot sl = the latest position < p0 + t with position % 4 == sl (rows of r are positions 4 * (p0 // 4) + i)
            rows = []
            for kind, i in ring_sources(n, s.ratio):
                if kind == "r":
                    rows.append(row_slice(r, i, i + 1))
                else:  # n < 4: this slot keeps the previous chunk's key
                    old_ring = old_ring or ring_of_user()
                    rows.append(row_slice(old_ring, i, i + 1))
            tile4 = keep(ttnn.concat(rows, dim=2, memory_config=DRAM))
            tile32 = keep(ttnn.pad(tile4, [(0, 0), (0, 0), (0, TILE - s.ratio), (0, 0)], 0.0, memory_config=DRAM))
            tile32 = keep(ttnn.to_layout(tile32, tile, memory_config=DRAM))
            update_rows(
                self.ring_flat, tile32, ring_index(p0 + t - 1) * TILE, self._mask(idm)
            )  # the ring after this chunk's last position
            for x in tmp:
                ttnn.deallocate(x)
            self._free("rk")

        def rows_attention():
            """P4: the sparse regime through ``sparse_sdpa`` index rows, in sub-blocks of ``n`` rows: [dense rows: the host table of positions 0..p] | [score -> top-512 -> physical token rows + tail] -> sparse_sdpa over the
            flat pool (no history read-back, no mask) -> the 8 live heads of the 32-head output; the blocks are concatenated back to [1,8,tp,256] TILE for ``gate_mul``.
            """
            q8 = T["q8r"]
            rp = self._rows_tables(p0, t, user, tp)
            plan = rp["plan"]
            outs = []
            stage = None
            if self.pidx is not None and not all(b.dense for b in plan):
                # IDX: ONE staging slab of the lane's index rows per chunk (index_state wrote the chunk's blocks above), long enough for the longest sub-block; each sub-block scores over it with its own runtime kv_len
                stage = self._idx_stage(user, max(rw.score_rows(p0 + b.a, b.n, s.ctx) for b in plan if not b.dense))
            for blk in plan:
                qb = (
                    q8
                    if blk.n == tp
                    else ttnn.slice(q8, (0, 0, blk.a, 0), (1, qh, blk.a + blk.n, hd), memory_config=DRAM)
                )
                sq = self._rows_query(qb, rp["q_zero", blk.n])
                if qb is not q8:
                    ttnn.deallocate(qb)
                idx, owned = self._rows_index(T["iqr"], blk, p0, user, rp, stage)
                if "rows" in self.tap:
                    self.dbg.setdefault("rows", []).append((blk, ttnn.to_torch(idx)))
                att = ttnn.transformer.sparse_sdpa(
                    sq,
                    ch.kv_flat,
                    idx,
                    hd,
                    kv_format=sparse_kv_format(self.layout),
                    scale=hd**-0.5,
                    k_chunk_size=rw.k_chunk(),
                    compute_kernel_config=ch.ckc_sdpa,
                )  # [1,32,n,hd] RM: rows of the 8 live heads + 24 zero-query heads
                ttnn.deallocate(sq)
                if owned:  # a dense block's rows are the chunk table (shared by the layers)
                    ttnn.deallocate(idx)
                a8 = ttnn.slice(att, (0, 0, 0, 0), (1, qh, blk.n, hd), memory_config=DRAM)
                ttnn.deallocate(att)
                outs.append(ttnn.to_layout(a8, tile, memory_config=DRAM))
                ttnn.deallocate(a8)
            if stage is not None:
                ttnn.deallocate(stage)
            T["att"] = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2, memory_config=DRAM)
            if len(outs) > 1:
                for x in outs:
                    ttnn.deallocate(x)
            if "att" in self.tap:
                self.dbg["att"] = ttnn.to_torch(T["att"])
            if "q8r" in self.tap:
                self.dbg["q8r"] = ttnn.to_torch(q8)
            self._free("q8r", "kr", "v", "iqr")

        sparse_steps = (
            [("index_q", index_q), ("score", score), ("topk", topk), ("block_mask", block_mask)] if sparse_mode else []
        )
        if rows_mode:
            return [
                ("proj", proj),
                ("qkv", qkv),
                ("qk_norm_rope", qk_norm_rope),
                ("kv_write", kv_write),
                ("index_state", index_state),
                ("index_q", index_q),
                ("rows_attention", rows_attention),
                ("gate_mul", gate_mul),
                ("out_proj", out_proj),
            ]
        return [
            ("proj", proj),
            ("qkv", qkv),
            ("qk_norm_rope", qk_norm_rope),
            ("kv_write", kv_write),
            ("index_state", index_state),
            *sparse_steps,
            ("attention", attention),
            ("gate_mul", gate_mul),
            ("out_proj", out_proj),
        ]

    # ------------------------------------------------------------------ P4: the rows path (sparse_sdpa index rows instead of the composite)
    def _up_u32(self, a: np.ndarray):
        """uint32 numpy [R, C] -> device u32 ROW_MAJOR [1,1,R,C] (replicated on a mesh)."""
        t = _u32(torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64)).reshape(1, 1, *a.shape))
        return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=DRAM)

    def _rows_tables(self, p0: int, t: int, user: int, tp: int) -> dict:
        """The chunk's request-bound tables of the rows path, built by the first QSA layer and shared by the others through the store (``rows_builds`` / ``rows_hits``), freed by ``free_rows``:
        ``plan`` (the sub-blocks), per dense block ``("dense", a)`` = the index rows of positions p0 + a .. (u32 [n, 2112]: the visible tokens, sentinels), per sparse block ``("tail", a)`` = the 64-wide tail rows
        (<= 3 tokens of the open block + sentinels), per distinct height n: ``("q_zero", n)`` (the zero half of the sparse query), and for sparse heights ``("gate", n)`` (indexer gate), ``("offs", n)`` (u32 [n, 2048]: the
        static lane base + 0..3 per token of a block) and, paged, ``("pt", n)`` (f32 [n, NPg]: the lane's page table, one copy per row, what the gather indexes).
        """
        self._check_rm()
        key = (p0, t, user, id(self.rm))
        st = self._store
        if key in st.rows:
            st.rows_hits += 1
            return st.rows[key]
        s = self.s
        sub = rows_sub_rows(tp, s.block_rows, self.sub_rows)
        why = rw.plan_violation(p0, tp, sub, s.ctx)
        if why:
            raise ValueError(why)
        st.rows_builds += 1
        plan = rw.plan_blocks(p0, tp, sub)
        paged = self.rm is not None
        row_of = rw.paged_row_of(self.rm, user) if paged else rw.static_row_of(user, s.ctx)
        out: dict = {"plan": plan}
        st.rows[key] = out  # registered first: a failure below still frees what was built
        bf = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=DRAM)
        heights = sorted({b.n for b in plan})
        for n in heights:
            out["q_zero", n] = ttnn.from_torch(torch.zeros(1, s.q_heads, n, self.kv_cols - s.head_dim).bfloat16(), **bf)
        for b in plan:
            if b.dense:
                out["dense", b.a] = self._up_u32(rw.dense_ids(p0 + b.a, b.n, row_of))
            else:
                out["tail", b.a] = self._up_u32(rw.tail_ids(p0 + b.a + np.arange(b.n), row_of))
        sparse = [b for b in plan if not b.dense]
        base = 0 if paged else user * s.ctx
        for n in sorted({b.n for b in sparse}):
            out["gate", n] = ttnn.from_torch(torch.full((1, 1, n, s.idx_heads), s.idx_dim**-0.5).bfloat16(), **bf)
            offs = base + np.tile(np.arange(s.ratio, dtype=np.int64), s.topk)
            out["offs", n] = self._up_u32(np.broadcast_to(offs, (n, offs.size)))
        if paged and sparse:
            kvl = max(rw.score_rows(p0 + b.a, b.n, s.ctx) for b in sparse)
            pt = rw.page_table_row(self.rm.pool, user, rw.page_table_width(kvl))
            for n in sorted({b.n for b in sparse}):
                out["pt", n] = ttnn.from_torch(
                    torch.from_numpy(np.broadcast_to(pt, (n, pt.size)).copy()).reshape(1, 1, n, -1),
                    dtype=ttnn.float32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.dev,
                    memory_config=DRAM,
                )
        return out

    def _rows_query(self, qb, zero):
        """[1,8,n,256] roped query rows -> the sparse query [1,32,n,kv_cols] RM = [0 | Q] (the K half of the pool row carries the key; heads 8..31 are zero queries), as the decode chain's ``sparse_q``."""
        c = ttnn.concat([zero, qb], dim=3, memory_config=DRAM)
        r = ttnn.to_layout(c, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
        out = ttnn.pad(r, [(0, 0), (0, TILE - self.s.q_heads), (0, 0), (0, 0)], 0.0, memory_config=DRAM)
        ttnn.deallocate(c)
        ttnn.deallocate(r)
        return out

    def _rows_index(self, iqr, blk, p0: int, user: int, rp: dict, stage=None):
        """-> (index rows u32 RM [1,1,n,2112], owned).  Dense block: the chunk table (not owned).  Sparse block: score the n index queries over the lane's blocks, top-512 block ids -> physical token rows
        (``_rows_body``) + the tail rows.  ``chunk_start`` / ``kv_len`` are runtime arguments: sub-blocks of equal height share one program.
        IDX (``stage`` = the chunk's ``_idx_stage`` slab, owned by the caller): the score reads the slab with no slot index and the top-k is the seam ``paged_idx.topk``; the block ids are logical either way, so ``_rows_body`` is unchanged.
        """
        s, ch = self.s, self.chain
        if blk.dense:
            return rp["dense", blk.a], False
        start, kvl = p0 + blk.a, rw.score_rows(p0 + blk.a, blk.n, s.ctx)
        whole = blk.a == 0 and blk.n == iqr.shape[2]
        iq = (
            iqr
            if whole
            else ttnn.slice(iqr, (0, 0, blk.a, 0), (1, s.idx_heads, blk.a + blk.n, s.idx_dim), memory_config=DRAM)
        )
        if iq.memory_config().buffer_type != ttnn.BufferType.DRAM:
            # D-631: ``indexer_score_dsa`` allocates its [n, rows] scores with q's memory config; an L1 q (small tail chunks) puts them in L1, where n = 256 at ~117K rows (3 row pages per bank) fills the region down
            # to the allocator base and the op's static CBs (end 174016) clash with it at enqueue, killing the engine
            iq = ttnn.to_memory_config(iq, DRAM)
        key, slot = (ch.idx, user) if stage is None else (stage, None)
        _l1_probe(self.dev, f"p0={p0} a={blk.a} n={blk.n} kvl={kvl}")
        sc = ttnn.experimental.indexer_score_dsa(
            iq,
            key,
            rp["gate", blk.n],
            chunk_start_idx=start,
            key_compression_ratio=s.ratio,
            kv_len=kvl,
            cache_batch_idx=slot,
            compute_kernel_config=self.ckc_idx,
            **self.idx_kw,
        )  # [1,1,n,block_rows] bf16 RM, only [0, kvl) written (paged: [1,1,n,stage rows])
        if iq is not iqr:
            ttnn.deallocate(iq)
        if self.pidx is not None:
            ids = paged_idx.topk(sc, s.topk, valid_length=kvl)
        else:
            ids = ttnn.experimental.topk_large_indices(
                sc, k=s.topk, valid_length=kvl
            )  # u32 RM [1,1,n,512]: >= 512 complete blocks, every pick is real
        ttnn.deallocate(sc)
        body = self._rows_body(ids, blk.n, rp)
        ttnn.deallocate(ids)
        idx = ttnn.concat([body, rp["tail", blk.a]], dim=3, memory_config=DRAM)
        ttnn.deallocate(body)
        return idx, True

    def _rows_body(self, ids, n: int, rp: dict):
        """Block ids u32 [1,1,n,512] -> the 2048 physical token rows of the selected blocks (``qsa_rows.body_device_math`` is the numpy twin): the decode chain's ``select_row`` ops, preceded (paged) by the page-table gather."""
        if self.rm is None:  # static slab: row = 4 * id + user * ctx (+ 0..3 below)
            b = ttnn.bitwise_left_shift(ids, 2, memory_config=DRAM)
        else:  # paged: phys page = table[id >> 5]; row = phys * 128 + (id & 31) * 4
            pg = ttnn.bitwise_right_shift(ids, rw.BLOCKS.bit_length() - 1, memory_config=DRAM)
            g = ttnn.gather(rp["pt", n], 3, pg, memory_config=DRAM)
            ph = ttnn.typecast(g, ttnn.uint32, memory_config=DRAM)
            lo = ttnn.bitwise_and(ids, rw.BLOCKS - 1, memory_config=DRAM)
            lo4 = ttnn.bitwise_left_shift(lo, 2, memory_config=DRAM)
            hi = ttnn.bitwise_left_shift(ph, rw.PAGE.bit_length() - 1, memory_config=DRAM)
            b = ttnn.add(hi, lo4, memory_config=DRAM)
            for x in (pg, g, ph, lo, lo4, hi):
                ttnn.deallocate(x)
        rep = ttnn.repeat_interleave(b, repeats=self.s.ratio, dim=3, memory_config=DRAM)
        ttnn.deallocate(b)
        body = ttnn.add(rep, rp["offs", n], memory_config=DRAM)
        ttnn.deallocate(rep)
        return body

    def _mask(self, width: int):
        return None if self.write_mask is None else self.write_mask[width]

    def _write_blocks(self, blk, user, b0, nb):
        """blk [1,1,nbp,128] TILE (rows >= nb are padding): write block rows b0..b0+nb-1 of slot ``user`` of ``idx``. ``update_padded_kv_cache`` needs a
        32-row aligned start, so the slab is [rows ba..b0-1 re-read from idx | the new blocks | zero pad] from ba = b0 rounded down to 32.
        """
        if self.pidx is not None:
            return self._write_blocks_paged(blk, user, b0, nb)
        s, ch = self.s, self.chain
        rm = ttnn.ROW_MAJOR_LAYOUT
        ba = (b0 // TILE) * TILE
        lead = b0 - ba
        tot = lead + nb
        totp = _ceil(tot, TILE)
        if lead == 0 and blk.shape[2] == totp:
            slab, tmp = blk, []
        else:
            tmp = []
            parts = []
            if lead:
                tile_rows = ttnn.slice(
                    ch.idx, (user, 0, ba, 0), (user + 1, 1, ba + TILE, s.idx_dim), memory_config=DRAM
                )
                tile_rows = ttnn.to_layout(tile_rows, rm, memory_config=DRAM)
                parts.append(ttnn.slice(tile_rows, (0, 0, 0, 0), (1, 1, lead, s.idx_dim), memory_config=DRAM))
                tmp += [tile_rows, parts[0]]
            new = ttnn.to_layout(
                ttnn.slice(blk, (0, 0, 0, 0), (1, 1, nb, s.idx_dim), memory_config=DRAM), rm, memory_config=DRAM
            )
            tmp.append(new)
            cat = ttnn.concat([*parts, new], dim=2, memory_config=DRAM) if parts else new
            if cat is not new:
                tmp.append(cat)
            if totp != tot:
                cat = ttnn.pad(cat, [(0, 0), (0, 0), (0, totp - tot), (0, 0)], 0.0, memory_config=DRAM)
                tmp.append(cat)
            slab = ttnn.to_layout(cat, ttnn.TILE_LAYOUT, memory_config=DRAM)
            tmp.append(slab)
        update_rows(ch.idx_flat, slab, user * s.block_rows + ba, self._mask(s.idx_dim))
        for x in tmp:
            ttnn.deallocate(x)

    # ---- IDX (QWEN4_PAGED_IDX): the helpers below run only under ``if self.pidx is not None``
    def _idx_owner(self) -> int:
        """DP pair whose page table this request writes through: the pair of ``self.rm`` (set by ``Sp4Ops.mixer`` around ``forward``); it must be one of the pairs the mesh devices belong to."""
        pair = next((p for p, r in enumerate(self.rowmaps or ()) if r is self.rm), None)
        if pair is None:
            raise RuntimeError("paged index: the prefill row map is not one of qp.rowmaps (qp.rm wiring)")
        if pair not in self._idx_pairs():
            raise RuntimeError(
                f"paged index: the owner pair {pair} is not on this mesh (device pairs {self._idx_pairs()})"
            )
        return pair

    def _idx_pairs(self) -> list:
        """The DP pair of every device of the mesh (the S1 table's own ``pairs``); [0] for the one-device views of tests."""
        t = self.pidx.table
        return [0] if t is None or t.pairs is None else t.pairs

    def _idx_up(self, tabs, dtype):
        """Upload one torch table per device (``PerDevice.upload`` of the S1 table's ``pd``; one device: a plain upload) as a ROW_MAJOR DRAM tensor."""
        t, rm = self.pidx.table, ttnn.ROW_MAJOR_LAYOUT
        if t is None or t.pd is None:
            return ttnn.from_torch(tabs[0], dtype=dtype, layout=rm, device=self.dev, memory_config=DRAM)
        return t.pd.upload(tabs, dtype, rm, DRAM)

    def _write_blocks_paged(self, blk, user, b0, nb):
        """blk [1,1,nbp,128] TILE (nbp = nb rounded to a page of 32 blocks, rows >= nb zero): the chunk's index blocks go to the lane's pages b0 / 32 .. by ``paged_fill_cache`` (a raw tile copy, one page per 32 blocks).
        The chunk starts on a page boundary (``chunk_pages`` refuses otherwise); the other pair's devices get an all-scratch table, so nothing real is written there (no owner blend).
        """
        if blk.shape[2] != _ceil(nb, TILE):
            raise ValueError(f"paged index write: {blk.shape[2]} rows for {nb} blocks (pages of {TILE})")
        tabs = self.pidx.chunk_tables(self._idx_owner(), user, b0 * self.s.ratio, nb, self._idx_pairs())
        tab = self._idx_up(tabs, ttnn.int32)
        ttnn.experimental.paged_fill_cache(self.chain.idx, blk, tab, batch_idx=0)
        ttnn.deallocate(tab)

    def _idx_stage(self, user, kvl):
        """The lane's first ``kvl`` index rows as a dense [1,1,kvl,128] bf16 TILE slab, gathered through its page row (G1 ``idx_page_gather``; pages past the mapped ones read the scratch page, whose columns the score masks);
        the stock ``indexer_score_dsa`` scores over it with no slot index.  The caller frees it."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

        tab = self._idx_up(self.pidx.stage_tables(self._idx_owner(), user, kvl, self._idx_pairs()), ttnn.uint32)
        stage = ttnn.zeros(
            (1, 1, _ceil(kvl, TILE), self.s.idx_dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.dev,
            memory_config=DRAM,
        )
        qsa_q4.idx_page_gather(self.chain.idx, tab, stage)
        ttnn.deallocate(tab)
        return stage

    @property
    def pidx(self):
        """``paged_idx.PagedIdx`` of the decode chain this prefill writes into (QWEN4_PAGED_IDX); None = the static per-lane index slab (``chain.idx`` / ``chain.idx_flat``).  With it set ``chain.idx`` is the
        pool ``[pages, 1, 32, 128]`` and ``chain.idx_flat`` is None: the slab paths of ``index_state`` / ``_write_blocks`` / ``score`` must not run.
        """
        return getattr(self.chain, "pidx", None)

    def close(self):
        self.free_prepared()
        for x in (self.w_proj, self.w_out, self.ring_flat):
            ttnn.deallocate(x)
