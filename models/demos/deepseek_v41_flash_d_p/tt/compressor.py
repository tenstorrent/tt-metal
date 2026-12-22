# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 KV compressor of a KV-source layer (reference/ds41_ref.py:_compressor; inference Compressor +
Indexer key path) on the SP x TP mesh, and the served caches it writes (serving_contract.md "KV cache":
1_compress_kv_r<r>, 2_index_k_r<r> / 4_index_k_r1, ...).

    kv = x wkv^T, gate = x wgate^T [S, 512] fp32 (x = attn_norm, fp32, no act quant; bf16 weights as stored)
    ratio 2: groups of 2 tokens from position 0; latent_j = sum_t kv_t softmax_t(gate)_t per channel; ratio 1: kv
    latent = compressor.norm(latent) (RMSNorm, fp32)
    ckv = fp4_qdq(rope(latent, pos 2 j), 16, e4m3 scale)                 the compressed KV, a group at its 1st token
    k   = fp4_qdq(rope(k_norm(latent wk^T), pos 2 j), 32, ue8m0 scale)  the index key
    out = [ckv | k] [S / r, 512 + 128]
(the released code's fp4 quant-dequant is not emulated: the device stores ckv / k in bf16 and casts to it, agent
rule 17; FIX.8)

Per chip (r, c) the input is attn_norm's column split [1, 1, S/SP, H/TP] fp32 TILE, natural row blocks (mesh row
r = positions [start + r S/SP, ...)); every start is a multiple of 32 and S/SP is even, so groups never straddle
a chip row and no group is pending at a chunk start (serving_contract.md "Compressor state").

    x [S/SP, H/TP] fp32 @ the chip's K rows of [wkv | wgate]^T (bf16, HiFi4, fp32 acc; ``ttnn.linear``)
                        -> tt/common.tp_sum (all_gather + SFPU add, exact fp32, K-30) -> [S/SP, 1024] replicated
    ratio 2: ttnn.reshape [S/SP / 2, 2048] = [kv_0 | g_0 | kv_1 | g_1] per pair -> slices; the pair softmax per
                        channel as torch computes it (max, exp(g - max), sum, divide; fp32 SFPU) -> kv_0 w_0 +
                        kv_1 w_1 (fp32 SFPU)
    tt/norm.TtDistributedRmsNorm(split=False) compressor.norm (fp32 SFPU)
    (a) tt/rope.rope_deinterleaved at the groups' positions (cos / sin from the load-time compressed-row table,
        positions r j) -> ckv bf16
    (b) ttnn.linear wk^T [512 -> 128] (replicated, bf16 as stored, HiFi4, fp32 acc) -> k_norm (fp32) -> RoPE ->
        k bf16
ROPE_IMPL=on (P.17, the default): (a) / (b) through ONE stock rotary_embedding_indexed each (tt/rope.rope_stock) on
bf16 (the latent cast once; k_norm writes bf16), every weight in checkpoint order; the paragraph below is the off
path.
The rope dims of every producing weight (wkv / wgate rows, compressor.norm, wk's input columns, wk's rows and
k_norm for the key) are permuted at load to [even | odd] (tt/rope.deinterleave_perm), so RoPE is the exact fp32
SFPU composition and returns the reference's interleaved order (DS41-15). The latent stays fp32 up to the bf16
cast (ATTN_GLUE=on: the rope's last ops write bf16, re-interleaved by a PairPerm matmul).

The served caches (``TtServedRows``): bf16 ROW_MAJOR [.., rows / r, width], one 32-token record (32 / r compressed
rows of the full width, the contract's shard [1, 1, 32 / r, width]) per ND shard round-robin over the DRAM banks
(tt/served.py). A compressed row j holds tokens [r j, r j + r). Writes go through the window cache's path
(server-order rows by ttnn.embedding from the load-time index row, then update_padded_kv_cache) in compressed rows;
a ratio-2 start (a multiple of 16 rows) takes the op's metadata path (DS41-54). Compressed KV TP-dedup (W / TP token
stripes), index keys TP-replicated (the plan). Rows of groups not complete by actual_end ((j + 1) r > end) are zero;
the last record ships whole with them zeroed.

INDEX_K_SERVED=fp8_row192 (P.39, the default; owner 2026-11-06, Blaze decode compatibility): the served index keys are
Blaze decode's indexer key cache rows, uint8 [.., rows / r, 192] (``fp8_rows``: [e4m3 of key / scale | fp32 scale |
zeros]), encoded on the device from the same server-order bf16 rows (tile, stock per_token_cast_to_fp8, the
ttnn.bringup.ds41.pack_fp8_rows packer) and written by the same update_padded_kv_cache, also into the served copies of the
re-index layers that read this source's keys (``mirrors``: Blaze's REINDEX layers keep layer 20's key). The indexer
scores a persistent private copy of the keys, INDEX_K_COPY: bfp8 (P.41, the default) = one bfloat8_b TILE copy
(``k8``) the new keys are rounded into once, the served rows encoded from the chunk's bf16 keys (INDEX_K_SERVED_FROM=
bf16, P.44, the default) or from those bfp8 keys (bfp8, P.41); bf16 = the old path's
bf16 slab (``slab``), the served rows encoded from it, tiled and rounded by the indexer each chunk.

No host work in ``__call__`` / ``write``: the per-chunk inputs are integers (start, end) picking load-time tables.
"""

from __future__ import annotations

import importlib as _importlib
import math

import torch

import ttnn

# DS41-311 (PB.HG): the package attribute fresh after a runner reload
_importlib.import_module(__package__ + ".history_gather")
from . import ccl, cores, history_gather, host_alloc, index_keys
from . import mm_configs as mm
from .ccl import dealloc
from .common import DRAM, SP_AXIS, TP_AXIS, attn_compute_config, cast, tp_sum
from .cores import dm_grid, from_torch, slice_write, sub_cores, sub_cores_tiled, to_rm, to_tile
from .norm import TtDistributedRmsNorm
from .rope import GluedStarts, RowsMemo, glued_slices, pair_table, rope_stock, rot_mats
from .served import CacheSlab, alloc_served
from .settings import settings


def _upload(mesh, t, dtype, layout, dims=None):
    return from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=DRAM,
        mesh_mapper=(
            ttnn.ReplicateTensorToMesh(mesh)
            if dims is None
            else ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=dims)
        ),
    )


class CompressRope:
    """cos / sin of the compressed rows' positions r j for j in [0, max_seq / r): [1, 1, J, R/2] fp32 ROW_MAJOR
    (ROPE_IMPL=on: [1, 1, J, R] bf16 in the Meta pair order, tt/rope.pair_table, + the trans-mat), replicated, built once at load (the reference's own fp32 table: torch.polar of fp32(pos x freq)). ``rows(g0,
    n)`` slices compressed rows [g0, g0 + n) on the device (any offset: ROW_MAJOR), tiles them and splits them over
    the SP axis, so mesh row r gets the groups of its natural token block."""

    def __init__(self, mesh, freqs: torch.Tensor, max_seq: int, ratio: int):
        from models.demos.deepseek_v41_flash_d_p.reference.ds41_ref import rope_table

        j = -(-max_seq // (32 * ratio)) * 32
        rot = rope_table(freqs.float(), torch.arange(j) * ratio)  # complex64 [J, R/2]
        self.mesh, self.rows_max, self.half, self.ratio = mesh, j, freqs.numel(), ratio
        assert self.half % 32 == 0, f"rope half width {self.half} is not a tile multiple"
        # ROPE_IMPL (P.17): [J, R] bf16 pair tables for tt/rope.rope_stock
        c2, s2 = pair_table(rot)
        self.width = 2 * self.half
        self.cos = _upload(mesh, c2.reshape(1, 1, j, self.width), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        self.sin = _upload(mesh, s2.reshape(1, 1, j, self.width), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        self.trans, _ = rot_mats(mesh)
        self.pairs = None
        self.memo = RowsMemo()  # INDEXER_GLUE (P.16): once per (g0, n) for every source layer

    def free(self, *ts) -> None:
        """Release rows from ``rows``: freed unless memoized (INDEXER_GLUE=on)."""
        self.memo.free(*ts)

    def rows(self, g0: int, n: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """cos, sin of compressed rows [g0, g0 + n), the mesh row's natural block. Release them with ``free``."""
        return self.memo.get((g0, n), lambda: self._rows(g0, n))

    def _rows(self, g0: int, n: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        sp = self.mesh.shape[SP_AXIS]
        from .page_copy import dyn

        if (
            dyn("rows") and not isinstance(g0, GluedStarts) and n % (32 * sp) == 0
        ):  # PB.7C / MB.2: one start is one glued piece (the slice's start would key a program on the position)
            g0 = GluedStarts(((int(g0), int(n)),))
        glued = isinstance(g0, GluedStarts)  # PB.7B: the glued chunk's pieces (tt/packed_glued.py)
        if glued:
            assert g0.rows == n and n % (32 * sp) == 0 and all(s + k <= self.rows_max for s, k in g0), (g0, n)
        else:
            assert n % (32 * sp) == 0 and g0 + n <= self.rows_max, (g0, n, sp, self.rows_max)
        out = []
        fast = glued and dyn("rows")  # PB.7C: the glued pieces as runtime values (each chip its rows)
        rows = None
        if fast:  # NC.7: cos and sin in ONE native program (the same pieces; tt/lane_rows.py)
            from .lane_rows import glued_rows_many

            rows = glued_rows_many([self.cos, self.sin], g0, n)
        for ti, t in enumerate((self.cos, self.sin)):
            if fast:
                sl = rows[ti]
            elif glued:
                sl = glued_slices(t, g0, self.width)
            else:
                sl = ttnn.slice(
                    t, [0, 0, g0, 0], [1, 1, g0 + n, self.width], memory_config=DRAM, sub_core_grids=sub_cores(t)
                )
            tl = ttnn.to_layout(sl, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(sl))
            dealloc(sl)
            if sp > 1 and not fast:
                part = ttnn.mesh_partition(tl, dim=2, cluster_axis=SP_AXIS, memory_config=DRAM)
                dealloc(tl)
                tl = part
            out.append(tl)
        return out[0], out[1]


WINDOW = 128  # the sparse table's window region: 128 carry rows (tt/attention.WINDOW)


def static_tables() -> bool:
    """STATIC_TABLES=on (P.21): one persistent sparse-attention table per KV source (``AttnTable``)."""
    return settings.get("STATIC_TABLES") == "on"


def ckv_bfp4() -> bool:
    """CKV_FORMAT=bfp4_rows (FIX.8): the attention table's history as 320 B bfloat4_b row records (``AttnTable``)."""
    return settings.get("CKV_FORMAT") == "bfp4_rows"


def history_only() -> bool:
    """The attention table holds the compressed history alone (no window region of its own): CKV_FORMAT=bfp4_rows,
    or CKV_FORMAT=bf16 with WINDOW_KV_FORMAT=bf16_tiles (P.38: each layer's window is its per-chip bf16 region, read by
    the sdpa fork as kv_window next to the bf16 table, KV_WINDOW)."""
    return ckv_bfp4() or settings.get("WINDOW_KV_FORMAT") == "bf16_tiles"


BFP4_ROW_BYTES = 320  # 512 values: the 32 shared exponents twice + 256 bytes of nibbles (ttnn.bringup.ds41.ckv_bfp4)
BFP4_ROW_VALUES, BFP4_GROUP = 512, 16
FP8_VALUES, FP8_ROW_BYTES = 128, 192  # INDEX_K_SERVED=fp8_row192 (P.39): Blaze decode's indexer key cache row


def compress_kv_served_bfp4() -> bool:
    """COMPRESS_KV_SERVED=bfp4_rows: the served compressed-KV caches hold the 320 B bfloat4_b row records (what the
    attention reads under HISTORY_FORMAT=bfp4 / CKV_FORMAT=bfp4_rows), not a bf16 copy of their values."""
    served = settings.get("COMPRESS_KV_SERVED") == "bfp4_rows"
    if served and not (ckv_bfp4() or settings.get("HISTORY_FORMAT") == "bfp4"):
        raise ValueError("COMPRESS_KV_SERVED=bfp4_rows needs HISTORY_FORMAT=bfp4 or CKV_FORMAT=bfp4_rows")
    return served


def ckv_records(mesh, rows_rm: ttnn.Tensor) -> ttnn.Tensor:
    """[.., n, 512] bf16 ROW_MAJOR rows (device, n % 32 == 0; not consumed) -> [.., n, 320] uint8 ROW_MAJOR bfloat4_b
    row records (ttnn.bringup.ds41.ckv_bfp4: SFPU round to nearest even, the bytes the attention table and the history
    gather hold for the same rows), a new DRAM interleaved tensor the caller frees."""
    shape = list(rows_rm.shape)
    assert shape[-1] == BFP4_ROW_VALUES and shape[-2] % 32 == 0, shape
    tile = to_tile(rows_rm, memory_config=DRAM)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape[:-1] + [BFP4_ROW_BYTES]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, mesh, DRAM
    )
    ttnn.bringup.ds41.ckv_bfp4(tile, out, 0, memory_config=DRAM, compact=True, max_grid=dm_grid())  # CC.1: no matmul
    STATS["encodes"] += 1
    if tile is not rows_rm:
        dealloc(tile)
    return out


# PW.1 (OWNER 2026-12-21): counters of the served compressed-KV write under COMPRESS_KV_SERVED=bfp4_rows: "encodes"
# (bf16 rows -> 320 B records, ckv_records / own_records), "row_moves" (record rows moved: a record_rows gather, an
# own block written as it is),
# "lane_record_writes" (write_lanes calls that moved a records cache's rows). Tests read the deltas.
STATS = {"encodes": 0, "row_moves": 0, "lane_record_writes": 0}


def own_records(t: ttnn.Tensor) -> ttnn.Tensor:
    """PW.1: t [1, 1, n, 512] bf16 TILE (a chip's own compressed rows, already masked; not consumed; n % 32 == 0) ->
    [1, 1, n, 320] uint8 ROW_MAJOR bfloat4_b row records (ttnn.bringup.ds41.ckv_bfp4, the same rule and bytes as
    ``ckv_records``: a record is a function of its row alone), a new DRAM tensor the caller frees. The only encode of
    the served compressed KV a chunk: every served write then moves these records as rows."""
    shape = list(t.shape)
    assert t.layout == ttnn.TILE_LAYOUT and shape[-1] == BFP4_ROW_VALUES and shape[-2] % 32 == 0, (t.layout, shape)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape[:-1] + [BFP4_ROW_BYTES]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, t.device(), DRAM
    )
    ttnn.bringup.ds41.ckv_bfp4(t, out, 0, memory_config=DRAM, compact=True, max_grid=dm_grid())  # CC.1: no matmul
    STATS["encodes"] += 1
    return out


def own_iota(mesh, tables, ratio: int) -> None:
    """PW.1 (load time): the SP row's natural compressed-row index of each of a chip's own W / r rows, kept in
    ``tables._sp_iota`` for ``tables.mask_local`` (the mask before ``own_records``; CKV_PACK_BEFORE_GATHER's table)."""
    g = tables.geo
    wr = g.w // ratio
    if wr % 32 == 0 and wr not in tables._sp_iota:
        ids = torch.arange(g.sp * wr, dtype=torch.float32).view(g.sp, 1, wr, 1)
        tables._sp_iota[wr] = _upload(mesh, ids, ttnn.float32, ttnn.TILE_LAYOUT, (0, None) if g.sp > 1 else None)


def record_rows(
    idx: ttnn.Tensor, recs: ttnn.Tensor, n_ids: int, ratio: int, keep: ttnn.Tensor | None = None
) -> ttnn.Tensor:
    """PW.1: the server-order (or lane) row gather of records: idx [.., n_ids] uint32 token offsets (a token-order index
    row: tables.srv_row, a lane's, every lane's concatenated), recs [1, 1, rows, 320] uint8 ROW_MAJOR natural-order
    records (not consumed) -> [1, 1, n_ids / ratio, 320] uint8, row i = recs[idx[ratio i] / ratio]
    (ttnn.bringup.ds41.embedding's index_stride: whole compressed rows, a byte copy). The same rows the bf16 path's
    token-width gather picks (every server-order run starts at a multiple of 32 tokens). ``keep`` (MK.1, a packed
    chunk's gathered records: [1, 1, >= rows, 1] bf16 TILE, GluedCall._ckeep): a row whose source row's keep is 0 comes
    out as zero bytes, the record of a zero row (the fork's keep option, in the same call): the 16-bit path's
    gathered-rows mask applied to the gathered records."""
    rows = int(recs.shape[-2])
    out = ttnn.bringup.ds41.embedding(
        ttnn.reshape(idx, [1, n_ids], sub_core_grids=sub_cores(idx)),
        ttnn.reshape(recs, [rows, BFP4_ROW_BYTES], sub_core_grids=sub_cores(recs)),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.uint8,
        memory_config=DRAM,
        max_grid=dm_grid(),
        index_stride=int(ratio),
        keep=keep,
    )  # [1, n_ids / ratio, 320]
    STATS["row_moves"] += 1
    flat = ttnn.reshape(out, [1, 1, n_ids // ratio, BFP4_ROW_BYTES], sub_core_grids=sub_cores(out))
    if flat.buffer_address() != out.buffer_address():
        dealloc(out)
    return flat


FUSED_ROWS = (256, 512, 640, 1024)  # KC.1: a chip's p rows the fused op takes (its SUPPORTED["rows"])
# KC.1 reach: fused op calls, records that reached a served write, calls that zeroed p rows first (process totals;
# per test file in _REACH)
FUSED_STATS = {"calls": 0, "served": 0, "masked": 0}
_REACH = {"label": None, "counts": {}}


def compressor_fused() -> bool:
    """COMPRESSOR_FUSED=on (KC.1): the KV sources' compressed-KV branch through the fused op (``fused_compress``).
    Refuses without COMPRESS_KV_SERVED=bfp4_rows or with STATIC_TABLES=on (owner: never a fallback)."""
    on = settings.get("COMPRESSOR_FUSED") == "on"
    if on and not compress_kv_served_bfp4():
        raise ValueError(
            "COMPRESSOR_FUSED=on needs COMPRESS_KV_SERVED=bfp4_rows (the fused op writes the 320 B served records); "
            "set DS41_COMPRESS_KV_SERVED=bfp4_rows or COMPRESSOR_FUSED=off"
        )
    if on and static_tables():
        raise ValueError("COMPRESSOR_FUSED=on needs STATIC_TABLES=off (no attention table: the served records only)")
    return on


def _reach_unit() -> str:
    """The gate unit's test file stem: the outermost test_*.py frame of the call stack that is not a runner (the
    resident runner's test_resident.py, the gate's test_batch.py, which run the unit's test inside them), i.e. the
    running test function (no environment read, rule 10), or "none". Names the KC.1 reach metrics only."""
    import sys

    stem, f = "none", sys._getframe(1)
    while f is not None:
        name = f.f_code.co_filename.rsplit("/", 1)[-1]
        if name.startswith("test_") and name.endswith(".py") and name not in _RUNNERS:
            stem = name[:-3]
        f = f.f_back
    return stem


_RUNNERS = ("test_resident.py", "test_batch.py")  # (the test files that run other tests in their process)


def _reach_write(lab: str) -> None:
    """The unit's reach counts under the gate's exact names. metrics.record appends F276's text tag
    (``_t<text>``, BRINGUP_POS_TOKENS) and F230's suffix after the whole name, which the gate's untagged threshold names
    (``compressor_fused_calls_<unit>``) would not match: the counts go into the task's metrics file as named (the same
    json and atomic replace as metrics.record; nothing read from the environment here, rule 10)."""
    import json
    import os
    import time

    from models.demos.common.bringup.core import metrics

    if metrics.in_precompile_collect_pass():
        return
    c = _REACH["counts"][lab]
    task = metrics.record_task()
    p = metrics._path(task)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(p.read_text()) if p.exists() else {"task": task, "metrics": {}}
    t = time.strftime("%Y-%m-%dT%H:%M:%S")
    for kind, key in (("calls", "calls"), ("records_served", "served")):
        data["metrics"][f"compressor_fused_{kind}_{lab}"] = {"value": c[key], "t": t}
    tmp = p.with_suffix(f".{os.getpid()}.reach.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, p)


def reach_flush() -> None:
    """Write the current unit's exact reach counts (a test calls it at its end; ``_reach`` writes at powers of two)."""
    if _REACH["label"] is not None:
        _reach_write(_REACH["label"])


def _reach(kind: str) -> None:
    """KC.1 reach (metrics compressor_fused_calls_<unit> / compressor_fused_records_served_<unit>): count one fused
    call / one served write of its records. Written to the metrics file when a count reaches a power of two and when
    the unit changes (a few host file writes a test, never one a call; exact at those points)."""
    FUSED_STATS[kind] += 1
    if kind not in ("calls", "served"):
        return
    lab = _reach_unit()
    c = _REACH["counts"].setdefault(lab, {"calls": 0, "served": 0})
    c[kind] += 1
    prev = _REACH["label"]
    if prev != lab:
        if prev is not None:
            _reach_write(prev)
        _REACH["label"] = lab
    if c[kind] & (c[kind] - 1) == 0:  # 1, 2, 4, 8, ...
        _reach_write(lab)


class FusedRecords:
    """KC.1 (COMPRESSOR_FUSED=on): the fused op's records of a chip's own compressed rows, [1, 1, n, 320] uint8
    ROW_MAJOR (each chip its SP row's natural block; the rows the write drops already zero), what PW.1's encode
    (``TtCompressor.records`` / the packed own_records) would give. Every served write takes them in place of the
    encode; the caller frees them with ``free``."""

    __slots__ = ("records",)

    def __init__(self, records: ttnn.Tensor):
        self.records = records

    def free(self) -> None:
        dealloc(self.records)


def fused_compress(
    p: ttnn.Tensor, norm_w: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor, valid: int, eps: float
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """KC.1: the native C++ op ttnn.operations.ds41_kv_compressor (NP.1) on every chip of the mesh, ONE ``valid`` for
    every chip (a runtime arg, not in the program key: one program for every value; no per-chip valid, OV-161: the
    model zeroes p rows where a chip's keep differs). p [1, 1, rows, 1024 | 512] fp32 TILE (the SP row's tokens,
    TP-replicated); cos / sin [1, 1, n, 64] bf16 TILE; norm_w [1, 1, 1, 512] bf16 ROW_MAJOR. Returns (latent [1, 1,
    n, 512] bf16 TILE, records [1, 1, n, 320] uint8 ROW_MAJOR), new DRAM tensors the caller frees. No matmul (copy +
    SFPU compute): the whole grid (rule 18 caps matmul cores only); never inside a gather-hide region."""
    from ttnn.operations.ds41_kv_compressor import ds41_kv_compressor

    assert not cores.in_region(), "COMPRESSOR_FUSED: the op takes the whole grid; never inside a gather-hide region"
    latent, records = ds41_kv_compressor(p, norm_w, cos, sin, valid=int(valid), eps=eps)
    _reach("calls")
    return latent, records


def bfp4_rows_decode(raw: torch.Tensor) -> torch.Tensor:
    """Host: 320-byte records uint8 [.., 320] -> the values they hold, float32 [.., 512] (copy A's exponent per
    16-value group, sign-magnitude nibbles m: (-1)^s (m / 4) 2^(E - 127); harness / serving boundary)."""
    r = raw.reshape(-1, BFP4_ROW_BYTES).to(torch.int64)
    n = r.shape[0]
    exp = r[:, : BFP4_ROW_VALUES // BFP4_GROUP].repeat_interleave(BFP4_GROUP, dim=1)
    packed = r[:, 2 * (BFP4_ROW_VALUES // BFP4_GROUP) :]
    code = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(n, BFP4_ROW_VALUES)
    mag = (code & 0x7).to(torch.float32)
    sign = torch.where((code & 0x8) != 0, -1.0, 1.0)
    out = sign * (mag / 4.0) * torch.pow(2.0, (exp - 127).to(torch.float32))
    return out.reshape(*raw.shape[:-1], BFP4_ROW_VALUES)


def index_k_fp8() -> bool:
    """INDEX_K_SERVED=fp8_row192 (P.39, owner 2026-11-06): the served index keys as Blaze decode's 192-byte rows."""
    return settings.get("INDEX_K_SERVED") == "fp8_row192"


def compress_kv_alias() -> bool:
    """COMPRESS_KV_SERVE=alias: the compressed-KV reuse layers' 1_compress_kv_r2 / 3_compress_kv_r1 table entries are
    their KV source's records (no slab allocated or written for them). False (sources): those configs list the KV
    sources only."""
    return settings.get("COMPRESS_KV_SERVE") == "alias"


def reindex_alias() -> bool:
    """REINDEX_SERVE=alias (P.42, owner 2026-11-07): the re-index layers' 4_index_k_r1 table entries are their key
    source's (layer 20's) records; no mirror slab is allocated or written. False (copy, P.39): mirrors written."""
    return settings.get("REINDEX_SERVE") == "alias"


_COPY_NOTED = set()


def index_k_copy() -> str:
    """INDEX_K_COPY (P.41, owner 2026-11-07) as it applies: "bfp8" (one bfloat8_b copy of the index keys, the served
    rows encoded from it) needs INDEX_K_FORMAT=bfp8 (the indexer scores that copy as it is) and INDEX_K_SERVED=
    fp8_row192 (no served bf16 slab to score); with any other value of either the bf16 copy is kept (logged once)."""
    want = settings.get("INDEX_K_COPY")
    if want != "bfp8":
        return want
    fmt, served = settings.get("INDEX_K_FORMAT"), settings.get("INDEX_K_SERVED")
    if fmt == "bfp8" and served == "fp8_row192":
        return "bfp8"
    if (fmt, served) not in _COPY_NOTED:
        _COPY_NOTED.add((fmt, served))
        from loguru import logger

        logger.info(
            f"INDEX_K_COPY=bfp8 falls back to the bf16 index-key copy: INDEX_K_FORMAT={fmt} / INDEX_K_SERVED={served} "
            "need it (bfp8 needs INDEX_K_FORMAT=bfp8 and INDEX_K_SERVED=fp8_row192)"
        )
    return "bf16"


def index_k_source() -> str:
    """INDEX_K_SOURCE (P.76, owner 2026-11-18) as it applies: "served" (the indexer scores the served 192-byte rows,
    decoded per chunk into a shared buffer, tt/index_keys.py; no private copy) needs INDEX_K_SERVED=fp8_row192 and
    INDEX_K_FORMAT=bfp8 (the ring scores bfloat8_b keys); otherwise "private" (INDEX_K_COPY's copy, logged once)."""
    want = settings.get("INDEX_K_SOURCE")
    if want != "served":
        return want
    fmt, served = settings.get("INDEX_K_FORMAT"), settings.get("INDEX_K_SERVED")
    if fmt == "bfp8" and served == "fp8_row192":
        return "served"
    if ("source", fmt, served) not in _COPY_NOTED:
        _COPY_NOTED.add(("source", fmt, served))
        from loguru import logger

        logger.info(
            f"INDEX_K_SOURCE=served falls back to private: INDEX_K_FORMAT={fmt} / INDEX_K_SERVED={served} (served needs "
            "INDEX_K_FORMAT=bfp8 and INDEX_K_SERVED=fp8_row192)"
        )
    return "private"


def cast_core_limit(mesh) -> int:
    """The most cores the stock per_token_cast_to_fp8 (one core a 32-row block, picked by the op) may run on. P1.6d
    (agent rule 18, owner 2026-12-01: only matmuls are capped): a non-matmul op, so the whole grid; CORE_CAPS=op:
    MAX_WORKER_CORES (the limit before P1.6d)."""
    if cores.in_region():  # (a gather-hide region: its compute sub-device; CORE_CAPS=op removed in CU.1)
        return cores.max_worker_cores(mesh)
    g = mesh.compute_with_storage_grid_size()
    return g.x * g.y


def _check_cast_cores(mesh, n: int, loop_blocks: bool = False) -> None:
    """``loop_blocks`` (GP.2, outside a gather-hide region only): more 32-row blocks than cores is fine, the stock
    cast's split_work_to_cores gives a core several blocks on the whole grid (a non-matmul op, agent rule 18)."""
    if loop_blocks and not cores.in_region():
        return
    blocks = -(-n // 32)
    limit = cast_core_limit(mesh)
    assert blocks <= limit, f"per_token_cast_to_fp8 would run {blocks} cores (> {limit})"


def fp8_rows(mesh, rows_rm: ttnn.Tensor, loop_blocks: bool = False) -> ttnn.Tensor:
    """[1, 1, n, 128] bf16 ROW_MAJOR keys (device; not consumed) -> [1, 1, n, 192] uint8 ROW_MAJOR Blaze rows: tiled
    (capped), the stock per_token_cast_to_fp8 (round_scale_to_power_of_two=False: scale = clamp(amax, 1e-4, 3e38) x
    fp32(1 / 448), values times the TF32 reciprocal, e4m3 truncated toward zero) and ttnn.bringup.ds41.pack_fp8_rows
    ([e4m3 | fp32 scale | zeros]; all-zero pad rows stay zero). The cast's TILE path runs one core per 32 x 128 block
    and takes no grid: n / 32 blocks must stay within MAX_WORKER_CORES (agent rule 18; 8x4: 10 / 20 rows of tiles)."""
    tile = ttnn.to_layout(rows_rm, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(rows_rm))
    out = fp8_rows_tile(mesh, tile, loop_blocks)
    if tile is not rows_rm:
        dealloc(tile)
    return out


def fp8_rows_tile(mesh, tile: ttnn.Tensor, loop_blocks: bool = False) -> ttnn.Tensor:
    """``fp8_rows`` of keys already tiled: [1, 1, n, 128] bf16 TILE (device; not consumed) -> [1, 1, n, 192] uint8
    ROW_MAJOR Blaze rows (INDEX_K_COPY=bfp8: the chunk's bf16 keys, or under INDEX_K_SERVED_FROM=bfp8 the bfp8 keys
    typecast to bf16, exact; the cast takes bf16 / fp32 only)."""
    _check_cast_cores(mesh, tile.shape[-2], loop_blocks)
    e4m3, scale = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(
        tile, memory_config=DRAM, round_scale_to_power_of_two=False
    )
    out = ttnn.bringup.ds41.pack_fp8_rows(e4m3, scale, memory_config=DRAM, max_grid=dm_grid())
    dealloc(e4m3)
    dealloc(scale)
    return out


def fp8_rows_decode(raw: torch.Tensor) -> torch.Tensor:
    """Host: 192-byte rows uint8 [.., 192] -> the values they hold, float32 [.., 128] (e4m3 x the fp32 scale, exact;
    harness / serving boundary, never in a forward)."""
    v = raw[..., :FP8_VALUES].contiguous().view(torch.float8_e4m3fn).double()
    sc = raw[..., FP8_VALUES : FP8_VALUES + 4].contiguous().view(torch.float32).double()
    return (v * sc).float()


def _alloc_zeroed(mesh, shape: list[int], dtype) -> ttnn.Tensor:
    """A zeroed TILE tensor ``shape`` ``dtype`` in DRAM, interleaved, replicated (load time): allocated, then the
    served caches' zero fill (tt/served.py; capped to MAX_WORKER_CORES on a Galaxy). A bfloat8_b page of zeros is 0."""
    from .served import zero_fill

    t = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, mesh, DRAM)
    zero_fill(t)
    return t


class AttnTable:
    """STATIC_TABLES=on (P.21, fusion report item 3): the sparse-attention table of one KV source and slot, allocated
    once with the source's served compressed cache and kept:

        rows [0, hist)                 the compressed history in natural order: group j at row j (hist = the cache's
                                       token capacity / r), the same bf16 rows as the served cache
        rows [base, base + 128 + S)    the window region (base = hist): [carry 128 | chunk S] of the layer running
                                       its attention (the source's compressed layers run in order and reuse it)

    [1, 1, hist + 128 + S, 512] bf16 ROW_MAJOR, replicated (every chip reads any row). Kept in step with the served
    cache by ``TtServedRows``: its device ``write`` appends the chunk's rows (the replicated natural-order rows it was
    given) with one slice_write, its host ``load_host`` writes the loaded rows the same way. A top-k id j is then the
    table row j as it is, and the window index lists are load-time lists offset by ``base`` (``index``). The shape
    never changes between chunks.

    CKV_FORMAT=bfp4_rows (FIX.8): ``buf`` is the history alone, [1, 1, hist, 320] uint8 ROW_MAJOR bfloat4_b row records
    written by ttnn.bringup.ds41.ckv_bfp4 (``append_tiles``: the compressor's gathered bf16 tiles, rounded to nearest even;
    it returns the rounded bf16 rows for the served cache), and ``win`` the window region [1, 1, 128 + S, 512] bf16
    (base 0): sparse_sdpa's ROW_BFP4 reads the two, the index list [window ids | top-k ids] as built, not compacted.
    WINDOW_KV_FORMAT=bfp8_blocks: no ``win``; the layers' window region is tt/attention.WindowTables.window_blocks.
    CKV_FORMAT=bf16 with WINDOW_KV_FORMAT=bf16_tiles (P.38, ``history_only``): ``buf`` is the bf16 history alone,
    [1, 1, hist, 512] (base 0), the window each layer's per-chip bf16 region (or, where a chip owns < 128 rows,
    tt/attention.WindowTables.window_rows), read by the sdpa fork as BF16 + kv_window (lists not compacted)."""

    def __init__(self, mesh, tables, hist: int, width: int):
        g = tables.geo
        self.mesh, self.width = mesh, width
        self.tables = tables  # (the chunk geometry of its window region and lists)
        self.hist = hist
        self.bfp4 = ckv_bfp4()
        self.win = None
        if self.bfp4:
            self.base, self.rows = 0, WINDOW + g.chunk
            self.buf = ttnn.zeros(
                [1, 1, hist, BFP4_ROW_BYTES],
                dtype=ttnn.uint8,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=DRAM,
            )
            if settings.get("WINDOW_KV_FORMAT") == "bf16":  # bfp8_blocks: tt/attention.WindowTables.window_blocks
                self.win = ttnn.zeros(
                    [1, 1, self.rows, width],
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh,
                    memory_config=DRAM,
                )
        else:
            # (P.38, history_only: CKV_FORMAT=bf16 + WINDOW_KV_FORMAT=bf16_tiles: no window region in the table)
            self.base, self.rows = (0, hist) if history_only() else (hist, hist + WINDOW + g.chunk)
            self.buf = ttnn.zeros(
                [1, 1, self.rows, width],
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=DRAM,
            )
        assert self.rows < (1 << 31), self.rows
        self.index = tables.index_lists(self.base)  # {start class: window ids + base}, chip (r, c) its query rows

    def _put(self, rows_rm: ttnn.Tensor, row0: int) -> None:
        """bf16 rows at row0 of the window region (bfp4_rows) or of the whole table (bf16)."""
        dst = self.win if self.bfp4 else self.buf
        n = rows_rm.shape[-2]
        assert rows_rm.shape[-1] == self.width and 0 <= row0 and row0 + n <= self.rows, (rows_rm.shape, row0, self.rows)
        slice_write(rows_rm, dst, [0, 0, row0, 0], [1, 1, row0 + n, self.width], [1, 1, 1, 1])

    def append(self, rows_rm: ttnn.Tensor, g0: int) -> None:
        """History: compressed rows [g0, g0 + n) = rows_rm [1, 1, n, 512] bf16 ROW_MAJOR, replicated (device)."""
        assert not self.bfp4, "CKV_FORMAT=bfp4_rows: the history is written by append_tiles"
        assert g0 + rows_rm.shape[-2] <= self.hist, (g0, rows_rm.shape, self.hist)
        self._put(rows_rm, g0)

    def append_tiles(self, rows_tile: ttnn.Tensor, g0: int, rounded: bool = True):
        """CKV_FORMAT=bfp4_rows: history rows [g0, g0 + n) from rows_tile [1, 1, n, 512] bf16 TILE (n % 32 == 0,
        replicated; not consumed) as row records; ``rounded``: also return their bf16 values (TILE, the caller frees).
        """
        assert self.bfp4 and g0 + rows_tile.shape[-2] <= self.hist, (self.bfp4, g0, rows_tile.shape, self.hist)
        return ttnn.bringup.ds41.ckv_bfp4(
            rows_tile, self.buf, g0, rounded=rounded, memory_config=DRAM, max_grid=dm_grid()
        )

    def put_records(self, records: ttnn.Tensor, g0: int) -> None:
        """CKV_FORMAT=bfp4_rows, CKV_PACK_BEFORE_GATHER=on (P.11): history rows [g0, g0 + n) from gathered row
        records [1, 1, n, 320] uint8 ROW_MAJOR (replicated; not consumed): one slice_write, the same bytes as
        ``append_tiles`` of their rows."""
        n = records.shape[-2]
        assert self.bfp4 and g0 + n <= self.hist and records.shape[-1] == BFP4_ROW_BYTES, (g0, records.shape, self.hist)
        slice_write(records, self.buf, [0, 0, g0, 0], [1, 1, g0 + n, BFP4_ROW_BYTES], [1, 1, 1, 1])

    def put_window(self, carry: ttnn.Tensor, kv_rm: ttnn.Tensor) -> None:
        """The window region = [carry 128 | chunk S] (device; both bf16 ROW_MAJOR, replicated, not consumed)."""
        assert carry.shape[-2] == WINDOW and kv_rm.shape[-2] == self.rows - self.base - WINDOW, (
            carry.shape,
            kv_rm.shape,
        )
        self._put(carry, self.base)
        self._put(kv_rm, self.base + WINDOW)

    def rows_copy(self, a: int, b: int) -> ttnn.Tensor:
        """DECODER_SKIP=decode (P.51): a copy of the history rows of groups [a, b) as stored (bfp4_rows: their 320 B
        records; bf16: the rows), for ``restore`` (device; never a full-range slice, K-1)."""
        assert 0 <= a < b <= self.hist and b - a < self.buf.shape[-2], (a, b, self.hist)
        w = self.buf.shape[-1]
        return ttnn.slice(self.buf, [0, 0, a, 0], [1, 1, b, w], memory_config=DRAM, sub_core_grids=sub_cores(self.buf))

    def restore(self, rows: ttnn.Tensor, a: int) -> None:
        """Writes ``rows_copy``'s rows back at group ``a`` (consumed): the table's rows there as they were."""
        n, w = rows.shape[-2], self.buf.shape[-1]
        slice_write(rows, self.buf, [0, 0, a, 0], [1, 1, a + n, w], [1, 1, 1, 1])
        dealloc(rows)

    def load_host(self, rows: torch.Tensor, g0: int) -> None:
        """Host boundary: compressed rows [n, 512] of groups [g0, g0 + n) (a loaded prefix). CKV_FORMAT=bfp4_rows:
        encoded on the device like a chunk's rows (the served rows hold bfp4-rounded values: the same records), n
        padded to whole tiles with zero rows (groups past the prefix, written again by their own chunk)."""
        n = rows.shape[0]
        if not n:
            return
        if self.bfp4:
            pad = -(-n // 32) * 32
            assert g0 + pad <= self.hist, (g0, n, self.hist)
            x = torch.zeros(pad, self.width)
            x[:n] = rows.float().reshape(n, self.width)
            t = _upload(self.mesh, x.reshape(1, 1, pad, self.width).to(torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            self.append_tiles(t, g0, rounded=False)
            dealloc(t)
            return
        t = _upload(
            self.mesh, rows.reshape(1, 1, -1, self.width).to(torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT
        )
        self.append(t, g0)
        dealloc(t)

    def free(self) -> None:
        for t in [self.buf, *([self.win] if self.win is not None else []), *self.index.values()]:
            if t.is_allocated():
                dealloc(t)
        self.index = {}


class TtServedRows:
    """One served compressed-row cache of one layer and slot (``width`` values per compressed row, ``ratio`` tokens
    per row): a slab [1, 1, rows / r, width] bf16 ROW_MAJOR per chip of a served-cache tensor (tt/served.py), ND-sharded
    one 32-token record (32 / r compressed rows) per shard, the contract's record. ``dedup``: TP-dedup
    (update_padded_kv_cache's sp x tp order: token g on mesh row (g / W) % SP, column (g mod W) / (W / TP), compressed
    row j at the local row of its first token / r); else SP-sharded, TP-replicated (row (g / W) % SP, local row
    ((g / S) W + g mod W) / r). ``slab``: a (slot, layer) of the serving engine's cache tensor; None = a tensor of its
    own (the ladder). ``rows`` counts local TOKEN rows (rows / r compressed rows per chip). ``write`` runs per chunk on
    the device; ``*_host`` is the harness / serving boundary.

    Writes: the chunk's rows in the server's order (the token-order index row of tables.srv, applied to token-width
    pieces, then viewed as compressed rows: every SP run of the server order starts at a multiple of 32), then
    update_padded_kv_cache in compressed rows. A ratio-2 start is a multiple of 16 rows, which the op's scalar path
    refuses; its metadata path (start / valid / slot as 1-element device tensors sliced from load-time tables,
    tt/served.DeviceScalars) works in page rows (DS41-54).

    ``fp8`` (index keys, INDEX_K_SERVED=fp8_row192, P.39): ``slab`` (the argument) is the served cache of 192-byte
    rows, uint8 [.., rows / r, 192] (``served``); ``self.slab`` is then this cache's own bf16 compute copy of the keys
    (the old path's slab, never served, which the indexer reads), and every write also encodes the same server-order
    rows into ``served`` and every ``mirrors`` slab (the served copies of the re-index layers that read these keys;
    None = an own tensor each, the ladder).

    INDEX_K_COPY=bfp8 (P.41, ``index_k_copy``; with ``fp8``): no bf16 slab. ``self.k8`` is the private copy instead,
    [1, 1, rows / r, 128] bfloat8_b TILE, DRAM interleaved (the same local rows, i.e. the same block-cyclic order, as
    the slab), which the indexer scores as it is. A write tiles the chunk's server-order rows and rounds them once to
    bfloat8_b (ttnn.bringup.ds41.bfp_round, nearest even, the rule the indexer applied to the slab before): start % S == 0
    in place at the chips' common tile row (every SP row's rows are its own W block at local row (start / S) W / r);
    any other start (a follow-up, the pulled-back last chunk: the chunk's rows then sit at a different local row on
    the c_start SP row, 16 rows off a tile for a ratio-2 start at 32 mod 64) through ``_region``. The served rows are
    encoded (``fp8_rows_tile``) per INDEX_K_SERVED_FROM: bf16 (P.44, the default) from the chunk's tiled bf16 keys,
    fp8(key) as Blaze's writer; bfp8 (P.41) from the bfp8 keys typecast to bf16 (exact), fp8(bfp8(key)).

    INDEX_K_SOURCE=served (P.76, ``k_served``; with ``fp8``, the default): neither slab nor k8. A write encodes the
    chunk's bf16 keys into the served rows (and the mirrors) only; the indexer decodes the served rows into the
    shared bfloat8_b buffer of (crows, ``layer``) (tt/index_keys.py) and scores that.

    ``bfp4_served`` (COMPRESS_KV_SERVED=bfp4_rows, compressed KV only): ``self.slab`` is the served cache of 320-byte
    bfloat4_b row records, uint8 [.., rows / r, 320] (the engine's slab, or an own tensor), the bytes the history
    gather and the attention table hold for the same rows. PW.1 (OWNER 2026-12-21, the default): the compressor
    encodes each chip's own rows once (``own_records``) and every write moves those records as rows: ``write_records``
    (own block; start % S == 0 as it is, else gathered over SP), ``write`` / ``write_lanes`` given uint8 natural-order
    records (``record_rows``: the server-order / lane gather of whole records, index_stride r), no encode inside the
    write. ``write`` given bf16 rows still encodes the server-order rows (``ckv_records``: a host-side tool's path,
    the bytes the record path must equal). The history gather (HISTORY_FORMAT=bfp4) moves the records as they are;
    a host read decodes them (``bfp4_rows_decode``). No bf16 copy of the compressed rows exists."""

    def __init__(
        self,
        mesh,
        tables,
        max_seq: int,
        width: int,
        ratio: int,
        dedup: bool,
        slab: CacheSlab | None = None,
        attn_table: bool = False,
        fp8: bool = False,
        mirrors: list | None = None,
        layer: int | None = None,
        bfp4_served: bool = False,
    ):
        assert width % ratio == 0 and 32 % ratio == 0, (width, ratio)
        assert not (fp8 and (dedup or attn_table or width != FP8_VALUES)), (fp8, dedup, attn_table, width)
        assert not (bfp4_served and (fp8 or width != BFP4_ROW_VALUES)), (bfp4_served, fp8, width)
        self.bfp4_served = bool(bfp4_served)
        self.mesh, self.tables, self.geo = mesh, tables, tables.geo
        if self.bfp4_served:  # PW.1: the own-row iota of TtCompressor.records' mask (made once, with the caches)
            own_iota(mesh, tables, ratio)
        g = self.geo
        self.width, self.ratio, self.tok_width = width, ratio, width // ratio
        self.tp_axis = TP_AXIS if (dedup and g.tp > 1) else None
        self.stripe = g.stripe if self.tp_axis is not None else g.w  # tokens per chip per W block
        self.owners = g.n if self.tp_axis is not None else g.sp  # chips holding distinct stripes
        self.rows = -(-max_seq // g.chunk) * self.stripe  # local token rows per chip
        self.crows = self.rows // ratio  # local compressed rows per chip
        self.max_seq = self.rows * self.owners
        self.fp8 = fp8
        self.served, self.mirrors = None, []
        self.k8 = None  # INDEX_K_COPY=bfp8 (P.41): the private bfloat8_b copy in place of the bf16 slab
        # INDEX_K_SOURCE=served (P.76): no private copy at all; the indexer decodes the served rows into the shared
        # buffer of (crows, key_layer) (tt/index_keys.py); ``serial`` tells caches apart in that buffer's record
        self.k_served = fp8 and index_k_source() == "served"
        self.key_layer = layer
        self.serial = index_keys.new_serial()
        if fp8:  # P.39: the served 192-byte rows (the engine's slab or an own tensor), the bf16 compute copy as slab
            self.served = slab if slab is not None else self._own_fp8(dedup)
            self.mirrors = [m if m is not None else self._own_fp8(dedup) for m in (mirrors or [])]
            for m in (self.served, *self.mirrors):
                assert (m.rows, m.width) == (self.crows, FP8_ROW_BYTES), (m.rows, m.width, self.crows)
            slab = None
            if self.k_served:
                index_keys.acquire(self)
            elif index_k_copy() == "bfp8":
                self.k8 = _alloc_zeroed(mesh, [1, 1, self.crows, width], ttnn.bfloat8_b)
        if self.k8 is None and not self.k_served:
            # (COMPRESS_KV_SERVED=bfp4_rows: the slab's rows are 320-byte records, uint8)
            slab_width = BFP4_ROW_BYTES if self.bfp4_served else width
            slab_dtype = ttnn.uint8 if self.bfp4_served else ttnn.bfloat16
            if slab is None:  # (an own slab: its rows rounded up to a tile and a whole chunk's stripe, DS41-289)
                unit = math.lcm(32, self.stripe // ratio)  # (update_padded_kv_cache: rows % the chip's chunk rows)
                own_rows = -(-self.crows // unit) * unit
                slab = CacheSlab(
                    alloc_served(mesh, slab_width, own_rows, 32 // ratio, 1, dedup=dedup, dtype=slab_dtype), owned=True
                )
                assert (slab.rows, slab.width) == (own_rows, slab_width), (slab.rows, slab.width, own_rows, slab_width)
            else:
                assert (slab.rows, slab.width) == (self.crows, slab_width), (
                    slab.rows,
                    slab.width,
                    self.crows,
                    slab_width,
                )
                assert slab.tensor.dtype == slab_dtype, (slab.tensor.dtype, slab_dtype)
        self.slab = slab  # (None under INDEX_K_COPY=bfp8 and INDEX_K_SOURCE=served)
        self.version = 0  # bumped by every write (INDEXER_GLUE=on: tt/sparse_attention.ChunkMemo keys on it)
        # STATIC_TABLES=on (P.21): a KV source's compressed KV keeps the sparse-attention table of its readers in step
        self.table = AttnTable(mesh, tables, self.max_seq // ratio, width) if attn_table and static_tables() else None
        assert not (attn_table and ckv_bfp4() and self.table is None), "CKV_FORMAT=bfp4_rows needs STATIC_TABLES=on"
        # STATIC_TABLES=off, HISTORY_GATHER=rows (P.74): the persistent gather buffer of this cache's size, shared by
        # every source / slot / chunk of that size (tt/history_gather.py), held while an attention that reads this
        # source runs in the model's mode (``hold_history``: the state's build and use_decoder_skip; never per chunk)
        self.history_rows = None
        self.history_key = None  # P.75: (rows, source layer) when HISTORY_GATHER_HIDE=on (a buffer per source)
        self._history_tails = ()
        self.history_gathered = attn_table and not static_tables() and settings.get("HISTORY_GATHER") == "rows"
        self.history_gathered = self.history_gathered and g.n > 1
        if ratio > 1:  # metadata-path values (load time): starts / valid ends in compressed rows, slot ids
            self._pos = tables.scalars(32 // ratio, max_seq // 32 + 1)
            slots = max(
                s.slots for s in ([slab] if slab is not None else []) + ([self.served] if fp8 else []) + self.mirrors
            )
            self._slot = tables.scalars(1, slots)

    def hold_history(self, on: bool, layer: int | None = None) -> None:
        """P.74 (STATIC_TABLES=off, HISTORY_GATHER=rows): hold (or let go of) the shared gather buffer of this
        cache's size (owners x slab rows; tt/history_gather.py). A no-op for a cache whose history is not gathered.
        P.75 (HISTORY_GATHER_HIDE=on, ``layer`` = the source layer): the buffer of this source (key (rows, layer),
        shared by every user) and the small tail buffers instead."""
        if not self.history_gathered:
            return
        if on and self.history_rows is None:
            self.history_rows = self.owners * self.slab.rows
            hide = layer is not None and settings.get("HISTORY_GATHER_HIDE") == "on"
            self.history_key = (self.history_rows, int(layer)) if hide else None
            hs = self.stripe // self.ratio
            self._history_tails = (hs, 2 * hs) if hide else ()
            self._history_bfp4 = history_gather.bfp4_on()  # P.77: HISTORY_FORMAT at the buffers' allocation
            history_gather.acquire(
                self.mesh,
                self.history_rows,
                self.history_key,
                owners=self.owners,
                tails=self._history_tails,
                bfp4=self._history_bfp4,
            )
        elif not on and self.history_rows is not None:
            history_gather.release(
                self.mesh,
                self.history_rows,
                self.history_key,
                owners=self.owners,
                tails=self._history_tails,
                bfp4=self._history_bfp4,
            )
            self.history_rows = self.history_key = None
            self._history_tails = ()

    def _own_fp8(self, dedup: bool) -> CacheSlab:
        """An own served tensor of 192-byte rows (the ladder: no engine cache)."""
        t = alloc_served(self.mesh, FP8_ROW_BYTES, self.crows, 32 // self.ratio, 1, dedup=dedup, dtype=ttnn.uint8)
        return CacheSlab(t, owned=True)

    # ------------------------------------------------------------------ per chunk (device)
    def _put(self, slab: ttnn.Tensor, start: int, end: int) -> None:
        """slab [1, 1, W / r, width] bf16 ROW_MAJOR per SP row (the server's order) -> token positions [start, end) of
        the cache, the last record whole (its rows past the complete groups are zero in ``slab``). ``fp8``: the same
        rows encoded once (``fp8_rows``) into the served cache and every mirror too. INDEX_K_COPY=bfp8: ``_put8``."""
        self.version += 1
        if self.k8 is not None:
            self._put8(slab, start, end)
            return
        if self.bfp4_served:  # COMPRESS_KV_SERVED=bfp4_rows: the rows' records (the same bytes in any row order)
            records = ckv_records(self.mesh, slab)
            self._put_into(self.slab, records, start, end)
            dealloc(records)
            return
        if self.k_served:  # P.76: only the served rows (fp8(key), as Blaze's writer and P.44)
            rows8 = fp8_rows(self.mesh, slab)
            for target in (self.served, *self.mirrors):
                self._put_into(target, rows8, start, end)
            dealloc(rows8)
            return
        self._put_into(self.slab, slab, start, end)
        if not self.fp8:
            return
        rows8 = fp8_rows(self.mesh, slab)
        for target in (self.served, *self.mirrors):
            self._put_into(target, rows8, start, end)
        dealloc(rows8)

    def _put8(self, slab: ttnn.Tensor, start: int, end: int) -> None:
        """INDEX_K_COPY=bfp8 (P.41): ``slab`` (as ``_put``'s) -> its rows rounded once to bfloat8_b into ``k8`` -> the
        served 192-byte rows (and the mirrors'), encoded per INDEX_K_SERVED_FROM: bf16 (P.44, the default) from the
        chunk's tiled bf16 rows (the bfp_round input; Blaze's writer encodes the bf16 key), bfp8 (P.41) from those bfp8
        values (k8's rows typecast to bf16, exact)."""
        g, r = self.geo, self.ratio
        wr = g.w // r  # compressed rows a chunk writes on each chip
        c, q = divmod(start, g.chunk)
        row0 = c * wr  # the chips' common local row of W block c (a tile row: wr % 32 == 0, TtIndexer asserts it)
        from_bf16 = settings.get("INDEX_K_SERVED_FROM") == "bf16"
        tile = ttnn.to_layout(slab, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(slab))
        k8 = None
        if q == 0:  # every SP row's rows are its own W block c: in place at row0 on every chip
            ttnn.bringup.ds41.bfp_round(tile, out=self.k8, row0=row0, max_grid=dm_grid())
            if not from_bf16:
                k8 = self._k8_rows(row0, row0 + wr)
        else:  # the region rounds the chunk's rows into k8 itself
            if not from_bf16:  # the chunk's rows in the server's order, rounded as the region rounds them (per row)
                k8 = ttnn.bringup.ds41.bfp_round(tile, ttnn.bfloat8_b, memory_config=DRAM, max_grid=dm_grid())
            self._region(slab, start, end, c, q)
        if from_bf16:  # P.44: fp8(key), the stock cast of the bf16 key; the tiled rows are a per-chunk transient
            rows8 = fp8_rows_tile(self.mesh, tile)
            if tile is not slab:
                dealloc(tile)
        else:  # P.41: fp8(bfp8(key))
            if tile is not slab:
                dealloc(tile)
            kb = ttnn.typecast(k8, ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores_tiled(k8))  # exact
            self._k8_free(k8)
            rows8 = fp8_rows_tile(self.mesh, kb)
            dealloc(kb)
        for target in (self.served, *self.mirrors):
            self._put_into(target, rows8, start, end)
        dealloc(rows8)

    def _k8_rows(self, lo: int, hi: int) -> ttnn.Tensor:
        """Local rows [lo, hi) of ``k8`` (bfloat8_b TILE; release with ``_k8_free``). A full-range slice is a new
        wrapper over k8's own buffer (K-1, DS41-52: a capacity of one chunk, or of two read as one region)."""
        return ttnn.slice(
            self.k8, [0, 0, lo, 0], [1, 1, hi, self.width], memory_config=DRAM, sub_core_grids=sub_cores(self.k8)
        )

    def _k8_free(self, t: ttnn.Tensor) -> None:
        if t.buffer_address() != self.k8.buffer_address():
            dealloc(t)

    def _region(self, slab: ttnn.Tensor, start: int, end: int, c: int, q: int) -> None:
        """INDEX_K_COPY=bfp8, start % S != 0: the chunk's rows land in W blocks c and c + 1 of every chip (local rows
        [c W / r, (c + 2) W / r), tile rows on every chip), at a row of its own on the c_start SP row (a ratio-2 start
        at 32 mod 64: 16 rows off a tile). Those rows of ``k8`` read back (bfloat8_b -> bf16 is exact) as a ROW_MAJOR
        region, the chunk written into it by update_padded_kv_cache as into the slab (start and end shifted by c S:
        the same local rows, offset by c W / r), then rounded back in place: the old rows are bfp8 values already, so
        their re-rounding is an identity (each 16-value group keeps its exponent: a rounded maximum stays in
        [2^e, 2^(e + 1))). Only follow-ups and the pulled-back last chunk take this path."""
        g, r = self.geo, self.ratio
        wr = g.w // r
        row0 = c * wr
        n = min(2 * wr, self.crows - row0)
        old = self._k8_rows(row0, row0 + n)
        ob = ttnn.typecast(old, ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores_tiled(old))
        self._k8_free(old)
        rm = to_rm(ob, memory_config=DRAM)
        if rm is not ob:
            dealloc(ob)
        region = CacheSlab(rm, owned=True)  # [1, 1, n, 128] bf16 ROW_MAJOR, interleaved (one slot, one layer)
        self._put_into(region, slab, start - c * g.chunk, end - c * g.chunk)
        tile = ttnn.to_layout(rm, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(rm))
        ttnn.bringup.ds41.bfp_round(tile, out=self.k8, row0=row0, max_grid=dm_grid())
        if tile is not rm:
            dealloc(tile)
        region.free()

    def _put_into(
        self, target: CacheSlab, slab: ttnn.Tensor, start: int, end: int, window: tuple | None = None
    ) -> None:
        """``window`` (PB.GAP, PACKED_CWRITE_FAST=on; ratio > 1 only): (first row, rows) of ``slab`` written as if that
        slice were the input (update_padded_kv_cache's input row window: the offset is a runtime value, not hashed)."""
        args = dict(layer_idx=target.row, num_layers=target.layers, cluster_axis=SP_AXIS, tp_axis=self.tp_axis)
        if window is not None:
            assert self.ratio != 1, "the input row window is the op's tensor form (ratio > 1)"
            args.update(input_row_offset=int(window[0]), input_rows=int(window[1]))
        if self.ratio == 1:
            ttnn.bringup.ds41.update_padded_kv_cache(
                target.tensor,
                slab,
                slot_idx=target.slot,
                kv_actual_global=start,
                valid_global=end,
                **args,
                max_grid=dm_grid(),
            )
            return
        slot = self._slot.at(target.slot)
        kv = self._pos.at(start // 32)  # start / r
        valid = self._pos.at(-(-end // 32))  # ceil32(end) / r: the last record's rows (zero past the groups)
        ttnn.bringup.ds41.update_padded_kv_cache(
            target.tensor, slab, slot, kv, valid_global=valid, **args, max_grid=dm_grid()
        )
        for t in (slot, kv, valid):
            self._slot.release(t) if t is slot else self._pos.release(t)

    def write(
        self,
        rows_rm: ttnn.Tensor,
        start: int,
        end: int,
        table: bool = True,
        idx: ttnn.Tensor | None = None,
        keep: ttnn.Tensor | None = None,
    ) -> None:
        """rows_rm [1, 1, S / r, width] bf16 ROW_MAJOR, the chunk's compressed rows in natural order, replicated, rows
        of incomplete groups zero: token positions [start, end) into the cache (the last record whole). ``table``
        False: the attention table was written already (CKV_FORMAT=bfp4_rows: AttnTable.append_tiles). ``idx`` (PB.3A,
        a packed chunk's lane): the server-order index row to read rows_rm with (the lane's tokens first; the
        caller's, not released here) instead of the start's own. ``keep`` (MK.1, records only): record_rows' keep."""
        g = self.geo
        assert start % 32 == 0 and start < end <= start + g.chunk and end <= self.max_seq, (start, end, self.max_seq)
        k = (start % g.chunk) // 32
        if rows_rm.dtype == ttnn.uint8:  # PW.1: natural-order records (bfp4_served): row moves only
            assert self.bfp4_served and self.table is None, "PW.1: records go to a records cache without a table"
            self._write_gathered_records(rows_rm, start, end, idx, k, keep)
            return
        assert keep is None, "MK.1: keep is a records write's"
        own = idx is None
        if own:
            idx = self.tables.srv_row(k)  # GLUE_FOLD=on (P.19): sliced once per start for the chunk's writes
        rows = ttnn.bringup.ds41.embedding(
            ttnn.reshape(idx, [1, g.w], sub_core_grids=sub_cores(idx)),
            ttnn.reshape(rows_rm, [g.chunk, self.tok_width], sub_core_grids=sub_cores(rows_rm)),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=DRAM,
            max_grid=dm_grid(),
        )
        if own:
            self.tables.release_srv(idx)
        slab = ttnn.reshape(rows, [1, 1, g.w // self.ratio, self.width], sub_core_grids=sub_cores(rows))
        self._put(slab, start, end)
        if self.table is not None and table:  # STATIC_TABLES=on (P.21): the same rows into the table, natural order
            self.table.append(rows_rm, start // self.ratio)
        view = slab.buffer_address() == rows.buffer_address()  # a reshape may return a view (K-1, DS41-52)
        dealloc(rows)
        if not view:
            dealloc(slab)

    def _write_gathered_records(self, recs: ttnn.Tensor, start: int, end: int, idx, k: int, keep=None) -> None:
        """PW.1: recs [1, 1, S / r, 320] uint8, the chunk's natural-order records (every chip the same; rows of
        incomplete groups / pad the records of zero rows) -> the server's order (``record_rows`` through the start's
        index row, or ``idx``) -> token positions [start, end). The same bytes as ``write`` of the bf16 rows."""
        g = self.geo
        own = idx is None
        if own:
            idx = self.tables.srv_row(k)
        slab = record_rows(idx, recs, g.w, self.ratio, keep)  # [1, 1, W / r, 320]
        if own:
            self.tables.release_srv(idx)
        self.version += 1
        self._put_into(self.slab, slab, start, end)
        dealloc(slab)

    def write_records(self, rec: ttnn.Tensor, start: int, end: int) -> None:
        """PW.1 (COMPRESS_KV_SERVED=bfp4_rows): rec [1, 1, W / r, 320] uint8 ROW_MAJOR = the SP row's own block of the
        chunk's records (``own_records``; rows of incomplete groups / pad: the records of zero rows; not consumed) ->
        token positions [start, end). start % S == 0: the server's order of SP row r is its own block (srv_row(0)), so
        the records go to the cache as they are; else they are gathered over SP (320 B a row) and moved into the
        server's order (``record_rows``). No encode."""
        g = self.geo
        assert self.bfp4_served and self.table is None, "PW.1: a records cache without an attention table"
        assert rec.dtype == ttnn.uint8 and list(rec.shape)[-2:] == [g.w // self.ratio, BFP4_ROW_BYTES], rec.shape
        assert start % 32 == 0 and start < end <= start + g.chunk and end <= self.max_seq, (start, end, self.max_seq)
        if start % g.chunk == 0:
            self.version += 1
            self._put_into(self.slab, rec, start, end)
            STATS["row_moves"] += 1
            return
        gathered = ccl.all_gather(rec, 2, SP_AXIS) if g.sp > 1 else rec
        self._write_gathered_records(gathered, start, end, None, (start % g.chunk) // 32)
        if gathered is not rec:
            dealloc(gathered)

    def lanes_ok(self, other: "TtServedRows") -> bool:
        """``write_lanes`` may write ``other`` in the same call as this cache (one geometry and one write path)."""
        g, h = self.geo, other.geo
        return (
            (h.chunk, h.w, h.sp, h.tp) == (g.chunk, g.w, g.sp, g.tp)
            and (other.width, other.ratio, other.fp8, other.k_served)
            == (self.width, self.ratio, self.fp8, self.k_served)
            and other.k8 is None
            and other.table is None
            and other.mesh is self.mesh
            # (PW.1: a records cache takes records rows, moved as they are: every cache of a call one format)
            and other.bfp4_served == self.bfp4_served
        )

    @staticmethod
    def write_lanes(
        items: list,
        rows_rm: ttnn.Tensor,
        idx_all: ttnn.Tensor,
        group: int | None = None,
        loop_blocks: bool = False,
        keep: ttnn.Tensor | None = None,
    ) -> None:
        """PACKED_HOST_FAST=on (PB.3K): ``write(rows_rm, start, end, idx=lane index row)`` for several caches at once
        (a packed chunk's segments: each its own slot's cache of one layer, ``items`` [(cache, start, end)], every
        pair ``lanes_ok``). ONE row gather through ``idx_all`` ([1, 1, 1, n W] per chip: the caches' lane index rows
        concatenated in ``items`` order), ONE fp8 encode of every cache's rows (index keys), then per cache a slice of
        its rows and its update_padded_kv_cache writes. The same bytes as n ``write`` calls: the gather picks rows,
        the encode is per row (per_token_cast_to_fp8, pack_fp8_rows). ``group``: at most that many caches' rows an
        encode (the cast's one-core-per-32-row-block path stays within MAX_WORKER_CORES; None: all at once). ``keep``
        (MK.1, records rows only): the lane gather's keep (record_rows)."""
        c0 = items[0][0]
        g, n = c0.geo, len(items)
        cr = g.w // c0.ratio
        for c, start, end in items:
            assert c0.lanes_ok(c) and c.k8 is None and c.table is None, "write_lanes: one geometry, no k8 / table"
            assert start % 32 == 0 and start < end <= start + g.chunk and end <= c.max_seq, (start, end, c.max_seq)
        from .glued_derive import cwrite_fast

        assert (rows_rm.dtype == ttnn.uint8) == c0.bfp4_served, "PW.1: a records cache takes records rows only"
        assert keep is None or rows_rm.dtype == ttnn.uint8, "MK.1: keep is a records write's"
        if cr % 32 == 0 and settings.get("PACKED_SEG_WRITES") == "multi":  # PF.4: one call a target role
            return TtServedRows._write_lanes_multi(items, rows_rm, idx_all, group, loop_blocks, keep)
        if cwrite_fast() and c0.ratio != 1 and cr % 32 == 0:
            return TtServedRows._write_lanes_window(items, rows_rm, idx_all, group, keep)
        rows = TtServedRows._lane_rows(c0, idx_all, rows_rm, n, keep)
        width = BFP4_ROW_BYTES if rows_rm.dtype == ttnn.uint8 else c0.width
        slab = ttnn.reshape(rows, [n, 1, cr, width], sub_core_grids=sub_cores(rows))
        if slab.buffer_address() != rows.buffer_address():
            dealloc(rows)

        def part(t: ttnn.Tensor, j: int, m: int = 1) -> ttnn.Tensor:
            w = int(t.shape[-1])
            return ttnn.slice(t, [j, 0, 0, 0], [j + m, 1, cr, w], memory_config=DRAM, sub_core_grids=sub_cores(t))

        r8 = []  # (first cache, [m, 1, cr, 192] the encoded rows of caches [first, first + m))
        if c0.fp8:  # the caches' 192-byte rows, ``group`` caches an encode ([1, 1, m W / r, 192])
            g = n if group is None else max(1, int(group))
            for j0 in range(0, n, g):
                m = min(g, n - j0)
                src = slab if m == n else part(slab, j0, m)
                flat = ttnn.reshape(src, [1, 1, m * cr, c0.width], sub_core_grids=sub_cores(src))
                rows8 = fp8_rows(c0.mesh, flat)
                if flat.buffer_address() != src.buffer_address():
                    dealloc(flat)
                if src is not slab:
                    dealloc(src)
                t8 = ttnn.reshape(rows8, [m, 1, cr, FP8_ROW_BYTES], sub_core_grids=sub_cores(rows8))
                if t8.buffer_address() != rows8.buffer_address():
                    dealloc(rows8)
                r8.append((j0, m, t8))

        for j, (c, start, end) in enumerate(items):
            c.version += 1  # (as ``_put``)
            if not c.k_served:
                s = part(slab, j)
                c._put_into(c.slab, s, start, end)
                dealloc(s)
            if c.fp8:
                j0, m, t8 = next(x for x in r8 if x[0] <= j < x[0] + x[1])
                s8 = t8 if m == 1 else part(t8, j - j0)
                for target in (c.served, *c.mirrors):
                    c._put_into(target, s8, start, end)
                if s8 is not t8:
                    dealloc(s8)
        dealloc(slab)
        for _, _, t8 in r8:
            dealloc(t8)

    @staticmethod
    def _lane_rows(
        c0: "TtServedRows", idx_all: ttnn.Tensor, rows_rm: ttnn.Tensor, n: int, keep: ttnn.Tensor | None = None
    ) -> ttnn.Tensor:
        """The lanes' row gather: cache j's server-order rows at [j W / r, (j + 1) W / r) of the result. bf16 rows
        ([1, 1, S / r, width]): the token-width embedding, [n W, tok_width]. PW.1, records ([1, 1, S / r, 320] uint8,
        a records cache): ``record_rows``, [1, 1, n W / r, 320], whole records moved (no encode)."""
        g = c0.geo
        if rows_rm.dtype == ttnn.uint8:
            STATS["lane_record_writes"] += 1
            return record_rows(idx_all, rows_rm, n * g.w, c0.ratio, keep)
        return ttnn.bringup.ds41.embedding(
            ttnn.reshape(idx_all, [1, n * g.w], sub_core_grids=sub_cores(idx_all)),
            ttnn.reshape(rows_rm, [g.chunk, c0.tok_width], sub_core_grids=sub_cores(rows_rm)),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=DRAM,
            max_grid=dm_grid(),
        )  # [n W, tok_width]: cache j's server-order rows at [j W, (j + 1) W)

    @staticmethod
    def _write_lanes_window(
        items: list, rows_rm: ttnn.Tensor, idx_all: ttnn.Tensor, group: int | None, keep: ttnn.Tensor | None = None
    ) -> None:
        """PB.GAP (PACKED_CWRITE_FAST=on): ``write_lanes`` without a slice a cache: the gathered rows stay one
        [1, 1, n W / r, width] tensor (and the encoded rows one [1, 1, m W / r, 192] tensor a group) and each cache's
        update_padded_kv_cache reads its rows [j W / r, (j + 1) W / r) through the op's input row window (a runtime
        value, not in the program key: rule 20). The same bytes as ``write_lanes``'s slices (a slice is a copy of those
        rows)."""
        c0 = items[0][0]
        g, n = c0.geo, len(items)
        cr = g.w // c0.ratio
        rows = TtServedRows._lane_rows(c0, idx_all, rows_rm, n, keep)
        width = BFP4_ROW_BYTES if rows_rm.dtype == ttnn.uint8 else c0.width
        flat = ttnn.reshape(rows, [1, 1, n * cr, width], sub_core_grids=sub_cores(rows))
        if flat.buffer_address() != rows.buffer_address():
            dealloc(rows)
        r8 = []  # (first cache, caches, [1, 1, m cr, 192] the encoded rows of caches [first, first + m))
        if c0.fp8:
            gs = n if group is None else max(1, int(group))
            for j0 in range(0, n, gs):
                m = min(gs, n - j0)
                if m == n:
                    rows8 = fp8_rows(c0.mesh, flat)
                else:
                    src = ttnn.slice(
                        flat,
                        [0, 0, j0 * cr, 0],
                        [1, 1, (j0 + m) * cr, c0.width],
                        memory_config=DRAM,
                        sub_core_grids=sub_cores(flat),
                    )
                    rows8 = fp8_rows(c0.mesh, src)
                    dealloc(src)
                r8.append((j0, m, rows8))
        for j, (c, start, end) in enumerate(items):
            c.version += 1  # (as ``_put``)
            if not c.k_served:
                c._put_into(c.slab, flat, start, end, window=(j * cr, cr))
            if c.fp8:
                j0, m, t8 = next(x for x in r8 if x[0] <= j < x[0] + x[1])
                for target in (c.served, *c.mirrors):
                    c._put_into(target, t8, start, end, window=((j - j0) * cr, cr))
        dealloc(flat)
        for _, _, t8 in r8:
            dealloc(t8)

    @staticmethod
    def _write_lanes_multi(
        items: list,
        rows_rm: ttnn.Tensor,
        idx_all: ttnn.Tensor,
        group: int | None,
        loop_blocks: bool = False,
        keep: ttnn.Tensor | None = None,
    ) -> None:
        """PF.4 (PACKED_SEG_WRITES=multi): ``_write_lanes_window`` (any ratio, cr % 32 == 0) with every segment's
        write of one target role in ONE fork call: the rows of every cache gathered once ([1, 1, n W / r, width]) and
        encoded once a group (as ``_write_lanes_window``), then per (served tensor, layer row, input) one
        ttnn.bringup.ds41.update_padded_kv_cache_targets: segment j's slot, start and valid end (``_put_into``'s
        values: tokens at ratio 1, compressed rows start / r and ceil32(end) / r above) and its input rows
        [j W / r, (j + 1) W / r) as runtime args (rule 20: only the target count is in the program key). No
        per-segment slice and no DeviceScalars pick. The same bytes as ``_write_lanes_window`` / ``write_lanes``:
        each target writes the pages its own call wrote (distinct slots a call: disjoint pages)."""
        c0 = items[0][0]
        g, n = c0.geo, len(items)
        cr = g.w // c0.ratio
        rows = TtServedRows._lane_rows(c0, idx_all, rows_rm, n, keep)
        width = BFP4_ROW_BYTES if rows_rm.dtype == ttnn.uint8 else c0.width
        flat = ttnn.reshape(rows, [1, 1, n * cr, width], sub_core_grids=sub_cores(rows))
        if flat.buffer_address() != rows.buffer_address():
            dealloc(rows)
        r8 = []  # (first cache, caches, [1, 1, m cr, 192] the encoded rows of caches [first, first + m))
        if c0.fp8:
            gs = n if group is None else max(1, int(group))
            for j0 in range(0, n, gs):
                m = min(gs, n - j0)
                if m == n:
                    rows8 = fp8_rows(c0.mesh, flat, loop_blocks)  # (GP.2: blocks past the cores)
                else:
                    src = ttnn.slice(
                        flat,
                        [0, 0, j0 * cr, 0],
                        [1, 1, (j0 + m) * cr, c0.width],
                        memory_config=DRAM,
                        sub_core_grids=sub_cores(flat),
                    )
                    rows8 = fp8_rows(c0.mesh, src)
                    dealloc(src)
                r8.append((j0, m, rows8))
        calls: dict = {}  # (tensor, layer row, layers, input) -> [[(slot, start, end, input row), ..], ..]
        order: list = []
        for j, (c, start, end) in enumerate(items):
            c.version += 1  # (as ``_put``)
            puts = [] if c.k_served else [(c.slab, flat, j * cr)]
            if c.fp8:
                j0, m, t8 = next(x for x in r8 if x[0] <= j < x[0] + x[1])
                puts += [(target, t8, (j - j0) * cr) for target in (c.served, *c.mirrors)]
            for target, inp, off in puts:
                key = (target.tensor.buffer_address(), target.row, target.layers, id(inp))
                if key not in calls:
                    calls[key] = []
                    order.append((key, target.tensor, inp))
                lists = calls[key]  # (a slot at most once a call: its targets' pages never overlap)
                dst = next((x for x in lists if all(t[0] != target.slot for t in x)), None)
                if dst is None:
                    dst = []
                    lists.append(dst)
                dst.append((target.slot, start, end, off))
        r = c0.ratio
        for key, tensor, inp in order:
            for ts in calls[key]:
                ttnn.bringup.ds41.update_padded_kv_cache_targets(
                    tensor,
                    inp,
                    [t[0] for t in ts],
                    [t[1] if r == 1 else t[1] // r for t in ts],  # (``_put_into``: tokens, or start / r)
                    [t[2] if r == 1 else -(-t[2] // 32) * (32 // r) for t in ts],  # (end, or ceil32(end) / r)
                    [t[3] for t in ts],
                    cr,
                    key[1],
                    key[2],
                    SP_AXIS,
                    tp_axis=c0.tp_axis,
                    max_grid=dm_grid(),
                )
        dealloc(flat)
        for _, _, t8 in r8:
            dealloc(t8)

    def write_local(self, rows_rm: ttnn.Tensor, start: int, end: int) -> None:
        """CKV_PACK_BEFORE_GATHER=on (P.11): rows_rm [1, 1, W / r, width] bf16 ROW_MAJOR = the SP row's own block of the
        chunk's compressed rows (rows of incomplete groups zero), start % S == 0: the server's order of SP row r is
        then its own block (srv_row(0) picks it), so ``write`` without the gathered rows and the embedding. The
        attention table is not touched (``AttnTable.put_records``)."""
        g = self.geo
        assert start % g.chunk == 0 and start < end <= start + g.chunk and end <= self.max_seq, (start, end)
        assert rows_rm.shape[-2] == g.w // self.ratio and rows_rm.shape[-1] == self.width, rows_rm.shape
        self._put(rows_rm, start, end)

    # ------------------------------------------------------------------ harness / serving boundary (host)
    def _owner_shards(self, slab: CacheSlab | None = None) -> list[torch.Tensor]:
        if slab is None and self.slab is None:  # INDEX_K_COPY=bfp8: what is served (the copy is private)
            slab = self.served
        shards = (slab or self.slab).host_rows()  # [crows, width] per chip, chip-linear r TP + c
        if self.tp_axis is None:  # replicated over TP: mesh column 0's copy of every SP row
            shards = shards[:: self.geo.tp]
        return shards

    def _natural(self, shards: list[torch.Tensor], length: int) -> torch.Tensor:
        width = shards[0].shape[-1]
        hs = self.stripe // self.ratio  # compressed rows per owner stripe
        blocks = self.crows // hs
        # (an own slab's rows past crows are its tile padding, DS41-289)
        stacked = torch.stack([s[: self.crows].reshape(blocks, hs, width) for s in shards], dim=1)
        nat = stacked.reshape(blocks * self.owners * hs, width)
        return nat[: -(-length // 32) * 32 // self.ratio]

    def served_bytes(self, length: int, slab: CacheSlab | None = None) -> torch.Tensor:
        """``fp8``: the served 192-byte rows of token positions [0, ceil32(length)) in natural order, host uint8
        [ceil32(length) / r, 192] (``slab``: a mirror's). ``bfp4_served``: the 320-byte records, uint8 [.., 320]."""
        assert self.fp8 or self.bfp4_served, "served_bytes: INDEX_K_SERVED=fp8_row192 / COMPRESS_KV_SERVED=bfp4_rows"
        return self._natural(self._owner_shards(slab or self.served), length)

    def to_host(self, length: int) -> torch.Tensor:
        """Natural-order compressed rows of token positions [0, ceil32(length)): host bf16 [ceil32(length) / r,
        width]. ``fp8``: what is served, the 192-byte rows decoded (fp8_rows_decode; float32). ``bfp4_served``: the
        records decoded (bfp4_rows_decode; float32, exact in bf16)."""
        if self.fp8:
            return fp8_rows_decode(self.served_bytes(length))
        if self.bfp4_served:
            return bfp4_rows_decode(self.served_bytes(length))
        return self._natural(self._owner_shards(), length).to(torch.bfloat16)

    def load_host(self, rows: torch.Tensor, p0: int) -> None:
        """Write host compressed rows [n, width] of token positions [p0, p0 + n r) (p0 % 32 == 0) through the device
        write path (a migrated / golden prefix)."""
        g, r = self.geo, self.ratio
        assert p0 % 32 == 0, p0
        rows = rows.float().reshape(-1, self.width)
        n, per = rows.shape[0], g.chunk // r
        for a in range(0, n, per):
            m = min(per, n - a)
            nat = torch.zeros(per, self.width)
            nat[:m] = rows[a : a + m]
            t0 = p0 + a * r
            srv = g.server_rows(t0)[:, ::r] // r  # compressed rows in the server's order
            slab = _upload(
                self.mesh,
                nat[srv].reshape(g.sp, 1, g.w // r, self.width),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                (0, None),
            )
            self._put(slab, t0, t0 + m * r)
            dealloc(slab)
        if self.table is not None:  # STATIC_TABLES=on (P.21): the loaded rows into the attention table too
            self.table.load_host(rows, p0 // r)

    def free(self) -> None:
        """Frees the tensor only when it is the cache's own (never the engine's); the attention table always."""
        if self.table is not None:
            self.table.free()
            self.table = None
        self.hold_history(False)  # (P.74: the shared gather buffer goes with its last cache)
        if self.slab is not None:
            self.slab.free()
        if self.k8 is not None and self.k8.is_allocated():
            dealloc(self.k8)
        if self.k_served:
            index_keys.release(self)
            self.k_served = False
        for m in ([self.served] if self.fp8 else []) + self.mirrors:
            m.free()


def reindex_layers(cfg, layers, src: int) -> list[int]:
    """The re-index layers among ``layers`` that read KV source ``src``'s index keys (index sources that are not KV
    sources: 24 / 28 / 32 / 36 over layer 20). Blaze decode keeps a local copy of those keys under each of them (its
    REINDEX stage quantizes the producer's key from the stage payload, csa_attention/op.py:1126-1161), so
    INDEX_K_SERVED=fp8_row192 serves the same rows under them too (P.39)."""
    return [
        j
        for j in layers
        if cfg.ratio(j) and cfg.is_index_source(j) and not cfg.is_kv_source(j) and cfg.kv_source_of(j) == src
    ]


def config_names(ratio: int) -> tuple[str, str]:
    """The served config names of a KV source's compressed KV and index keys (serving_contract.md table order)."""
    return {2: ("1_compress_kv_r2", "2_index_k_r2"), 1: ("3_compress_kv_r1", "4_index_k_r1")}[ratio]


class TtCompressCaches:
    """A KV-source layer's two served caches (one slot): compressed KV (TP-dedup) and index keys (TP-replicated).
    ``slabs``: {config name: CacheSlab} of the serving engine's tensors; None = tensors of their own."""

    def __init__(
        self,
        mesh,
        tables,
        max_seq: int,
        ratio: int,
        head_dim: int,
        index_dim: int,
        slabs=None,
        mirrors=None,
        layer: int | None = None,
    ):
        """``mirrors`` (INDEX_K_SERVED=fp8_row192, P.39): one entry per re-index layer that reads these index keys
        (Blaze decode serves the same rows under it): its engine slab of the index config, or None (an own tensor)."""
        self.ratio = ratio
        self.names = config_names(ratio)
        slabs = slabs or {}
        self.ckv = TtServedRows(
            mesh,
            tables,
            max_seq,
            head_dim,
            ratio,
            dedup=True,
            slab=slabs.get(self.names[0]),
            attn_table=True,
            bfp4_served=compress_kv_served_bfp4(),
        )
        fp8 = index_k_fp8()
        self.index_k = TtServedRows(
            mesh,
            tables,
            max_seq,
            index_dim,
            ratio,
            dedup=False,
            slab=slabs.get(self.names[1]),
            fp8=fp8,
            mirrors=list(mirrors or []) if fp8 else None,
            layer=layer,  # (P.76, INDEX_K_SOURCE=served: the decoded-key buffer of this source)
        )

    def by_config(self) -> dict:
        return {self.names[0]: self.ckv, self.names[1]: self.index_k}

    def free(self) -> None:
        self.ckv.free()
        self.index_k.free()


class TtCompressor:
    """compressor step of one KV-source layer. ``__call__(x, start)``: attn_norm [1, 1, S/SP, H/TP] fp32 ->
    (ckv [1, 1, S/SP/r, head_dim], k [1, 1, S/SP/r, index_dim]) bf16 TILE, row-split, TP-replicated.
    ``write(ckv, k, start, end, caches)``: the served-cache write of the groups complete by ``end``. Does not consume
    its input."""

    def __init__(
        self, mesh, w: dict[str, torch.Tensor], cfg, ratio: int, rope: CompressRope, tables, full_rows: bool = False
    ):
        self.mesh, self.ratio, self.rope, self.tables = mesh, ratio, rope, tables
        # ATTN_SP32=on (P.10, ``full_rows``): x is the chip's own rows with whole hidden rows [1, 1, S/(SP TP), H]:
        # [wkv | wgate] replicated, the projection's whole sum over the hidden in one matmul (fp32 DEST, fp32 out),
        # then ONE all_gather over TP of the chip's rows -> [S/SP, 512 | 1024] (the SP row's block, replicated over
        # TP) in place of the TP sum; the rest as before. (Pooling 160 rows a chip would give 80 compressed rows on
        # 8x4, not whole tiles, and two 32-way gathers (ckv, k) where this takes one TP gather + the SP gathers.)
        self.full_rows = full_rows
        self.hd, self.idx = cfg.head_dim, cfg.index_dim
        assert ratio in (1, 2), ratio
        # ROPE_IMPL (P.17): every weight in checkpoint order (the stock rope reads interleaved pairs)
        perm, permk = torch.arange(self.hd), torch.arange(self.idx)
        tp = mesh.shape[TP_AXIS]
        self.ckc = attn_compute_config(mesh)  # [wkv | wgate] and wk: ATTN_FIDELITY (P.7)
        blocks = [w["wkv"].float()[perm]] + ([w["wgate"].float()[perm]] if ratio > 1 else [])
        w_t = torch.cat(blocks, dim=0).t().contiguous()  # [H, 512 | 1024]
        hidden = w_t.shape[0]
        assert hidden % (32 * tp) == 0, f"hidden {hidden} does not split into tiles over TP {tp}"
        assert torch.equal(w_t.bfloat16().float(), w_t), "compressor weights must be bf16-exact (as stored)"
        dims = (None, 2) if TP_AXIS == 1 else (2, None)
        if full_rows:
            dims = None  # replicated
        self.proj_w = _upload(mesh, w_t.reshape(1, 1, hidden, -1), ttnn.bfloat16, ttnn.TILE_LAYOUT, dims)
        # BF16_ACTIVATIONS=on (P.20, ROPE_IMPL=on): the normed latent written bf16 (the GPU code's norm(kv.to(dtype))),
        # read as is by the rope (ckv) and by wk, which writes bf16 too (the GPU code's bf16 wk)
        self.norm = TtDistributedRmsNorm(mesh, w["norm"].float()[perm], cfg.eps, split=False, dtype=ttnn.bfloat16)
        wk = w["wk"].float()[permk][:, perm].t().contiguous()  # [512 (latent, de-interleaved), 128]
        assert torch.equal(wk.bfloat16().float(), wk), "wk must be bf16-exact (as stored)"
        self.wk = _upload(mesh, wk.reshape(1, 1, self.hd, self.idx), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        # ROPE_IMPL=on: k_norm writes the bf16 the stock rope reads (its last multiply's packer rounds once)
        self.k_norm = TtDistributedRmsNorm(mesh, w["k_norm"].float()[permk], cfg.eps, split=False, dtype=ttnn.bfloat16)
        self.pool_site = None  # TINY_KERNELS (P.24): pair_pool's load-time output site (tt/host_alloc.reserve_forks)
        # COMPRESSOR_FUSED (KC.1): the fused op's norm weight [1, 1, 1, 512] bf16 ROW_MAJOR (checkpoint order, bf16-exact
        # as stored; 1 KiB, uploaded at load whatever the switch so a call-time switch needs no upload) and eps
        self.eps = float(cfg.eps)
        nw = w["norm"].float()[perm]
        self.fused_norm_exact = bool(torch.equal(nw.bfloat16().float(), nw))  # (the op reads it bf16)
        self.fused_norm_w = _upload(mesh, nw.reshape(1, 1, 1, self.hd), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        if compressor_fused():  # (raises without COMPRESS_KV_SERVED=bfp4_rows: the model refuses to build)
            self._fused_check()
        own_iota(mesh, tables, 1)  # KC.1: the SP row's token index (``_mask_p``; load time, shared with ratio 1)

    def _fused_check(self) -> None:
        """COMPRESSOR_FUSED=on: the shapes the fused op takes (its SUPPORTED; owner: no padding around a kernel limit).
        Refuses at build: a chip's rows must be in FUSED_ROWS (8x4: 2048 .. 8192-token chunks; galaxy_4x4 / loudbox_2x4 /
        quietbox_2x2 chunks give 1280 / 2560 rows a chip: COMPRESSOR_FUSED=off there), whole hidden rows (full_rows)."""
        rows = self.tables.geo.chunk // self.mesh.shape[SP_AXIS]
        assert self.fused_norm_exact, "COMPRESSOR_FUSED=on: compressor.norm must be bf16-exact (the op reads bf16)"
        if not self.full_rows or rows not in FUSED_ROWS or self.hd != 512:
            raise ValueError(
                f"COMPRESSOR_FUSED=on: the fused KV compressor takes a chip's rows in {FUSED_ROWS} with whole hidden "
                f"rows (ATTN_SP32) and head dim 512; this model has {rows} rows a chip (chunk {self.tables.geo.chunk}, "
                f"SP {self.mesh.shape[SP_AXIS]}), full_rows={self.full_rows}, head dim {self.hd}: use COMPRESSOR_FUSED=off"
            )

    def _mm(self, a: ttnn.Tensor, b: ttnn.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
        return mm.linear(a, b, site="compressor", dtype=dtype, compute_kernel_config=self.ckc, memory_config=DRAM)

    def _pool(self, p: ttnn.Tensor) -> ttnn.Tensor:
        """[1, 1, R, 2 hd] = [kv | gate] per token -> the pair-pooled latent [1, 1, R / 2, hd] fp32."""
        rows, hd = p.shape[-2], self.hd
        if p.dtype == ttnn.float32 and rows % 64 == 0:  # (TINY_KERNELS=on, its only value since CU.1)
            # TINY_KERNELS=on (P.24): ONE fork program, the chain's fp32 steps (a load-time output when reserved)
            out = host_alloc.fork_out(self.mesh, self.pool_site, [1, 1, rows // 2, hd], ttnn.float32)
            return ttnn.bringup.ds41.pair_pool(p, output_tensor=out, max_grid=dm_grid())
        pr = ttnn.reshape(p, [1, 1, rows // 2, 4 * hd], sub_core_grids=sub_cores(p))  # [kv_0 | g_0 | kv_1 | g_1]

        def col(i):
            return ttnn.slice(
                pr, [0, 0, 0, i * hd], [1, 1, rows // 2, (i + 1) * hd], memory_config=DRAM, sub_core_grids=sub_cores(pr)
            )

        kv0, g0, kv1, g1 = col(0), col(1), col(2), col(3)
        m = cores.maximum(g0, g1, memory_config=DRAM)
        e = []
        for g in (g0, g1):
            d = ttnn.subtract(g, m, dtype=ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores(g))
            e.append(ttnn.exp(d, memory_config=DRAM, sub_core_grids=sub_cores(d)))
            dealloc(d)
            dealloc(g)
        dealloc(m)
        den = ttnn.add(e[0], e[1], dtype=ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores())
        acc = None
        for kv, ei in zip((kv0, kv1), e):
            wt = ttnn.divide(ei, den, memory_config=DRAM, sub_core_grids=sub_cores(ei))
            t = ttnn.multiply(kv, wt, dtype=ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores(kv))
            for u in (wt, ei, kv):
                dealloc(u)
            if acc is None:
                acc = t
            else:
                nxt = ttnn.add(acc, t, dtype=ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores(acc))
                dealloc(acc)
                dealloc(t)
                acc = nxt
        dealloc(den)
        return acc

    def __call__(
        self, x: ttnn.Tensor, start: int, end: int | None = None, write_from: int | None = None
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """COMPRESSOR_FUSED=on (KC.1): ckv is the fused op's records (``FusedRecords``) of the rows the write keeps:
        a single-request chunk passes ``end`` / ``write_from`` (the values ``write`` gets); a packed chunk (GluedStarts)
        passes neither (MK.1: its record move masks the padding after the gather). Off: they are not read."""
        r = self.ratio
        rows = x.shape[-2]
        # PB.7B (tt/packed_glued.py): each glued piece its own start, rope only
        lanes = isinstance(start, GluedStarts)
        assert (lanes or start % 32 == 0) and rows % r == 0, (start, rows, r)
        fused = compressor_fused()
        if fused:
            self._fused_check()
        if self.full_rows:  # ATTN_SP32=on (P.10): the chip's rows' whole sum, gathered over TP (a data move)
            part = self._mm(x, self.proj_w, dtype=ttnn.float32)
            if self.mesh.shape[TP_AXIS] > 1:
                p = ccl.all_gather(part, 2, TP_AXIS)
                dealloc(part)
            else:
                p = part
            rows = p.shape[-2]
            assert rows % r == 0, (rows, r)
        else:
            # INDEXER_GLUE=on (P.16): the TP partial written in the CCL's partial dtype (bf16 under fabric_bf16: the
            # RS's input, q_a's choice, P.6), not fp32 + a typecast in tt/ccl.py
            pdt = ccl.partial_dtype(self.mesh)
            part = self._mm(x, self.proj_w, dtype=pdt)
            p = tp_sum(self.mesh, part)
            dealloc(part)
        if fused:
            return self._fused(p, start, end, write_from, lanes)
        if r > 1:
            pooled = self._pool(p)
            dealloc(p)
        else:
            pooled = p
        latent = self.norm(pooled)
        dealloc(pooled)
        n = rows // r
        cos, sin = self.rope.rows(start.scaled(r) if lanes else start // r, n * self.mesh.shape[SP_AXIS])
        return self._rope_stock(latent, cos, sin)

    def _fused(self, p: ttnn.Tensor, start, end, write_from, lanes: bool) -> tuple:
        """COMPRESSOR_FUSED=on (KC.1): p [1, 1, rows, 1024 | 512] fp32 (consumed) -> (``FusedRecords``, k): the fused op's
        records of the chip's own rows (``fused_compress``) in place of PW.1's mask + encode (``records`` / the packed
        own_records), so every served write moves them as it moved the encoded ones. The rows the stock path zeroes
        before its encode (rows of groups at or past ``end``; below ``write_from`` in a replay) differ by chip, and the
        native op takes ONE valid for the mesh (OV-161): their p rows are zeroed first (``_mask_p``; a zero row pools,
        norms and ropes to zero and encodes to the zero record), the op runs at valid n. A whole chunk (single
        request, no write_start inside it) zeroes nothing; a packed chunk neither (MK.1: record_rows' keep zeroes its
        padding rows after the gather, as for the stock encode's records).
        k: the index-key branch on the op's bf16 latent (wk -> k_norm -> stock rope), written as before."""
        r, sp = self.ratio, self.mesh.shape[SP_AXIS]
        n = p.shape[-2] // r
        if lanes:
            pm = p  # (MK.1: the packed record move applies the chunk's keep after the gather)
        else:
            assert end is not None, "COMPRESSOR_FUSED=on: a single-request chunk passes end (and write_from)"
            lo = int(start) if write_from is None else max(int(start), int(write_from))
            valid, first = int(end) // r - int(start) // r, (lo - int(start)) // r
            pm = p if valid >= n * sp and first <= 0 else self._mask_p(p, valid=valid, first=first)
        if pm is not p:
            dealloc(p)
            _reach("masked")
        cos, sin = self.rope.rows(start.scaled(r) if lanes else start // r, n * sp)
        latent, records = fused_compress(pm, self.fused_norm_w, cos, sin, n, self.eps)
        dealloc(pm)
        kp = self._mm(latent, self.wk, dtype=ttnn.bfloat16)
        dealloc(latent)
        kn = self.k_norm(kp)
        dealloc(kp)
        k = rope_stock(kn, cos, sin, self.rope.trans)
        dealloc(kn)
        self.rope.free(cos, sin)  # INDEXER_GLUE=on: the chunk's memoized rows stay
        return FusedRecords(records), k

    def _mask_p(self, p: ttnn.Tensor, valid: int, first: int = 0) -> ttnn.Tensor:
        """KC.1: p (not consumed) with the token rows of dropped groups zeroed, a new fp32 tensor: the same keep as
        ``records`` (natural compressed rows c kept iff first <= c < valid) at token rows (t kept iff first r <= t <
        valid r: whole groups, so no group pools a kept and a dropped token). One fp32 multiply (exact: x * 1, x * 0);
        the thresholds are scalars (no program per value)."""
        r = self.ratio
        iota = self.tables._sp_iota[int(p.shape[-2])]  # the SP row's natural token index (own_iota, ratio 1)
        sc = sub_cores(p)
        k = ttnn.lt(iota, float(valid * r), dtype=ttnn.float32, memory_config=DRAM, sub_core_grids=sc)
        if first > 0:
            lo = ttnn.ge(iota, float(first * r), dtype=ttnn.float32, memory_config=DRAM, sub_core_grids=sc)
            both = ttnn.multiply(k, lo, dtype=ttnn.float32, memory_config=DRAM, sub_core_grids=sc)
            for x in (k, lo):
                dealloc(x)
            k = both
        out = ttnn.multiply(p, k, dtype=ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores(p))
        dealloc(k)
        return out

    def _rope_stock(self, latent: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """ROPE_IMPL=on (P.17): the fp32 latent (consumed) -> (ckv, k) bf16 through tt/rope.rope_stock: ckv = rope of
        the latent cast to bf16; k = rope of k_norm(latent wk^T) written bf16 (wk reads the fp32 latent, as before)."""
        lb = cast(latent, ttnn.bfloat16)  # BF16_ACTIVATIONS=on: the latent itself (already bf16)
        ckv = rope_stock(lb, cos, sin, self.rope.trans)
        if lb is not latent:
            dealloc(lb)
        kp = self._mm(latent, self.wk, dtype=ttnn.bfloat16)
        dealloc(latent)
        kn = self.k_norm(kp)
        dealloc(kp)
        k = rope_stock(kn, cos, sin, self.rope.trans)
        dealloc(kn)
        self.rope.free(cos, sin)  # INDEXER_GLUE=on: the chunk's memoized rows stay
        return ckv, k

    def _gathered(self, t: ttnn.Tensor, valid: int, pre: ttnn.Tensor | None = None) -> ttnn.Tensor:
        """[1, 1, n, w] bf16 TILE row-split -> [1, 1, SP n, w] bf16 ROW_MAJOR on every chip (natural order), rows at
        or past ``valid`` zero. ``pre`` (PB.3A): the gathered rows already (not consumed)."""
        g = self._gathered_tile(t, valid, pre)
        rm = to_rm(g, memory_config=DRAM)
        if g is not t and g is not pre and rm is not g:
            dealloc(g)
        return rm

    def _gathered_tile(self, t: ttnn.Tensor, valid: int, pre: ttnn.Tensor | None = None) -> ttnn.Tensor:
        """``_gathered`` before its ROW_MAJOR: [1, 1, SP n, w] bf16 TILE (t itself on one SP row with every row valid;
        the caller frees it when it is not t). ``pre`` (PB.3A, PACKED_ATTN_ONECALL=on: one segment's rows of a
        packed chunk, gathered once and rolled to row 0 by tt/packed_onecall.py): those rows instead of t's gather
        (returned as ``pre`` when every row is valid; never freed here)."""
        g = t
        if pre is not None:
            g = pre
        elif self.mesh.shape[SP_AXIS] > 1:
            g = ccl.all_gather(t, 2, SP_AXIS)
        total = g.shape[-2]
        if valid < total:
            # ratio 1: total == the iota's rows, and a full-range slice returns a wrapper over the load-time iota's
            # buffer (DS41-52, K-1): use the iota itself then, never free it
            full = total == self.tables.iota.shape[-2]
            iota = (
                self.tables.iota
                if full
                else ttnn.slice(
                    self.tables.iota,
                    [0, 0, 0, 0],
                    [1, 1, total, 1],
                    memory_config=DRAM,
                    sub_core_grids=sub_cores(self.tables.iota),
                )
            )
            keep = ttnn.lt(  # (FIX.36: capped, rule 18)
                iota, float(valid), dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(iota)
            )
            if not full:
                dealloc(iota)
            masked = ttnn.multiply(g, keep, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(g))
            dealloc(keep)
            if g is not t and g is not pre:
                dealloc(g)
            g = masked
        return g

    def write(
        self,
        ckv: ttnn.Tensor,
        k: ttnn.Tensor,
        start: int,
        end: int,
        caches: TtCompressCaches,
        write_from: int | None = None,
        gathered: tuple | None = None,
    ) -> None:
        """The chunk's groups complete by actual_end ((j + 1) r <= end) into the served caches; the other rows of the
        chunk (an incomplete last group, pad) written as zeros. Does not consume its inputs. ``write_from`` (P.51,
        DECODER_SKIP=decode: the engine's global_write_start): no row of a position below it is written (``_write_from``),
        nothing at all when it is at or past ``end``."""
        lo = int(start) if write_from is None else max(int(start), int(write_from))
        if isinstance(ckv, FusedRecords):  # COMPRESSOR_FUSED=on (KC.1): the op's records in place of the encode
            assert gathered is None and caches.ckv.bfp4_served and caches.ckv.table is None, "KC.1: records writes only"
        if lo >= end:
            return
        pres = (None, None) if gathered is None else gathered  # PB.3A: (ckv, k) gathered rows, tt/packed_onecall.py
        if lo > start:
            for t, cache, pre in ((ckv, caches.ckv, pres[0]), (k, caches.index_k, pres[1])):
                self._write_from(t, start, lo, end, cache, pre)
            return
        valid = end // self.ratio - start // self.ratio  # complete groups of the chunk
        for t, cache, pre in ((ckv, caches.ckv, pres[0]), (k, caches.index_k, pres[1])):
            table = cache.table
            if isinstance(t, FusedRecords):  # KC.1: the fused op's records (rows past valid zero already)
                cache.write_records(t.records, start, end)
                _reach("served")
                continue
            if cache.bfp4_served and table is None and pre is None:  # PW.1: encode own rows once, move records
                rec = self.records(t, valid)
                cache.write_records(rec, start, end)
                dealloc(rec)
                continue
            if pre is not None:  # (PB.3A: the gathered path; the packed chunk's table-less served caches)
                assert table is None, "PACKED_ATTN_ONECALL=on: STATIC_TABLES=off (no attention table)"
                rm = self._gathered(t, valid, pre)
                cache.write(rm, start, end)
                if rm is not pre:
                    dealloc(rm)
                continue
            if table is not None and table.bfp4 and self.tables.packs("rows", t.shape[-2], start):
                self._write_packed(t, start, end, valid, cache)  # CKV_PACK_BEFORE_GATHER=on (P.11)
                continue
            if table is not None and table.bfp4:
                # CKV_FORMAT=bfp4_rows: the table's records from the gathered tiles; the served cache gets their bf16
                # values (the rounded rows), so serving and a later host load see what attention reads
                g = self._gathered_tile(t, valid)
                rounded = table.append_tiles(g, start // self.ratio)
                if g is not t:
                    dealloc(g)
                rm = to_rm(rounded, memory_config=DRAM)
                if rm is not rounded:
                    dealloc(rounded)
                cache.write(rm, start, end, table=False)
            else:
                rm = self._gathered(t, valid)
                cache.write(rm, start, end)
            dealloc(rm)

    def records(self, t: ttnn.Tensor, valid: int, first: int = 0) -> ttnn.Tensor:
        """PW.1: t [1, 1, W / r, 512] bf16 TILE (the chip's own compressed rows, natural block of its SP row; not
        consumed) -> rows at or past ``valid`` (natural chunk rows) and, ``first`` > 0 (an encoder replay), rows below
        ``first`` zeroed as the gathered path zeroes them (the same multiply by a 0 / 1 keep: tables.mask_local, or
        its two-sided keep) -> the records (``own_records``), [1, 1, W / r, 320] uint8, a new tensor the caller frees.
        The one encode of a write."""
        if first <= 0:
            masked = self.tables.mask_local(t, valid)
        else:
            iota = self.tables._sp_iota[int(t.shape[-2])]
            hi = ttnn.lt(iota, float(valid), dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(t))
            lo = ttnn.ge(iota, float(first), dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(t))
            keep = ttnn.multiply(hi, lo, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(t))
            for x in (hi, lo):
                dealloc(x)
            masked = ttnn.multiply(t, keep, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(t))
            dealloc(keep)
        rec = own_records(masked)
        if masked is not t:
            dealloc(masked)
        return rec

    def _rotate(self, rm: ttnn.Tensor, off: int) -> ttnn.Tensor:
        """[1, 1, n, w] ROW_MAJOR (not consumed) -> its rows rotated up by ``off`` (rows [off, n) then [0, off)), a new
        tensor: MB.2 / NC.9 two page copies in one program (the offset a runtime value), else slice + concat."""
        n, w = rm.shape[-2], rm.shape[-1]
        from .page_copy import dyn, page_copy_many

        if dyn("replay"):
            rot = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, n, w]), rm.dtype, rm.layout, rm.device(), DRAM)
            page_copy_many([(rm, rot, off, 0, n - off), (rm, rot, 0, n - off, off)])
            return rot
        head = ttnn.slice(rm, [0, 0, off, 0], [1, 1, n, w], memory_config=DRAM, sub_core_grids=sub_cores(rm))
        tail = ttnn.slice(rm, [0, 0, 0, 0], [1, 1, off, w], memory_config=DRAM, sub_core_grids=sub_cores(rm))
        rot = ttnn.concat([head, tail], dim=2, memory_config=DRAM, sub_core_grids=sub_cores(head))
        for x in (head, tail):
            dealloc(x)
        return rot

    def _write_from(
        self, t: ttnn.Tensor, start: int, lo: int, end: int, cache: TtServedRows, pre: ttnn.Tensor | None = None
    ) -> None:
        """DECODER_SKIP=decode (P.51), an encoder replay chunk [start, end) whose rows below ``lo`` (global_write_start,
        start < lo < end) are the cached prefix's: t (as ``write``'s, not consumed) -> the served cache gets only the
        groups of [lo, end): the chunk's natural-order rows shifted up by (lo - start) / r (rows from lo on first; the
        rows moved to the end lie at positions >= start + S >= ceil32(end), zeroed as pad, never written: the cache
        write stops at ceil32(end)) and written as a chunk at ``lo`` (the write path of any 32-aligned start: the
        server's order, the bf16 / fp8 / bfp8 copies). The attention table (private, not served) is written as today
        and its rows of groups [start / r, lo / r) put back as they were, so attention keeps reading the cached rows
        there. The gathered path (never the P.11 pack path), the same bytes as ``write`` for the groups it writes."""
        r = self.ratio
        assert start % 32 == 0 and lo % 32 == 0 and start < lo < end, (start, lo, end)
        if cache.bfp4_served and cache.table is None and pre is None:
            # PW.1: the own rows' records gathered over SP, rotated by (lo - start) / r as records (page copies: a
            # runtime offset), written as a chunk at lo. Masked before the encode as the bf16 path masks them: rows of
            # the chunk's incomplete groups and the rows rotated to the end (natural rows below (lo - start) / r: the
            # cache write rounds its end up to 32 page rows, so some of them are written, as zeros)
            fused = isinstance(t, FusedRecords)  # KC.1: the op's records, masked the same way (TtCompressor._fused)
            rec = t.records if fused else self.records(t, end // r - start // r, (lo - start) // r)
            gathered = ccl.all_gather(rec, 2, SP_AXIS) if self.mesh.shape[SP_AXIS] > 1 else rec
            if fused:
                _reach("served")
            elif gathered is not rec:
                dealloc(rec)
            rot = self._rotate(gathered, (lo - start) // r)
            dealloc(gathered)
            cache.write(rot, lo, end, table=False)
            dealloc(rot)
            return
        g = self._gathered_tile(t, end // r - start // r, pre)  # [1, 1, S / r, w] TILE natural order, pad rows zero
        table, src = cache.table, g
        if table is not None:
            a = start // r
            old = table.rows_copy(a, lo // r)
            if table.bfp4:  # CKV_FORMAT=bfp4_rows: the records, and their rounded bf16 values for the served rows
                src = table.append_tiles(g, a)
            else:
                full = to_rm(g, memory_config=DRAM)
                table.append(full, a)
                if full is not g:
                    dealloc(full)
            table.restore(old, a)
        rm = to_rm(src, memory_config=DRAM)
        if src is not g and rm is not src:
            dealloc(src)
        # MB.2: the rotation as two page copies (the replay offset a runtime value); NC.9: in one program
        rot = self._rotate(rm, (lo - start) // r)
        if rm is not g:
            dealloc(rm)
        if g is not t and g is not pre:
            dealloc(g)
        tile = ttnn.to_layout(rot, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(rot))
        if tile is not rot:
            dealloc(rot)
        masked = self._mask_rows(tile, end // r - lo // r)  # rows of groups past end (the moved rows too) -> 0
        if masked is not tile:
            dealloc(tile)
        shifted = to_rm(masked, memory_config=DRAM)
        if shifted is not masked:
            dealloc(masked)
        cache.write(shifted, lo, end, table=False)
        dealloc(shifted)

    def _mask_rows(self, g: ttnn.Tensor, valid: int) -> ttnn.Tensor:
        """g [1, 1, n, w] bf16 TILE (not consumed) with rows at or past ``valid`` zero (``g`` itself when none are)."""
        total = g.shape[-2]
        if valid >= total:
            return g
        full = total == self.tables.iota.shape[-2]
        iota = (
            self.tables.iota
            if full
            else ttnn.slice(
                self.tables.iota,
                [0, 0, 0, 0],
                [1, 1, total, 1],
                memory_config=DRAM,
                sub_core_grids=sub_cores(self.tables.iota),
            )
        )
        keep = ttnn.lt(  # (FIX.36: capped, rule 18)
            iota, float(valid), dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(iota)
        )
        if not full:
            dealloc(iota)
        out = ttnn.multiply(g, keep, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(g))
        dealloc(keep)
        return out

    def _write_packed(self, t: ttnn.Tensor, start: int, end: int, valid: int, cache: TtServedRows) -> None:
        """CKV_PACK_BEFORE_GATHER=on (P.11; CKV_FORMAT=bfp4_rows, start % S == 0): t [1, 1, W / r, 512] bf16 TILE (the SP
        row's own compressed rows, TP-replicated; not consumed) -> rows at or past ``valid`` zeroed -> rounded and
        packed into 320 B records here (ckv_bfp4 compact into the load-time local buffer, the rounded bf16 values
        returned) -> the served cache written locally from the rounded values -> the records all_gathered over SP
        and slice_written into the attention table. The same table bytes and served values as the gathered path."""
        n = t.shape[-2]
        tables = self.tables
        masked = tables.mask_local(t, valid)
        rounded = ttnn.bringup.ds41.ckv_bfp4(
            masked,
            tables.packed("rows", n),
            0,
            rounded=True,
            memory_config=DRAM,
            compact=True,
            max_grid=dm_grid(),
        )
        if masked is not t:
            dealloc(masked)
        gat = tables.gather_packed("rows", n)  # [1, 1, S / r, 320]
        cache.table.put_records(gat, start // self.ratio)
        if not tables.is_kept(gat):
            dealloc(gat)
        rm = to_rm(rounded, memory_config=DRAM)
        if rm is not rounded:
            dealloc(rounded)
        cache.write_local(rm, start, end)
        dealloc(rm)


def compressor_weights(ck, layer: int) -> dict[str, torch.Tensor]:
    p = f"layers.{layer}.attn."
    names = {
        "wkv": "compressor.wkv.weight",
        "wgate": "compressor.wgate.weight",
        "norm": "compressor.norm.weight",
        "wk": "indexer.wk.weight",
        "k_norm": "indexer.k_norm.weight",
    }
    return {k: ck.weight(p + v, torch.float32) for k, v in names.items() if (p + v) in ck.weight_map}


def build_compressor(mesh, ck, cfg, layer: int, max_seq: int, tables, rope: CompressRope | None = None):
    from .kv import rope_freqs

    r = cfg.ratio(layer)
    rope = rope or CompressRope(mesh, rope_freqs(cfg, layer), max_seq, r)
    return TtCompressor(mesh, compressor_weights(ck, layer), cfg, r, rope, tables)
