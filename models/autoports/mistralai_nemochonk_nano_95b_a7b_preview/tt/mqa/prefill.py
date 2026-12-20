"""Sparse MQA (DSA) prefill on the 1x4 mesh with ttnn ops.

Sharding (prefill): the chunk's query rows are split over the 4 chips (chip c takes rows c*R..c*R+R-1 of every
sub-chunk of 4R rows), each chip runs all 16 heads for its rows: the indexer scores, top-k and the masked attention
are per query row, so splitting rows divides that work by 4 with no exchange (splitting heads would repeat the
indexer and top-k on every chip). K, V and the indexer keys of all rows are computed on every chip (the caches are
replicated). wq / wo are full copies on every chip (bfp8, 2 x 12.6 MB per layer).

Selection: scores are bf16 (indexer_score_dsa); a row keeps the keys whose score is >= its 2048th largest score
(topk_large_indices + gather), i.e. ties at the threshold are kept; rows at positions < 2048 keep all causal keys.
The attention is the dense flash SDPA over [0, L) with that additive mask (compute grows with L, but it reads K/V once
per chunk instead of 2048 rows per query, which made the gather-based sparse_sdpa 5 us per query row).
"""
from __future__ import annotations

import os

import torch

import ttnn

from .. import ckpt
from . import cache as C
from . import fp8idx as FX
from . import golden as G

A_H, A_D, I_H, I_D, TOPK = 16, 256, 4, 128, 2048
NEG_INF = float("-inf")


def _hifi(fid="hifi2", fp32=True):
    f = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}[fid]
    return ttnn.WormholeComputeKernelConfig(math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=fp32,
                                            packer_l1_acc=False)


def _fid(part: str) -> str:
    """Math fidelity of the prefill's q / qI / wo projections (PROJ) and of the SDPA (SDPA); env
    NEMOCHONK_MQA_PF_<part>_FID. Default hifi4: HiFi2 truncates operand mantissas, y gain vs fp32 was 0.985 at a
    fresh 1100-token prompt (hifi4 on both: 1.00034, PCC 0.999982; job mqa_fid); cost +11 % per layer (mqa_fid_bench2,
    card: fresh 8K 23.7 -> 26.3 ms, 32K in one call 232.5 -> 258.1 ms)."""
    return os.environ.get(f"NEMOCHONK_MQA_PF_{part}_FID", "hifi4")


def _idx_cfg():
    """indexer_score_dsa compute config: its own default is HiFi2 for bf16 q x bfp8 k (fp32 DEST off: the only mode
    its LLK is validated for); NEMOCHONK_MQA_PF_IDX_FID overrides the fidelity (None = the op's default)."""
    f = os.environ.get("NEMOCHONK_MQA_PF_IDX_FID")
    return None if not f else _hifi(f, fp32=False)


def _rep(mesh, t, dtype, layout=ttnn.TILE_LAYOUT, cache_name=None):
    kw = {}
    if cache_name is not None:
        kw["cache_file_name"] = os.path.join(ckpt.CACHE, "mqa", cache_name)
    out = ttnn.as_tensor(t.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                         mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), **kw)
    if cache_name is not None:
        import glob

        from ..common import evict_page_cache

        evict_page_cache(*glob.glob(kw["cache_file_name"] + "*.tensorbin"))
    return out


def prepare_mqa_weights(mesh, block: ckpt.Block, deployed: bool = True) -> dict:
    """Prefill weights of one MQA block, replicated on every chip (cached on disk under ckpt.CACHE/mqa)."""
    from ..common import heartbeat

    with heartbeat(f"mqa weights b{block.idx}", every=20):
        return _prepare(mesh, block, deployed)


def _prepare(mesh, block, deployed):
    W = G.load_weights(block, deployed)
    tag = f"b{block.idx}_{'dep' if deployed else 'bf16'}"
    os.makedirs(os.path.join(ckpt.CACHE, "mqa"), exist_ok=True)
    ww = torch.zeros(32, 3072)
    ww[:I_H] = W["i_ww"] * G.W_SCALE
    ln = lambda v: v.reshape(1, 1, -1, 32)  # noqa: E731
    extra = {}
    if _sel32():  # sparse_prefill/sel32.py: the unscaled head weights (bf16 checkpoint values, exact); W_SCALE in fp32
        wr = torch.zeros(32, 3072)
        wr[:I_H] = W["i_ww"]
        extra["i_ww_raw"] = _rep(mesh, wr.T, ttnn.bfloat16, cache_name=f"{tag}_iwwr")
    # the key LayerNorm's weights in fp32 for NEMOCHONK_MQA_KI32 (_ln32)
    extra["i_kn_w32"] = _rep(mesh, W["i_kn_w"].reshape(1, 1, 1, -1), ttnn.float32)
    extra["i_kn_b32"] = _rep(mesh, W["i_kn_b"].reshape(1, 1, 1, -1), ttnn.float32)
    return dict(
        **extra,
        block=block.idx,
        wq=_rep(mesh, W["wq"].T, ttnn.bfloat8_b, cache_name=f"{tag}_wq"),
        wkv=_rep(mesh, torch.cat([W["wk"], W["wv"]]).T, ttnn.bfloat16, cache_name=f"{tag}_wkv"),
        wo=_rep(mesh, W["wo"].T, ttnn.bfloat8_b, cache_name=f"{tag}_wo"),
        # q-side LayerNorm affine folded into wq_b: qI = (wq_b * w) norm(h) + wq_b b
        i_wq=_rep(mesh, (W["i_wq"] * W["i_qn_w"][None, :]).T, ttnn.bfloat8_b, cache_name=f"{tag}_iwqf"),
        i_wq_b=_rep(mesh, (W["i_wq"] @ W["i_qn_b"]).reshape(1, -1), ttnn.bfloat16, cache_name=f"{tag}_iwqb"),
        i_wk=_rep(mesh, W["i_wk"].T, ttnn.bfloat16, cache_name=f"{tag}_iwk"),
        i_ww=_rep(mesh, ww.T, ttnn.bfloat16, cache_name=f"{tag}_iww"),
        i_kn_w=_rep(mesh, ln(W["i_kn_w"]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, f"{tag}_iknw"),
        i_kn_b=_rep(mesh, ln(W["i_kn_b"]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, f"{tag}_iknb"),
    )


_ROWS = {}


def _rows(mesh, n, lo, hi, width):
    """Replicated bool-like bf16 [1, 1, n, width]: 1 on rows lo..hi-1."""
    key = (n, lo, hi, width)
    if key not in _ROWS:
        m = torch.zeros(1, 1, n, width)
        m[:, :, lo:hi] = 1.0
        _ROWS[key] = ttnn.from_torch(m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                     memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                     mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    return _ROWS[key]


_ROWMASK = {}


def _rowmask(mesh, R):
    """Per-chip [1, 1, nd*R, 1] mask (column broadcast): 1 on the chip's own rows of an nd*R-row sub-chunk."""
    nd = mesh.shape[1]
    if R not in _ROWMASK:
        m = torch.zeros(nd, 1, nd * R, 1)
        for c in range(nd):
            m[c, :, c * R:(c + 1) * R] = 1.0
        _ROWMASK[R] = ttnn.from_torch(m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
    return _ROWMASK[R]


def _idx_keys(kI):
    """kI bf16 TILE [1,1,T,128] (padding rows zero) -> the cache's indexer keys: the checkpoint's fp8 e4m3 keys in bf16
    (C.IDX_FP8, fp8idx.qdq_rows: per-token pow2 scale; cached rows merged in are already fp8 values, and the qdq maps
    them to themselves) or bfp8_b."""
    if C.IDX_FP8:
        return FX.qdq_rows_tt(kI)
    return ttnn.typecast(kI, ttnn.bfloat8_b)


def _ki32() -> bool:
    return os.environ.get("NEMOCHONK_MQA_KI32", "0") != "0"


_ONES = {}


def _rowsum32(x):
    """fp32 TILE [1,1,T,128] -> [1,1,T,128], every column the row sum, to ~fp32 accuracy: x split into 3 bf16 parts
    (hi + mid + lo = x exactly), each times a 128 x 128 ones matrix (HiFi4: exact products, fp32 accumulation).
    ttnn reductions / layer_norm truncate fp32 operands to tf32 on the FPU (decode's klnx finding)."""
    mesh = x.device()
    if id(mesh) not in _ONES:
        _ONES[id(mesh)] = ttnn.from_torch(torch.ones(1, 1, I_D, I_D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                          device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                          mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    ones = _ONES[id(mesh)]
    acc, r = None, x
    for k in range(3):
        hb = ttnn.typecast(r, ttnn.bfloat16)
        if k < 2:
            r = ttnn.subtract(r, ttnn.typecast(hb, ttnn.float32))
        s = ttnn.matmul(hb, ones, dtype=ttnn.float32, compute_kernel_config=_hifi("hifi4"))
        acc = s if acc is None else ttnn.add(acc, s)
    return acc


def _ln32(x, w):
    """The indexer key LayerNorm in fp32 as the reference (golden.layernorm): mu, var by _rowsum32, the rest
    elementwise fp32 (SFPU); weights fp32 [1,1,1,128]."""
    mu = ttnn.multiply(_rowsum32(x), 1.0 / I_D)
    d = ttnn.subtract(x, mu)
    var = ttnn.multiply(_rowsum32(ttnn.multiply(d, d)), 1.0 / I_D)
    y = ttnn.multiply(d, ttnn.rsqrt(ttnn.add(var, G.I_EPS)))
    return ttnn.add(ttnn.multiply(y, w["i_kn_w32"]), w["i_kn_b32"])


def _ki_normed(w, h, lin=None):
    """LayerNorm'd indexer keys [1,1,T,128] bf16 (before _idx_keys). Default: bf16 linear (hifi4) -> layer_norm.
    NEMOCHONK_MQA_KI32=1 (opt-in): as the reference: fp32 projection, LayerNorm in fp32 (_ln32; ttnn.layer_norm's
    statistics differ: ki32_t1 3 % of the fp8 keys off the reference with the bf16 or the fp32 projection), bf16 by
    nearest-even (fp8idx.rne_bf16_tt), then the fp8 qdq."""
    if _ki32():
        kI = ttnn.linear(h, w["i_wk"], compute_kernel_config=_hifi("hifi4"), dtype=ttnn.float32)
        return FX.rne_bf16_tt(_ln32(kI, w))
    if lin is None:
        kI = ttnn.linear(h, w["i_wk"], compute_kernel_config=_hifi("hifi4"), dtype=ttnn.bfloat16)
    else:
        kI = lin(h, w["i_wk"], _hifi("hifi4"))
    return ttnn.layer_norm(kI, epsilon=G.I_EPS, weight=w["i_kn_w"], bias=w["i_kn_b"], compute_kernel_config=_hifi("hifi4"))


def prefill_index_keys(w: dict, h_rows):
    """Read-only (no cache writes): the indexer-key rows the prefill writes to the cache for these rows, by the same
    ops as mqa_prefill / _st_keys (_ki_normed: bf16 linear (hifi4) -> ttnn.layer_norm (hifi4), or fp32 into the
    layer_norm with NEMOCHONK_MQA_KI32=1) -> _idx_keys (C.IDX_FP8: fp8idx
    qdq_rows_tt, bf16 holding e4m3 values; else bfp8_b). h_rows: replicated bf16 TILE [1, 1, T, 3072] (T % 32 == 0),
    every row real. Returns TILE [1, 1, T, 128] in C.IDX_DTYPE (for decode-vs-prefill bit-identity tests)."""
    kI = _ki_normed(w, h_rows)
    return _idx_keys(kI)


def _idx_to_bf16(t):
    return t if t.dtype == ttnn.bfloat16 else ttnn.typecast(t, ttnn.bfloat16)


def _idx_q(qI):
    """qI [1,4,R,128] (fp32 when C.IDX_FP8, else bf16) -> the indexer queries: fp8 e4m3 per (token, head), or as is."""
    return FX.qdq_rows_tt(qI) if C.IDX_FP8 else qI


def _q_dtype():
    return ttnn.float32 if C.IDX_FP8 else ttnn.bfloat16  # the reference quantizes qI from fp32


DEBUG_KEEP = None  # tests: a list -> every sub-chunk's key selection is appended (see _debug_keep)


def _debug_keep(keep, first_pos, R):
    """Append (positions, bool [rows, keys]) of a sub-chunk's selection: chip c holds rows first_pos + c R + i."""
    parts = [ttnn.to_torch(t).reshape(R, -1) != 0 for t in ttnn.get_device_tensors(keep)]
    DEBUG_KEEP.append((first_pos, torch.cat(parts, 0)))


def _sel32() -> bool:
    """NEMOCHONK_MQA_SEL32: exact fp32 top-2048 (sparse_prefill/sel32.py). Default on with the fp8 indexer (its
    prerequisite; default since sel32_t5, 300247b8b2d: keep mask bit-equal to torch, y / caches identical under the
    32M row cap; sel32_model1: KL vs bf16 selection mean 1.17e-3), off with NEMOCHONK_MQA_FP8IDX=0; =0 off, =1 on.
    Was opt-in from 07946de012e: as served (KV pool clamped to its 8208-block floor, ~1.0 GiB per chip left after
    decode traces, fragmented), unpieced select() hit a DRAM OOM on a 32K prompt's last 8K chunk (rc_final at
    28cfccbdbc3, 02:53Z: 128 MB buffer, largest free block 8 MB per bank). Default on again with row pieces
    (NEMOCHONK_SEL32_PIECE, 8M elements; bit-identical, sel32_pieces1) after the served-config run rc_cand
    (25262d06128, 12-20 12:03Z): 32K and 128K prompts served, 22 API tests as before, GPQA-10 10/10."""
    v = os.environ.get("NEMOCHONK_MQA_SEL32")
    return C.IDX_FP8 if v is None else v != "0"


def _sel32_piece_rows(R, L) -> int:
    """NEMOCHONK_SEL32_PIECE (elements, default 8M; 0 = the whole sub-chunk): rows per SEL32 piece. rc_final (02:53Z)
    died in select() on a 128 MB fp32 [R, Lb] buffer (32K prompt, R 1024 x Lb 32K at the 32M row cap): as served the
    KV pool sits at its floor, ~1.0 GiB per chip is left after the decode traces, and the largest free block was 8 MB
    per bank (64 MB per chip). Pieces of <= 8M elements keep every fp32 temporary at <= 32 MB (4 MB per bank)."""
    el = int(os.environ.get("NEMOCHONK_SEL32_PIECE", str(8 << 20)))
    if el <= 0:
        return R
    return min(R, max(32, el // L // 32 * 32))


def _sel32_keep(w, hq, qI, kI, first_pos):
    """NEMOCHONK_MQA_SEL32: the exact fp32 top-2048 of the sub-chunk rows (sel32.py), in row pieces
    (_sel32_piece_rows); returns the keep mask in bf16 (1 / 0; the bf16 path's dtype: the mask built from it is the
    same bf16 0 / -inf, without the fp32 [R, Lb] keep and where output of the unpieced path)."""
    from .sparse_prefill import sel32 as SEL

    assert C.IDX_FP8, "NEMOCHONK_MQA_SEL32 needs NEMOCHONK_MQA_FP8IDX=1 (e4m3-valued qI / kI)"
    R, L = int(qI.shape[2]), int(kI.shape[2])
    wI32 = ttnn.linear(hq, w["i_ww_raw"], compute_kernel_config=_hifi("hifi4"), dtype=ttnn.float32)  # [1,1,R,32]
    wI32 = ttnn.multiply(wI32, G.W_SCALE)
    r = _sel32_piece_rows(R, L)
    keeps = []
    for a in range(0, R, r):
        b = min(R, a + r)
        qp = qI if (a == 0 and b == R) else ttnn.slice(qI, [0, 0, a, 0], [1, int(qI.shape[1]), b, int(qI.shape[3])])
        wp = wI32 if (a == 0 and b == R) else ttnn.slice(wI32, [0, 0, a, 0], [1, 1, b, int(wI32.shape[3])])
        sc32 = SEL.scores32(qp, kI, wp, first_pos + a, row_stride=R)  # chip c row i: first_pos + c R + a + i
        if qp is not qI:
            _free(qp, wp)
        k = ttnn.gt(sc32, -1e30) if L <= TOPK else SEL.select(sc32)
        _free(sc32)
        kb = ttnn.typecast(k, ttnn.bfloat16) if k.dtype != ttnn.bfloat16 else k
        if kb is not k:
            _free(k)
        keeps.append(kb)
    _free(wI32)
    if len(keeps) == 1:
        return keeps[0]
    keep = ttnn.concat(keeps, dim=2)
    _free(*keeps)
    return keep


def _sdpa_cfg(mesh, q_rows, L):
    g = mesh.compute_with_storage_grid_size()
    qc = 64 if q_rows % 64 == 0 else 32
    kc = 256 if L % 256 == 0 else (128 if L % 128 == 0 else 32)  # 512 x d=256 chunks overflow L1 with the mask
    # debug (padding A/B): force the chunk sizes, e.g. NEMOCHONK_MQA_SDPA_CHUNKS=32,32
    force = os.environ.get("NEMOCHONK_MQA_SDPA_CHUNKS")
    if force:
        qc, kc = (int(x) for x in force.split(","))
        assert q_rows % qc == 0 and L % kc == 0, (q_rows, qc, L, kc)
    return ttnn.SDPAProgramConfig(compute_with_storage_grid_size=g, q_chunk_size=qc, k_chunk_size=kc,
                                  exp_approx_mode=False)


def mqa_prefill(w: dict, h, caches: C.MQACache, page_table_row, start_pos: int, n_valid: int | None = None, *,
                reduced: bool = False, max_rows_per_chip: int = 1024):
    """One prefill chunk of one sequence.

    h: replicated bf16 TILE [1, 1, T, 3072] (T % 32 == 0), rows 0..n_valid-1 = positions start_pos ..
    start_pos+n_valid-1 (rows past n_valid are padding); any start_pos >= 0 and n_valid >= 1. Writes the chunk's K/V
    and indexer keys of the n_valid real rows into `caches`. An unaligned chunk (a = start_pos % 32 > 0) is run as
    the tile-aligned chunk from p0 = start_pos - a: its first a rows take the cached K/V/indexer keys of p0..start_pos-1
    (rewritten unchanged), their query rows are dropped. The indexer cache is tiled by 32 positions, so the rows of
    the last partial tile past n_valid are written as zeros (positions no token holds yet). Returns the per-chip partial [1, 1, T, 3072] (chip c holds its
    own query rows, zeros elsewhere; the caller all-reduces), or with reduced=True the replicated output.
    """
    if sparse_enabled():
        return _mqa_prefill_sparse(w, h, caches, page_table_row, start_pos, n_valid, reduced=reduced)
    from .sparse_prefill import stable

    if stable.enabled():
        return _mqa_prefill_stable(w, h, caches, page_table_row, start_pos, n_valid, reduced=reduced,
                                   max_rows_per_chip=max_rows_per_chip)
    mesh = h.device()
    T0 = int(h.shape[2])
    n_valid = T0 if n_valid is None else n_valid
    assert T0 % 32 == 0 and 1 <= n_valid <= T0 and start_pos >= 0
    pt = C.page_table_tensor(mesh, page_table_row)
    ck = _hifi(_fid("PROJ"))
    a = start_pos % 32
    p0 = start_pos - a
    if a:  # shift the rows down by a (row-major concat), first a rows: cached positions p0..start_pos-1
        hr = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT)
        tail = (a + T0 + 31) // 32 * 32 - a - T0
        parts = [ttnn.zeros([1, 1, a, 3072], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh), hr]
        if tail:
            parts.append(ttnn.zeros([1, 1, tail, 3072], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                    device=mesh))
        h = ttnn.to_layout(ttnn.concat(parts, dim=2), ttnn.TILE_LAYOUT)
    T = int(h.shape[2])
    nv = a + n_valid  # rows written to the caches (from p0)
    # query sub-chunks of nd*R rows, chip c takes rows [c*R, (c+1)*R) of each
    nd = mesh.shape[1]
    R = min(max_rows_per_chip, max(32, (T // nd + 31) // 32 * 32))
    S4 = nd * R
    Tp = (T + S4 - 1) // S4 * S4
    hp = h if Tp == T else ttnn.pad(h, [(0, 0), (0, 0), (0, Tp - T), (0, 0)], 0.0)
    L = p0 + Tp  # keys of positions 0 .. L-1 (rows past nv are causal-invisible padding)

    # ---- K, V, indexer keys of every row (all chips); fill the caches with the n_valid real rows
    kv = ttnn.linear(hp, w["wkv"], compute_kernel_config=_hifi("hifi4"), dtype=ttnn.bfloat16)  # [1,1,Tp,512]
    kI = _ki_normed(w, hp)
    if a:  # rows < a: the cached K|V and indexer keys of p0..start_pos-1 (where, not arithmetic: the rest of the
        # gathered tile may hold uninitialised memory)
        tkv = ttnn.to_layout(ttnn.reshape(C.gather_kv(mesh, caches, pt, 32, start=p0), [1, 1, 32, 512]),
                             ttnn.TILE_LAYOUT)
        tki = _idx_to_bf16(C.gather_idx(mesh, caches, pt, 32, start=p0))
        if Tp > 32:
            tkv = ttnn.pad(tkv, [(0, 0), (0, 0), (0, Tp - 32), (0, 0)], 0.0)
            tki = ttnn.pad(tki, [(0, 0), (0, 0), (0, Tp - 32), (0, 0)], 0.0)
        kv = ttnn.where(_rows(mesh, Tp, 0, a, 2 * A_D), tkv, kv)
        kI = ttnn.where(_rows(mesh, Tp, 0, a, I_D), tki, kI)
    if nv < Tp:  # zero the padding rows (the cache gets whole 32-row tiles)
        kI = ttnn.where(_rows(mesh, Tp, 0, nv, I_D), kI, 0.0)
    kI8 = _idx_keys(kI)
    kv_rm = ttnn.to_layout(kv, ttnn.ROW_MAJOR_LAYOUT)
    C.fill_kv(mesh, caches, kv_rm, pt, p0, nv)
    C.fill_idx(mesh, caches, kI8, pt, p0, nv)

    # ---- keys/values over [0, L) in contiguous form
    if p0 > 0:
        pre_kv = C.gather_kv(mesh, caches, pt, p0)  # [p0, 512] RM
        pre_kv = ttnn.to_layout(ttnn.reshape(pre_kv, [1, 1, p0, 512]), ttnn.TILE_LAYOUT)
        kv_all = ttnn.concat([pre_kv, kv], dim=2)
        kI_all = ttnn.concat([C.gather_idx(mesh, caches, pt, p0), kI8], dim=2)
        ttnn.deallocate(pre_kv)
    else:
        kv_all, kI_all = kv, kI8
    K = ttnn.slice(kv_all, [0, 0, 0, 0], [1, 1, L, A_D])
    V = ttnn.slice(kv_all, [0, 0, 0, A_D], [1, 1, L, 2 * A_D])

    outs = []
    for s0 in range(0, Tp, S4):
        hs = ttnn.slice(hp, [0, 0, s0, 0], [1, 1, s0 + S4, 3072])
        hq = ttnn.mesh_partition(hs, dim=2, cluster_axis=1)  # [1,1,R,3072], rows s0 + c*R ..
        q = ttnn.linear(hq, w["wq"], compute_kernel_config=ck, dtype=ttnn.bfloat16)  # [1,1,R,4096]
        q = ttnn.permute(ttnn.reshape(q, [1, R, A_H, A_D]), [0, 2, 1, 3])  # [1,16,R,256]
        # LayerNorm over 3072 by ops (ttnn.layer_norm's CBs for this width overflow L1); affine folded into i_wq
        mu = ttnn.mean(hq, dim=-1, keepdim=True)
        hc = ttnn.subtract(hq, mu)
        var = ttnn.mean(ttnn.multiply(hc, hc), dim=-1, keepdim=True)
        hn = ttnn.multiply(hc, ttnn.rsqrt(ttnn.add(var, G.I_EPS)))
        qI = ttnn.linear(hn, w["i_wq"], bias=w["i_wq_b"], compute_kernel_config=ck, dtype=_q_dtype())  # [1,1,R,512]
        qI = _idx_q(ttnn.permute(ttnn.reshape(qI, [1, R, I_H, I_D]), [0, 2, 1, 3]))  # [1,4,R,128]
        wI = ttnn.linear(hq, w["i_ww"], compute_kernel_config=_hifi("hifi4"), dtype=ttnn.bfloat16)  # [1,1,R,32]
        wI = ttnn.slice(wI, [0, 0, 0, 0], [1, 1, R, I_H])
        Lq = p0 + s0 + S4  # keys any row of this sub-chunk can see
        kIq = kI_all if Lq == L else ttnn.slice(kI_all, [0, 0, 0, 0], [1, 1, Lq, I_D])
        if _sel32():
            keep = _sel32_keep(w, hq, qI, kIq, p0 + s0)
        else:
            sc = ttnn.experimental.indexer_score_dsa(qI, kIq, ttnn.to_layout(wI, ttnn.TILE_LAYOUT),
                                                      chunk_start_idx=p0 + s0, seq_shard_axes=[1],
                                                      compute_kernel_config=_idx_cfg())  # [1,1,R,Lq] RM
            sc = ttnn.to_layout(sc, ttnn.TILE_LAYOUT)
            finite = ttnn.gt(sc, -1e30)
            if Lq > TOPK:
                idx = ttnn.experimental.topk_large_indices(ttnn.to_layout(sc, ttnn.ROW_MAJOR_LAYOUT), k=TOPK)
                last = ttnn.slice(idx, [0, 0, 0, TOPK - 1], [1, 1, R, TOPK])
                # sentinel 0xFFFFFFFF (row with < 2048 keys) -> key Lq-1, a future key of that row (score -inf)
                last = ttnn.typecast(ttnn.to_layout(last, ttnn.TILE_LAYOUT), ttnn.float32)
                last = ttnn.typecast(ttnn.minimum(last, float(Lq - 1)), ttnn.uint32)
                tau = ttnn.gather(sc, -1, last)
                keep = ttnn.logical_and(finite, ttnn.ge(sc, tau))
            else:
                keep = finite
        if DEBUG_KEEP is not None:
            _debug_keep(keep, p0 + s0, R)
        mask = ttnn.where(keep, 0.0, NEG_INF)
        mask = ttnn.typecast(mask, ttnn.bfloat16)
        Kq = K if Lq == L else ttnn.slice(K, [0, 0, 0, 0], [1, 1, Lq, A_D])
        Vq = V if Lq == L else ttnn.slice(V, [0, 0, 0, 0], [1, 1, Lq, A_D])
        o = ttnn.transformer.scaled_dot_product_attention(
            q, Kq, Vq, attn_mask=mask, is_causal=False, scale=A_D**-0.5,
            program_config=_sdpa_cfg(mesh, R, Lq), compute_kernel_config=_hifi(_fid("SDPA")))  # [1,16,R,256]
        o = ttnn.reshape(ttnn.permute(o, [0, 2, 1, 3]), [1, 1, R, A_H * A_D])
        y = ttnn.linear(o, w["wo"], compute_kernel_config=ck, dtype=ttnn.bfloat16)  # [1,1,R,3072]
        if reduced:
            y = ttnn.all_gather(y, dim=2, cluster_axis=1, topology=ttnn.Topology.Linear)
        else:
            y = ttnn.multiply(ttnn.concat([y] * nd, dim=2), _rowmask(mesh, R))
        outs.append(y)
    y = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
    if a:  # rows a .. a+T0-1 are the caller's rows
        y = ttnn.slice(ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT), [0, 0, a, 0], [1, 1, a + T0, 3072])
        y = ttnn.to_layout(y, ttnn.TILE_LAYOUT)
    elif Tp != T0:
        y = ttnn.slice(y, [0, 0, 0, 0], [1, 1, T0, 3072])
    return y


def sparse_enabled() -> bool:
    """Sparse prefill (sparse_prefill/README.md): exact per-query top-2048 indexer and attention over the selected
    keys on the sequence-sharded caches. NEMOCHONK_SPARSE_PREFILL=0 selects the dense path."""
    return os.environ.get("NEMOCHONK_SPARSE_PREFILL", "0") != "0"


def _shift_rows(h, a, T0):
    """Rows down by a (row-major concat): first a rows zero, padded to a multiple of 32."""
    mesh = h.device()
    hr = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT)
    tail = (a + T0 + 31) // 32 * 32 - a - T0
    parts = [ttnn.zeros([1, 1, a, 3072], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh), hr]
    if tail:
        parts.append(ttnn.zeros([1, 1, tail, 3072], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh))
    return ttnn.to_layout(ttnn.concat(parts, dim=2), ttnn.TILE_LAYOUT)


def _pin(x, wt):
    """Explicit matmul program config for [T, K] x [K, N] (auto configs slow down under the decode L1 reservation);
    NEMOCHONK_SP_PIN=0: auto."""
    if os.environ.get("NEMOCHONK_SP_PIN", "1") == "0":
        return None
    from ..moe.prefill import mm_cfg

    return mm_cfg(x.device(), int(x.shape[-2]), int(x.shape[-1]), int(wt.shape[-1]))


def _lin(x, wt, cfg, **kw):
    return ttnn.linear(x, wt, compute_kernel_config=cfg, dtype=ttnn.bfloat16, program_config=_pin(x, wt), **kw)


def _sp_keys(w, h, caches, pt, p0, a, nv, T):
    """K, V, indexer keys of the sparse path; fills the caches (as the dense path)."""
    mesh = h.device()
    kv = _lin(h, w["wkv"], _hifi("hifi4"))
    kI = _lin(h, w["i_wk"], _hifi("hifi4"))
    kI = ttnn.layer_norm(kI, epsilon=G.I_EPS, weight=w["i_kn_w"], bias=w["i_kn_b"], compute_kernel_config=_hifi("hifi4"))
    if a:
        tkv = ttnn.to_layout(ttnn.reshape(C.gather_kv(mesh, caches, pt, 32, start=p0), [1, 1, 32, 512]),
                             ttnn.TILE_LAYOUT)
        tki = _idx_to_bf16(C.gather_idx(mesh, caches, pt, 32, start=p0))
        if T > 32:
            tkv = ttnn.pad(tkv, [(0, 0), (0, 0), (0, T - 32), (0, 0)], 0.0)
            tki = ttnn.pad(tki, [(0, 0), (0, 0), (0, T - 32), (0, 0)], 0.0)
        kv = ttnn.where(_rows(mesh, T, 0, a, 2 * A_D), tkv, kv)
        kI = ttnn.where(_rows(mesh, T, 0, a, I_D), tki, kI)
    if nv < T:
        kI = ttnn.where(_rows(mesh, T, 0, nv, I_D), kI, 0.0)
    kI8 = _idx_keys(kI)
    kv_rm = ttnn.to_layout(kv, ttnn.ROW_MAJOR_LAYOUT)
    C.fill_kv(mesh, caches, kv_rm, pt, p0, nv)
    C.fill_idx(mesh, caches, kI8, pt, p0, nv)
    for t in (kv, kI, kI8, kv_rm):
        ttnn.deallocate(t)


def _mqa_prefill_sparse(w, h, caches, page_table_row, start_pos, n_valid=None, *, reduced=False):
    """mqa_prefill on the sparse path (same contract). Every chip runs all rows over its own keys; returns the
    per-chip partial (the chips' partials sum to the output)."""
    from .sparse_prefill import sparse as SP

    from .sparse_prefill import stable

    mesh = h.device()
    T0 = int(h.shape[2])
    n_valid = T0 if n_valid is None else n_valid
    assert T0 % 32 == 0 and 1 <= n_valid <= T0 and start_pos >= 0
    # the sparse indexer kernels (idx_pass.cpp) read bfp8_b key tiles and quantize no queries yet
    assert not C.IDX_FP8, "NEMOCHONK_SPARSE_PREFILL is not built for the fp8 indexer (default): set NEMOCHONK_MQA_FP8IDX=0"
    st = stable.enabled()
    ck = _hifi(_fid("PROJ"))
    a = start_pos % 32
    p0 = start_pos - a
    if a:
        h = _st_shift_in(h, a, n_valid, T0) if st else _shift_rows(h, a, T0)
    T = int(h.shape[2])
    nv = a + n_valid
    if st:
        B = caches.block_size
        pt = stable.page_table(mesh, page_table_row, (p0 + T + B - 1) // B)
        kv, kI8 = _st_keys(w, h, caches, pt, p0, a, nv, lin=_lin)
        ttnn.deallocate(kv)
        ttnn.deallocate(kI8)
    else:
        pt = C.page_table_tensor(mesh, page_table_row)
        _sp_keys(w, h, caches, pt, p0, a, nv, T)
    # ---- queries of every row (all chips)
    q = _lin(h, w["wq"], ck)  # [1,1,T,4096]
    mu = ttnn.mean(h, dim=-1, keepdim=True)
    hc = ttnn.subtract(h, mu)
    var = ttnn.mean(ttnn.multiply(hc, hc), dim=-1, keepdim=True)
    hn = ttnn.multiply(hc, ttnn.rsqrt(ttnn.add(var, G.I_EPS)))
    qI = _lin(hn, w["i_wq"], ck, bias=w["i_wq_b"])  # [1,1,T,512]
    wI = _lin(h, w["i_ww"], _hifi("hifi4"))  # [1,1,T,32]
    for t in (hc, hn):
        ttnn.deallocate(t)
    o = SP.sparse_attention(mesh, caches, pt, q, qI, wI, p0, a, n_valid)  # per-chip partial, fp32 [1,1,T,4096]
    for t in (q, qI, wI):
        ttnn.deallocate(t)
    y = _lin(o, w["wo"], ck)  # [1,1,T,3072] per-chip partial
    ttnn.deallocate(o)
    if reduced:
        from ..common import all_reduce

        y = all_reduce(y)
    if a and st:
        y = _st_shift_out(y, a, T0)
    elif a:
        y = ttnn.slice(ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT), [0, 0, a, 0], [1, 1, a + T0, 3072])
        y = ttnn.to_layout(y, ttnn.TILE_LAYOUT)
    elif T != T0:
        y = ttnn.slice(y, [0, 0, 0, 0], [1, 1, T0, 3072])
    return y


# ---- shape-stable prefill (NEMOCHONK_PREFILL_P0_BUCKETS=1, sparse_prefill/stable.py): the start position enters
# only through runtime arguments and the bucketed key length, so a new cached-prefix length compiles nothing


def _st_shift_in(h, a, n_valid, T0):
    """Rows down by a (a > 0) with zeros in front: [1,1,T,3072], T = T0 or T0 + 32 (a + n_valid > T0)."""
    from .sparse_prefill import stable

    mesh = h.device()
    T = T0 if a + n_valid <= T0 else T0 + 32
    hr = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT)
    hs = stable.shift(mesh, hr, [1, 1, T, 3072], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, 3072 * 2, a, 0, min(T0, T - a))
    ttnn.deallocate(hr)
    out = ttnn.to_layout(hs, ttnn.TILE_LAYOUT)
    ttnn.deallocate(hs)
    return out


def _st_shift_out(y, a, T0):
    """Rows a .. a + T0 - 1 of y [1,1,T,3072] -> [1,1,T0,3072]."""
    from .sparse_prefill import stable

    mesh = y.device()
    T = int(y.shape[2])
    yr = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
    ys = stable.shift(mesh, yr, [1, 1, T0, 3072], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, 3072 * 2, 0, a,
                      min(T0, T - a))
    ttnn.deallocate(yr)
    out = ttnn.to_layout(ys, ttnn.TILE_LAYOUT)
    ttnn.deallocate(ys)
    return out


def _st_rowmask(mesh, T, nv):
    """[1,1,T,1] bf16: 1 on rows < nv (uploaded per call: an op scalar could enter a program hash)."""
    m = torch.zeros(1, 1, T, 1)
    m[:, :, :nv] = 1.0
    return ttnn.from_torch(m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def _st_keys(w, h, caches, pt, p0, a, nv, lin=None):
    """K|V and indexer keys of the T rows from p0, rows < a from the cache, kI rows >= nv zero; fills the caches.
    -> (kv TILE bf16 [1,1,T,512], kI8 TILE bfp8 [1,1,T,128])."""
    from .sparse_prefill import stable

    mesh = h.device()
    T = int(h.shape[2])
    if lin is None:
        lin = lambda x, wt, cfg: ttnn.linear(x, wt, compute_kernel_config=cfg, dtype=ttnn.bfloat16)  # noqa: E731
    kv = lin(h, w["wkv"], _hifi("hifi4"))
    kI = _ki_normed(w, h, lin)
    if a:
        B = caches.block_size
        o = p0 % B
        blk = stable.gather_block(mesh, caches, pt, p0 // B, True)  # [1,1,B,512] RM
        tkv = stable.shift(mesh, blk, [1, 1, 32, 512], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, 1024, 0, o, 32)
        ttnn.deallocate(blk)
        blk = stable.gather_block(mesh, caches, pt, p0 // B, False)  # [1,1,B,128] C.IDX_DTYPE TILE
        tki = stable.shift(mesh, blk, [1, 1, 32, 128], C.IDX_DTYPE, ttnn.TILE_LAYOUT, C.IDX_TILE_BYTES, 0,
                           o // 32 * 4, 4)
        ttnn.deallocate(blk)
        tkv = ttnn.to_layout(tkv, ttnn.TILE_LAYOUT)
        tki = _idx_to_bf16(tki)
        if T > 32:
            tkv = ttnn.pad(tkv, [(0, 0), (0, 0), (0, T - 32), (0, 0)], 0.0)
            tki = ttnn.pad(tki, [(0, 0), (0, 0), (0, T - 32), (0, 0)], 0.0)
        kv = ttnn.where(_rows(mesh, T, 0, a, 2 * A_D), tkv, kv)
        kI = ttnn.where(_rows(mesh, T, 0, a, I_D), tki, kI)
    m = _st_rowmask(mesh, T, nv)
    kI = ttnn.multiply(kI, m)
    ttnn.deallocate(m)
    kI8 = _idx_keys(kI)
    ttnn.deallocate(kI)
    kv_rm = ttnn.to_layout(kv, ttnn.ROW_MAJOR_LAYOUT)
    stable.fill_kv(mesh, caches, kv_rm, pt, p0, nv)
    stable.fill_idx(mesh, caches, kI8, pt, p0, nv)
    ttnn.deallocate(kv_rm)
    return kv, kI8


def stable_rows(T: int, nd: int, max_rows_per_chip: int = 1024):
    """Query rows per chip R and padded rows Tp of the shape-stable path: passes = ceil(T / (nd * max)), R = T / passes
    / nd rounded up to 32 (T0 + 32 rows of an unaligned 8192 chunk: Tp 8448, not 12288)."""
    passes = -(-T // (nd * max_rows_per_chip))
    R = max(32, -(-T // (passes * nd * 32)) * 32)
    return R, passes * nd * R


def _st_elems() -> int:
    """NEMOCHONK_MQA_ST_ELEMS: cap on rows per chip x Lb of the shape-stable path's [R, Lb] temporaries (scores, finite,
    ge, keep, mask: each R Lb elements; served_diag3 died in warm-up on a 96 MiB one at T0 6144, Lb 65536 with a
    9232-block KV pool). 0 = no cap (R from max_rows_per_chip only). Default 32M (lead, for the RC: serving headroom
    1.06 GiB after traces, 64M's peak unmeasured; stcap_t2, 73a136faa9c: y chip sum and caches bit-identical at 8M and
    32M; per layer at Lb 64K 8M +83-91 %, 32M +16-22 %): R <= 1024 up to Lb 32K, 672 at 48K, 512 at 64K, 256 at 128K."""
    return int(os.environ.get("NEMOCHONK_MQA_ST_ELEMS", str(32 << 20)))


def stable_row_cap(Lb: int, max_rows_per_chip: int = 1024) -> int:
    """Rows per chip allowed at key length Lb: max_rows_per_chip, lowered (multiple of 32, >= 32) so R Lb <= the cap."""
    e = _st_elems()
    if e <= 0:
        return max_rows_per_chip
    return min(max_rows_per_chip, max(32, e // Lb // 32 * 32))


def kchunk_len(Lb: int) -> int:
    """NEMOCHONK_MQA_ST_KCHUNK = L (0 / unset: off): key buckets Lb > L run the key-chunked stable path
    (_st_attn_kchunk: no [Lb, *] gather, peak independent of Lb). -> the key chunk Kc (the largest power of 2
    dividing Lb, <= 8192), or 0 for the whole-Lb path. Default 131072 (stkc_t2, 3f9b926f60e): keys <= 128K stay on
    the whole-Lb path (unchanged); past 128K the whole path's [Lb, *] gathers exceed the serving headroom (Lb 1M: 2.25
    GiB per chip, 5.2 s per layer per 8K chunk) while the chunked one stays at 0.17 GiB (2.5 s at 1M). Open defect:
    y gain 0.994 vs the fp8 golden at 32K (whole 1.0006; rel err 0.114 vs 0.115), see sparse_prefill/README.md."""
    lim = int(os.environ.get("NEMOCHONK_MQA_ST_KCHUNK", "131072"))
    if lim <= 0 or Lb <= lim:
        return 0
    kc = int(os.environ.get("NEMOCHONK_MQA_ST_KC", "8192"))  # debug (test_st_kchunk_diag): the largest key chunk
    while Lb % kc:
        kc //= 2
    assert kc > 2 * TOPK, (Lb, kc)
    return kc


def stable_plan(T: int, nd: int, p0: int, B: int, max_rows_per_chip: int = 1024):
    """(R, Tp, Lb) of the shape-stable path for T rows from the aligned start p0: Lb = the key bucket of p0 + Tp
    (rounded to the block size B), R at most stable_row_cap(Lb). Smallest Lb from key_bucket(p0 + T) up whose R gives
    p0 + Tp <= Lb. With no cap: R, Tp = stable_rows(T, nd, max_rows_per_chip), Lb = bucket(p0 + Tp) (unchanged)."""
    from .sparse_prefill import stable

    def bk(x):
        return (stable.key_bucket(x) + B - 1) // B * B

    L = bk(p0 + T)
    while True:
        R, Tp = stable_rows(T, nd, stable_row_cap(kchunk_len(L) or L, max_rows_per_chip))
        Lt = bk(p0 + Tp)
        if Lt <= L:
            return R, Tp, L
        L = Lt


def _free(*ts):
    """Deallocate device tensors now (the stable path's [R, Lb] temporaries; None skipped)."""
    for t in ts:
        if t is not None:
            ttnn.deallocate(t)


def _topk_vals(x, W: int):
    """x TILE bf16 [1,1,R,W] (W > TOPK) -> its TOPK largest values, descending, bf16 TILE [1,1,R,TOPK] (-inf where
    topk_large_indices returns its sentinel: fewer finite values than TOPK)."""
    xr = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    idx = ttnn.experimental.topk_large_indices(xr, k=TOPK)
    _free(xr)
    idf = ttnn.typecast(ttnn.to_layout(idx, ttnn.TILE_LAYOUT), ttnn.float32)
    _free(idx)
    sent32 = ttnn.gt(idf, float(W - 1))
    sent = ttnn.typecast(sent32, ttnn.bfloat16)  # where takes one dtype: 0/1 predicate in v's bf16 (stkc_t1)
    _free(sent32)
    idu = ttnn.typecast(ttnn.minimum(idf, float(W - 1)), ttnn.uint32)
    _free(idf)
    v = ttnn.gather(x, -1, idu)
    _free(idu)
    out = ttnn.where(sent, NEG_INF, v)
    _free(sent, v)
    return out


def _st_scores_chunk(mesh, caches, pt, qI, wt, k0, Kc, valid, rowpos):
    """Indexer scores of the pass rows against keys [k0, k0 + Kc) (bf16 TILE [1,1,R,Kc], -inf on keys past each row:
    future = k0 + col > rowpos). The op gets Kc + 32 keys (a zero tile appended) and chunk_start_idx = Kc, so its
    own causal mask hides none of the Kc keys; causality comes from rowpos (positions of chip c row i)."""
    from .sparse_prefill import sel32 as SEL
    from .sparse_prefill import stable

    B = caches.block_size
    kI = ttnn.reshape(stable._gather(mesh, caches, pt, Kc // B, valid, False, boff=k0 // B), [1, 1, Kc, I_D])
    kIp = ttnn.pad(kI, [(0, 0), (0, 0), (0, 32), (0, 0)], 0.0)
    _free(kI)
    sc = ttnn.experimental.indexer_score_dsa(qI, kIp, wt, chunk_start_idx=Kc, compute_kernel_config=_idx_cfg())
    _free(kIp)
    R = int(qI.shape[2])
    st = ttnn.to_layout(ttnn.slice(sc, [0, 0, 0, 0], [1, 1, R, Kc]), ttnn.TILE_LAYOUT)
    _free(sc)
    thr = ttnn.subtract(rowpos, float(k0))
    fut32 = ttnn.gt(SEL._colidx(mesh, Kc), thr)  # fp32 positions (exact to 2^24)
    _free(thr)
    fut = ttnn.typecast(fut32, ttnn.bfloat16)  # where: mixed fp32 / bf16 is a TT_FATAL (stkc_t1)
    _free(fut32)
    out = ttnn.where(fut, NEG_INF, st)
    _free(fut, st)
    return out


def _st_attn_kchunk(mesh, caches, pt, q, qI, wI, Lb, Kc, pos0, valid):
    """Key-chunked attention of one pass (NEMOCHONK_MQA_ST_KCHUNK): the dense path's ties-kept selection
    (keep = finite & sc >= tau, tau = the 2048th largest score of the row over all keys) and masked SDPA, with K / V /
    kI read per key chunk from the paged caches. Pass 1: running top-2048 over the chunks (merge = top-2048 of
    [R, 4096]) -> tau. Pass 2: per chunk keep -> additive mask (-1e30: a row with no key in the chunk gets weight 0,
    not NaN), SDPA with stats (LSE = scale M + ln L), online combine in fp32. Chunks past the pass's last row skipped.
    q [1,16,R,256] bf16, qI [1,4,R,128], wI [1,1,R,4]; pos0 = position of chip 0 row 0. -> o [1,16,R,256] bf16."""
    from .sparse_prefill import sel32 as SEL

    R = int(q.shape[2])
    nd = mesh.shape[1]
    B = caches.block_size
    last = pos0 + nd * R - 1
    chunks = [k0 for k0 in range(0, Lb, Kc) if k0 <= last]
    rowpos = ttnn.add(SEL._rowoff(mesh, R), float(pos0))  # fp32 [1,1,R,1] per chip
    wt = ttnn.to_layout(wI, ttnn.TILE_LAYOUT)
    run = None
    for k0 in chunks:  # pass 1: tau
        sc = _st_scores_chunk(mesh, caches, pt, qI, wt, k0, Kc, valid, rowpos)
        v = _topk_vals(sc, Kc)
        _free(sc)
        if run is None:
            run = v
        else:
            cat = ttnn.concat([run, v], dim=-1)
            _free(run, v)
            run = _topk_vals(cat, 2 * TOPK)
            _free(cat)
    tau = ttnn.slice(run, [0, 0, 0, TOPK - 1], [1, 1, R, TOPK])
    _free(run)
    scale = A_D**-0.5
    cfg = _hifi(_fid("SDPA"))
    O = lse = None
    for k0 in chunks:  # pass 2: masked SDPA per chunk, online combine
        sc = _st_scores_chunk(mesh, caches, pt, qI, wt, k0, Kc, valid, rowpos)
        fin = ttnn.gt(sc, -1e30)
        ge = ttnn.ge(sc, tau)
        _free(sc)
        keep = ttnn.logical_and(fin, ge)
        _free(fin, ge)
        if DEBUG_KEEP is not None:
            _debug_keep(keep, (pos0, k0), R)
        m0 = ttnn.where(keep, 0.0, -1e30)
        _free(keep)
        mask = ttnn.typecast(m0, ttnn.bfloat16)
        if mask.buffer_address() != m0.buffer_address():
            _free(m0)
        from .sparse_prefill import stable

        kv = ttnn.reshape(stable._gather(mesh, caches, pt, Kc // B, valid, True, boff=k0 // B), [1, 1, Kc, 2 * A_D])
        kv = ttnn.to_layout(kv, ttnn.TILE_LAYOUT)
        K = ttnn.slice(kv, [0, 0, 0, 0], [1, 1, Kc, A_D])
        V = ttnn.slice(kv, [0, 0, 0, A_D], [1, 1, Kc, 2 * A_D])
        _free(kv)
        oc, st = ttnn.transformer.scaled_dot_product_attention_with_stats(
            q, K, V, attn_mask=mask, is_causal=False, scale=scale, program_config=_sdpa_cfg(mesh, R, Kc),
            compute_kernel_config=cfg)  # [1,16,R,256], stats fp32 [1,16,R,64]
        _free(mask, K, V)
        mx = ttnn.slice(st, [0, 0, 0, 0], [1, A_H, R, 1])
        ls = ttnn.slice(st, [0, 0, 0, 32], [1, A_H, R, 33])
        _free(st)
        lc = ttnn.add(ttnn.multiply(mx, scale), ttnn.log(ls))
        _free(mx, ls)
        oc32 = ttnn.typecast(oc, ttnn.float32)
        _free(oc)
        if O is None:
            O, lse = oc32, lc
            continue
        m = ttnn.maximum(lse, lc)
        a = ttnn.exp(ttnn.subtract(lse, m))
        b = ttnn.exp(ttnn.subtract(lc, m))
        _free(lse, lc)
        ab = ttnn.add(a, b)
        On = ttnn.multiply(ttnn.add(ttnn.multiply(O, a), ttnn.multiply(oc32, b)), ttnn.reciprocal(ab))
        _free(O, oc32, a, b)
        O = On
        lse = ttnn.add(m, ttnn.log(ab))
        _free(m, ab)
    _free(lse, rowpos, wt, tau)
    o = ttnn.typecast(O, ttnn.bfloat16)
    _free(O)
    return o


def _mqa_prefill_stable(w, h, caches, page_table_row, start_pos, n_valid=None, *, reduced=False,
                        max_rows_per_chip=1024):
    """The dense path (mqa_prefill) with shapes that depend on the start only through key_bucket(p0 + Tp): keys over
    [0, Lb) gathered from the caches after the fill (zeros past the chunk's last real row; positions past a row are
    causally masked by the indexer's chunk_start_idx), one Lb for every sub-chunk."""
    from .sparse_prefill import stable

    mesh = h.device()
    T0 = int(h.shape[2])
    n_valid = T0 if n_valid is None else n_valid
    assert T0 % 32 == 0 and 1 <= n_valid <= T0 and start_pos >= 0
    ck = _hifi(_fid("PROJ"))
    a = start_pos % 32
    p0 = start_pos - a
    if a:
        h = _st_shift_in(h, a, n_valid, T0)
    T = int(h.shape[2])
    nv = a + n_valid
    nd = mesh.shape[1]
    B = caches.block_size
    R, Tp, Lb = stable_plan(T, nd, p0, B, max_rows_per_chip)
    S4 = nd * R
    hp = h if Tp == T else ttnn.pad(h, [(0, 0), (0, 0), (0, Tp - T), (0, 0)], 0.0)
    pt = stable.page_table(mesh, page_table_row, Lb // B)
    kv, kI8 = _st_keys(w, hp, caches, pt, p0, a, nv)
    ttnn.deallocate(kv)
    ttnn.deallocate(kI8)
    Kc = kchunk_len(Lb)
    if Kc:  # key-chunked: K / V / kI read per chunk in _st_attn_kchunk
        # known limit (lead): no SEL32 here; past the KCHUNK limit (128K keys) the selection is the bf16 one
        K = V = kI_all = None
    else:
        kv_all = ttnn.to_layout(ttnn.reshape(stable.gather_kv(mesh, caches, pt, Lb, p0 + nv), [1, 1, Lb, 512]),
                                ttnn.TILE_LAYOUT)
        kI_all = stable.gather_idx(mesh, caches, pt, Lb, p0 + nv)
        K = ttnn.slice(kv_all, [0, 0, 0, 0], [1, 1, Lb, A_D])
        V = ttnn.slice(kv_all, [0, 0, 0, A_D], [1, 1, Lb, 2 * A_D])
        ttnn.deallocate(kv_all)

    outs = []
    for s0 in range(0, Tp, S4):
        hs = ttnn.slice(hp, [0, 0, s0, 0], [1, 1, s0 + S4, 3072])
        hq = ttnn.mesh_partition(hs, dim=2, cluster_axis=1)  # [1,1,R,3072], rows s0 + c*R ..
        q = ttnn.linear(hq, w["wq"], compute_kernel_config=ck, dtype=ttnn.bfloat16)  # [1,1,R,4096]
        q = ttnn.permute(ttnn.reshape(q, [1, R, A_H, A_D]), [0, 2, 1, 3])  # [1,16,R,256]
        mu = ttnn.mean(hq, dim=-1, keepdim=True)
        hc = ttnn.subtract(hq, mu)
        var = ttnn.mean(ttnn.multiply(hc, hc), dim=-1, keepdim=True)
        hn = ttnn.multiply(hc, ttnn.rsqrt(ttnn.add(var, G.I_EPS)))
        qI = ttnn.linear(hn, w["i_wq"], bias=w["i_wq_b"], compute_kernel_config=ck, dtype=_q_dtype())
        qI = _idx_q(ttnn.permute(ttnn.reshape(qI, [1, R, I_H, I_D]), [0, 2, 1, 3]))  # [1,4,R,128]
        wI = ttnn.linear(hq, w["i_ww"], compute_kernel_config=_hifi("hifi4"), dtype=ttnn.bfloat16)  # [1,1,R,32]
        wI = ttnn.slice(wI, [0, 0, 0, 0], [1, 1, R, I_H])
        if Kc:
            o = _st_attn_kchunk(mesh, caches, pt, q, qI, wI, Lb, Kc, p0 + s0, p0 + nv)
            _free(q, qI, wI)
        elif _sel32():
            keep = _sel32_keep(w, hq, qI, kI_all, p0 + s0)
        else:
            sc = ttnn.experimental.indexer_score_dsa(qI, kI_all, ttnn.to_layout(wI, ttnn.TILE_LAYOUT),
                                                      chunk_start_idx=p0 + s0, seq_shard_axes=[1],
                                                      compute_kernel_config=_idx_cfg())  # [1,1,R,Lb] RM
            sc_t = ttnn.to_layout(sc, ttnn.TILE_LAYOUT)
            if sc_t.buffer_address() != sc.buffer_address():
                _free(sc)
            sc = sc_t
            finite = ttnn.gt(sc, -1e30)
            if Lb > TOPK:
                sc_rm = ttnn.to_layout(sc, ttnn.ROW_MAJOR_LAYOUT)
                idx = ttnn.experimental.topk_large_indices(sc_rm, k=TOPK)
                _free(sc_rm)
                last = ttnn.slice(idx, [0, 0, 0, TOPK - 1], [1, 1, R, TOPK])
                _free(idx)
                last = ttnn.typecast(ttnn.to_layout(last, ttnn.TILE_LAYOUT), ttnn.float32)
                last = ttnn.typecast(ttnn.minimum(last, float(Lb - 1)), ttnn.uint32)
                tau = ttnn.gather(sc, -1, last)
                ge = ttnn.ge(sc, tau)
                _free(sc, last, tau)
                keep = ttnn.logical_and(finite, ge)
                _free(finite, ge)
            else:
                _free(sc)
                keep = finite
        if not Kc:
            if DEBUG_KEEP is not None:
                _debug_keep(keep, p0 + s0, R)
            m0 = ttnn.where(keep, 0.0, NEG_INF)
            _free(keep)
            mask = ttnn.typecast(m0, ttnn.bfloat16)
            if mask.buffer_address() != m0.buffer_address():
                _free(m0)
            o = ttnn.transformer.scaled_dot_product_attention(
                q, K, V, attn_mask=mask, is_causal=False, scale=A_D**-0.5,
                program_config=_sdpa_cfg(mesh, R, Lb), compute_kernel_config=_hifi(_fid("SDPA")))  # [1,16,R,256]
            _free(mask, q)
        o = ttnn.reshape(ttnn.permute(o, [0, 2, 1, 3]), [1, 1, R, A_H * A_D])
        y = ttnn.linear(o, w["wo"], compute_kernel_config=ck, dtype=ttnn.bfloat16)  # [1,1,R,3072]
        if reduced:
            y = ttnn.all_gather(y, dim=2, cluster_axis=1, topology=ttnn.Topology.Linear)
        else:
            y = ttnn.multiply(ttnn.concat([y] * nd, dim=2), _rowmask(mesh, R))
        outs.append(y)
    y = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
    _free(K, V, kI_all)
    if a:
        y = _st_shift_out(y, a, T0)
    elif Tp != T0:
        y = ttnn.slice(y, [0, 0, 0, 0], [1, 1, T0, 3072])
    return y


def _flush_print(msg):
    print(msg, flush=True)


def warm_p0_shapes(w: dict, mesh, chunk_lens, max_len: int, max_rows_per_chip: int = 1024, log=_flush_print) -> dict:
    """Compile the shape-stable prefill's start-dependent programs (NEMOCHONK_PREFILL_P0_BUCKETS=1) for every
    chunk length in `chunk_lens` (the model's padded chunk buckets) and every key bucket up to max_len: per (T0, Lb)
    an aligned call, an unaligned call that fits T0 rows and one that needs T0 + 32 rows (the three families). One MQA
    layer on a 2-block scratch cache (programs are shared by all MQA layers; every write lands in block 0, the reads
    of [0, Lb) are padded entries of the same block). Inputs are zeros. Logs one line per chunk length (a cold JIT
    build takes ~18 min: the output keeps a stall watchdog fed; log=None: silent). -> {"calls", "seconds"}."""
    import time

    from .sparse_prefill import stable

    if not stable.enabled() or sparse_enabled():  # other paths: nothing start-dependent to warm here
        return {"calls": 0, "seconds": 0.0, "skipped": "sparse" if sparse_enabled() else "p0 buckets off"}
    nd = mesh.shape[1]
    cache = C.allocate(mesh, 2)
    B = cache.block_size
    t0, calls = time.perf_counter(), 0

    def tp(T, Lb):  # rows of the call that stable_plan puts on key bucket Lb (row cap at Lb)
        return stable_rows(T, nd, stable_row_cap(Lb, max_rows_per_chip))[1]

    for T0 in chunk_lens:
        h = ttnn.from_torch(torch.zeros(1, 1, T0, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        fams = [(0, T0, T0)] + ([(1, T0 - 1, T0), (1, T0, T0 + 32)] if T0 > 32 else [(1, T0, T0 + 32)])
        for a, n, T in fams:
            for Lb in stable.key_buckets(max_len):
                Lb = (Lb + B - 1) // B * B
                Tp = tp(T, Lb)
                p0 = Lb - Tp
                if p0 < 0 or (p0 == 0 and a):
                    continue
                if stable_plan(T, nd, p0, B, max_rows_per_chip)[2] != Lb:  # host-checked: does not happen
                    log is not None and log(f"warm_p0_shapes: T0 {T0} a {a} Lb {Lb}: start {p0} plans another Lb")
                y = mqa_prefill(w, h, cache, [0], p0 + a, n, max_rows_per_chip=max_rows_per_chip)
                ttnn.deallocate(y)
                calls += 1
        ttnn.synchronize_device(mesh)
        ttnn.deallocate(h)
        if log is not None:
            log(f"warm_p0_shapes: T0 {T0} done, {calls} calls, {time.perf_counter() - t0:.1f} s")
    ttnn.deallocate(cache.kv)
    ttnn.deallocate(cache.idx)
    return {"calls": calls, "seconds": round(time.perf_counter() - t0, 1)}
