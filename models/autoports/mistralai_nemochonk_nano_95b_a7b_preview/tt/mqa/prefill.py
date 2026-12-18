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
from . import golden as G

A_H, A_D, I_H, I_D, TOPK = 16, 256, 4, 128, 2048
NEG_INF = float("-inf")


def _hifi(fid="hifi2", fp32=True):
    f = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}[fid]
    return ttnn.WormholeComputeKernelConfig(math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=fp32,
                                            packer_l1_acc=False)


def _rep(mesh, t, dtype, layout=ttnn.TILE_LAYOUT, cache_name=None):
    kw = {}
    if cache_name is not None:
        kw["cache_file_name"] = os.path.join(ckpt.CACHE, "mqa", cache_name)
    return ttnn.as_tensor(t.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                          mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), **kw)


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
    return dict(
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


def _sdpa_cfg(mesh, q_rows, L):
    g = mesh.compute_with_storage_grid_size()
    qc = 64 if q_rows % 64 == 0 else 32
    kc = 256 if L % 256 == 0 else (128 if L % 128 == 0 else 32)  # 512 x d=256 chunks overflow L1 with the mask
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
    mesh = h.device()
    T0 = int(h.shape[2])
    n_valid = T0 if n_valid is None else n_valid
    assert T0 % 32 == 0 and 1 <= n_valid <= T0 and start_pos >= 0
    pt = C.page_table_tensor(mesh, page_table_row)
    ck = _hifi("hifi2")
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
    kI = ttnn.linear(hp, w["i_wk"], compute_kernel_config=_hifi("hifi4"), dtype=ttnn.bfloat16)
    kI = ttnn.layer_norm(kI, epsilon=G.I_EPS, weight=w["i_kn_w"], bias=w["i_kn_b"], compute_kernel_config=_hifi("hifi4"))
    if a:  # rows < a: the cached K|V and indexer keys of p0..start_pos-1 (where, not arithmetic: the rest of the
        # gathered tile may hold uninitialised memory)
        tkv = ttnn.to_layout(ttnn.reshape(C.gather_kv(mesh, caches, pt, 32, start=p0), [1, 1, 32, 512]),
                             ttnn.TILE_LAYOUT)
        tki = ttnn.typecast(C.gather_idx(mesh, caches, pt, 32, start=p0), ttnn.bfloat16)
        if Tp > 32:
            tkv = ttnn.pad(tkv, [(0, 0), (0, 0), (0, Tp - 32), (0, 0)], 0.0)
            tki = ttnn.pad(tki, [(0, 0), (0, 0), (0, Tp - 32), (0, 0)], 0.0)
        kv = ttnn.where(_rows(mesh, Tp, 0, a, 2 * A_D), tkv, kv)
        kI = ttnn.where(_rows(mesh, Tp, 0, a, I_D), tki, kI)
    if nv < Tp:  # zero the padding rows (the cache gets whole 32-row tiles)
        kI = ttnn.where(_rows(mesh, Tp, 0, nv, I_D), kI, 0.0)
    kI8 = ttnn.typecast(kI, ttnn.bfloat8_b)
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
        qI = ttnn.linear(hn, w["i_wq"], bias=w["i_wq_b"], compute_kernel_config=ck, dtype=ttnn.bfloat16)  # [1,1,R,512]
        qI = ttnn.permute(ttnn.reshape(qI, [1, R, I_H, I_D]), [0, 2, 1, 3])  # [1,4,R,128]
        wI = ttnn.linear(hq, w["i_ww"], compute_kernel_config=_hifi("hifi4"), dtype=ttnn.bfloat16)  # [1,1,R,32]
        wI = ttnn.slice(wI, [0, 0, 0, 0], [1, 1, R, I_H])
        Lq = p0 + s0 + S4  # keys any row of this sub-chunk can see
        kIq = kI_all if Lq == L else ttnn.slice(kI_all, [0, 0, 0, 0], [1, 1, Lq, I_D])
        sc = ttnn.experimental.indexer_score_dsa(qI, kIq, ttnn.to_layout(wI, ttnn.TILE_LAYOUT),
                                                  chunk_start_idx=p0 + s0, seq_shard_axes=[1])  # [1,1,R,Lq] RM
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
        mask = ttnn.where(keep, 0.0, NEG_INF)
        mask = ttnn.typecast(mask, ttnn.bfloat16)
        Kq = K if Lq == L else ttnn.slice(K, [0, 0, 0, 0], [1, 1, Lq, A_D])
        Vq = V if Lq == L else ttnn.slice(V, [0, 0, 0, 0], [1, 1, Lq, A_D])
        o = ttnn.transformer.scaled_dot_product_attention(
            q, Kq, Vq, attn_mask=mask, is_causal=False, scale=A_D**-0.5,
            program_config=_sdpa_cfg(mesh, R, Lq), compute_kernel_config=_hifi("hifi2"))  # [1,16,R,256]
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


def _mqa_prefill_sparse(w, h, caches, page_table_row, start_pos, n_valid=None, *, reduced=False):
    """mqa_prefill on the sparse path (same contract). Every chip runs all rows over its own keys; returns the
    per-chip partial (the chips' partials sum to the output)."""
    from .sparse_prefill import sparse as SP

    mesh = h.device()
    T0 = int(h.shape[2])
    n_valid = T0 if n_valid is None else n_valid
    assert T0 % 32 == 0 and 1 <= n_valid <= T0 and start_pos >= 0
    pt = C.page_table_tensor(mesh, page_table_row)
    ck = _hifi("hifi2")
    a = start_pos % 32
    p0 = start_pos - a
    if a:
        h = _shift_rows(h, a, T0)
    T = int(h.shape[2])
    nv = a + n_valid
    # ---- K, V, indexer keys; caches (as the dense path)
    kv = _lin(h, w["wkv"], _hifi("hifi4"))
    kI = _lin(h, w["i_wk"], _hifi("hifi4"))
    kI = ttnn.layer_norm(kI, epsilon=G.I_EPS, weight=w["i_kn_w"], bias=w["i_kn_b"], compute_kernel_config=_hifi("hifi4"))
    if a:
        tkv = ttnn.to_layout(ttnn.reshape(C.gather_kv(mesh, caches, pt, 32, start=p0), [1, 1, 32, 512]),
                             ttnn.TILE_LAYOUT)
        tki = ttnn.typecast(C.gather_idx(mesh, caches, pt, 32, start=p0), ttnn.bfloat16)
        if T > 32:
            tkv = ttnn.pad(tkv, [(0, 0), (0, 0), (0, T - 32), (0, 0)], 0.0)
            tki = ttnn.pad(tki, [(0, 0), (0, 0), (0, T - 32), (0, 0)], 0.0)
        kv = ttnn.where(_rows(mesh, T, 0, a, 2 * A_D), tkv, kv)
        kI = ttnn.where(_rows(mesh, T, 0, a, I_D), tki, kI)
    if nv < T:
        kI = ttnn.where(_rows(mesh, T, 0, nv, I_D), kI, 0.0)
    kI8 = ttnn.typecast(kI, ttnn.bfloat8_b)
    kv_rm = ttnn.to_layout(kv, ttnn.ROW_MAJOR_LAYOUT)
    C.fill_kv(mesh, caches, kv_rm, pt, p0, nv)
    C.fill_idx(mesh, caches, kI8, pt, p0, nv)
    for t in (kv, kI, kI8, kv_rm):
        ttnn.deallocate(t)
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
    if a:
        y = ttnn.slice(ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT), [0, 0, a, 0], [1, 1, a + T0, 3072])
        y = ttnn.to_layout(y, ttnn.TILE_LAYOUT)
    elif T != T0:
        y = ttnn.slice(y, [0, 0, 0, 0], [1, 1, T0, 3072])
    return y
