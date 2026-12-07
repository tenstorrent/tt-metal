# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One-chip microbenchmark of the sparse-DSA decode step's indexer scoring + pool selection
(mla.MLA._dsa_mask_decode) and pool-row gather (mla.MLA._pool_step): the current forms against the compact ones.

* scoring ``old``: heads as the batch dim, ``[1, h, 1, P]`` fp32 (each head's one row padded to a 32-row tile:
  32x the bytes for every elementwise op), then ``sum(dim=1)``.
  ``new``: heads as the rows of one ``[1, 1, h, P]`` tile row: one matmul (reads the pooled keys once), relu /
  weight / ``sum(dim=-2)`` over 1/32 of the bytes.
* selection ``pairwise`` ([P, P] gt + ones matmul) vs ``sort`` (kth value of a descending ``ttnn.sort``).
* gather ``onehot``: [32, S] one-hot @ [S, 128] cache (4 cores, K = S); ``blocked``: the cache viewed as S / 128
  blocks of 128 rows, a [B, 32, 128] one-hot batched matmul, then the blocks summed.

    python models/experimental/glm53_flash_wh/scripts/bench_dsa_decode.py --seq 32896
"""

from __future__ import annotations

import argparse
import time

import torch

import ttnn

DRAM = ttnn.DRAM_MEMORY_CONFIG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=32896)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--heads", type=int, default=32)
    a = ap.parse_args()
    S, H, D, K = a.seq, a.heads, 128, a.k
    P = S // 4
    dev = ttnn.open_device(device_id=0)
    hifi4 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    up = lambda x, dt=ttnn.bfloat16: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    g = torch.Generator().manual_seed(0)
    qi_h = torch.randn(1, 1, 1, H * D, generator=g).bfloat16()
    pooled_h = torch.randn(1, 1, P, D, generator=g).bfloat16()
    wts_h = torch.randn(1, 1, 1, H, generator=g)
    valid = torch.ones(1, 1, 1, P)
    valid[..., P - 300 :] = 0
    # torch reference (fp32 math on the bf16 inputs)
    sc = torch.relu((qi_h.float().reshape(H, D) @ pooled_h.float()[0, 0].T) * D**-0.5)  # [H, P]
    ref_score = (sc * (wts_h.float().reshape(H, 1) * H**-0.5)).sum(0)  # [P]
    ref_score = torch.where(valid[0, 0, 0] > 0, ref_score, torch.tensor(-1e30))
    ref_sel = ref_score >= torch.sort(ref_score, descending=True).values[K - 1]

    qi = up(torch.nn.functional.pad(qi_h, (0, 0, 0, 31)))  # [1, 1, 32, H D], row 0 real
    pooled = up(pooled_h)
    wts = up(torch.nn.functional.pad(wts_h, (0, 0, 0, 31)), ttnn.float32)
    pv = up(valid, ttnn.float32)
    ones = up(torch.ones(1, 1, P, 32))

    def score_old():
        q = ttnn.reshape(ttnn.slice(qi, (0, 0, 0, 0), (1, 1, 1, H * D)), (1, H, 1, D))
        s = ttnn.matmul(
            q, pooled, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=hifi4, memory_config=DRAM
        )
        s = ttnn.relu(ttnn.multiply(s, D**-0.5))
        w = ttnn.permute(ttnn.multiply(ttnn.slice(wts, (0, 0, 0, 0), (1, 1, 1, H)), H**-0.5), (0, 3, 2, 1))
        out = ttnn.sum(ttnn.multiply(s, w), dim=1, keepdim=True)
        return ttnn.where(pv, out, -1e30)

    def score_new():
        q = ttnn.reshape(ttnn.slice(qi, (0, 0, 0, 0), (1, 1, 1, H * D)), (1, 1, H, D))
        s = ttnn.matmul(
            q, pooled, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=hifi4, memory_config=DRAM
        )
        s = ttnn.relu(ttnn.multiply(s, D**-0.5))  # [1, 1, H, P]
        w = ttnn.transpose(ttnn.multiply(ttnn.slice(wts, (0, 0, 0, 0), (1, 1, 1, H)), H**-0.5), -2, -1)  # [1,1,H,1]
        out = ttnn.sum(ttnn.multiply(s, w), dim=-2, keepdim=True)
        return ttnn.where(pv, out, -1e30)

    def sel_pairwise(score):
        higher = ttnn.gt(score, ttnn.transpose(score, -2, -1), dtype=ttnn.bfloat16)
        cnt = ttnn.matmul(higher, ones, dtype=ttnn.float32, compute_kernel_config=hifi4, memory_config=DRAM)
        cnt = ttnn.slice(ttnn.transpose(cnt, -2, -1), (0, 0, 0, 0), (1, 1, 1, P))
        return ttnn.lt(cnt, float(K))

    def sel_sort(score):
        vals, _ = ttnn.sort(score, dim=-1, descending=True)
        return ttnn.ge(score, ttnn.slice(vals, (0, 0, 0, K - 1), (1, 1, 1, K)))

    # gather of the 4 pool rows at pool_start
    cache_h = torch.randn(1, 1, S, D, generator=g).bfloat16()
    cache = up(cache_h)
    ps = 4 * (P - 517)
    j = torch.arange(S).float()
    G = torch.zeros(1, 1, 32, S)
    for r in range(4):
        G[0, 0, r, ps + r] = 1
    gath = up(G)
    B = S // 128
    Gb = torch.zeros(1, B, 32, 128)
    for r in range(4):
        Gb[0, (ps + r) // 128, r, (ps + r) % 128] = 1
    gath_b = up(Gb)
    ref_g = cache_h.float()[0, 0, ps : ps + 4]

    def gather_onehot():
        return ttnn.matmul(gath, cache, dtype=ttnn.float32, compute_kernel_config=hifi4, memory_config=DRAM)

    def gather_blocked():
        c = ttnn.reshape(cache, (1, B, 128, D))
        o = ttnn.matmul(gath_b, c, dtype=ttnn.float32, compute_kernel_config=hifi4, memory_config=DRAM)
        return ttnn.sum(o, dim=1, keepdim=True)

    def gather_blocked_nc():
        c = ttnn.reshape(cache, (1, B, 128, D))
        o = ttnn.matmul(gath_b, c, dtype=ttnn.float32, compute_kernel_config=hifi4, memory_config=DRAM)
        return ttnn.experimental.fast_reduce_nc(o, dims=[1])

    def timeit(fn, n=10):
        out = fn()
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        for _ in range(n):
            out = fn()
        ttnn.synchronize_device(dev)
        return (time.perf_counter() - t) / n * 1e3, out

    try:
        for name, fn in [("score_old", score_old), ("score_new", score_new)]:
            ms, out = timeit(fn)
            s = ttnn.to_torch(out).float().reshape(-1)[:P]
            err = (s - ref_score).abs()[valid[0, 0, 0] > 0].max().item()
            rel = err / ref_score[valid[0, 0, 0] > 0].abs().max().item()
            for sname, sfn in [("pairwise", sel_pairwise), ("sort", sel_sort)]:
                ms2, sel = timeit(lambda: sfn(out))
                sel = ttnn.to_torch(sel).float().reshape(-1)[:P] > 0
                print(
                    f"S={S} {name} {ms:7.3f} ms max_abs_err={err:.3e} rel={rel:.2e} | {sname:8s} {ms2:7.3f} ms "
                    f"sel_vs_ref_mismatch={int((sel != ref_sel).sum())} n_sel={int(sel.sum())}",
                    flush=True,
                )
        for name, fn in [("onehot", gather_onehot), ("blocked", gather_blocked), ("blocked_nc", gather_blocked_nc)]:
            try:
                ms, out = timeit(fn)
                got = ttnn.to_torch(out).float()[0, 0, :4]
                print(f"S={S} gather_{name:10s} {ms:7.3f} ms exact={torch.equal(got, ref_g)}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"S={S} gather_{name} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
