# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One-chip microbenchmark of the DSA decode pool selection (mla.MLA._dsa_mask_decode): keep pool p iff its score is
>= the k-th largest valid score (ties included).

* ``pairwise`` (current): [P, P] ``gt`` + a matmul with ones counts the strictly-higher pools; O(P^2).
* ``sort``: ``ttnn.sort`` (fp32, descending; multi-core for wide rows), the k-th value as the threshold; O(P log^2 P).
* ``topk``: ``ttnn.topk`` k = 512 (single core above k = 64), the k-th value as the threshold.

Each method's selection must equal the pairwise one bit for bit (random scores with forced ties, -1e30 invalid tail).

    python models/experimental/glm53_flash_wh/scripts/bench_dsa_select.py --pools 2048,8192
"""

from __future__ import annotations

import argparse
import time

import torch

import ttnn

DRAM = ttnn.DRAM_MEMORY_CONFIG


def pairwise(score, ones, k, hifi4):
    higher = ttnn.gt(score, ttnn.transpose(score, -2, -1), dtype=ttnn.bfloat16)
    count = ttnn.matmul(higher, ones, dtype=ttnn.float32, compute_kernel_config=hifi4, memory_config=DRAM)
    P = score.shape[-1]
    count = ttnn.slice(ttnn.transpose(count, -2, -1), (0, 0, 0, 0), (1, 1, 1, P))
    return ttnn.lt(count, float(k))


def pairwise_fast(score, ones, k, ckc, dtype):
    """pairwise with the [P, P] 0/1 matrix in ``dtype`` and the count matmul at ``ckc`` (0/1 x 1: exact at LoFi)."""
    higher = ttnn.gt(score, ttnn.transpose(score, -2, -1), dtype=dtype)
    count = ttnn.matmul(higher, ones, dtype=ttnn.float32, compute_kernel_config=ckc, memory_config=DRAM)
    P = score.shape[-1]
    count = ttnn.slice(ttnn.transpose(count, -2, -1), (0, 0, 0, 0), (1, 1, 1, P))
    return ttnn.lt(count, float(k))


def by_sort(score, k):
    vals, _ = ttnn.sort(score, dim=-1, descending=True)
    kth = ttnn.slice(vals, (0, 0, 0, k - 1), (1, 1, score.shape[-2], k))
    return ttnn.ge(score, kth)


def by_topk(score, k):
    vals, _ = ttnn.topk(score, k=k, dim=-1, largest=True, sorted=True)
    kth = ttnn.slice(vals, (0, 0, 0, k - 1), (1, 1, score.shape[-2], k))
    return ttnn.ge(score, kth)


def timeit(fn, dev, n=5):
    out = fn()
    ttnn.synchronize_device(dev)
    t = time.perf_counter()
    for _ in range(n):
        out = fn()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t) / n * 1e3, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="2048,8192")
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--rows", type=int, default=1, help="query rows (prefill: 256 a block; decode: 1)")
    ap.add_argument("--methods", default="pairwise,sort,topk")
    a = ap.parse_args()
    dev = ttnn.open_device(device_id=a.device)
    hifi4 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    lofi = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    try:
        for P in [int(x) for x in a.pools.split(",")]:
            g = torch.Generator().manual_seed(P)
            R = a.rows
            s = torch.randn(1, 1, R, P, generator=g) * 3
            s[..., ::7] = s[..., 3:4]  # ties, some around the k-th value
            s[..., P - P // 16 :] = -1e30  # invalid (incomplete / beyond-length) pools
            s[..., 100 : 100 + 40] = torch.sort(s[..., : P - P // 16], descending=True).values[..., a.k - 20 : a.k + 20]
            if R > 1:
                s[..., R // 2 :, P // 2 :] = -1e30  # rows with fewer valid pools
            score = ttnn.from_torch(s, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            ones = ttnn.from_torch(torch.ones(1, 1, P, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            ones8 = ttnn.from_torch(torch.ones(1, 1, P, 32), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
            ref_t = (s >= torch.sort(s, descending=True).values[..., a.k - 1 : a.k]).float()
            res = {}
            for name, fn in [
                ("pairwise", lambda: pairwise(score, ones, a.k, hifi4)),
                ("pw_lofi", lambda: pairwise_fast(score, ones, a.k, lofi, ttnn.bfloat16)),
                ("pw_lofi8", lambda: pairwise_fast(score, ones, a.k, lofi, ttnn.bfloat8_b)),
                ("pw_lofi8b", lambda: pairwise_fast(score, ones8, a.k, lofi, ttnn.bfloat8_b)),
                ("sort", lambda: by_sort(score, a.k)),
                ("topk", lambda: by_topk(score, a.k)),
            ]:
                if name not in a.methods.split(",") or (name.startswith("p") and R > 1):
                    continue
                try:
                    ms, out = timeit(fn, dev)
                    got = ttnn.to_torch(out).float()[..., :R, :P]
                    res[name] = got
                    ok = torch.equal(got, ref_t)
                    print(f"P={P} {name:8s} {ms:8.3f} ms  exact_vs_torch={ok} n_sel={int(got.sum())}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"P={P} {name:8s} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
