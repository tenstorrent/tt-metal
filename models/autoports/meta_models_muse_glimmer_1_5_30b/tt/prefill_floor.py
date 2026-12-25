# SPDX-License-Identifier: Apache-2.0
"""Prefill floors per chip (PREFILL.md): FPU cycles of all tile matmuls over 110 cores, weight and KV bytes over DRAM."""
CYC = {"LoFi": 16, "HiFi2": 32, "HiFi4": 64}
MM_ROW = 208 * 72 + 32 * 208 + 2 * 208 * 156 + 156 * 208  # tile matmuls per tile row and layer without attention


def attention(L, start=0):
    """tile matmuls per chip for tokens [start, start + L): 8 heads x (4 + 4) per (query row, visible key tile)"""
    r0, r1 = start // 32, -(-(start + L) // 32)
    loc = sum(min(r, 64) + 0.5 for r in range(r0, r1)) * 64 * 39
    glob = sum(r + 0.5 for r in range(r0, r1)) * 64 * 13
    return loc + glob


def floor(L, fid="HiFi2", start=0, chunk=512, wbytes=1088, cores=110, clk=1.35e9, bw=510e9):
    rows = -(-L // 32)
    mm, att = rows * MM_ROW * 52, attention(L, start)
    fpu = lambda n: n * CYC[fid] / cores / clk  # noqa: E731
    n = -(-L // chunk)
    dram = n * MM_ROW * 52 * wbytes / bw
    kv = sum(34816 * (13 * (start + c * chunk) / 128 + 39 * min((start + c * chunk) / 128, 16)) for c in range(n)) / bw
    return {"fpu_mm": fpu(mm), "fpu_att": fpu(att), "weights": dram, "kv": kv}


if __name__ == "__main__":
    for L in (128, 4096, 32768, 131072, 1048576):
        f = floor(L, chunk=min(L, 512))
        print(f"{L:8d} | " + " | ".join(f"{f[k] * 1e3:10.1f}" for k in f) + f" | {max(f['fpu_mm'] + f['fpu_att'], f['weights'] + f['kv']) * 1e3:10.1f}")
