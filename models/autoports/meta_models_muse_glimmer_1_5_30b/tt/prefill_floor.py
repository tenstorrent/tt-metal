# SPDX-License-Identifier: Apache-2.0
"""Prefill floors per chip (PREFILL.md): FPU cycles of all tile matmuls over 110 cores, weight and KV bytes over DRAM."""
CYC = {"LoFi": 16, "HiFi2": 32, "HiFi3": 48, "HiFi4": 64}
ATT_ROW = 208 * 72 + 32 * 208  # tile matmuls per tile row and layer: q, k, v, gate columns and o
MM_ROW = ATT_ROW + 2 * 208 * 156 + 156 * 208  # with the feed-forward; the products with K and V are in attention()


def attention(L, start=0):
    """tile matmuls per chip for tokens [start, start + L): 8 heads x (4 + 4) per (query row, visible key tile)"""
    r0, r1 = start // 32, -(-(start + L) // 32)
    loc = sum(min(r, 64) + 0.5 for r in range(r0, r1)) * 64 * 39
    glob = sum(r + 0.5 for r in range(r0, r1)) * 64 * 13
    return loc + glob


def floor(L, fid="HiFi2", att_fid="HiFi3", kv_fid="HiFi2", start=0, chunk=512, wbytes=1088, cores=110, clk=1.35e9, bw=510e9):
    rows = -(-L // 32)
    # fid: the feed-forward's fidelity, att_fid: the attention's weights' (q, k, v, gate, o), kv_fid: the products with K and V. The defaults are the program's
    fpu = lambda n, f: n * CYC[f] / cores / clk  # noqa: E731
    n = -(-L // chunk)
    dram = n * MM_ROW * 52 * wbytes / bw
    kv = sum(34816 * (13 * (start + c * chunk) / 128 + 39 * min((start + c * chunk) / 128, 16)) for c in range(n)) / bw
    return {"fpu_mm": rows * 52 * (fpu(ATT_ROW, att_fid) + fpu(MM_ROW - ATT_ROW, fid)), "fpu_att": fpu(attention(L, start), kv_fid), "weights": dram, "kv": kv}


if __name__ == "__main__":
    for kv_fid in ("HiFi2", "HiFi3"):
        print(f"feed-forward HiFi2, attention's weights HiFi3, products with K and V {kv_fid}: ms, FPU weight matmuls | FPU attention | weight reads | KV reads | floor")
        for L in (128, 4096, 32768, 131072, 1048576):
            f = floor(L, kv_fid=kv_fid, chunk=min(L, 512))
            print(f"{L:8d} | " + " | ".join(f"{f[k] * 1e3:10.1f}" for k in f) + f" | {max(f['fpu_mm'] + f['fpu_att'], f['weights'] + f['kv']) * 1e3:10.1f}")
