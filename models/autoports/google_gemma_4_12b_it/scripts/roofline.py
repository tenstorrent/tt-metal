"""Roofline for gemma-4-12B-it on p300 (TP=2): decode DRAM floor per chip, prefill FPU floor.

Usage: python roofline.py [--measured-decode b,ctx,ms ...] [--measured-prefill L,s ...]
Dtype bytes per element: bf16 2, bfp8 1088/1024, bfp4 576/1024.
"""
import argparse

H, I, V, NL = 3840, 15360, 262144, 48
WINDOW = 1024
LAYER_TYPES = ["g" if (i % 6 == 5) else "s" for i in range(NL)]
TP = 2
BYTES = {"bf16": 2.0, "bfp8": 1088 / 1024, "bfp4": 576 / 1024}
DRAM_BW = 512e9  # nominal per chip


def layer_params_per_chip(t):
    """(attn_params, mlp_params) per chip for one layer."""
    if t == "s":
        q, kv, o = 16 * 256 // TP, 2 * 8 * 256 // TP, 16 * 256 // TP
        attn = H * (q + kv) + o * H
    else:
        q, k, o = 16 * 512 // TP, 512, 16 * 512 // TP  # single kv head replicated, K=V shares k_proj
        attn = H * (q + k) + o * H
    mlp = 3 * H * I // TP
    return attn, mlp


def decode_bytes_per_chip(
    batch, ctx, w_attn="bfp8", w_mlp="bfp8", w_head="bfp8", kv="bfp8", global_kv_split=1, global_kv_dims=1024
):
    """Bytes each chip reads per decode step. global_kv_split: global-layer KV sequence split over chips (1 = replicated).
    global_kv_dims: dims stored per global token (K 512 + V 512 = 1024; 640 with shared-V MLA-style layout)."""
    wa = wm = 0
    for t in LAYER_TYPES:
        a, m = layer_params_per_chip(t)
        wa += a
        wm += m
    weights = wa * BYTES[w_attn] + wm * BYTES[w_mlp]
    head = V // TP * H * BYTES[w_head]
    n_s = LAYER_TYPES.count("s")
    n_g = NL - n_s
    kv_s = n_s * min(ctx, WINDOW) * (8 // TP) * 256 * 2 * BYTES[kv]
    kv_g = n_g * ctx * global_kv_dims * BYTES[kv] / global_kv_split
    kvb = batch * (kv_s + kv_g)
    return dict(
        weights=weights, head=head, kv=kvb, kv_sliding=batch * kv_s, kv_global=batch * kv_g, total=weights + head + kvb
    )


def prefill_tiles_per_chip(L, causal=True):
    """Tile matmuls (32x32x32) on the busiest chip for an L-token prompt (last-token LM head only)."""
    t = 0.0
    m = L / 32
    for lt in LAYER_TYPES:
        a, mm = layer_params_per_chip(lt)
        t += m * (a + mm) / (32 * 32)
        if lt == "s":
            heads, hd = 16 // TP, 256
            # each query attends min(pos+1, WINDOW) keys
            keys = sum(min(p + 1, WINDOW) for p in range(0, L, 32)) * 32 / L if L else 0
            t += heads * 2 * m * (keys / 32) * (hd / 32)  # QK^T and PV
        else:
            heads, hd = 16 // TP, 512
            keys = (L + 1) / 2 if causal else L
            t += heads * 2 * m * (keys / 32) * (hd / 32)
    t += 1 * (V // TP) * H / (32 * 32)  # last-token head, one tile row
    return t


def fpu_floor_s(L, cycles_per_tile=32, cores=110, clock_hz=1.35e9):
    return prefill_tiles_per_chip(L) * cycles_per_tile / (cores * clock_hz)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w-attn", default="bfp8")
    ap.add_argument("--w-mlp", default="bfp8")
    ap.add_argument("--w-head", default="bfp8")
    ap.add_argument("--kv", default="bfp8")
    ap.add_argument("--global-kv-split", type=int, default=1)
    ap.add_argument("--global-kv-dims", type=int, default=1024)
    ap.add_argument("--measured-decode", nargs="*", default=[], help="batch,ctx,ms")
    ap.add_argument("--measured-prefill", nargs="*", default=[], help="L,seconds")
    ap.add_argument("--clock-mhz", type=float, default=1350)
    ap.add_argument("--fidelity-cycles", type=int, default=32, help="16 LoFi, 32 HiFi2, 48 HiFi3, 64 HiFi4")
    a = ap.parse_args()
    kw = dict(
        w_attn=a.w_attn,
        w_mlp=a.w_mlp,
        w_head=a.w_head,
        kv=a.kv,
        global_kv_split=a.global_kv_split,
        global_kv_dims=a.global_kv_dims,
    )
    print(f"dtypes: {kw}")
    print(f"{'batch':>5} {'ctx':>7} {'weights GB':>10} {'head GB':>8} {'kv GB':>7} {'total GB':>8} {'floor ms':>8}")
    for b in (1, 16):
        for c in (4096, 32768, 262144):
            d = decode_bytes_per_chip(b, c, **kw)
            print(
                f"{b:>5} {c:>7} {d['weights']/1e9:>10.3f} {d['head']/1e9:>8.3f} {d['kv']/1e9:>7.3f} "
                f"{d['total']/1e9:>8.3f} {d['total']/DRAM_BW*1e3:>8.2f}"
            )
    for s in a.measured_decode:
        b, c, ms = s.split(",")
        d = decode_bytes_per_chip(int(b), int(c), **kw)
        fl = d["total"] / DRAM_BW * 1e3
        print(f"measured b={b} ctx={c}: {float(ms):.2f} ms, floor {fl:.2f} ms, DRAM util {fl/float(ms):.3f}")
    print(f"\nprefill FPU floor @ {a.clock_mhz} MHz, {a.fidelity_cycles} cyc/tile, 110 cores:")
    for L in (128, 4096, 32768, 262144):
        fl = fpu_floor_s(L, a.fidelity_cycles, clock_hz=a.clock_mhz * 1e6)
        print(f"  L={L:>6}: tiles/chip {prefill_tiles_per_chip(L):.3e}  floor {fl:.3f} s")
    for s in a.measured_prefill:
        L, sec = s.split(",")
        fl = fpu_floor_s(int(L), a.fidelity_cycles, clock_hz=a.clock_mhz * 1e6)
        print(f"measured L={L}: {float(sec):.3f} s, FPU floor {fl:.3f} s, FPU util {fl/float(sec):.3f}")
