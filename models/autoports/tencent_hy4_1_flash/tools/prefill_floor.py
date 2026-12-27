"""Prefill floors per chip: FPU (tile matmuls on 110 cores at 1.35 GHz) and DRAM (bytes read / 512 GB/s), 4 chips.

  python tools/prefill_floor.py                    per layer kind and chunk, then whole prompts
Cycles per 32x32 tile matmul: 16 per fidelity phase. Dense bfp8 weights: --dense phases (default 3), experts bfp4: 2,
attention scores 2. Counted: every projection, the routed experts' share, attention over the 512-token window (SWA) or
the 2048-token budget (DSA, scored in latent form over the union of the groups that 32 neighbouring queries select),
the index scoring over all earlier groups (grows with the square of the length)."""
import argparse
import numpy as np

CORES, HZ, CHIPS, BW = 110, 1.35e9, 4, 512e9
DSA = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
B8, B4 = 1088, 576
EXPERT = 124416 * 8                       # bytes per chip
DISTINCT = {128: 395, 256: 454, 512: 488, 1024: 504}  # measured on the goldens; 512 above
UNION = 770                                # groups selected by 32 neighbouring queries: measured 753-777 of about 900 existing (mixed4k);
                                           # longer contexts are not measured and may select more


def layer(i, T, pos, ph):
    """tile matmuls x phases for T tokens at position pos, over all chips; bytes per chip"""
    r = T / 32
    dsa, H = i in DSA, 32 if i in DSA else 64
    proj = 96 * 32 + 96 * 18 + 96 * H * 8 + 32 * H * 8 + H * 8 * 96
    if dsa:
        proj += 96 * 5 + 32 * 64
    by = proj * B8 / CHIPS + 3 * (96 * 50) * B8 / CHIPS  # q_a, kv_a are replicated
    cyc = {}
    if dsa:
        # K and V per head from the latents while the whole prefix is short, else scores and sums on the latents
        L = pos + T
        full = 16 * H * (16 * L / 32 / r * 14 * 1 + 0) / 16 + H * (pos + T / 2) / 32 * 16
        lat = H * 6 * 16 + H * min(UNION * 4, L) / 32 * (18 + 16) + H * 16 * 8
        by += 0
        cyc["attention"] = 2 * min(full, lat)
        cyc["index"] = 2 * 16 * (pos + T / 2) / 4 / 32 * 4
        kv = min(UNION * 4, L) * 1152 / CHIPS * (r if L > 4096 else 1) + L / 4 * 256 / CHIPS
    else:
        cyc["attention"] = 2 * (H * 17 * 16)
        proj += 16 * H * 14 * (1 + 512 / T if pos else 1)
        kv = 512 * 1152 if pos else 0
    cyc["projections"] = ph * proj
    if i == 0:
        cyc["mlp"] = ph * 3 * 96 * 432
        by += 3 * 96 * 432 * B8 / CHIPS
    else:
        cyc["moe dense"] = ph * (96 * 16 + 5 * 96 * 48)
        cyc["experts"] = 2 * 16 * 3 * 48 * 48
        by += (96 * 16 * 2048 + 5 * 96 * 48 * B8) / CHIPS + DISTINCT.get(T, 512) * EXPERT
    f = {k: v * r * 16 / CHIPS / CORES / HZ for k, v in cyc.items()}
    return f, (by + kv) / BW


def parts(T, pos=0, ph=3):
    """floor of every program of a layer with experts, us: {program: (sliding-window layer, sparse layer, what sets it)}. FPU as in layer();
    links: 26 GB/s per link and direction, PREFILL.md P3; tiles: every tile once through the unpacker, 64 bytes per cycle, on all cores"""
    r = T / 32
    fpu = lambda tiles, phases: tiles * phases * r * 16 / CHIPS / CORES / HZ * 1e6
    tiles = lambda n, bytes_: n * bytes_ / 64 / CORES / HZ * 1e6
    link = lambda us: us * T / 2048
    s, d = layer(2, T, pos, ph)[0], layer(5, T, pos, ph)[0]
    heads = lambda H: 96 * 32 + 96 * 18 + 96 * H * 8  # q_a, kv_a, gate
    x = {
        "attention matmul": (fpu(heads(64), ph), fpu(heads(32) + 96 * 5, ph), "FPU"),
        "attention": (s["attention"] * 1e6 + fpu(32 * 64 * 8 + 16 * 64 * 14, ph), (d["attention"] + d["index"]) * 1e6 + fpu(32 * 32 * 8 + 32 * 64, ph), "FPU"),
        "o_proj": (fpu(64 * 8 * 96, ph), fpu(32 * 8 * 96, ph), "FPU"),
        "shuffle out": (link(121),) * 2 + ("links",),
        # 96 hidden tiles x (about 30 products and sums of tiles, 4 phases) per tile row of the chip's quarter; constants 16 KB per hidden tile
        "boundary": (max(fpu(96 * 30, 4), 96 * 16384 / BW * 1e6),) * 2 + ("FPU, about",),
        "shuffle in": (link(91),) * 2 + ("links",),
        "edge": (link(121 + 91),) * 2 + ("links, both exchanges",),  # the two shuffles and the boundary in one program
        "matmul 1": (fpu(96 * 16 + 3 * 96 * 48, ph),) * 2 + ("FPU",),
        "shuffle 1": (link(106),) * 2 + ("links",),
        # 512 keys per token in fp32: read once, three SFPU cycles per 32 keys; the sort itself is not counted
        "glue 2": (max(tiles(r * 16, 4096), r * 16 * 32 * 3 / CORES / HZ * 1e6),) * 2 + ("SFPU, without the sort",),
        "experts": (max(s["experts"] * 1e6, DISTINCT.get(T, 512) * EXPERT / BW * 1e6),) * 2 + ("DRAM or FPU",),
        "shuffle 2": (link(61),) * 2 + ("links",),
        "matmul 2": (fpu(96 * 48, ph),) * 2 + ("FPU",),
        "matmul 3": (fpu(96 * 48, ph),) * 2 + ("FPU",),
    }
    for n, k in {"o_proj to bf16": 96, "glue 1": 48 + 32, "sums to bf16": 48, "tilize": 48, "add parts": 48, "glue 5": 96}.items():
        x[n] = (tiles(r * k, 4096),) * 2 + ("tiles",)
    return x


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--dense", type=float, default=3)
    a.add_argument("--union", type=int, default=UNION)
    a = a.parse_args(); UNION = a.union
    print("us per layer, chunk at position 0: FPU | DRAM")
    print("chunk     " + "".join(f"{n:>22s}" for n in ("SWA + MoE", "DSA + MoE", "DSA + dense")) + "   all 42 layers, ms: FPU, DRAM, max per layer")
    for T in (128, 256, 512, 1024, 2048, 4096, 8192):
        x = [layer(i, T, 0, a.dense) for i in range(42)]
        s = "".join(f"{sum(x[i][0].values()) * 1e6:12.0f} |{x[i][1] * 1e6:8.0f}" for i in (2, 5, 0))
        t = [(sum(f.values()), d) for f, d in x]
        print(f"{T:6d}    {s}   {sum(f for f, _ in t) * 1e3:6.1f} {sum(d for _, d in t) * 1e3:6.1f} {sum(max(p) for p in t) * 1e3:6.1f}")
    print("parts of the FPU floor, chunk 2048:", {n: {k: round(v * 1e6) for k, v in layer(i, 2048, p, a.dense)[0].items()} for n, i, p in (("SWA+MoE", 2, 0), ("DSA+MoE at 32K", 5, 30720), ("DSA+MoE at 1M", 5, 1 << 20))})
    for T in (128, 512, 2048):
        print(f"by program, chunk {T} at 0, us: sliding / sparse: " + ", ".join(f"{n} {a:.1f} / {b:.1f} ({w})" for n, (a, b, w) in parts(T, 0, a.dense).items()))
    print("whole prompts, seconds: FPU floor, DRAM floor, sum over layers and chunks of the larger")
    for C in (1024, 2048, 4096):
        for L in (128, 4096, 32768, 131072, 1048576):
            n = [(p, min(C, L - p)) for p in range(0, L, C)]
            F = D = M = 0
            for p, T in n:
                for i in range(42):
                    f, d = layer(i, T, p, a.dense)
                    F += sum(f.values()); D += d; M += max(sum(f.values()), d)
            print(f"  chunk {C:5d} length {L:8d}: {F:8.3f} {D:8.3f} {M:8.3f}   {L / M:8.0f} tok/s")
