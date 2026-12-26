"""Decode DRAM roofline per chip: bytes each chip must read per step / 512 GB/s, per stage and per step.

  python tools/roofline.py                         floors at every batch size and context of the run spec
  python tools/roofline.py --ms 9.3 -b 1 -c 32768  DRAM utilization of a measured step

The floor counts every dense matrix once over the 4 chips. Matrices the implementation replicates (REPL) are bytes it
chooses to read, not bytes it must read: they are printed as "read as built" and stay part of the gap.
At batch > 1 pass --experts, the mean union of routed experts per layer measured on real routes; without it the
uniform-routing expectation is used and marked, which overstates the union (real routes are correlated).
"""
import argparse

CHIPS, BW = 4, 512e9
B8, B4, BF16 = 1088 / 1024, 576 / 1024, 2.0
H, QA, LAT, KROT, HD, LATQ, INT = 3072, 1024, 512, 64, 256, 192, 1536
NE, TOPK, VOCAB, WINDOW, BUDGET = 512, 16, 120832, 512, 2048
DSA = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
ENGRAM = (1, 11, 21, 31)
REPL = {"q_a", "kv_a"}  # read whole on every chip (no all-reduce between them and the next stage)


def union_uniform(b):
    return NE * (1 - (1 - TOPK / NE) ** b)


def layer(i, b, ctx, experts, built=False):
    """{stage: bytes per chip per step} of layer i: the floor, or as built (with replication)."""
    dsa, heads = i in DSA, 32 if i in DSA else 64
    share = lambda n: 1 if built and n in REPL else 1 / CHIPS
    p = {"q_a": H * QA, "kv_a": H * (LAT + KROT), "q_b": QA * heads * HD, "kv_b": LAT * heads * (LATQ + HD),
         "gate": H * heads * HD, "o_proj": heads * HD * H}  # fmt: skip
    if dsa:
        p["indexer"] = QA * 16 * 128 + H * 128 + H * 16
    r = {n: v * B8 * share(n) for n, v in p.items()}
    toks = min(ctx, BUDGET if dsa else WINDOW)
    # SWA latents are held whole on every chip; DSA latents and index keys are split over the chips by sequence
    r["kv"] = b * toks * (LAT + KROT) * BF16 * (1 / CHIPS if dsa else 1)
    if dsa:
        r["index_keys"] = b * ctx / 4 * 128 * BF16 / CHIPS
    if i == 0:
        r["mlp"] = 3 * H * 13824 * B8 / CHIPS
    else:
        r["moe_static"] = (H * NE * BF16 + 5 * H * INT * B8) / CHIPS  # the router is bf16
        r["experts"] = experts * 3 * INT * INT * B4 / CHIPS
    if i in ENGRAM:
        r["engram"] = 5 * INT * H * B8 / CHIPS  # table rows come from host memory
    return r


def step(b, ctx, experts=None, built=False):
    e = TOPK if b == 1 else (experts or union_uniform(b))
    out = {}
    for i in range(42):
        for k, v in layer(i, b, ctx, e, built).items():
            out[k] = out.get(k, 0) + v
    out["lm_head"] = H * VOCAB * B8 / CHIPS
    return out, e


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--ms", type=float); a.add_argument("-b", type=int); a.add_argument("-c", type=int)
    a.add_argument("--experts", type=float)
    a = a.parse_args()
    us = lambda v: v / BW * 1e6
    for name, i in (("SWA+MoE", 2), ("DSA+MoE", 5), ("DSA+dense", 0), ("DSA+MoE+engram", 1)):
        r = layer(i, 1, 32768, TOPK)
        print(f"{name:15s} {us(sum(r.values())):6.1f} us  " + " ".join(f"{k} {us(v):.1f}" for k, v in r.items()))
    for b in [a.b] if a.b else (1, 16):
        for c in [a.c] if a.c else (4096, 32768, 131072, 1048576):
            r, e = step(b, c, a.experts)
            f = us(sum(r.values())) / 1e3
            g = us(sum(step(b, c, a.experts, True)[0].values())) / 1e3
            note = " (uniform-routing estimate)" if b > 1 and not a.experts else ""
            print(f"b{b} ctx {c}: floor {f:.2f} ms (read as built {g:.2f}), experts/layer {e:.0f}{note}" + (f", utilization {f / a.ms:.3f}" if a.ms else ""))
