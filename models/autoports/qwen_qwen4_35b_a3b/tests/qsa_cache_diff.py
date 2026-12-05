"""QSA caches after a 32K context: decode-built vs prefill-built vs the fp32 reference, per QSA layer.

  python -m models.autoports.qwen_qwen4_35b_a3b.tests.qsa_cache_diff DEC.pt PF.pt [REF.pt] [--n 32768]

DEC / PF: state dumps of test_generator_accuracy (--dump-state; {"qsa": {L: {"kv", "kc", "bt", "tail": per chip}}}).
REF: tests/qsa_block_occupancy.py --save-caches ({L: {k, v: [2, n, 256], ckeys: [n / 4, 128]}}). Per layer, for
chip 0 (KV head 0) and chip 2 (KV head 1): k and v rel error per token (|a - b| / |b| over the 256 values) as the mean
per 4K position bucket, kc per group likewise, for pf vs dec and (with REF) dec vs ref and pf vs ref; and the mean over
the first 32 tokens of every C-token prefill chunk vs all tokens (C = 2048, 8192), to show chunk-start effects.
"""

import argparse

import torch


def per_row_rel(a, b):
    return (a.double() - b.double()).norm(dim=-1) / (b.double().norm(dim=-1) + 1e-30)


def tt_rows(d, L, c, n):
    q = d["qsa"][L]
    bt = q["bt"][c][0].long()
    t = torch.arange(n)
    p = bt[t // 128] * 32 + (t % 128) // 4
    kv = q["kv"][c].float().reshape(-1, 4, 512)[p, t % 4]
    g = torch.arange(n // 4)
    kc = q["kc"][c].float()[bt[g // 32] * 32 + g % 32]
    return kv[:, :256], kv[:, 256:], kc


def fmt_buckets(r, step):
    return " ".join(f"{float(r[i : i + step].mean()):.4f}" for i in range(0, r.numel(), step))


def chunk_start(r, C, per=1):
    t = torch.arange(r.numel()) * per
    m = (t % C) < 32
    return f"{float(r[m].mean()):.4f}/{float(r.mean()):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dec")
    ap.add_argument("pf")
    ap.add_argument("ref", nargs="?", default="")
    ap.add_argument("--n", type=int, default=32768)
    a = ap.parse_args()
    n = a.n
    dd = torch.load(a.dec, map_location="cpu", weights_only=False)
    dp = torch.load(a.pf, map_location="cpu", weights_only=False)
    rf = torch.load(a.ref, map_location="cpu", weights_only=False) if a.ref else {}
    print(f"rel error per token, mean per 4K bucket (k, v) / per 1K groups (kc); "
          f"chunk starts: mean over the first 32 tokens of each chunk / all")  # fmt: skip
    for L in sorted(dd["qsa"]):
        for c in (0, 2):
            h = c // 2
            kd, vd, cd = tt_rows(dd, L, c, n)
            kp, vp, cp = tt_rows(dp, L, c, n)
            pairs = [("pf-dec", (kp, vp, cp), (kd, vd, cd))]
            if L in rf:
                kr, vr = rf[L]["k"][h, :n].float(), rf[L]["v"][h, :n].float()
                cr = rf[L]["ckeys"][: n // 4].float()
                pairs += [("dec-ref", (kd, vd, cd), (kr, vr, cr)), ("pf-ref", (kp, vp, cp), (kr, vr, cr))]
            for name, (k1, v1, c1), (k0, v0, c0) in pairs:
                rk, rv, rc = per_row_rel(k1, k0), per_row_rel(v1, v0), per_row_rel(c1, c0)
                print(f"L{L:02d} kvh{h} {name:7s} k {float(rk.mean()):.4f} [{fmt_buckets(rk, 4096)}] "
                      f"v {float(rv.mean()):.4f} [{fmt_buckets(rv, 4096)}] kc {float(rc.mean()):.4f} "
                      f"[{fmt_buckets(rc, 1024)}] | starts k 2K {chunk_start(rk, 2048)} 8K {chunk_start(rk, 8192)} "
                      f"kc 2K {chunk_start(rc, 2048, 4)} 8K {chunk_start(rc, 8192, 4)}")  # fmt: skip


if __name__ == "__main__":
    main()
