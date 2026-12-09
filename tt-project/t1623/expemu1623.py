#!/usr/bin/env python3
"""Task 1623 Step C: which part of the device's attention op (ring SDPA, streaming path) makes its error?

CPU emulation on the device's own dumped inputs of a block (qn, kn, v) against the device's dumped output (att).
Every arm is the online softmax over K chunks the kernel runs (running max, correction exp(prev_max - new_max),
running sum, output accumulator); the reference E is that in float32 with the exact exp.
  A   the main exp is Schraudolph's fast approximation, as the streaming kernel hard-codes it
      (compute_streaming.hpp:385 `exp_packthread_tile<true, ...>`, ckernel_sfpu_exp.h:1081); the rest float32
  B   exact exp; bf16 where the op has bf16 without fp32_dest_acc_en: Q.K^T accumulated over 32-wide tiles of the
      head dim, weights, row sum and weights.V accumulated over 32-key tiles, running max, sum and output per K chunk
  AB  both: the device emulation
Not modelled: the ring merge between devices (one stream over all keys here), the packer's rounding mode
(round to nearest even here), HiFi4's own multiply error.
Host CPUs only (f201: nice 19, at most 24 threads).
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.environ.get("T1623_SITE"), os.environ.get("T1623_SRC")):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--threads", type=int, default=24)
ap.add_argument("--blocks", default="0,24")
ap.add_argument("--stride", type=int, default=8)
ap.add_argument("--heads", type=int, default=56)
ap.add_argument("--k-chunk", type=int, default=512)
ap.add_argument("--arms", default="E,A,B,AB", help="E first; see FLAGS")
ap.add_argument("--tag", default="expemu")
ap.add_argument("--q-step", type=int, default=2, help="use every n-th sampled query row")
a = ap.parse_args()

torch.set_num_threads(max(1, min(a.threads, 24)))
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)

import cmp1577 as C  # noqa: E402

R = a.root
DEV, CPU, OUT = f"{R}/dev", f"{R}/cpu", f"{R}/out"
os.makedirs(OUT, exist_ok=True)
SCHR_A, SCHR_BC = 369.329925537109375, 32500.818359375  # ckernel_sfpu_exp.h: A = 256/ln2, B - C
TILE = 32
# what is bf16 (or fast) in an arm: f fast exp, L logits (Q.K^T over the head dim's tiles, and the max subtraction),
# W the weights, T row sum and weights.V accumulated over 32-key tiles inside a K chunk, s / o the running sum / output
# per K chunk, c the max-correction factor
FLAGS = {"E": "", "A": "f", "B": "LWTsoc", "AB": "fLWTsoc", "L": "L", "W": "W", "T": "T", "Ss": "s", "So": "o"}
NAMES = {
    "A": "fast exp alone (Schraudolph, as the kernel's main exp)",
    "B": "bf16 accumulation alone (exact exp)",
    "AB": "both: the device emulation",
    "L": "bf16 only in the logits (Q.K^T over the head dim's 4 tiles, max subtraction)",
    "W": "bf16 only in the weights after the exp",
    "T": "bf16 only in the 32-key tile steps inside a K chunk (row sum, weights.V)",
    "Ss": "bf16 only in the running row sum, per K chunk",
    "So": "bf16 only in the running output, per K chunk",
}


def say(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def r16(t):
    return t.to(torch.bfloat16).to(torch.float32)


def schr(x):
    """Schraudolph exp of x <= 0 as the kernel runs it: int16(A x + (B - C)) << 15 read as a float; negative -> 0."""
    i = torch.round(x * SCHR_A + SCHR_BC).clamp_(min=0, max=32767).to(torch.int32)
    return (i << 15).view(torch.float32)


def rel(x, y):
    return 100.0 * math.sqrt(float((x.double() - y.double()).pow(2).sum()) / max(float(y.double().pow(2).sum()), 1e-300))


def cos(x, y):
    x, y = x.double().flatten(), y.double().flatten()
    return float((x * y).sum() / max(float(x.norm() * y.norm()), 1e-300))


def row_map():
    lay = C.load(f"{CPU}/layout.pt")
    ent = C.load(f"{DEV}/entry.pt")
    meta = json.load(open(f"{DEV}/meta.json")) if os.path.exists(f"{DEV}/meta.json") else {}
    notes = []
    rm = C.build_rowmap(ent, lay, meta, notes)
    if rm is None:
        raise SystemExit(f"row map: {notes}")
    return rm


def run_block(i, rm):
    t0 = time.time()
    b = f"block{i:02d}"
    H, st = a.heads, a.stride
    ld = lambda t: C.load(f"{DEV}/{b}-{t}.pt")  # noqa: E731
    v = ld("v")
    HD = v.shape[-1]
    D = HD // H
    dc = rm.dev_of_cpu.long()
    keys = torch.sort(dc).values  # the valid device rows, in the device's order
    sub = torch.sort(dc[(dc % st == 0).nonzero().flatten()] // st).values[:: a.q_step]
    vv = v.reshape(-1, HD)[keys].float().unflatten(-1, (H, D)).permute(1, 0, 2).contiguous()  # [H, n, D]
    k = ld("kn").reshape(H, -1, D)[:, keys].float().contiguous()  # [H, n, D]
    q = ld(f"qn-s{st}").reshape(H, -1, D)[:, sub].float().contiguous()  # [H, nq, D]
    attd = ld(f"att-s{st}").reshape(-1, HD)[sub].float()  # [nq, H*D]
    n, nq, scale = k.shape[1], q.shape[1], D**-0.5
    say(f"{b}: {n} keys, {nq} query rows, {H} heads x {D}, K chunk {a.k_chunk}; loaded {time.time() - t0:.0f} s")
    arms = a.arms.split(",")
    m = {x: torch.full((H, nq, 1), float("-inf")) for x in arms}
    ssum = {x: torch.zeros(H, nq, 1) for x in arms}
    out = {x: torch.zeros(H, nq, D) for x in arms}
    low = [0, 0]  # scaled logits under -88, the fast exp's stated lower bound
    for lo in range(0, n, a.k_chunk):
        kt = k[:, lo : lo + a.k_chunk].transpose(1, 2).contiguous()  # [H, D, kc]
        vc = vv[:, lo : lo + a.k_chunk]
        kc = vc.shape[1]
        s32 = torch.bmm(q, kt)
        s16 = torch.zeros_like(s32)  # Q.K^T accumulated tile by tile over the head dim in a bf16 register
        for d0 in range(0, D, TILE):
            s16 = r16(s16 + torch.bmm(q[:, :, d0 : d0 + TILE], kt[:, d0 : d0 + TILE]))
        for x in arms:
            fl = FLAGS[x]
            s = s16 if "L" in fl else s32
            m_new = torch.maximum(m[x], s.amax(-1, keepdim=True))
            corr = torch.exp((m[x] - m_new) * scale)
            xs = (s - m_new) * scale
            if "L" in fl:
                xs = r16(xs)  # the kernel subtracts the max in a bf16 register
            if x == "A":
                low[0] += int((xs < -88).sum())
                low[1] += xs.numel()
            w = schr(xs) if "f" in fl else torch.exp(xs)
            if "W" in fl:
                w = r16(w)
            if "c" in fl:
                corr = r16(corr)
            if "T" in fl:
                cs, co = torch.zeros(H, nq, 1), torch.zeros(H, nq, D)
                for k0 in range(0, kc, TILE):
                    cs = r16(cs + w[:, :, k0 : k0 + TILE].sum(-1, keepdim=True))
                    co = r16(co + torch.bmm(w[:, :, k0 : k0 + TILE], vc[:, k0 : k0 + TILE]))
            else:
                cs, co = w.sum(-1, keepdim=True), torch.bmm(w, vc)
            ns, no = ssum[x] * corr + cs, out[x] * corr + co
            ssum[x] = r16(ns) if "s" in fl else ns
            out[x] = r16(no) if "o" in fl else no
            m[x] = m_new
        if (lo // a.k_chunk) % 10 == 0:
            say(f"{b}: key chunk {lo // a.k_chunk + 1} of {-(-n // a.k_chunk)}, {time.time() - t0:.0f} s")
    res = {x: (out[x] / ssum[x]).permute(1, 0, 2).flatten(1, 2) for x in arms}
    for x in arms:
        if "o" in FLAGS[x]:
            res[x] = r16(res[x])  # the op's output is bf16
    E, dev_err = res["E"], attd - res["E"]
    row = {"block": i, "keys": n, "query_rows": nq, "k_chunk": a.k_chunk, "device_pct": rel(attd, E), "arms": {}}
    for x in arms[1:]:
        row["arms"][x] = {
            "pct": rel(res[x], E),
            "cos_with_device_error": cos(dev_err, res[x] - E),
            "device_against_arm_pct": rel(attd, res[x]),
        }
    row["logits_under_minus_88"] = low[0]
    row["logits"] = low[1]
    row["s"] = time.time() - t0
    say(f"{b}: {json.dumps(row)}")
    return row


def main():
    rm = row_map()
    rows = [run_block(int(x), rm) for x in a.blocks.split(",")]
    json.dump(rows, open(f"{OUT}/{a.tag}.json", "w"), indent=1)
    names = NAMES
    lines = [
        "| block | arm | error at the op's output, % of the exact float32 op | same direction as the device's error (cosine) | device against this arm, % |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(f"| {r['block']} | the device's op (dump) | {r['device_pct']:.3f} | 1 | 0 |")
        for x, d in r["arms"].items():
            lines.append(
                f"| {r['block']} | {names[x]} | {d['pct']:.3f} | {d['cos_with_device_error']:.3f} | {d['device_against_arm_pct']:.3f} |"
            )
    open(f"{OUT}/{a.tag}.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
