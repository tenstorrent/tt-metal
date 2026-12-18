"""Host routing statistics of a real prefill chunk (u dumped by tt/moe/prefill.py NEMO_MOE_DUMP) and a load model of
the prefill experts kernel: per core (G = 110, expert ranges [512g/G, 512(g+1)/G)) the weight bytes it streams
(every chunk of <= MT row tiles re-reads the expert's 1.67 MB) and its row tiles; compared with random u and with
other assignments / chunk sizes.

python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.moe_route_stats --ug DIR --block 3 --T 8192
"""
import argparse
import os

import torch

from ..tt import ckpt
from ..tt.moe import layout as L

EXPERT_MB = L.BANKS * L.expert_stride("bfp8") / 1e6


def route(u, blk):
    pre = ckpt.sub(blk, "ffn")
    gate = ckpt.linear(pre + "gate").float()  # [512, 3072]
    bias = ckpt.vec(pre + "router_biases").float()
    p = torch.sigmoid(u.float() @ gate.T)
    ids = torch.topk(p + bias, 10, dim=-1).indices
    return ids


def load(counts, G, MT, assign):
    rows_t = [(int(n) + 31) // 32 for n in counts]
    chunks = [(rt + MT - 1) // MT if rt else 0 for rt in rows_t]
    wmb = [0.0] * G
    rtl = [0] * G
    for e in range(L.E):
        g = assign[e]
        wmb[g] += chunks[e] * EXPERT_MB
        rtl[g] += rows_t[e]
    return sum(chunks), wmb, rtl


def contiguous(G):
    return [min(G - 1, (e * G) // L.E) for e in range(L.E)]


def lpt(counts, G, MT):
    # greedy: largest cost first onto the least loaded core; cost = weight MB / (per-core stream rate) + row tiles
    cost = []
    for e in range(L.E):
        rt = (int(counts[e]) + 31) // 32
        ch = (rt + MT - 1) // MT if rt else 0
        cost.append((ch * EXPERT_MB * 0.43 + rt * 0.06, e))  # ms at 2.3 GB/s per core; ~0.06 ms per row tile
    cost.sort(reverse=True)
    tot = [0.0] * G
    a = [0] * L.E
    for c, e in cost:
        g = min(range(G), key=lambda i: tot[i])
        a[e] = g
        tot[g] += c
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ug", required=True)
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--T", type=int, default=8192)
    a = ap.parse_args()
    blk = ckpt.blocks()[a.block]
    d = torch.load(os.path.join(a.ug, f"ug_b{a.block}_T{a.T}.pt"))
    u = d["u"].float()
    ids = route(u, blk)
    counts = torch.bincount(ids.reshape(-1), minlength=L.E)
    s = counts.sort(descending=True).values
    print(f"block {a.block} T={a.T}: touched {int((counts > 0).sum())}, max tokens/expert {int(s[0])}, top-10 "
          f"{s[:10].tolist()}, median {int(s[L.E // 2])}, share of top-32 experts {float(s[:32].sum() / s.sum()):.3f}")
    torch.manual_seed(0)
    ur = torch.randn_like(u)
    ur = ur / ur.pow(2).mean(-1, keepdim=True).sqrt() * u.pow(2).mean().sqrt()
    cr = torch.bincount(route(ur, blk).reshape(-1), minlength=L.E)
    G = 110
    for name, c in (("real", counts), ("random", cr)):
        for MT in (6, 12, 24):
            for an, asg in (("contiguous", contiguous(G)), ("lpt", lpt(c, G, MT))):
                nch, wmb, rtl = load(c, G, MT, asg)
                gmax = max(range(G), key=lambda i: wmb[i])
                print(f"  {name:6s} MT={MT:2d} {an:10s}: chunks {nch:4d}, weight GB/chip {sum(wmb) / 1e3:.2f}, max-core "
                      f"weights {max(wmb):.1f} MB (mean {sum(wmb) / G:.1f}), max-core row tiles {max(rtl)} "
                      f"(mean {sum(rtl) / G:.1f}), busiest-weights core row tiles {rtl[gmax]}")


if __name__ == "__main__":
    main()
