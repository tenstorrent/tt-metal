"""Host only: precision emulation of the decode router gate and latent down-proj as streamer matvecs
(custom_mm, LoFi) vs alternatives, on real block inputs u captured from the fp32 reference (tests/moe_capture_u.py).

LoFi multiplies the top 1+4 mantissa bits of srcA (the weight, after unpack from bfp8_b) by the top 1+6 of srcB (the
activation); producers round the activation to nearest at 1+6 bits (tt/fused/kernels/sfpu_round.h), the weight bits
below 1+4 are truncated. Accumulation fp32.

Variants (weights stored bfp8_b [N,K] tiles, shared exponent per 16 K values, or bf16):
  lofi_bfp8   weight bfp8 -> truncated to 1+4, u rounded to 1+6          (streamer as is)
  hifi4_bfp8  weight bfp8 exact, u bf16                                   (bfp8 + HiFi4)
  hifi4_bf16  weight bf16 (deployed fp32 value rounded to bf16), u bf16
  fp32        exact fp32 gate (the reference; GateLinear computes in fp32)
Reports, over all MoE blocks: router logits rel; top-10 set equal (fraction of tokens) and mean overlap; routing
weight rel; down-proj latent rel / gain.

python tests/moe_lofi_emul.py [--cap .../u_capture.pt]
"""
import argparse

import torch

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.reference.model import BLOCKS, Reference


def bfp8(w):
    """Exact bfp8_b value of w [N, K]: groups of 16 along K share the max exponent, 7-bit magnitude, round half even."""
    n, k = w.shape
    g = w.reshape(n, k // 16, 16)
    e = torch.frexp(g.abs().amax(-1, keepdim=True))[1]  # amax in [2^(e-1), 2^e)
    scale = torch.pow(2.0, (e - 1 - 6).float())  # magnitude m * 2^(e-1-6), m <= 127
    q = torch.round(g / scale).clamp(-127, 127) * scale
    return q.reshape(n, k)


def trunc_bits(x, keep):
    """fp32 -> keep explicit mantissa bits, toward zero."""
    b = x.contiguous().view(torch.int32)
    return (b & ~((1 << (23 - keep)) - 1)).view(torch.float32)


def round_bits(x, keep):
    """fp32 -> keep explicit mantissa bits, to nearest (ties away), as ncf_sfpu::round_srcb for keep=6."""
    b = x.contiguous().view(torch.int32)
    s = 23 - keep
    return ((b + (1 << (s - 1))) & ~((1 << s) - 1)).view(torch.float32)


def bf16(x):
    return x.bfloat16().float()


def route(r, bias, k=10, scale=3.16):
    p = torch.sigmoid(r)
    ids = torch.sort(torch.topk(p + bias, k, dim=-1).indices, -1).values  # id order (weights compared per id)
    w = p.gather(1, ids)
    return ids, w / w.sum(-1, keepdim=True) * scale


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def gain(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float((a * b).sum() / (b * b).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", default="/home/ttuser/bringup-nemochonk-claude/cache/moe_capture/u_capture.pt")
    a = ap.parse_args()
    d = torch.load(a.cap)["data"]
    ref = Reference()
    variants = {
        "lofi_bfp8": (lambda w: trunc_bits(bfp8(w), 4), lambda u: round_bits(u, 6)),
        "lofi_bfp8_unrounded_u": (lambda w: trunc_bits(bfp8(w), 4), lambda u: trunc_bits(bf16(u), 6)),
        "hifi2_bfp8": (lambda w: bfp8(w), lambda u: round_bits(u, 6)),  # HiFi2: weight full, act 1+6
        "hifi4_bfp8": (lambda w: bfp8(w), bf16),
        "hifi4_bf16": (bf16, bf16),
    }
    acc = {v: {"lr": [], "set": 0, "ov": 0, "wr": [], "xr": [], "xg": [], "n": 0, "near": []} for v in variants}
    blocks = sorted({int(k[1:3]) for k in d if k.endswith("shortcut_normed_in")})
    for b in blocks:
        W = ref.block_weights(b)
        u = d[f"b{b:02d}.shortcut_normed_in"]
        r_ref = u @ W["gate"].T
        ids_ref, w_ref = route(r_ref, W["router_bias"])
        x_ref = u @ W["down"].T
        # margin between the 10th and 11th key (how close selection is to flipping)
        keys = torch.sort(torch.sigmoid(r_ref) + W["router_bias"], -1, descending=True).values
        margin = (keys[:, 9] - keys[:, 10])
        line = [f"b{b:02d} T={u.shape[0]} margin10/11 min {margin.min():.2e} med {margin.median():.2e}"]
        for v, (fw, fu) in variants.items():
            r = fu(u) @ fw(W["gate"]).T
            ids, w = route(r, W["router_bias"])
            same = [set(i.tolist()) == set(j.tolist()) for i, j in zip(ids, ids_ref)]
            ov = sum(len(set(i.tolist()) & set(j.tolist())) for i, j in zip(ids, ids_ref)) / (10 * len(ids))
            x = fu(u) @ fw(W["down"]).T
            s = acc[v]
            s["lr"].append(rel(r, r_ref))
            s["set"] += sum(same)
            s["ov"] += ov * len(ids)
            s["n"] += len(ids)
            ok = torch.tensor(same)
            if ok.any():
                s["wr"].append(rel(w[ok], w_ref[ok]))
            s["xr"].append(rel(x, x_ref))
            s["xg"].append(gain(x, x_ref))
            line.append(f"{v}: logit rel {rel(r, r_ref):.2e} sets {sum(same)}/{len(same)}")
        print("  ".join(line), flush=True)
        ref._block_w.pop(b, None)
    print("SUMMARY over", len(blocks), "MoE blocks")
    for v, s in acc.items():
        n = s["n"]
        print(f"RES {v:22s} logits rel mean {sum(s['lr'])/len(s['lr']):.2e} max {max(s['lr']):.2e} | top-10 set equal "
              f"{s['set']}/{n} ({s['set']/n:.4f}), overlap {s['ov']/n:.5f} | wts rel (same-set) "
              f"{sum(s['wr'])/max(1,len(s['wr'])):.2e} | down-proj latent rel mean {sum(s['xr'])/len(s['xr']):.2e} "
              f"max {max(s['xr']):.2e} gain mean {sum(s['xg'])/len(s['xg']):.5f} min {min(s['xg']):.5f} "
              f"max {max(s['xg']):.5f}", flush=True)


if __name__ == "__main__":
    main()
