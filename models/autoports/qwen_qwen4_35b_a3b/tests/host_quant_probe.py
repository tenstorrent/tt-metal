#!/usr/bin/env python3
"""Host-only probe: how much of the device's per-layer gain / error comes from bfp8 weights alone?
Runs reference blocks of a layer in fp32 with the weights rounded to bfp8 (round-to-nearest, 16-element groups
along N of W^T, as ttnn packs them), fed with the golden block inputs. No device."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
from qwen4_ref import GDNState, Qwen4Ref  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/short.pt"


def bfp8(w_nk):
    """w as stored [N, K] (out, in); ttnn stores W^T [K, N] tiles: groups of 16 along N within each row k."""
    wt = w_nk.float().T.contiguous()  # [K, N]
    K, N0 = wt.shape
    N = (N0 + 15) // 16 * 16
    if N != N0:
        wt = torch.nn.functional.pad(wt, (0, N - N0))
    g = wt.reshape(K, N // 16, 16)
    mx = g.abs().amax(-1, keepdim=True).clamp_min(1e-38)
    e = torch.floor(torch.log2(mx))
    step = torch.pow(2.0, e - 6)
    q = torch.clamp(torch.round(g / step), -127, 127) * step
    return q.reshape(K, N)[:, :N0].T.contiguous()


def stats(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    g = float((a @ b) / (b @ b))
    am, bm = a - a.mean(), b - b.mean()
    return f"pcc={float(am @ bm / (am.norm() * bm.norm())):.5f} gain={g:.4f} rel={float((a - b).norm() / b.norm()):.4f}"


def main():
    li = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    gold = torch.load(GOLD)
    d = gold["dump"]
    m = Qwen4Ref(threads=8)
    pf = f"layers.{li}."
    xa = d[f"L{li}.attn_in"].float()
    xm = d[f"L{li}.moe_in"].float()
    st = m.new_state()
    ref = m.gdn(li, xa, st.layers[li]) if m.cfg.layer_types[li] == "linear_attention" else None
    print("fp32 recompute vs golden attn_out:", stats(ref, d[f"L{li}.attn_out"]))
    # quantize the GDN matmul weights
    for n in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
        full = m.p + pf + f"linear_attn.{n}.weight"
        m._cache[full] = bfp8(m.W(pf + f"linear_attn.{n}.weight"))
    st = m.new_state()
    q = m.gdn(li, xa, st.layers[li])
    print("bfp8 weights, fp32 math: attn_out", stats(q, d[f"L{li}.attn_out"]))
    # bf16 activations into the matmuls too
    q2 = m.gdn(li, xa.bfloat16().float(), m.new_state().layers[li])
    print("bfp8 weights + bf16 input: attn_out", stats(q2, d[f"L{li}.attn_out"]))
    # MoE
    y = m.moe(li, xm)
    print("fp32 recompute vs golden moe_out:", stats(y, d[f"L{li}.moe_out"]))
    for n in ("shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"):
        full = m.p + pf + f"mlp.{n}.weight"
        m._cache[full] = bfp8(m.W(pf + f"mlp.{n}.weight"))
    raw = m.raw

    def raw_q(name):
        t = raw(name)
        if name.endswith("experts.gate_up_proj") or name.endswith("experts.down_proj"):
            return torch.stack([bfp8(t[e]) for e in range(t.shape[0])]).bfloat16()
        return t

    # note: bf16 storage of the bfp8 values is exact (7-bit mantissa)
    m.raw = raw_q
    y2 = m.moe(li, xm)
    print("bfp8 experts+shared, fp32 math: moe_out", stats(y2, d[f"L{li}.moe_out"]))
    y3 = m.moe(li, xm.bfloat16().float())
    print("  + bf16 input: moe_out", stats(y3, d[f"L{li}.moe_out"]))


if __name__ == "__main__":
    main()
