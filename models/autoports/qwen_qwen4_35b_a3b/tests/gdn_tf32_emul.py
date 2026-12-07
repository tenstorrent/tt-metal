# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU emulation (no ttnn) of chunk_gated_delta_rule's scan with the matrix engine's operand precision: fp32 CB
operands enter srcA / srcB as TF32 (mantissa cut to 10 bits; the unpacker truncates), DST accumulates fp32. Layer-0
inputs of the 32K long prompt (tests/gdn_long_ref.py); S rel vs the reference fed the same bf16 q / k / v.
  /home/ubuntu/bringup/ref_env/bin/python models/autoports/qwen_qwen4_35b_a3b/tests/gdn_tf32_emul.py [INP]"""
import sys

import torch

INP = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/bringup/ref/gdn_long_bisect/pf/l0_inputs.pt"
torch.set_num_threads(12)
C = 32


def tf32(x, mode):
    if mode == "exact":
        return x
    b = x.contiguous().view(torch.int32)
    if mode == "trunc":
        return (b & ~0x1FFF).view(torch.float32)
    return ((b + 0x1000) & ~0x1FFF).view(torch.float32)  # round half up in magnitude (sign-magnitude)


def split(x, mode):
    hi = tf32(x, "trunc")
    return hi, x - hi


def run(d, N, mode="trunc", fix=None):
    """mode: operand rounding of every matmul; fix: None | 'decay' (the decay term dl * S exact) | 'split' (S and dl
    as hi + lo tf32 pairs in the S paths: nkd @ S, q_decay @ S, dl @ S)"""
    q = d["q"][:N].bfloat16().float().reshape(N, 4, 128).repeat_interleave(2, 1).transpose(0, 1)  # [8, N, 128]
    k = d["k"][:N].bfloat16().float().reshape(N, 4, 128).repeat_interleave(2, 1).transpose(0, 1)
    v = d["v"][:N].bfloat16().float().reshape(N, 8, 128).transpose(0, 1)
    g, beta = d["g"][:N].t(), d["beta"][:N].t()  # [8, N]
    q = q / (q.norm(dim=-1, keepdim=True) + 1e-6) * 128**-0.5
    k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
    R = lambda x: tf32(x, mode)  # noqa: E731
    mm = lambda a, b: R(a) @ R(b)  # noqa: E731
    tril = torch.tril(torch.ones(C, C))
    S = torch.zeros(8, 128, 128)
    out = {}
    for c in range(N // C):
        s = slice(c * C, (c + 1) * C)
        qc, kc, vc, gc, bc = q[:, s], k[:, s], v[:, s], g[:, s], beta[:, s]
        G = mm(tril[None], gc[..., None])[..., 0]  # decay = tril @ g (prep: a matmul)
        gsum = G[:, -1]
        kb = kc * bc[..., None]
        vb = vc * bc[..., None]
        dG = G[:, :, None] - G[:, None, :]
        Dm = torch.exp(dG.masked_fill(tril == 0, -float("inf"))) * torch.tril(torch.ones(C, C), -1)
        Di = torch.exp(dG.masked_fill(tril == 0, -float("inf")))
        N_ = mm(kb, kc.transpose(1, 2)) * Dm
        Tinv = torch.linalg.inv(torch.eye(C) + N_)  # the WY inverse (exact here)
        nkd = -(kb * torch.exp(G)[..., None])
        qd = qc * torch.exp(G)[..., None]
        intra = mm(qc, kc.transpose(1, 2)) * Di
        kdec_t = (kc * torch.exp(gsum[:, None] - G)[..., None]).transpose(1, 2)
        dl = torch.exp(gsum)[:, None, None]
        if fix == "split":
            Sh, Sl = split(S, mode)
            dh, dlo = split(dl.expand(8, 1, 1).contiguous(), mode)
            diff = mm(nkd, Sh) + mm(nkd, Sl) + R(vb)
            vnew = mm(Tinv, diff)
            o = mm(qd, Sh) + mm(qd, Sl) + mm(intra, vnew)
            S = dh * Sh + dh * Sl + dlo * Sh + mm(kdec_t, vnew)  # (dl I) @ S as three exact-operand products
        else:
            diff = mm(nkd, S) + R(vb)
            vnew = mm(Tinv, diff)
            o = mm(qd, S) + mm(intra, vnew)
            if fix == "delta":  # planned kernel fix: S + ((dl - 1) I) @ S (tf32 operands) + kdec^T v_new, packed with
                # L1 accumulation onto the fp32 S in place (one fp32 add per chunk)
                S = S + R(dl - 1.0) * R(S) + mm(kdec_t, vnew)
                n = (c + 1) * C
                if n in d["S_ref16"]:
                    out[n] = S.clone()
                continue
            decay = {"decay": lambda: dl * S, "dl_exact": lambda: dl * R(S), "S_exact": lambda: R(dl) * S}.get(
                fix, lambda: R(dl) * R(S)
            )()
            S = decay + mm(kdec_t, vnew)
        n = (c + 1) * C
        if n in d["S_ref16"]:
            out[n] = S.clone()
    return out


d = torch.load(INP)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 32768
rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
SEL = sys.argv[3].split(",") if len(sys.argv) > 3 else None
for name, mode, fix in (("exact", "exact", None), ("tf32 trunc (device model)", "trunc", None),
                        ("tf32 trunc, decay term exact", "trunc", "decay"), ("tf32 trunc, S / dl hi+lo split", "trunc", "split"),
                        ("tf32 round-nearest", "rne", None),
                        ("tf32 trunc, dl exact (S tf32)", "trunc", "dl_exact"), ("tf32 trunc, S exact (dl tf32)", "trunc", "S_exact"),
                        ("tf32 trunc, S += (dl-1) S + kdec v (fix)", "trunc", "delta")):  # fmt: skip
    if SEL and str(fix) not in SEL:
        continue
    r = run(d, N, mode, fix)
    print(
        f"{name:32s} "
        + "  ".join(f"n {n}: {rel(S, d['S_ref16'][n]):.5f}" for n, S in r.items())
        + "  | per head @N: "
        + " ".join(f"{rel(r[N][h], d['S_ref16'][N][h]):.3f}" for h in range(8)),
        flush=True,
    )
