#!/usr/bin/env python3
"""Per-op precision probe of the prefill GDN block (layer 0, chip 0): each device intermediate is compared with the
host fp32 computation of that step from the device's previous intermediate (op-local error), using the device's
own (bfp8) weights read back. Device job."""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
from qwen4_ref import gdn_chunk, l2norm  # noqa: E402
from test_prefill import GOLD, open_mesh, setup  # noqa: E402

import ttnn  # noqa: E402


def st(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    g = float((a @ b) / (b @ b))
    am, bm = a - a.mean(), b - b.mean()
    return f"pcc={float(am @ bm / (am.norm() * bm.norm())):.6f} gain={g:.5f} rel={float((a - b).norm() / b.norm()):.5f}"


def h0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def main():
    li = 0
    gold = torch.load(os.path.join(GOLD, "short.pt"))
    d = gold["dump"]
    toks = gold["tokens"].tolist()
    mesh = open_mesh()
    try:
        W, S, P = setup(mesh, [li], head=False)
        a = W.layers[li].attn
        ctx = {}
        P.prepare(toks, 0, 0, ctx)
        T, Tp = ctx["T"], ctx["Tp"]
        xa = d[f"L{li}.attn_in"].float()
        xa = torch.cat([xa, xa[-1:].repeat(Tp - T, 1)])
        xa_d = ttnn.typecast(P.up(xa.reshape(1, 1, Tp, -1), ttnn.float32), ttnn.bfloat16)
        P.dbg = {}
        out = P.gdn(li, a, xa_d, T, 0, True, ctx["rowmask"])
        dbg = {k: h0(v) for k, v in P.dbg.items()}
        out = h0(out)[0, 0, :T]
        Wq = h0(a["Wqkvzab"])  # [2048, 6176]
        Wo = h0(a["Wout"])
        taps = h0(a["conv_taps"])[:4]  # [4, 4096]
        negA = h0(a["neg_A"])[0, :16]
        dtb = h0(a["dt_bias"])[0, :16]
        nw = h0(a["norm_w"])[0, :128]
        xb = xa.bfloat16().float()[:T]
        y_h = xb @ Wq
        y_d = dbg["gdn_y"].reshape(Tp, -1)[:T]
        print("matmul y:", st(y_d, y_h))
        qkv = y_d[:, :4096]
        hist = torch.cat([torch.zeros(3, 4096), qkv])
        conv_h = F.silu(sum(taps[k] * hist[k : k + T] for k in range(4)))
        conv_d = dbg["gdn_conv"].reshape(Tp, -1)[:T]
        print("conv+silu:", st(conv_d, conv_h))
        ab = y_d[:, 6144:6176]
        beta_h = torch.sigmoid(ab[:, :16])
        g_h = negA * F.softplus(ab[:, 16:] + dtb)
        print("beta:", st(dbg["gdn_beta"].reshape(Tp, -1)[:T], beta_h))
        print("g:", st(dbg["gdn_g"].reshape(Tp, -1)[:T], g_h))
        # GDN core from the device's conv output (q,k,v in bf16 as the op casts them)
        cv = conv_d.bfloat16().float()
        q = l2norm(cv[:, :1024].view(T, 8, 128)).repeat_interleave(2, 1) * 128**-0.5
        k = l2norm(cv[:, 1024:2048].view(T, 8, 128)).repeat_interleave(2, 1)
        v = cv[:, 2048:].view(T, 16, 128)
        gd = dbg["gdn_g"].reshape(Tp, -1)[:T]
        bd = dbg["gdn_beta"].reshape(Tp, -1)[:T]
        o_h, s_h = gdn_chunk(q, k, v, gd, bd, torch.zeros(16, 128, 128))
        o_d = dbg["gdn_o"].reshape(16, Tp, 128)[:, :T].transpose(0, 1)
        print("gdn core o:", st(o_d, o_h))
        print("gdn core state:", st(dbg["gdn_s1"].reshape(16, 128, 128), s_h))
        # q/k in fp32 (no bf16 cast) to see the op's input-cast cost
        cv32 = conv_d
        q32 = l2norm(cv32[:, :1024].view(T, 8, 128)).repeat_interleave(2, 1) * 128**-0.5
        k32 = l2norm(cv32[:, 1024:2048].view(T, 8, 128)).repeat_interleave(2, 1)
        o32, _ = gdn_chunk(q32, k32, cv32[:, 2048:].view(T, 16, 128), gd, bd, torch.zeros(16, 128, 128))
        print("  bf16-input host vs fp32-input host:", st(o_h, o32))
        on_h = o_d * torch.rsqrt(o_d.pow(2).mean(-1, keepdim=True) + 1e-6) * nw
        on_d = dbg["gdn_onorm"].reshape(Tp, -1)[:T].view(T, 16, 128)
        print("gated rmsnorm:", st(on_d, on_h))
        z = y_d[:, 4096:6144]
        gt_h = on_d.reshape(T, -1) * torch.sigmoid(z)
        gt_d = dbg["gdn_gated"].reshape(Tp, -1)[:T]
        print("x sigmoid(z):", st(gt_d, gt_h))
        out_h = gt_d.bfloat16().float() @ Wo
        print("out_proj:", st(out, out_h))
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def variants():
    """matmul and GDN-op precision variants on layer-0 data."""
    li = 0
    gold = torch.load(os.path.join(GOLD, "short.pt"))
    d = gold["dump"]
    toks = gold["tokens"].tolist()
    mesh = open_mesh()
    try:
        W, S, P = setup(mesh, [li], head=False)
        a = W.layers[li].attn
        ctx = {}
        P.prepare(toks, 0, 0, ctx)
        T, Tp = ctx["T"], ctx["Tp"]
        xa = d[f"L{li}.attn_in"].float()
        xa = torch.cat([xa, xa[-1:].repeat(Tp - T, 1)])
        xa_d = ttnn.typecast(P.up(xa.reshape(1, 1, Tp, -1), ttnn.float32), ttnn.bfloat16)
        Wq = h0(a["Wqkvzab"])
        y_h = xa.bfloat16().float()[:T] @ Wq
        arch = mesh.arch()
        for fid in ("LoFi", "HiFi2", "HiFi3", "HiFi4"):
            for l1 in (False, True):
                for odt in (ttnn.float32, ttnn.bfloat16):
                    cc = ttnn.init_device_compute_kernel_config(
                        arch,
                        math_fidelity=getattr(ttnn.MathFidelity, fid),
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        packer_l1_acc=l1,
                    )
                    y = ttnn.matmul(xa_d, a["Wqkvzab"], dtype=odt, compute_kernel_config=cc)
                    print(f"mm {fid} l1acc={l1} out={odt}: {st(h0(y).reshape(Tp, -1)[:T], y_h)}")
        # GDN op variants from the same inputs
        P.dbg = {}
        P.gdn(li, a, xa_d, T, 0, True, P.up((torch.arange(Tp) < T).float().reshape(1, 1, Tp, 1), ttnn.float32))
        conv = P.dbg["gdn_conv"]
        g, beta = P.dbg["gdn_g"], P.dbg["gdn_beta"]
        conv_h = h0(conv).reshape(Tp, -1)[:T]
        cv = conv_h.bfloat16().float()
        q = l2norm(cv[:, :1024].view(T, 8, 128)).repeat_interleave(2, 1) * 128**-0.5
        k = l2norm(cv[:, 1024:2048].view(T, 8, 128)).repeat_interleave(2, 1)
        v = cv[:, 2048:].view(T, 16, 128)
        gd = h0(g).reshape(Tp, -1)[:T]
        bd = h0(beta).reshape(Tp, -1)[:T]
        o_h, s_h = gdn_chunk(q, k, v, gd, bd, torch.zeros(16, 128, 128))
        qd = ttnn.reshape(ttnn.typecast(P.cols(conv, 0, 1024), ttnn.bfloat16), [1, Tp, 1024])
        kd = ttnn.reshape(ttnn.typecast(P.cols(conv, 1024, 2048), ttnn.bfloat16), [1, Tp, 1024])
        vd = ttnn.reshape(ttnn.typecast(P.cols(conv, 2048, 4096), ttnn.bfloat16), [1, Tp, 2048])
        eye, tril, ones, masks = P._gdn_consts
        for wy in ("AUTO", "HORNER"):
            for ex in (False, True):
                try:
                    o, s1 = ttnn.transformer.chunk_gated_delta_rule(
                        qd,
                        kd,
                        vd,
                        ttnn.reshape(g, [1, Tp, 16]),
                        ttnn.reshape(beta, [1, Tp, 16]),
                        scale=128**-0.5,
                        output_final_state=True,
                        chunk_size=32,
                        output_head_major=True,
                        eye=eye,
                        tril=tril,
                        ones=ones,
                        masks=masks,
                        num_key_heads=8,
                        wy_inverse=getattr(ttnn.ChunkGdnWyInverse, wy),
                        exact_state=ex,
                    )
                    od = h0(o).reshape(16, Tp, 128)[:, :T].transpose(0, 1)
                    print(
                        f"gdn wy={wy} exact_state={ex}: o {st(od, o_h)} | state {st(h0(s1).reshape(16, 128, 128), s_h)}"
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"gdn wy={wy} exact_state={ex}: FAILED {str(e)[:200]}")
        # rms_norm variants on o
        o = P.dbg["gdn_o"]
        od = h0(o).reshape(16, Tp, 128)[:, :T]
        nw = h0(a["norm_w"])[0, :128]
        on_h = od * torch.rsqrt(od.pow(2).mean(-1, keepdim=True) + 1e-6) * nw
        for fid in ("HiFi2", "HiFi4"):
            cc = ttnn.init_device_compute_kernel_config(
                arch,
                math_fidelity=getattr(ttnn.MathFidelity, fid),
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )
            r = ttnn.rms_norm(o, epsilon=1e-6, weight=a["norm_w"], compute_kernel_config=cc)
            print(f"rmsnorm {fid}: {st(h0(r).reshape(16, Tp, 128)[:, :T], on_h)}")
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "variants":
    variants()
