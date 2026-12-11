# SPDX-License-Identifier: Apache-2.0
"""V2 probe: how precise are ttnn's fp32 ops on this build (Blackhole)? For the device vision tower (fp32 residual /
attention). Each op on fp32 inputs vs torch fp64; prints max rel error in units of fp32 / tf32 / bf16 ulps.
Run (board): python -m models.autoports.qwen_qwen4_35b_a3b.tests.probe_fp32_ops"""

import torch

import ttnn


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm()), float(((a - b).abs() / b.abs().clamp(min=1e-3)).max())


def main():
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

    mesh = open_mesh("torus")
    rep = ttnn.ReplicateTensorToMesh(mesh)
    hifi4 = ttnn.init_device_compute_kernel_config(
        mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True,
        math_approx_mode=False)  # fmt: skip

    def dev(t, dtype=ttnn.float32):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)

    def host(t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

    torch.manual_seed(0)
    a = torch.randn(1, 1, 256, 1152) * 3
    b = torch.randn(1, 1, 256, 1152) * 1e-2
    w = torch.randn(1152, 1024).bfloat16().float() / 30
    res = {}
    try:
        A, B = dev(a), dev(b)
        res["add"] = rel(host(ttnn.add(A, B)), a.double() + b.double())
        res["add_cfg"] = rel(host(ttnn.add(A, B, dtype=ttnn.float32)), a.double() + b.double())
        res["mul"] = rel(host(ttnn.multiply(A, B)), a.double() * b.double())
        res["mul_scalar"] = rel(host(ttnn.multiply(A, 0.1178511301977579)), a.double() * 0.1178511301977579)
        W = dev(w, ttnn.bfloat16)
        res["matmul_f32xbf16"] = rel(host(ttnn.matmul(A, W, compute_kernel_config=hifi4, dtype=ttnn.float32)),
                                      a.double()[0, 0] @ w.double())  # fmt: skip
        W32 = dev(w)
        res["matmul_f32xf32"] = rel(host(ttnn.matmul(A, W32, compute_kernel_config=hifi4, dtype=ttnn.float32)),
                                     a.double()[0, 0] @ w.double())  # fmt: skip
        g = torch.randn(1152) * 0.2 + 1
        bb = torch.randn(1152) * 0.1
        ref_ln = torch.nn.functional.layer_norm(a.double(), (1152,), g.double(), bb.double(), 1e-6)
        res["layernorm"] = rel(host(ttnn.layer_norm(A, epsilon=1e-6, weight=dev(g.reshape(1, 1152)), bias=dev(bb.reshape(1, 1152)),
                                                    compute_kernel_config=hifi4)), ref_ln)  # fmt: skip
        s = torch.randn(1, 4, 128, 2048) * 4
        res["softmax"] = rel(host(ttnn.softmax(dev(s), dim=-1, numeric_stable=True, compute_kernel_config=hifi4)),
                             torch.softmax(s.double(), -1))  # fmt: skip
        res["gelu_tanh"] = rel(host(ttnn.gelu(A, variant=ttnn.GeluVariant.Tanh)),
                               torch.nn.functional.gelu(a.double(), approximate="tanh"))  # fmt: skip
        res["gelu_exact"] = rel(host(ttnn.gelu(A)), torch.nn.functional.gelu(a.double()))
        q = torch.randn(1, 16, 256, 128)
        k = torch.randn(1, 16, 128, 512)
        res["bmm_f32"] = rel(host(ttnn.matmul(dev(q), dev(k), compute_kernel_config=hifi4, dtype=ttnn.float32)),
                             q.double() @ k.double())  # fmt: skip
        res["concat_slice"] = rel(host(ttnn.concat([ttnn.slice(dev(q), [0, 0, 0, 64], [1, 16, 256, 128]),
                                                    ttnn.slice(dev(q), [0, 0, 0, 0], [1, 16, 256, 64])], dim=-1)),
                                  torch.cat([q[..., 64:], q[..., :64]], -1).double())  # fmt: skip
        mask = torch.zeros(1, 1, 1, 512)
        mask[..., 400:] = -1e30
        o = host(ttnn.add(dev(q @ k), dev(mask)))
        res["add_bcast"] = rel(o[..., :400], (q @ k).double()[..., :400])
        res["bcast_masked_max"] = (float(o[..., 400:].max()), 0.0)
        # split-bf16 primitives (fp32 emulation through bf16 matmuls)
        def split(X):
            hi = ttnn.typecast(X, ttnn.bfloat16)
            lo = ttnn.typecast(ttnn.subtract(X, ttnn.typecast(hi, ttnn.float32)), ttnn.bfloat16)
            return hi, lo

        def mm(X, Wb):
            hi, lo = split(X)
            return ttnn.add(ttnn.matmul(hi, Wb, compute_kernel_config=hifi4, dtype=ttnn.float32),
                            ttnn.matmul(lo, Wb, compute_kernel_config=hifi4, dtype=ttnn.float32))

        def mm3(X, Y):
            xh, xl = split(X)
            yh, yl = split(Y)
            f = lambda a_, b_: ttnn.matmul(a_, b_, compute_kernel_config=hifi4, dtype=ttnn.float32)  # noqa: E731
            return ttnn.add(ttnn.add(f(xh, yh), f(xh, yl)), f(xl, yh))

        res["mm_split"] = rel(host(mm(A, W)), a.double()[0, 0] @ w.double())
        res["mm3_split"] = rel(host(mm3(dev(q), dev(k))), q.double() @ k.double())
        res["typecast_hi"] = rel(host(ttnn.typecast(ttnn.typecast(A, ttnn.bfloat16), ttnn.float32)), a.bfloat16().double())
        ones = dev(torch.ones(1152, 32), ttnn.bfloat16)
        rs = ttnn.slice(mm(A, ones), [0, 0, 0, 0], [1, 1, 256, 1])
        res["rowsum_split"] = rel(host(rs), a.double().sum(-1, keepdim=True))
        mean = ttnn.multiply(rs, 1.0 / 1152)
        xc = ttnn.subtract(A, mean)
        res["bcast_col_sub"] = rel(host(xc), a.double() - a.double().mean(-1, keepdim=True))
        var = ttnn.multiply(ttnn.slice(mm(ttnn.multiply(xc, xc), ones), [0, 0, 0, 0], [1, 1, 256, 1]), 1.0 / 1152)
        rstd = ttnn.rsqrt(ttnn.add(var, 1e-6))
        rref = 1 / torch.sqrt(a.double().var(-1, unbiased=False, keepdim=True) + 1e-6)
        res["rsqrt"] = rel(host(rstd), rref)
        rstd2 = ttnn.reciprocal(ttnn.sqrt(ttnn.add(var, 1e-6)))
        res["recip_sqrt"] = rel(host(rstd2), rref)
        G, Bb = dev(g.reshape(1, 1152)), dev(bb.reshape(1, 1152))
        y = ttnn.add(ttnn.multiply(ttnn.multiply(xc, rstd), G), Bb)
        res["ln_manual"] = rel(host(y), ref_ln)
        S = dev(s)
        mx = ttnn.max(S, dim=-1, keepdim=True)
        E = ttnn.exp(ttnn.subtract(S, mx))
        res["exp"] = rel(host(E), torch.exp(s.double() - s.double().amax(-1, keepdim=True)))
        res["max"] = rel(host(mx), s.double().amax(-1, keepdim=True))
        ones2 = dev(torch.ones(2048, 32), ttnn.bfloat16)
        sm = ttnn.slice(mm(E, ones2), [0, 0, 0, 0], [1, 4, 128, 1])
        res["softmax_manual"] = rel(host(ttnn.multiply(E, ttnn.reciprocal(sm))), torch.softmax(s.double(), -1))
    finally:
        for k_, v in res.items():
            print(f"[probe] {k_:16s} rel_fro {v[0]:.3e}  max_rel {v[1]:.3e}   (fp32 ulp 6e-8, tf32 4.9e-4, bf16 3.9e-3)")
        close_mesh(mesh)


if __name__ == "__main__":
    main()
