# SPDX-License-Identifier: Apache-2.0
"""V2 probe: can ttnn's flash SDPA (bf16 inputs) give fp32-level attention via the split trick?
  plain : SDPA(bf16(q), bf16(k), bf16(v))
  split : SDPA([qh|qh|ql], [kh|kl|kh], [vh|vl|0]) with head dim 384, out = o[:128] + o[128:256]
vs fp64 softmax(q k^T * s) v on random data shaped like the tower (16 heads, N keys, 72 real dims in 128)."""

import torch

import ttnn


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def main():
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

    mesh = open_mesh("torus")
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def dev(t, dtype=ttnn.bfloat16):
        return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)

    def host(t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

    ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                fp32_dest_acc_en=True, packer_l1_acc=False, math_approx_mode=False)  # fmt: skip
    torch.manual_seed(0)
    try:
        for N in (1024, 4096):
            H = 16
            q = torch.zeros(1, H, N, 128)
            k = torch.zeros(1, H, N, 128)
            v = torch.zeros(1, H, N, 128)
            for t_ in (q, k):
                t_[..., :36] = torch.randn(1, H, N, 36) * 2.5
                t_[..., 64:100] = torch.randn(1, H, N, 36) * 2.5
            v[..., :36] = torch.randn(1, H, N, 36)
            v[..., 64:100] = torch.randn(1, H, N, 36)
            s = 72**-0.5
            ref = torch.softmax((q.double() * s) @ k.double().transpose(-1, -2), -1) @ v.double()
            hi = lambda x: x.bfloat16().float()  # noqa: E731
            qs = q * s
            for kq in (64, 128, 256):
                try:
                    pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(8, 8), q_chunk_size=kq, k_chunk_size=kq,
                                                exp_approx_mode=False)  # fmt: skip
                    o = ttnn.transformer.scaled_dot_product_attention(dev(qs), dev(k), dev(v), is_causal=False, scale=1.0,
                                                                      program_config=pc, compute_kernel_config=ck)  # fmt: skip
                    r_plain = rel(host(o), ref)
                    qh, kh, vh = hi(qs), hi(k), hi(v)
                    ql, kl, vl = hi(qs - qh), hi(k - kh), hi(v - vh)
                    Q = torch.cat([qh, qh, ql], -1)
                    K = torch.cat([kh, kl, kh], -1)
                    Vv = torch.cat([vh, vl, torch.zeros_like(vh)], -1)
                    o = host(ttnn.transformer.scaled_dot_product_attention(dev(Q), dev(K), dev(Vv), is_causal=False, scale=1.0,
                                                                           program_config=pc, compute_kernel_config=ck))  # fmt: skip
                    r_split = rel(o[..., :128] + o[..., 128:256], ref)
                    # timing
                    import time

                    Qd, Kd, Vd = dev(Q), dev(K), dev(Vv)
                    ttnn.synchronize_device(mesh)
                    t0 = time.time()
                    for _ in range(3):
                        oo = ttnn.transformer.scaled_dot_product_attention(Qd, Kd, Vd, is_causal=False, scale=1.0,
                                                                           program_config=pc, compute_kernel_config=ck)  # fmt: skip
                        ttnn.deallocate(oo)
                    ttnn.synchronize_device(mesh)
                    dt = (time.time() - t0) / 3
                    print(f"[probe_sdpa] N={N} chunk {kq}: plain rel {r_plain:.2e}  split384 rel {r_split:.2e}  split time {dt * 1e3:.1f} ms", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"[probe_sdpa] N={N} chunk {kq}: ERR {str(e)[:300]}", flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
