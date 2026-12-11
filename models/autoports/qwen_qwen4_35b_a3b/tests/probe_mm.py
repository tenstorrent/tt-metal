# SPDX-License-Identifier: Apache-2.0
"""V2 probe: where does a bf16 x bf16 -> fp32 matmul lose precision on this build? (products are exact in HiFi4;
fp32 dest accumulate should make the result ~fp32-accurate). Variants: K, packer_l1_acc, fidelity, in0_block_w."""

import torch

import ttnn


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def main():
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

    mesh = open_mesh("torus")
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def ck(fid=ttnn.MathFidelity.HiFi4, l1acc=True, fp32=True):
        return ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=fid, fp32_dest_acc_en=fp32,
                                                      packer_l1_acc=l1acc, math_approx_mode=False)  # fmt: skip

    def dev(t, dtype=ttnn.bfloat16):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)

    def host(t):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

    torch.manual_seed(0)
    try:
        for K in (32, 128, 1152, 4608):
            x = torch.randn(256, K).bfloat16().float()
            w = (torch.randn(K, 512) / K**0.5).bfloat16().float()
            ref = x.double() @ w.double()
            X, Wt = dev(x), dev(w)
            out = {}
            out["hifi4_l1acc"] = rel(host(ttnn.matmul(X, Wt, compute_kernel_config=ck(), dtype=ttnn.float32)), ref)
            out["hifi4_nol1acc"] = rel(host(ttnn.matmul(X, Wt, compute_kernel_config=ck(l1acc=False), dtype=ttnn.float32)), ref)
            out["hifi2"] = rel(host(ttnn.matmul(X, Wt, compute_kernel_config=ck(ttnn.MathFidelity.HiFi2), dtype=ttnn.float32)), ref)
            out["lofi"] = rel(host(ttnn.matmul(X, Wt, compute_kernel_config=ck(ttnn.MathFidelity.LoFi), dtype=ttnn.float32)), ref)
            out["bf16_out"] = rel(host(ttnn.matmul(X, Wt, compute_kernel_config=ck(), dtype=ttnn.bfloat16)), ref)
            for bw in sorted({1, 2, min(8, K // 32), K // 32}):
                if (K // 32) % bw:
                    continue
                try:
                    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                        compute_with_storage_grid_size=(8, 8), in0_block_w=bw, out_subblock_h=1, out_subblock_w=2,
                        per_core_M=1, per_core_N=2, transpose_mcast=False, fused_activation=None)  # fmt: skip
                    out[f"bw{bw}_l1acc"] = rel(host(ttnn.matmul(X, Wt, compute_kernel_config=ck(), dtype=ttnn.float32, program_config=pc)), ref)
                    out[f"bw{bw}_nol1acc"] = rel(host(ttnn.matmul(X, Wt, compute_kernel_config=ck(l1acc=False), dtype=ttnn.float32, program_config=pc)), ref)
                except Exception as e:  # noqa: BLE001
                    out[f"bw{bw}"] = f"ERR {str(e)[:120]}"
            # SFPU-only reference path: elementwise multiply + sum over a 32-wide reshape is not a matmul; skip
            print(f"[probe_mm] K={K}: " + "  ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in out.items()), flush=True)
        # fp32 output of a pure copy: does the packer round fp32 outputs? (x @ I)
        x = torch.randn(256, 128).bfloat16().float()
        I = torch.eye(128)
        print(f"[probe_mm] x@I rel {rel(host(ttnn.matmul(dev(x), dev(I), compute_kernel_config=ck(), dtype=ttnn.float32)), x.double()):.2e}")
        xs = torch.randn(256, 128)  # fp32 (not bf16-exact) through I in fp32
        print(f"[probe_mm] fp32 x@I rel {rel(host(ttnn.matmul(dev(xs, ttnn.float32), dev(I), compute_kernel_config=ck(), dtype=ttnn.float32)), xs.double()):.2e}")
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
