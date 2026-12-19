"""What scaled_dot_product_attention_with_stats returns as stats (stkc_diag1: the key-chunked combine shrinks y by
0.5 % at 2 chunks and 0.7 % at 4 with identical selections, one chunk == whole: the LSE weights are off). One chip,
q [1,16,64,256], K / V [1,1,Lk,256] bf16, additive bf16 mask (0 / -1e30, ~half kept), scale 1/16, the prefill's SDPA
config: stats col 0 and col 32 vs torch's unscaled max M = max(q.k + mask / scale), scaled max scale M, and
L = sum exp(scale (s - M)); then the two-chunk combine with LSE = scale M + ln L vs the one-call output.
Run (snapjob, a card lane is enough): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_sdpa_stats
"""
import sys

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import prefill as P


def main():
    mesh = CM.open_mesh()
    try:
        g = torch.Generator().manual_seed(1)
        H, R, D, Lk = 16, 64, 256, 1024
        scale = D**-0.5
        q = torch.randn(1, H, R, D, generator=g).bfloat16()
        k = (torch.randn(1, 1, Lk, D, generator=g) * 0.5).bfloat16()
        v = torch.randn(1, 1, Lk, D, generator=g).bfloat16()
        keep = torch.rand(1, 1, R, Lk, generator=g) < 0.5
        mask = torch.where(keep, 0.0, -1e30).bfloat16()

        def dev(t):
            return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

        def run(k0, k1):
            o, st = ttnn.transformer.scaled_dot_product_attention_with_stats(
                dev(q), dev(k[:, :, k0:k1]), dev(v[:, :, k0:k1]), attn_mask=dev(mask[:, :, :, k0:k1]),
                is_causal=False, scale=scale, program_config=P._sdpa_cfg(mesh, R, k1 - k0),
                compute_kernel_config=P._hifi("hifi4"))
            o = ttnn.to_torch(ttnn.get_device_tensors(o)[0]).float()
            st = ttnn.to_torch(ttnn.get_device_tensors(st)[0]).float()
            return o, st

        def ref(k0, k1):
            s = q.float() @ k[:, :, k0:k1].float().transpose(-1, -2) + mask[:, :, :, k0:k1].float() / scale
            Mx = s.max(-1).values
            Ls = torch.exp(scale * (s - Mx[..., None])).sum(-1)
            p = torch.softmax(scale * s, -1)
            return p @ v[:, :, k0:k1].float(), Mx, Ls

        o, st = run(0, Lk)
        ro, rM, rL = ref(0, Lk)
        c0, c32 = st[..., 0], st[..., 32]
        print(f"one call: out rel {float((o - ro).norm() / ro.norm()):.3e}", flush=True)
        for name, val in (("col0", c0), ("col32", c32), ("col1", st[..., 1]), ("col33", st[..., 33])):
            print(f"  stats {name}: mean {float(val.mean()):.4f}; ratio to M {float((val / rM).mean()):.4f}, to "
                  f"scale M {float((val / (scale * rM)).mean()):.4f}, to L {float((val / rL).mean()):.4f}; max |val - M| "
                  f"{float((val - rM).abs().max()):.3e}, max |val - L| {float((val - rL).abs().max()):.3e}", flush=True)
        h = Lk // 2
        oa, sa = run(0, h)
        ob, sb = run(h, Lk)
        for name, f in (("scale M + ln L", lambda s: scale * s[..., 0] + torch.log(s[..., 32])),
                        ("M + ln L", lambda s: s[..., 0] + torch.log(s[..., 32])),
                        ("scale M + ln L (col 1 as L)", lambda s: scale * s[..., 0] + torch.log(s[..., 1]))):
            la, lb = f(sa), f(sb)
            m = torch.maximum(la, lb)
            a, b = torch.exp(la - m), torch.exp(lb - m)
            oc = (oa * a[..., None] + ob * b[..., None]) / (a + b)[..., None]
            gain = float((oc * ro).sum() / (ro * ro).sum())
            print(f"combine with LSE = {name}: rel vs torch {float((oc - ro).norm() / ro.norm()):.3e} gain {gain:.5f}; "
                  f"rel vs one call {float((oc - o).norm() / o.norm()):.3e}", flush=True)
    finally:
        CM.close_mesh(mesh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
