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


def scenario(mesh, name, H, R, D, Lk, nch, keep_fn, seed):
    g = torch.Generator().manual_seed(seed)
    scale = D**-0.5
    q = torch.randn(1, H, R, D, generator=g).bfloat16()
    k = (torch.randn(1, 1, Lk, D, generator=g) * 0.5).bfloat16()
    v = torch.randn(1, 1, Lk, D, generator=g).bfloat16()
    keep = keep_fn(g, R, Lk)
    mask = torch.where(keep, 0.0, -1e30).bfloat16()

    def dev(t):
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    def run(k0, k1):
        o, st = ttnn.transformer.scaled_dot_product_attention_with_stats(
            dev(q), dev(k[:, :, k0:k1]), dev(v[:, :, k0:k1]), attn_mask=dev(mask[:, :, :, k0:k1]),
            is_causal=False, scale=scale, program_config=P._sdpa_cfg(mesh, R, k1 - k0),
            compute_kernel_config=P._hifi("hifi4"))
        return (ttnn.to_torch(ttnn.get_device_tensors(o)[0]).float(),
                ttnn.to_torch(ttnn.get_device_tensors(st)[0]).float())

    def ref(k0, k1):
        s = q.float() @ k[:, :, k0:k1].float().transpose(-1, -2) + mask[:, :, :, k0:k1].float() / scale
        Mx = s.max(-1).values
        Ls = torch.exp(scale * (s - Mx[..., None])).sum(-1)
        return torch.softmax(scale * s, -1) @ v[:, :, k0:k1].float(), Mx, Ls

    def gain(a, b):
        return float((a * b).sum() / (b * b).sum())

    ro, _, _ = ref(0, Lk)
    plain = ttnn.transformer.scaled_dot_product_attention(
        dev(q), dev(k), dev(v), attn_mask=dev(mask), is_causal=False, scale=scale,
        program_config=P._sdpa_cfg(mesh, R, Lk), compute_kernel_config=P._hifi("hifi4"))
    plain = ttnn.to_torch(ttnn.get_device_tensors(plain)[0]).float()
    o1, _ = run(0, Lk)
    print(f"{name}: kept per row {float(keep.float().sum(-1).mean()):.0f} of {Lk}; plain SDPA gain {gain(plain, ro):.5f} "
          f"rel {float((plain - ro).norm() / ro.norm()):.3e}; with_stats one call gain {gain(o1, ro):.5f} rel "
          f"{float((o1 - ro).norm() / ro.norm()):.3e}", flush=True)
    Kc = Lk // nch
    O = lse = None
    for c in range(nch):
        oc, st = run(c * Kc, (c + 1) * Kc)
        _, rM, rL = ref(c * Kc, (c + 1) * Kc)
        has = keep[0, 0, :, c * Kc:(c + 1) * Kc].any(-1)  # rows with a kept key in this chunk
        dM = (st[..., 0] - rM)[..., has].abs()
        dL = ((st[..., 32] - rL) / rL)[..., has].abs()
        print(f"  chunk {c}: rows with keys {int(has.sum())}/{R}; stats M max |err| {float(dM.max()):.3e}, L max rel "
              f"{float(dL.max()):.3e}; empty rows: M {st[0, 0, ~has, 0][:2].tolist()} L {st[0, 0, ~has, 32][:2].tolist()}",
              flush=True)
        lc = scale * st[..., 0] + torch.log(st[..., 32])
        if O is None:
            O, lse = oc, lc
            continue
        m = torch.maximum(lse, lc)
        a, b = torch.exp(lse - m), torch.exp(lc - m)
        O = (O * a[..., None] + oc * b[..., None]) / (a + b)[..., None]
        lse = m + torch.log(a + b)
    print(f"  combine of {nch} chunks (host fp32): gain {gain(O, ro):.5f} rel {float((O - ro).norm() / ro.norm()):.3e}; "
          f"vs one call rel {float((O - o1).norm() / o1.norm()):.3e}", flush=True)


def main():
    mesh = CM.open_mesh()
    try:
        def half(g, R, Lk):
            return torch.rand(1, 1, R, Lk, generator=g) < 0.5

        def topk_like(g, R, Lk):  # 2048 random kept keys per row (the DSA selection density)
            sc = torch.rand(1, 1, R, Lk, generator=g)
            return sc >= sc.topk(2048, dim=-1).values[..., -1:]

        def clustered(g, R, Lk):  # 2048 kept keys per row in a few runs (recent + a few far blocks)
            m = torch.zeros(1, 1, R, Lk, dtype=torch.bool)
            for r in range(R):
                m[0, 0, r, Lk - 1024:] = True
                for _ in range(4):
                    s0 = int(torch.randint(0, Lk - 256, (1,), generator=g))
                    m[0, 0, r, s0:s0 + 256] = True
            return m

        scenario(mesh, "half 2 chunks", 16, 64, 256, 1024, 2, half, 1)
        scenario(mesh, "topk-like 2 chunks", 16, 128, 256, 16384, 2, topk_like, 2)
        scenario(mesh, "topk-like 4 chunks", 16, 128, 256, 32768, 4, topk_like, 3)
        scenario(mesh, "clustered 4 chunks", 16, 128, 256, 32768, 4, clustered, 4)
    finally:
        CM.close_mesh(mesh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
