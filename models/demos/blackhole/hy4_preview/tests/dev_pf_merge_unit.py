"""hy4opt unit test (one chip, 1x1 mesh): hy4_pf_merge.MergeScale and TileScale vs the ttnn op chains they replace (Hy4AttentionPF._pf_merge_scale math / to_layout + multiply) and vs torch fp32."""
import os

import torch

import ttnn
from models.demos.blackhole.hy4_preview.tt import hy4_pf_merge as M

md = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=16384)
torch.manual_seed(int(os.environ.get("SEED", "1")))
n = 512
scale = 256**-0.5
sl = (torch.randn(64) * 2).float()
# stats like the sparse sdpa: raw max (scaled domain /scale) and sums; some columns empty (-inf / 0)
m = (torch.randn(8, 1, n, 64) * 20).float()
l = (torch.rand(8, 1, n, 64) * 30 + 0.1).float()
empty = torch.rand(8, 1, n, 64) < 0.2
m[empty] = float("-inf")
l[empty] = 0
sg = torch.cat([m, l], dim=3).bfloat16()
sgd = ttnn.from_torch(sg, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def ref_ttnn(sgd, sl_t):
    sg32 = ttnn.typecast(sgd, ttnn.float32)
    mm = ttnn.slice(sg32, [0, 0, 0, 0], [8, 1, n, 64])
    ll = ttnn.slice(sg32, [0, 0, 0, 64], [8, 1, n, 128])
    ms = ttnn.multiply(mm, scale)
    mx = ttnn.maximum(ttnn.max(ms, dim=0, keepdim=True), sl_t)
    e = ttnn.exp(ttnn.subtract(ms, mx))
    w = ttnn.multiply(ll, e)
    den = ttnn.add(ttnn.sum(w, dim=0, keepdim=True), ttnn.exp(ttnn.subtract(sl_t, mx)))
    f = ttnn.multiply(w, ttnn.reciprocal(den))
    return ttnn.to_torch(f).float()  # [8,1,n,64]


sl_t = ttnn.from_torch(sl.reshape(1, 1, 1, 64), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
ref = ref_ttnn(sgd, sl_t)[0, 0]  # source 0 (device column 0 of a 1-device mesh): [n,64]
# torch fp32
ms = m * scale
mx = torch.maximum(ms.amax(0, keepdim=True), sl.reshape(1, 1, 1, 64))
w = l * torch.exp(ms - mx)
den = w.sum(0, keepdim=True) + torch.exp(sl.reshape(1, 1, 1, 64) - mx)
tref = (w / den)[0, 0]
mk = M.MergeScale(md, sl * 1.0, scale, n=n)
mk.sl = ttnn.from_torch(
    sl.reshape(1, 1, 1, 64).expand(1, 1, 32, 64).contiguous(),
    device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
# the unit scale passed to MergeScale is `scale`; sl is already in the scaled-logit domain (sl_t above), MergeScale(sink_logit_row) is that domain too
out = ttnn.to_torch(mk(sgd)).float()[0, 0]


def rep(name, a, b):
    a, b = a.double().flatten(), b.double().flatten()
    ok = torch.isfinite(a) & torch.isfinite(b)
    pcc = float(torch.corrcoef(torch.stack([a[ok], b[ok]]))[0, 1])
    rel = float(((a[ok] - b[ok]).abs() / (b[ok].abs() + 1e-6)).max())
    print(f"UNIT {name}: pcc {pcc:.7f} maxabs {float((a[ok]-b[ok]).abs().max()):.3e} maxrel {rel:.3e} finite {bool(ok.all())} nonfinite {int((~ok).sum())}")


refb = ref.bfloat16().float()
rep("merge kernel vs ttnn chain (bf16 out vs fp32)", out, ref)
print("UNIT merge: bit-equal fraction vs chain rounded to bf16:", float((out == refb).float().mean()), " max ulp-ish diff", float((out - refb).abs().max()))
rep("merge kernel vs torch fp32", out, tref)
rep("ttnn chain vs torch fp32", ref, tref)
# tilescale
H = 64
o = (torch.randn(1, H, n, 512) * 3).bfloat16()
s_ = torch.rand(1, H, n, 1).bfloat16()
od = ttnn.from_torch(o, device=md, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
sd = ttnn.from_torch(s_, device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
ot = ttnn.to_layout(od, ttnn.TILE_LAYOUT)
ref2 = ttnn.to_torch(ttnn.multiply(ot, sd)).float()
mine = ttnn.to_torch(M.TileScale(md)(od, sd)).float()
t2 = (o.float() * s_.float()).bfloat16().float()
print("UNIT tilescale equal to ttnn multiply:", bool(torch.equal(ref2, mine)), "mismatch frac", float((ref2 != mine).float().mean()))
rep("tilescale mine vs ttnn", mine, ref2)
print("UNIT tilescale ttnn vs torch exact-rounded equal frac", float((ref2 == t2).float().mean()), " mine vs torch", float((mine == t2).float().mean()))
ttnn.close_mesh_device(md)
