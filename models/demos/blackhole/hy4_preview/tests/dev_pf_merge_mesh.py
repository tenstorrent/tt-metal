"""hy4opt unit test (4x8 mesh, no CCL): MergeScale vs the production ttnn chain INCLUDING the per-device one-hot select, on per-device different stats."""
import torch

import ttnn
from models.demos.blackhole.hy4_preview.tt import hy4_pf_merge as M

md = ttnn.open_mesh_device(ttnn.MeshShape(4, 8), l1_small_size=16384)
torch.manual_seed(3)
n, scale = 512, 256**-0.5
NC = 8
sl = (torch.randn(64) * 2).float()
ND = 32
m = (torch.randn(ND, 8, 1, n, 64) * 20).float()
l = (torch.rand(ND, 8, 1, n, 64) * 30 + 0.1).float()
e = torch.rand(ND, 8, 1, n, 64) < 0.2
m[e] = float("-inf")
l[e] = 0
sg = torch.cat([m, l], dim=4).bfloat16()  # [32 devices, 8, 1, n, 128]
sgd = ttnn.from_torch(
    sg.reshape(ND * 8, 1, n, 128), device=md, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
    mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0), memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
rep = ttnn.ReplicateTensorToMesh(md)
sl_t = ttnn.from_torch(sl.reshape(1, 1, 1, 64), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
eye = torch.eye(NC).reshape(NC * NC, 1, 1, 1)
onehot = ttnn.from_torch(
    eye.float(), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
    mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(None, 0), mesh_shape=tuple(md.shape)), memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
sg32 = ttnn.typecast(sgd, ttnn.float32)
mm = ttnn.slice(sg32, [0, 0, 0, 0], [8, 1, n, 64])
ll = ttnn.slice(sg32, [0, 0, 0, 64], [8, 1, n, 128])
ms = ttnn.multiply(mm, scale)
mx = ttnn.maximum(ttnn.max(ms, dim=0, keepdim=True), sl_t)
ex = ttnn.exp(ttnn.subtract(ms, mx))
w = ttnn.multiply(ll, ex)
den = ttnn.add(ttnn.sum(w, dim=0, keepdim=True), ttnn.exp(ttnn.subtract(sl_t, mx)))
f = ttnn.multiply(ttnn.multiply(w, ttnn.reciprocal(den)), onehot)
own = ttnn.sum(f, dim=0, keepdim=True)
ref = ttnn.to_torch(ttnn.typecast(own, ttnn.bfloat16), mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float()
mk = M.MergeScale(md, sl.clone(), scale, n=n)
out = ttnn.to_torch(mk(sgd), mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float()
print("MESH shapes", tuple(ref.shape), tuple(out.shape))
ref = ref.reshape(ND, -1)
out = out.reshape(ND, -1)
eqf = (ref == out).float().mean(1)
print("MESH bit-equal fraction per device (row-major dev order):", [round(float(x), 4) for x in eqf])
print("MESH overall", float((ref == out).float().mean()), "maxabs", float((ref - out).abs().max()))
ttnn.close_mesh_device(md)
