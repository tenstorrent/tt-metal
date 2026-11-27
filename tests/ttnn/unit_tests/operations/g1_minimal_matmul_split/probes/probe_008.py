import torch, ttnn, collections
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

device = ttnn.open_device(device_id=0)
a = ttnn.from_torch(torch.randn(1, 256, 6144), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
b = ttnn.from_torch(torch.randn(6144, 9216), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
outs = [
    ttnn.from_torch(torch.zeros(1, 256, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    for _ in range(3)
]
geom, grid, blk, _ = pd.plan(a, b, outs, True, device, math_fidelity=ttnn.MathFidelity.HiFi2)
print("homes", geom.bank_home)
gx = device.compute_with_storage_grid_size().x
lay = pd.bank_layout(geom, gx, grid.grid_n // gx)
byrow = collections.defaultdict(list)
for (x, y), (u, t0, w) in sorted(lay.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    v = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    byrow[y].append(f"{x}->v({v.x},{v.y}) u{u} w{w}")
for y in sorted(byrow):
    print(y, " | ".join(byrow[y]))
cls = collections.defaultdict(lambda: [0, 0])
for u, t0, w in lay.values():
    cls[u][0] += 1
    cls[u][1] = max(cls[u][1], w)
print("class cores/maxw", dict(cls))
ttnn.close_device(device)
