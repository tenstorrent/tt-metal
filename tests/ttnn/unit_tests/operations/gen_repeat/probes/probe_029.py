import torch, ttnn
from ttnn.operations.gen_repeat import gen_repeat
from ttnn.operations.gen_repeat.gen_repeat_program_descriptor import plan_report

dev = ttnn.open_device(device_id=0)
for shape, reps in [([1, 1, 20, 40], [1, 2, 3, 3]), ([1, 8, 50, 200], [1, 1, 3, 2])]:
    x = 1 + torch.randint(0, 8, shape).float() / 8
    xt = ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    xr = ttnn.to_torch(xt).float()
    o = ttnn.to_torch(gen_repeat(xt, reps)).float()
    print("R", shape, reps, torch.equal(o, xr.repeat(*reps)), torch.equal(xr, x))
    try:
        ttnn.repeat(xt, ttnn.Shape(reps))
    except Exception as e:
        print("R stock", str(e)[:60])
try:
    xt = ttnn.from_torch(
        torch.rand(1, 1, 20, 40), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, tile=ttnn.Tile([16, 16])
    )
    gen_repeat(xt, [1, 1, 2, 1])
except Exception as e:
    print("R bfp8 16x16 gather:", type(e).__name__, str(e)[:120])
xt = ttnn.from_torch(
    torch.rand(1, 1, 32, 64), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, tile=ttnn.Tile([16, 16])
)
print(
    "R bfp8 16x16 pages",
    torch.equal(ttnn.to_torch(gen_repeat(xt, [1, 1, 3, 2])).float(), ttnn.to_torch(xt).float().repeat(1, 1, 3, 2)),
)
ttnn.close_device(dev)
