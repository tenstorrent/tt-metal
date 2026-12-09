import torch, ttnn

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
tiles = {
    "16x16": ttnn.Tile([16, 16]),
    "8x32": ttnn.Tile([8, 32]),
    "32x16": ttnn.Tile([32, 16]),
    "T32": ttnn.Tile([32, 32], transpose_tile=True),
    "16x32": ttnn.Tile([16, 32]),
}
cases = [
    ([1, 1, 32, 64], [1, 1, 3, 1]),
    ([1, 1, 32, 64], [1, 2, 1, 2]),
    ([2, 1, 64, 32], [1, 1, 2, 1]),
    ([1, 1, 20, 40], [1, 1, 2, 1]),
    ([1, 1, 20, 40], [1, 1, 1, 3]),
    ([1, 1, 32, 64], [1, 1, 1, 3]),
]
for tn, t in tiles.items():
    for shape, reps in cases:
        x = torch.rand(shape, dtype=torch.bfloat16)
        try:
            xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, tile=t)
            back = ttnn.to_torch(xt)
            rt = torch.equal(back, x)
            o = ttnn.repeat(xt, ttnn.Shape(reps))
            o2 = ttnn.repeat(xt, ttnn.Shape(reps))
            ot = ttnn.to_torch(o)
            print(
                "R",
                tn,
                shape,
                reps,
                "roundtrip",
                rt,
                "eq",
                torch.equal(ot, x.repeat(*reps)),
                "self",
                torch.equal(ot, ttnn.to_torch(o2)),
                "tile",
                o.tile.tile_shape,
                o.tile.transpose_tile if hasattr(o.tile, "transpose_tile") else "",
                o.shape,
                o.padded_shape,
                o.memory_config().memory_layout,
            )
        except Exception as e:
            print("R", tn, shape, reps, "ERR", str(e).splitlines()[0][:150])
ttnn.close_device(dev)
