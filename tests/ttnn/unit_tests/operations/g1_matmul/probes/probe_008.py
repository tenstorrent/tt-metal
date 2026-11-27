import torch, ttnn
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd
from eval.golden_tests.g1_matmul import feature_spec as fs

dev = ttnn.open_device(device_id=0)


def t(shape, dt, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(torch.randn(shape), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)


B16, B8, B4, F32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32
cells = [(B16, B16, True), (B8, B8, False), (F32, B16, True), (B16, B4, True), (B8, B8, True)]
shapes = (
    list(fs.INPUTS)
    + [s for s, _ in fs.API_INPUTS]
    + [
        ((1, 1, 512, 1024), (1024, 1024)),
        ((2, 3, 64, 128), (128, 96)),
        ((4, 64, 128), (4, 128, 64)),
        ((3, 50, 128), (128, 256)),
    ]
)
for a, b in shapes:
    a4 = [1] * (4 - len(a)) + list(a)
    b4 = [1] * (4 - len(b)) + list(b)
    if a4[-1] % 32 or b4[-1] % 32:
        continue
    lead = [max(x, y) for x, y in zip(a4[:2], b4[:2])]
    for da, db, acc in cells:
        for omc in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
            A = t(a4, da)
            B = t(b4, db)
            O = ttnn.allocate_tensor_on_device(ttnn.Shape([*lead, a4[-2], b4[-1]]), da, ttnn.TILE_LAYOUT, dev, omc)
            geom, grid, blk, g = pd.plan(A, B, O, acc, dev)
            if pd.out_split_all(geom, grid, blk, O):
                print(
                    "SH ON", a, b, da, db, acc, omc.buffer_type, (grid.grid_b, grid.grid_m, grid.grid_n, grid.placement)
                )
            O.deallocate()
            A.deallocate()
            B.deallocate()
print("SH done")
ttnn.close_device(dev)
