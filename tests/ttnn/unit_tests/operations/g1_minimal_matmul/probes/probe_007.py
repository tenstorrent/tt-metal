import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul_program_descriptor as pd

dev = ttnn.open_device(device_id=0)
a = ttnn.from_torch(torch.zeros(1, 1, 256, 6144), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
for wd in [ttnn.bfloat16]:
    b = ttnn.from_torch(torch.zeros(6144, 18432), dtype=wd, layout=ttnn.TILE_LAYOUT, device=dev)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 256, 9216]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    geom, grid, blk, _ = pd.plan(a, b, out, True, dev, epilogue="swiglu", math_fidelity=ttnn.MathFidelity.HiFi2)
    print(wd, geom.xchg, grid, blk)
ttnn.close_device(dev)
