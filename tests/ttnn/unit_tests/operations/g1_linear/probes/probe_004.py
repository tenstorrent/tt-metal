import torch, ttnn
from ttnn.operations.g1_linear import g1_linear_program_descriptor as pd

device = ttnn.open_device(device_id=0)
try:
    a = ttnn.from_torch(
        torch.randn(1, 128, 5120),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    b = ttnn.from_torch(torch.randn(5120, 8704), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)
    o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 128, 8704]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device)
    geom, grid, blk, (gx, gy) = pd.plan(a, b, o, True, device, math_fidelity=ttnn.MathFidelity.LoFi)
    print("grid", gx, gy, "homes", geom.bank_home)
    lay = pd.bank_layout(geom, gx, gy)
    for y in range(gy):
        print("y", y, " ".join(f"{lay[(x,y)][0]}:{lay[(x,y)][2]}" for x in range(gx)))
    w = ttnn.get_optimal_dram_bank_to_logical_worker_assignment(device, ttnn.NOC.NOC_0)
    print("budget", pd.l1_cb_budget(device, [a, b, o]))
    for x in range(gx):
        c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, 0))
        print("logical x", x, "-> phys", c.x, c.y)
    for y in range(gy):
        c = device.worker_core_from_logical_core(ttnn.CoreCoord(0, y))
        print("logical y", y, "-> phys", c.x, c.y)
finally:
    ttnn.close_device(device)
