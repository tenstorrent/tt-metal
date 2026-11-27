# Refinement 3: does ACT_STREAM_HEAVY_A_DEPTH change any split choice / blocking beyond the bank-split depths?
import torch, ttnn
from ttnn.operations.g1_linear import g1_linear_program_descriptor as pd

device = ttnn.open_device(device_id=0)
try:
    shapes = [
        (m, k, n, bt, l1)
        for m in (32, 64, 128, 256, 512, 1024, 2048)
        for (k, n) in (
            (5120, 8704),
            (5120, 4160),
            (1536, 5120),
            (4352, 5120),
            (5120, 3584),
            (6144, 18432),
            (15360, 3072),
        )
        for bt in (ttnn.bfloat4_b, ttnn.bfloat8_b)
        for l1 in (False,)
    ]
    shapes += [
        (1, 6144, 6144, ttnn.bfloat16, False),
        (1, 6144, 52224, ttnn.bfloat16, False),
        (256, 6144, 9216, ttnn.bfloat8_b, False),
        (1, 256, 6144, ttnn.bfloat16, False),
    ]
    for m, k, n, bt, l1 in shapes:
        a = ttnn.allocate_tensor_on_device(ttnn.Shape([1, m, k]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device)
        b = ttnn.allocate_tensor_on_device(ttnn.Shape([k, n]), bt, ttnn.TILE_LAYOUT, device)
        o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, m, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device)
        res = []
        for d in (3, 0):
            pd.ACT_STREAM_HEAVY_A_DEPTH = d
            geom, grid, blk, _ = pd.plan(a, b, o, True, device, math_fidelity=ttnn.MathFidelity.LoFi)
            res.append((grid, blk, pd.operand_mode(geom, grid, blk)))
        pd.ACT_STREAM_HEAVY_A_DEPTH = 3
        g0, b0, m0 = res[1]
        g1, b1, m1 = res[0]
        tag = "SAME" if res[0] == res[1] else "DIFF"
        print(
            f"{tag} {m}x{k}x{n} {bt}: old {g0.placement} {g0.grid_m}x{g0.grid_n} mode{m0} bk{b0.block_k_tiles}x{b0.num_k_blocks} d{b0.depth_act} | new {g1.placement} {g1.grid_m}x{g1.grid_n} mode{m1} bk{b1.block_k_tiles}x{b1.num_k_blocks} d{b1.depth_act} bm{b1.block_m_tiles}"
        )
        for t in (a, b, o):
            ttnn.deallocate(t)
finally:
    ttnn.close_device(device)
