# R13: which native ttnn.group_norm(use_welford=True) calls run (sharded RM in place, DRAM fp32 / bf8b input).
import torch, ttnn, traceback

dev = ttnn.open_device(device_id=0)
BF16, F32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


def rel(a, e):
    d = a.double() - e.double()
    return (d.pow(2).mean().sqrt() / e.double().std()).item()


def ref(x, G, g, b, eps):
    N, _, HW, C = x.shape
    o = torch.nn.functional.group_norm(
        x.double().squeeze(1).permute(0, 2, 1), G, weight=g.double(), bias=b.double(), eps=eps
    )
    return o.permute(0, 2, 1).unsqueeze(1)


def native_dram(x, G, g, b, dtype, eps=1e-5):
    N, _, HW, C = x.shape
    grid = ttnn.determine_expected_group_norm_dram_grid_size(
        device=dev, num_channels=C, num_groups=G, input_nhw=N * HW, num_batches=N
    )
    [tg, tb], mask = ttnn.dram_group_norm_params_from_torch([g, b], C, G, dev, core_grid=grid, return_mask=True)
    xr = ttnn.from_torch(x, dtype=dtype, layout=TILE, device=dev, memory_config=DRAM)
    o = ttnn.group_norm(
        xr,
        num_groups=G,
        epsilon=eps,
        input_mask=mask,
        weight=tg,
        bias=tb,
        memory_config=DRAM,
        inplace=False,
        use_welford=True,
    )
    return ttnn.to_torch(o).float()


def native_sharded(x, G, g, b, gx, gy, eps=1e-5, layout=RM, inplace=True):
    N, _, HW, C = x.shape
    grid = ttnn.CoreGrid(y=gy, x=gx)
    m = ttnn.create_group_norm_input_mask(C, G, grid.y)
    m = ttnn.from_torch(m, dtype=B8, layout=TILE, device=dev, memory_config=DRAM)
    gt = ttnn.from_torch(
        ttnn.create_group_norm_weight_bias_rm(g, C, grid.y), dtype=BF16, layout=RM, device=dev, memory_config=DRAM
    )
    bt = ttnn.from_torch(
        ttnn.create_group_norm_weight_bias_rm(b, C, grid.y), dtype=BF16, layout=RM, device=dev, memory_config=DRAM
    )
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    spec = ttnn.ShardSpec(shard_grid, [N * HW // grid.x, C // grid.y], ttnn.ShardOrientation.COL_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)
    xt = ttnn.from_torch(x, dtype=BF16, layout=layout, device=dev, memory_config=DRAM)
    xt = ttnn.to_memory_config(xt, mc)
    o = ttnn.group_norm(
        xt,
        num_groups=G,
        epsilon=eps,
        input_mask=m,
        weight=gt,
        bias=bt,
        memory_config=mc,
        core_grid=grid,
        inplace=inplace,
        use_welford=True,
    )
    return ttnn.to_torch(o).float()


try:
    torch.manual_seed(1)
    g = torch.randn(640).to(torch.bfloat16)
    b = torch.randn(640).to(torch.bfloat16)
    for mean in [0.0, 100.0]:
        torch.manual_seed(0)
        x = (torch.randn(1, 1, 4096, 640) + mean).to(torch.bfloat16)
        try:
            y = native_sharded(x, 32, g, b, 8, 8)
            print(f"NATIVE sharded RM ip 4096x640 mean {mean}: rel {rel(y, ref(x, 32, g, b, 1e-5)):.5f}")
        except Exception as e:
            print("ERR sharded", repr(e)[:400])
    torch.manual_seed(1)
    g = torch.randn(768).to(torch.bfloat16)
    b = torch.randn(768).to(torch.bfloat16)
    for dtype, name in [(F32, "fp32"), (B8, "bf8b")]:
        torch.manual_seed(0)
        x = torch.randn(1, 1, 512, 768) + 100.0
        try:
            xq = ttnn.to_torch(ttnn.from_torch(x, dtype=dtype, layout=TILE)).float()
            y = native_dram(x, 32, g, b, dtype)
            print(f"NATIVE dram {name} mean 100: rel {rel(y, ref(xq, 32, g, b, 1e-5)):.5f} out dtype ok")
        except Exception as e:
            print("ERR", name, repr(e)[:400])
finally:
    ttnn.close_device(dev)
