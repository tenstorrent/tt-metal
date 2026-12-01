# R13: fp32 input, ours vs native welford (DRAM TILE 512x768), and the native sharded RM in-place call.
import torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

dev = ttnn.open_device(device_id=0)
BF16, F32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


def rel(a, e):
    d = a.double() - e.double()
    return (d.pow(2).mean().sqrt() / e.double().std()).item()


def ref(x, G, g, b, eps):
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


def ours_dram(x, G, g, b, dtype, eps=1e-5):
    C = x.shape[-1]
    tg = ttnn.from_torch(g.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=dev, memory_config=DRAM)
    tb = ttnn.from_torch(b.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=dev, memory_config=DRAM)
    xt = ttnn.from_torch(x, dtype=dtype, layout=TILE, device=dev, memory_config=DRAM)
    return ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(xt, G, gamma=tg, beta=tb, eps=eps)).float()


def to_t(t):
    return t if isinstance(t, torch.Tensor) else ttnn.to_torch(t)


def native_sharded(x, G, g, b, gx, gy, eps=1e-5, layout=RM, inplace=True):
    N, _, HW, C = x.shape
    grid = ttnn.CoreGrid(y=gy, x=gx)
    m = ttnn.from_torch(
        to_t(ttnn.create_group_norm_input_mask(C, G, grid.y)), dtype=B8, layout=TILE, device=dev, memory_config=DRAM
    )
    gt = ttnn.from_torch(
        to_t(ttnn.create_group_norm_weight_bias_rm(g, C, grid.y)), dtype=BF16, layout=RM, device=dev, memory_config=DRAM
    )
    bt = ttnn.from_torch(
        to_t(ttnn.create_group_norm_weight_bias_rm(b, C, grid.y)), dtype=BF16, layout=RM, device=dev, memory_config=DRAM
    )
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    spec = ttnn.ShardSpec(shard_grid, [N * HW // grid.x, C // grid.y], ttnn.ShardOrientation.COL_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)
    xt = ttnn.to_memory_config(ttnn.from_torch(x, dtype=BF16, layout=layout, device=dev, memory_config=DRAM), mc)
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
    g = torch.randn(768).to(torch.bfloat16)
    b = torch.randn(768).to(torch.bfloat16)
    for mean in [0.0, 1.0, 10.0, 100.0, 1000.0]:
        torch.manual_seed(0)
        x = torch.randn(1, 1, 512, 768) + mean
        e = ref(x, 32, g, b, 1e-5)
        print(
            f"T fp32 mean {mean:g}: ours {rel(ours_dram(x, 32, g, b, F32), e):.5f} native {rel(native_dram(x, 32, g, b, F32), e):.5f}"
        )
    torch.manual_seed(1)
    g = torch.randn(640).to(torch.bfloat16)
    b = torch.randn(640).to(torch.bfloat16)
    for mean in [0.0, 100.0]:
        torch.manual_seed(0)
        x = (torch.randn(1, 1, 4096, 640) + mean).to(torch.bfloat16)
        try:
            print(
                f"NATIVE sharded RM ip 4096x640 mean {mean:g}: {rel(native_sharded(x, 32, g, b, 8, 8), ref(x, 32, g, b, 1e-5)):.5f}"
            )
        except Exception as ex:
            print("ERR sharded", repr(ex)[:600])
finally:
    ttnn.close_device(dev)
