import torch, ttnn
from ttnn.operations.g6_pad import g6_pad

dev = ttnn.open_device(device_id=0)
try:
    pf_native = ttnn._ttnn.operations.data_movement.pad_force_native
    # 1. RM single-core front padding
    x = torch.rand((1, 1, 1, 1985)).bfloat16().float()
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    ref = torch.nn.functional.pad(x, (49290, 0), value=0)
    for mc in (False, True):
        o = ttnn.to_torch(g6_pad(t, padding=((0, 0), (0, 0), (0, 0), (49290, 0)), value=0, use_multicore=mc))
        print("R9 rm_front mc=", mc, "g6==torch", torch.equal(o, ref))
        n = ttnn.to_torch(pf_native(t, ((0, 0), (0, 0), (0, 0), (49290, 0)), 0.0, use_multicore=mc))
        print("R9 rm_front mc=", mc, "native==torch", torch.equal(n, ref))
    # 2. bf8b TILE value=1
    torch.manual_seed(0)
    x = torch.rand((16, 3, 224, 224)).bfloat16()
    t = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b)
    ref = torch.nn.functional.pad(x.float(), (0, 32, 0, 32, 0, 1), value=1)
    dev.clear_program_cache()
    for i in range(2):
        o = ttnn.to_torch(g6_pad(t, padding=((0, 1), (0, 32), (0, 32)), value=1)).float()
        print(
            "R9 bf8b iter",
            i,
            "maxdiff",
            (o - ref).abs().max().item(),
            "pad region exact",
            bool((o[..., 224:] == 1).all() and (o[..., 224:, :] == 1).all() and (o[:, 3:] == 1).all()),
            "entries",
            dev.num_program_cache_entries(),
        )
    # 3. input padded past tile grid
    x = torch.rand([1, 1, 32, 32], dtype=torch.bfloat16)
    rm = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    xt = ttnn.tilize_with_val_padding(rm, [1, 1, 64, 64], 7.0)
    ref = torch.nn.functional.pad(x, (0, 32), value=0.0)
    o = ttnn.to_torch(g6_pad(xt, [[0, 0], [0, 0], [0, 0], [0, 32]], 0.0))
    n = ttnn.to_torch(pf_native(xt, [[0, 0], [0, 0], [0, 0], [0, 32]], 0.0))
    print(
        "R9 past_grid g6==torch",
        torch.equal(o, ref),
        "native==torch",
        torch.equal(n, ref),
        "native pad region uniq",
        n[..., 32:].unique().tolist()[:5],
    )
    # 4. fp32 single core
    x = torch.rand([1, 1, 45, 70], dtype=torch.float32)
    xt = ttnn.from_torch(
        x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    ref = torch.nn.functional.pad(x, (0, 30, 0, 30), value=1.5)
    for c in (
        {"use_multicore": False},
        {"sub_core_grids": ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})},
    ):
        o = ttnn.to_torch(g6_pad(xt, [[0, 0], [0, 0], [0, 30], [0, 30]], 1.5, **c))
        n = ttnn.to_torch(pf_native(xt, [[0, 0], [0, 0], [0, 30], [0, 30]], 1.5, **c))
        print(
            "R9 fp32",
            list(c),
            "g6==torch",
            torch.equal(o, ref),
            "native==torch",
            torch.equal(n, ref),
            "g6==native",
            torch.equal(o, n),
        )
finally:
    ttnn.close_device(dev)
