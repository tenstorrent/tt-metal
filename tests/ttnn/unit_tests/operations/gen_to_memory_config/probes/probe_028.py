import importlib, torch, ttnn

op = importlib.import_module("ttnn.operations.gen_to_memory_config.gen_to_memory_config")
dm = importlib.import_module("ttnn.operations.gen_to_memory_config.gen_to_memory_config_program_descriptor")
dev = ttnn.open_device(device_id=0)


def hs(grid, shard):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid))]),
            shard,
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


def bits(t):
    v = ttnn.to_torch(t).contiguous()
    return (
        v.view(torch.int32) if v.dtype == torch.float32 else (v.view(torch.int16) if v.dtype == torch.bfloat16 else v)
    )


torch.manual_seed(0)
for shape, cfg, name in [
    ([1, 2, 64, 96], hs((3, 0), (32, 96)), "hs4"),
    ([1024, 1024], ttnn.L1_MEMORY_CONFIG, "l1big"),
    ([1024, 1024], ttnn.DRAM_MEMORY_CONFIG, "drambig"),
]:
    for src, dst in [
        (ttnn.int32, ttnn.float32),
        (ttnn.bfloat16, ttnn.int32),
        (ttnn.uint16, ttnn.float32),
        (ttnn.float32, ttnn.bfloat8_b),
    ]:
        x = (
            torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
            if src == ttnn.int32
            else (
                torch.randint(0, 65535, shape, dtype=torch.int32) if src == ttnn.uint16 else torch.randn(shape) * 1000
            )
        )
        t = ttnn.from_torch(
            x,
            dtype=src,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG if name != "drambig" else ttnn.L1_MEMORY_CONFIG,
        )
        ref = bits(ttnn.to_memory_config(t, cfg, dtype=dst))
        for bp in (1, 2, 8):
            dm.GENERAL_CONVERT_BLOCK_PAGES = {ttnn.BufferType.DRAM: bp, ttnn.BufferType.L1: bp}
            o = bits(op.gen_to_memory_config(t, cfg, dtype=dst))
            print(f"P {name} {src}->{dst} bp={bp} diff={int((o != ref).sum())}")
ttnn.close_device(dev)
