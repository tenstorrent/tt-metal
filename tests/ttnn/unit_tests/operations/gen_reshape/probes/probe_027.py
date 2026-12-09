import torch, ttnn
from ttnn.operations.gen_reshape.gen_reshape import describe_plan

dev = ttnn.open_device(device_id=0)


def mc(kind, end, sh):
    L = {
        "h": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        "w": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        "b": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    }[kind]
    return ttnn.MemoryConfig(
        L,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*end))]),
            sh,
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


for ins, m, o in [
    ((1, 1, 768, 64), mc("h", (2, 0), [256, 64]), (1, 1, 1536, 32)),
    ((1, 1, 1024, 64), mc("h", (7, 0), [128, 64]), (1, 1, 512, 128)),
    ((1, 1, 16, 5120), mc("w", (7, 0), [32, 640]), (1, 1, 32, 2560)),
    ((1, 1, 256, 512), mc("b", (3, 1), [128, 128]), (1, 1, 512, 256)),
]:
    x = ttnn.from_torch(torch.randn(ins), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=m)
    d = describe_plan(x, list(o))
    d.pop("roles")
    d.pop("core_ranges")
    print("P", ins, o, d)
ttnn.close_device(dev)
