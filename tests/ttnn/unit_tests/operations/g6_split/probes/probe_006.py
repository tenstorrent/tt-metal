import torch, ttnn

dev = ttnn.open_device(device_id=0)
TL = ttnn.TensorMemoryLayout
BT = ttnn.BufferType


def crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


for name, shp, lay, mc in [
    ("dram tile", [64, 64], ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    ("dram rm 64", [64, 64], ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    ("dram rm 30", [64, 30], ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    ("l1 rm 30", [64, 30], ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    (
        "H tile",
        [128, 64],
        ttnn.TILE_LAYOUT,
        ttnn.MemoryConfig(
            TL.HEIGHT_SHARDED, BT.L1, ttnn.ShardSpec(crs(0, 0, 0, 3), [32, 64], ttnn.ShardOrientation.ROW_MAJOR)
        ),
    ),
    (
        "W rm",
        [64, 128],
        ttnn.ROW_MAJOR_LAYOUT,
        ttnn.MemoryConfig(
            TL.WIDTH_SHARDED, BT.L1, ttnn.ShardSpec(crs(0, 0, 3, 0), [64, 32], ttnn.ShardOrientation.ROW_MAJOR)
        ),
    ),
]:
    t = ttnn.from_torch(torch.randn(shp).bfloat16(), dtype=ttnn.bfloat16, layout=lay, device=dev, memory_config=mc)
    a = ttnn.TensorAccessorArgs(t)
    print(
        "CT",
        name,
        list(a.get_compile_time_args()),
        list(a.get_common_runtime_args()),
        t.buffer_page_size(),
        t.buffer_aligned_page_size(),
        t.buffer_num_pages(),
        flush=True,
    )
ttnn.close_device(dev)
