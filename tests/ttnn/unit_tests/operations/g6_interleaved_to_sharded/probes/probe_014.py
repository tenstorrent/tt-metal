import torch, ttnn

device = ttnn.open_device(device_id=0)


def crs(x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x1, y1))})


for shape, nd, g in [
    ([1, 1, 128, 64], [1, 1, 32, 64], crs(3, 0)),
    ([1, 1, 64, 256], [1, 1, 64, 64], crs(3, 0)),
    ([1, 1, 128, 128], [1, 1, 64, 64], crs(1, 1)),
    ([4, 32, 64], [2, 32, 64], crs(1, 0)),
    ([6, 32, 64], [3, 32, 32], crs(3, 0)),
]:
    mc = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(nd, g, orientation=ttnn.ShardOrientation.ROW_MAJOR))
    print("ND", shape, nd, mc.memory_layout, mc.shard_spec, mc.is_sharded())
    for layout in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        x = ttnn.from_torch(torch.randn(shape).bfloat16(), layout=layout, device=device)
        try:
            y = ttnn.interleaved_to_sharded(x, mc)
            print(
                "  ok",
                layout,
                y.memory_config(),
                y.buffer_aligned_page_size() if hasattr(y, "buffer_aligned_page_size") else None,
            )
        except Exception as e:
            print("  ERR", layout, type(e).__name__, str(e).splitlines()[0][:200])
# RM width sharded page size
x = ttnn.from_torch(torch.randn(1, 1, 64, 416).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
mc = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.BufferType.DRAM,
    ttnn.ShardSpec(crs(3, 0), (64, 128), ttnn.ShardOrientation.ROW_MAJOR),
)
y = ttnn.interleaved_to_sharded(x, mc)
print("RM WS", y.memory_config(), y.buffer_aligned_page_size(), x.buffer_aligned_page_size(), y.padded_shape, y.shape)
y2 = ttnn.interleaved_to_sharded(x, mc, keep_l1_aligned=True)
print("RM WS kla", y2.memory_config(), y2.buffer_aligned_page_size())
print(ttnn.get_dram_alignment(), ttnn.get_l1_alignment() if hasattr(ttnn, "get_l1_alignment") else None)
ttnn.close_device(device)
