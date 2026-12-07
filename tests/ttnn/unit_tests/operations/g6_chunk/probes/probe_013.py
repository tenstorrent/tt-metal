import torch, ttnn

dev = ttnn.open_device(device_id=0)


def short(mc):
    return f"{mc.memory_layout} ss={mc.shard_spec.shape if mc.shard_spec else None} nd={list(mc.nd_shard_spec.shard_shape) if mc.nd_shard_spec else None}"


def show(name, x, chunks, dim):
    try:
        r = ttnn.chunk(x, chunks, dim)
        print("CASE", name, "P=", len(r), [(list(p.shape), short(p.memory_config())) for p in r][:3])
    except Exception as e:
        print("CASE", name, "ERR", type(e).__name__, str(e)[:200])


def mk(shape, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        torch.randn(shape).to(torch.bfloat16), dtype=dtype, layout=layout, device=dev, memory_config=mem
    )


grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))])
for sh, shard, lay in [
    ((4, 8, 64), (2, 4, 32), ttnn.ROW_MAJOR_LAYOUT),
    ((6, 8, 64), (2, 4, 32), ttnn.ROW_MAJOR_LAYOUT),
    ((6, 96, 64), (2, 64, 32), ttnn.TILE_LAYOUT),
    ((5, 3, 40, 70), (2, 2, 32, 32), ttnn.TILE_LAYOUT),
    ((5, 3, 40, 70), (2, 2, 7, 32), ttnn.ROW_MAJOR_LAYOUT),
]:
    for buf in [ttnn.BufferType.L1, ttnn.BufferType.DRAM]:
        mc = ttnn.MemoryConfig(buf, ttnn.NdShardSpec(ttnn.Shape(shard), grid))
        try:
            x = mk(sh, lay, mc)
        except Exception as e:
            print("CASE mk fail", sh, shard, buf, str(e)[:150])
            continue
        print(
            "CASE x",
            sh,
            lay,
            buf,
            short(x.memory_config()),
            "pages",
            x.buffer_num_pages(),
            "pgsz",
            x.buffer_page_size(),
        )
        for chunks, dim in [(2, 0), (3, 0), (2, 1), (2, -2), (2, -1), (3, -1)]:
            show(f"  c{chunks} d{dim}", x, chunks, dim)
ttnn.close_device(dev)
