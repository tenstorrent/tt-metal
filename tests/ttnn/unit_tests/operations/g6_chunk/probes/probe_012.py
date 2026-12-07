import torch, ttnn, math, time
from ttnn.operations.g6_chunk import g6_chunk

dev = ttnn.open_device(device_id=0)


def show(name, x, chunks, dim):
    t = time.time()
    try:
        r = ttnn.chunk(x, chunks, dim)
        print("CASE", name, "P=", len(r), "t=%.2f" % (time.time() - t))
        for i in sorted(set([0, len(r) - 1])):
            print("  ", i, list(r[i].shape), r[i].dtype, r[i].layout, r[i].memory_config())
    except Exception as e:
        print("CASE", name, "ERR", type(e).__name__, str(e)[:300])
    try:
        g6_chunk(x, chunks, dim)
        print("ok g6")
    except Exception as e:
        print("ERR g6", type(e).__name__, str(e)[:200])


def mk(shape, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        torch.randn(shape).to(torch.bfloat16), dtype=dtype, layout=layout, device=dev, memory_config=mem
    )


show("tileW300", mk((32, 32 * 300)), 300, -1)
show("rm300d0", mk((300, 64), ttnn.ROW_MAJOR_LAYOUT), 300, 0)
show("rm_rowsplit300", mk((4, 600), ttnn.ROW_MAJOR_LAYOUT), 300, -1)
show("tileshift300", mk((32, 16 * 300)), 300, -1)
show("bigrow_d1", mk((2, 400000), ttnn.ROW_MAJOR_LAYOUT), 2, -1)
show("bigrow_d0", mk((4, 400000), ttnn.ROW_MAJOR_LAYOUT), 2, 0)
grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))])
for sh, shard, lay in [
    ((4, 64, 64), (1, 64, 64), ttnn.TILE_LAYOUT),
    ((4, 64, 64), (2, 32, 64), ttnn.TILE_LAYOUT),
    ((4, 8, 64), (1, 8, 64), ttnn.ROW_MAJOR_LAYOUT),
    ((4, 8, 64), (2, 4, 32), ttnn.ROW_MAJOR_LAYOUT),
]:
    for buf in [ttnn.BufferType.L1, ttnn.BufferType.DRAM]:
        g = (
            grid
            if buf == ttnn.BufferType.L1
            else ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))])
        )
        mc = ttnn.MemoryConfig(buf, ttnn.NdShardSpec(ttnn.Shape(shard), g))
        try:
            x = mk(sh, lay, mc)
        except Exception as e:
            print("CASE mk fail", sh, shard, buf, str(e)[:150])
            continue
        print("CASE xmem", x.memory_config())
        for chunks, dim in [(2, 0), (2, 1), (2, -1), (3, 1)]:
            show(f"nd {sh} {shard} {buf} c{chunks} d{dim}", x, chunks, dim)
ttnn.close_device(dev)
