import torch, ttnn
from ttnn.operations.g6_chunk import g6_chunk

dev = ttnn.open_device(device_id=0)
grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))])
for buf in [ttnn.BufferType.DRAM]:
    for shape, shard, c, d in [
        ((5, 3, 40, 70), (2, 2, 7, 32), 2, 0),
        ((5, 3, 40, 64), (2, 2, 7, 32), 2, 0),
        ((5, 3, 40, 48), (2, 2, 7, 16), 2, 0),
        ((2, 1, 1, 70), (1, 1, 1, 32), 2, 0),
    ]:
        mem = ttnn.MemoryConfig(buf, ttnn.NdShardSpec(ttnn.Shape(shard), grid))
        t = torch.arange(torch.tensor(shape).prod().item()).reshape(shape).float()
        x = ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mem)
        out = g6_chunk(x, c, d)
        ref = ttnn.chunk(x, c, d)
        for k, (o, e) in enumerate(zip(out, ref)):
            a, b = ttnn.to_torch(o), ttnn.to_torch(e)
            bad = a != b
            cols = bad.reshape(-1, shape[-1]).any(0).nonzero().flatten().tolist()
            rows = bad.reshape(-1, shape[-1]).any(1).nonzero().flatten().tolist()
            print(
                "R",
                shape,
                shard,
                k,
                o.memory_config().nd_shard_spec.shard_shape,
                "badcols",
                cols[:5],
                cols[-3:] if cols else None,
                "badrows",
                len(rows),
                rows[:6],
                "of",
                a.reshape(-1, shape[-1]).shape[0],
            )
            if rows:
                r = rows[0]
                print(
                    "R   got",
                    a.reshape(-1, shape[-1])[r, :8].tolist(),
                    a.reshape(-1, shape[-1])[r, 24:30].tolist(),
                    "want",
                    b.reshape(-1, shape[-1])[r, 24:30].tolist(),
                )
ttnn.close_device(dev)
