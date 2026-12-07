import torch, ttnn

dev = ttnn.open_device(device_id=0)


def ops(fn):
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out = fn()
    finally:
        g = ttnn.graph.end_graph_capture()
    return out, [n.get("params", {}).get("name", "")[:40] for n in g if n.get("node_type") == "function_start"]


x = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
hole = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
b = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
ttnn.deallocate(hole)
o, n = ops(lambda: ttnn.move(b))
print("G d!=0:", n)


def sh(layout, shape_hw, grid, bt=ttnn.BufferType.L1):
    return ttnn.MemoryConfig(
        layout,
        bt,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid))}),
            list(shape_hw),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


T = torch.randn(1, 1, 256, 256)
mcs = {
    "dram": ttnn.DRAM_MEMORY_CONFIG,
    "l1": ttnn.L1_MEMORY_CONFIG,
    "hs": sh(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 256), (7, 0)),
    "ws": sh(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (256, 32), (7, 0)),
    "bs": sh(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (64, 64), (3, 3)),
    "hs_dram": sh(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 256), (7, 0), ttnn.BufferType.DRAM),
}
for ni, mi in mcs.items():
    for no, mo in [("none", None)] + list(mcs.items()):
        for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
            try:
                a = ttnn.from_torch(T, dtype=ttnn.bfloat16, layout=lay, device=dev, memory_config=mi)
                aa = a.buffer_address()
                if mo is None:
                    o, n = ops(lambda: ttnn.move(a))
                else:
                    o, n = ops(lambda: ttnn.move(a, memory_config=mo))
                ok = torch.equal(ttnn.to_torch(o).float(), T.bfloat16().float())
                print(
                    "R",
                    ni,
                    "->",
                    no,
                    lay,
                    "ok" if ok else "MISMATCH",
                    "d=",
                    o.buffer_address() - aa,
                    a.is_allocated(),
                    str(o.memory_config().memory_layout),
                    o.memory_config().buffer_type,
                    n[1:],
                )
                ttnn.deallocate(o)
            except Exception as e:
                print("ERR", ni, "->", no, lay, type(e).__name__, str(e).split("info:")[-1][:200].replace("\n", " "))
ttnn.close_device(dev)
