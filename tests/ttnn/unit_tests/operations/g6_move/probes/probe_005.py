import torch, ttnn

dev = ttnn.open_device(device_id=0)
print("A grid", dev.compute_with_storage_grid_size(), dev.dram_grid_size() if hasattr(dev, "dram_grid_size") else None)
print("A devattrs", [a for a in dir(dev) if not a.startswith("_")])
x = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
print("A tattrs", [a for a in dir(x) if not a.startswith("_")])
print("A ttnnalloc", [a for a in dir(ttnn) if "bank" in a.lower() or "alloc" in a.lower() or "l1" in a.lower()][:50])
for shp in [(), (5,), (0,), (1, 0, 32), (3, 5), (2, 3, 4, 5, 6), (1, 1, 1, 2, 3, 4, 5, 64), (0, 32, 32)]:
    for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        try:
            T = torch.randn(shp)
            a = ttnn.from_torch(T, dtype=ttnn.bfloat16, layout=lay, device=dev)
            hole = ttnn.from_torch(torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            b = ttnn.from_torch(T, dtype=ttnn.bfloat16, layout=lay, device=dev)
            ttnn.deallocate(hole)
            ba = b.buffer_address()
            o = ttnn.move(b)
            print(
                "R",
                shp,
                lay,
                "d=",
                o.buffer_address() - ba,
                o.shape,
                o.padded_shape,
                torch.equal(ttnn.to_torch(o).float(), T.bfloat16().float()),
                o.buffer_num_pages(),
                o.buffer_aligned_page_size(),
            )
        except Exception as e:
            print("ERR", shp, lay, type(e).__name__, str(e).split("info:")[-1][:200].replace("\n", " "))
ttnn.close_device(dev)
