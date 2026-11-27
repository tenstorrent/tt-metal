import ttnn

d = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
print("GRID", d.dram_grid_size())
mv = ttnn.get_memory_view(d, ttnn.BufferType.DRAM)
print("MV", [a for a in dir(mv) if not a.startswith("_")])
print("NB", getattr(mv, "num_banks", None))
ttnn.close_mesh_device(d)
