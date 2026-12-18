import ttnn

ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
md = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
print("mesh", md.shape, "grid", md.compute_with_storage_grid_size(), "dram grid", md.dram_grid_size())
for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
    print(noc, [(c.x, c.y) for c in md.get_optimal_dram_bank_to_logical_worker_assignment(noc)])
print("l1 size", md.l1_size_per_core() if hasattr(md, "l1_size_per_core") else None)
d0 = md.get_device(0) if hasattr(md, "get_device") else None
print("num dram ch", md.num_dram_channels() if hasattr(md, "num_dram_channels") else None)
print("fabric max payload", ttnn.get_tt_fabric_max_payload_size_bytes())
ttnn.close_mesh_device(md)
