import ttnn
cfg = ttnn.FabricRouterConfig(); cfg.max_packet_payload_size_bytes = 14400
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, ttnn.FabricReliabilityMode.RELAXED_INIT, None, ttnn.FabricTensixConfig.DISABLED, ttnn.FabricUDMMode.DISABLED, ttnn.FabricManagerMode.DEFAULT, cfg)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
try:
    node = lambda c: mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, c))
    print("wrap 3->0 links", ttnn.get_forwarding_link_indices(mesh, node(3), node(0)), "0->3", ttnn.get_forwarding_link_indices(mesh, node(0), node(3)))
finally:
    ttnn.close_mesh_device(mesh)
