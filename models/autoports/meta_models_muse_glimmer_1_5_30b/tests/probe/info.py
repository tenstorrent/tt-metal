import ttnn
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
m = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), l1_small_size=0, trace_region_size=0)
g = m.compute_with_storage_grid_size(); print("GRID", g.x, g.y, "dram", m.dram_grid_size())
print("L1 size", m.l1_size_per_core() if hasattr(m,'l1_size_per_core') else None)
for c in range(4):
    mc = ttnn.MeshCoordinate(0, c)
    print("CHIP", c, "node", m.get_fabric_node_id(mc))
    for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
        a = m.get_optimal_dram_bank_to_logical_worker_assignment(noc, mc)
        print("  ", noc, {int(b): (int(v.x), int(v.y)) for b, v in a.items()} if hasattr(a,'items') else [(int(v.x), int(v.y)) for v in a])
print("VIRT", [(m.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x, m.worker_core_from_logical_core(ttnn.CoreCoord(0, min(x,9))).y) for x in range(g.x)])
print([a for a in dir(m) if 'harv' in a.lower() or 'phys' in a.lower() or 'noc' in a.lower() or 'dram' in a.lower()])
for a, b in ((0,1),(1,2),(2,3),(3,0)):
    na, nb = m.get_fabric_node_id(ttnn.MeshCoordinate(0,a)), m.get_fabric_node_id(ttnn.MeshCoordinate(0,b))
    try: print("links", a, b, ttnn._ttnn.fabric.get_forwarding_link_indices(na, nb))
    except Exception as e: print("links?", [x for x in dir(ttnn._ttnn.fabric)][:60], e); break
ttnn.close_mesh_device(m)
