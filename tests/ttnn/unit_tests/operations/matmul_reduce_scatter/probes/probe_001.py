import ttnn
from eval.golden_tests._ccl.mesh_fixtures import FabricMeshCache

c = FabricMeshCache()
m = c.get(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, (1, 4))
g = m.compute_with_storage_grid_size()
print("PROBE grid", g.x, g.y, "dram", m.dram_grid_size(), "payload", ttnn.get_tt_fabric_max_payload_size_bytes())
print("PROBE defines", ttnn.get_fabric_kernel_defines("Linear"))
for c0 in range(4):
    a = m.get_fabric_node_id(ttnn.MeshCoordinate(0, c0))
    for d in (1, -1):
        b = m.get_fabric_node_id(ttnn.MeshCoordinate(0, (c0 + d) % 4))
        print("PROBE links", c0, d, ttnn.get_forwarding_link_indices(m, a, b), a, b)
print(
    "PROBE l1",
    [x for x in dir(m) if "l1" in x.lower()],
    [x for x in dir(ttnn) if "l1_size" in x.lower() or "alloc" in x.lower()][:20],
)
print(
    "PROBE virt",
    [(x, m.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x) for x in range(g.x)],
    [m.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y for y in range(g.y)],
)
print("PROBE id", m.id())
c.close()
