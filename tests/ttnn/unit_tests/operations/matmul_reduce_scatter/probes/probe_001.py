import ttnn
from eval.golden_tests._ccl.mesh_fixtures import FabricMeshCache
from eval.golden_tests._ccl.topology import system_mesh_shape

print("system mesh", system_mesh_shape())
c = FabricMeshCache()
m = c.get(ttnn.FabricConfig.FABRIC_2D, (1, 4))
print("grid", m.compute_with_storage_grid_size(), "dram", m.dram_grid_size())
print("payload", ttnn.get_tt_fabric_max_payload_size_bytes())
node = lambda rc: m.get_fabric_node_id(ttnn.MeshCoordinate(*rc))
for a, b in [((0, 0), (0, 1)), ((0, 1), (0, 2)), ((0, 2), (0, 3)), ((0, 1), (0, 0)), ((0, 3), (0, 2))]:
    print(a, b, ttnn.get_forwarding_link_indices(m, node(a), node(b)))
print("fabric cfg", ttnn.get_fabric_config(m))
for x in range(14):
    try:
        print(x, m.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)))
    except Exception as e:
        print(x, e)
        break
print(m.worker_core_from_logical_core(ttnn.CoreCoord(0, 9)))
c.close()
