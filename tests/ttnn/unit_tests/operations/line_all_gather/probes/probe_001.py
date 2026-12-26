import ttnn
from eval.golden_tests._ccl.mesh_fixtures import FabricMeshCache

c = FabricMeshCache()
for shape in [(1, 4), (4, 1)]:
    m = c.get(ttnn.FabricConfig.FABRIC_2D, shape)
    print(
        "shape",
        shape,
        "payload",
        ttnn.get_tt_fabric_max_payload_size_bytes(),
        "dram",
        m.dram_grid_size(),
        "grid",
        m.compute_with_storage_grid_size(),
    )
    print("fabric cfg", ttnn.get_fabric_config(m) if hasattr(ttnn, "get_fabric_config") else None)
    R, C = shape
    coords = [(r, cc) for r in range(R) for cc in range(C)]
    for r, cc in coords:
        n = m.get_fabric_node_id(ttnn.MeshCoordinate(r, cc))
        print(
            (r, cc), "node", int(n.mesh_id), int(n.chip_id), "w", m.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        )
    for i in range(len(coords) - 1):
        a = m.get_fabric_node_id(ttnn.MeshCoordinate(*coords[i]))
        b = m.get_fabric_node_id(ttnn.MeshCoordinate(*coords[i + 1]))
        print(
            coords[i],
            "->",
            coords[i + 1],
            ttnn.get_forwarding_link_indices(m, a, b),
            "back",
            ttnn.get_forwarding_link_indices(m, b, a),
        )
    a = m.get_fabric_node_id(ttnn.MeshCoordinate(*coords[0]))
    b = m.get_fabric_node_id(ttnn.MeshCoordinate(*coords[-1]))
    print("wrap", ttnn.get_forwarding_link_indices(m, a, b))
c.close()
