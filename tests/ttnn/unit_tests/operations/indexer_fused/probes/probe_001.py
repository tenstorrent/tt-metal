import ttnn
from eval.golden_tests.indexer_fused.conftest import _FabricMeshCache

for shape in [(2, 2), (1, 4)]:
    c = _FabricMeshCache()
    m = c.get(shape)
    print(
        "shape",
        shape,
        "grid",
        m.compute_with_storage_grid_size(),
        "payload",
        ttnn.get_tt_fabric_max_payload_size_bytes(),
        "dram",
        m.dram_grid_size(),
    )
    node = lambda rc: m.get_fabric_node_id(ttnn.MeshCoordinate(*rc))
    R, C = shape
    for r in range(R):
        for cc in range(C):
            n = node((r, cc))
            outs = []
            for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                rr, c2 = (r + dr) % R, (cc + dc) % C
                if (rr, c2) == (r, cc):
                    continue
                try:
                    li = ttnn.get_forwarding_link_indices(n, node((rr, c2)))
                except Exception as e:
                    li = str(e)[:40]
                outs.append(((rr, c2), li))
            print((r, cc), int(n.chip_id), int(n.mesh_id), outs)
    print(
        "worker(0,0)",
        m.worker_core_from_logical_core(ttnn.CoreCoord(0, 0)),
        m.worker_core_from_logical_core(ttnn.CoreCoord(10, 9)),
    )
    c.close()
