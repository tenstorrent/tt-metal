import ttnn
from eval.golden_tests.indexer_fused.conftest import _FabricMeshCache

for shape in [(2, 2), (1, 4), (4, 1)]:
    c = _FabricMeshCache()
    m = c.get(shape)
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
                    li = ttnn.get_forwarding_link_indices(m, n, node((rr, c2)))
                except Exception as e:
                    li = str(e)[:60]
                outs.append(((rr, c2), li))
            print(shape, (r, cc), int(n.chip_id), outs)
    c.close()
