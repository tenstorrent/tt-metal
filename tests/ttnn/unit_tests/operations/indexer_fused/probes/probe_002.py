import ttnn
from eval.golden_tests.indexer_fused.conftest import _FabricMeshCache

c = _FabricMeshCache()
m = c.get((1, 4))
n0 = m.get_fabric_node_id(ttnn.MeshCoordinate(0, 0))
n1 = m.get_fabric_node_id(ttnn.MeshCoordinate(0, 1))
n3 = m.get_fabric_node_id(ttnn.MeshCoordinate(0, 3))
print(type(n0))
try:
    print(ttnn.get_forwarding_link_indices(n0, n1))
except Exception as e:
    print(e)
print(ttnn.get_forwarding_link_indices.__doc__)
c.close()
