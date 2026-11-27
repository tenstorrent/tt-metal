import ttnn
from eval.golden_tests.indexer_fused.conftest import _FabricMeshCache

c = _FabricMeshCache()
m = c.get((2, 2))
print("BASE", ttnn.get_allocator_base_address(m, ttnn.BufferType.L1))
mv = ttnn.get_memory_view(m, ttnn.BufferType.L1)
print("MV", [a for a in dir(mv) if not a.startswith("_")])
print("MV", mv.total_bytes_per_bank, mv.total_bytes_allocated_per_bank, mv.largest_contiguous_bytes_free_per_bank)
try:
    occ = ttnn.experimental_get_l1_occupied_ranges(m, ttnn.MeshCoordinate(0, 0), ttnn.CoreCoord(0, 0))
    print("OCC", occ)
except Exception as e:
    print("OCC err", str(e)[:200])
c.close()
