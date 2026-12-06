import torch, ttnn
from ttnn.operations.g6_zeros import g6_zeros

dev = ttnn.open_device(device_id=0) if False else None
import ttnn

d = ttnn.open_device(device_id=0)
t = ttnn.zeros([32, 32], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=d)
print(
    "host-written topo",
    t.tensor_topology(),
    t.tensor_topology().distribution_shape(),
    t.tensor_topology().placements(),
    t.tensor_topology().mesh_coords(),
)
a = ttnn.allocate_tensor_on_device(
    ttnn.Shape([32, 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, ttnn.DRAM_MEMORY_CONFIG
)
print("alloc topo", a.tensor_topology())
a.update_tensor_topology(t.tensor_topology())
print("stamped", a.tensor_topology(), str(a.tensor_topology()) == str(t.tensor_topology()))
grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
spec = ttnn.ShardSpec(grid, [32, 32], ttnn.ShardOrientation.ROW_MAJOR)
mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
s = ttnn.allocate_tensor_on_device(ttnn.Shape([128, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, d, mc)
print("sharded pages", s.buffer_num_pages(), s.buffer_aligned_page_size())
print(dir(ttnn.TensorTopology))
ttnn.close_device(d)
