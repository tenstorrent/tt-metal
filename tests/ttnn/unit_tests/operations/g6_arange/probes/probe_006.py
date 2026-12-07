import torch, ttnn
from ttnn.operations.g6_arange import g6_arange
from ttnn.operations.g6_arange import g6_arange as mod
import ttnn.operations.g6_arange.g6_arange as m

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
calls = []
orig = ttnn.generic_op


def spy(*a, **k):
    calls.append(1)
    return orig(*a, **k)


ttnn.generic_op = spy
for dt in [ttnn.bfloat16, ttnn.uint16, ttnn.int32]:
    for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        t = g6_arange(-5, 70000, 3, dtype=dt, layout=lay, device=dev)
        r = ttnn.arange(-5, 70000, 3, dtype=dt, layout=lay, device=dev)
        a = ttnn.to_torch(ttnn.from_device(t))
        b = ttnn.to_torch(ttnn.from_device(r))
        print(dt, lay, ttnn.is_tensor_storage_on_device(t), torch.equal(a, b), a[:5].tolist(), a[-3:].tolist())
print("generic_op calls", len(calls))
ttnn.close_mesh_device(dev)
