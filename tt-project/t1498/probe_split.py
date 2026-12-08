"""CPU probe (task 1498): can a row-parallel to_out tensorbin be written from the col-parallel leaf without a device?"""
import sys

import ttnn

L = sys.argv[1]
names = [n for n in dir(ttnn) if any(k in n.lower() for k in ("shard", "combine", "aggregate", "distribute", "mesh_mapper", "mesh_composer", "host"))]
print("api:", names)
for name in sys.argv[2:]:
    t = ttnn.load_tensor(f"{L}/{name}.tensorbin", device=None)
    print(name, "shape", tuple(t.shape), t.dtype, t.layout, "storage", t.storage_type())
    shards = ttnn.get_device_tensors(t)
    print("  shards", len(shards), [tuple(s.shape) for s in shards[:5]])
    for attr in ("tensor_topology", "distribution_shape", "host_buffer"):
        if hasattr(t, attr):
            try:
                v = getattr(t, attr)()
                print("  ", attr, v if attr != "host_buffer" else type(v))
            except Exception as e:  # noqa: BLE001
                print("  ", attr, "raised", repr(e)[:200])
    topo = t.tensor_topology()
    for attr in dir(topo):
        if not attr.startswith("_"):
            try:
                print("    topo.", attr, getattr(topo, attr)())
            except Exception as e:  # noqa: BLE001
                print("    topo.", attr, "raised", repr(e)[:120])
