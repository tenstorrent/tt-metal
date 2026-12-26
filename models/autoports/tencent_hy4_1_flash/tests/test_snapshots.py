"""Snapshots of the rings: python tests/test_snapshots.py. Random rings in 3 slots of 2 layers; save, overwrite, load."""
import sys, time
import numpy as np, torch, ttnn
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.decode import program as D
from models.autoports.tencent_hy4_1_flash.tt.decode.snapshots import Snapshots

with mesh("FABRIC_1D_RING") as m:
    d = D.Decode(m, Checkpoint(), [(D.SWA, 2), (D.SWA, 3)], rings=3)
    d.upload()
    s = Snapshots(d, 4)
    rng = np.random.default_rng(1)
    new = lambda: torch.from_numpy(rng.integers(-(2**31), 2**31 - 1, tuple(d.ring.shape), np.int32))
    put = lambda x: ttnn.copy_host_to_device_tensor(ttnn.from_torch(x, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(m)), d.ring)
    slot = lambda x, k: x.reshape(2, 3, -1)[:, k]
    a, b = new(), new()
    put(a)
    s.save(1, 3)
    s.save(2, 0)
    put(b)
    s.load(3, 0)
    s.load(0, 1)
    ok = True
    for t in ttnn.get_device_tensors(d.ring):
        g = ttnn.to_torch(t).to(torch.int64).numpy().astype(np.uint32).astype(np.int32).reshape(a.shape)
        g = torch.from_numpy(g)
        ok &= torch.equal(slot(g, 0), slot(a, 1)) and torch.equal(slot(g, 1), slot(a, 2)) and torch.equal(slot(g, 2), slot(b, 2))
    t0 = time.perf_counter()
    for i in range(50):
        s.save(i % 3, i % 4)
    ttnn.synchronize_device(m)
    print(f"RES {(time.perf_counter() - t0) / 50 * 1e3:.2f} ms per copy of 2 layers")
print("RES", "PASS" if ok else "FAIL")
sys.exit(not ok)
