import sys, torch, ttnn

sys.path.insert(0, "tests/ttnn/unit_tests/operations/g6_reshape")
from noc_trid_probe import dirty_trid_counters

dev = ttnn.open_device(device_id=0)
d = dirty_trid_counters(dev)
print("R at open:", len(d), list(d.items())[:1])
x = ttnn.from_torch(torch.rand(32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
ttnn.synchronize_device(dev)
d = dirty_trid_counters(dev)
print("R after from_torch:", len(d), list(d.items())[:1])
y = ttnn.add(x, x)
ttnn.synchronize_device(dev)
d = dirty_trid_counters(dev)
print("R after native add:", len(d), list(d.items())[:1])
ttnn.close_device(dev)
