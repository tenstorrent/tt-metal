import sys, ttnn

sys.path.insert(0, "tests/ttnn/unit_tests/operations/gen_reshape")
from noc_trid_probe import dirty_trid_counters

dev = ttnn.open_device(device_id=0)
d = dirty_trid_counters(dev)
print("P first", len(d), list(d.items())[:2])
d = dirty_trid_counters(dev)
print("P second", len(d), list(d.items())[:2])
ttnn.close_device(dev)
