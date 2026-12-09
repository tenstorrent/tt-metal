import torch, ttnn

dev = ttnn.open_device(device_id=0)
from ttnn._ttnn import reports

di = reports.get_device_info(dev) if hasattr(reports, "get_device_info") else None
print("A", [(a, getattr(di, a)) for a in dir(di) if not a.startswith("_")])
print("A l1 align", ttnn.get_l1_alignment() if callable(getattr(ttnn, "get_l1_alignment", None)) else None)
import inspect

print("A", ttnn.get_allocator_base_address.__doc__[:300] if ttnn.get_allocator_base_address.__doc__ else "")
ttnn.close_device(dev)
