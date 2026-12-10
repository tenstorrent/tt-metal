import ttnn, torch
from ttnn.operations.gen_repeat import gen_repeat_program_descriptor as D
import importlib, sys

sys.path.insert(0, "generated/meta/gen_repeat/bench")
dev = ttnn.open_device(device_id=0)
try:
    import bench_cases as B

    for cid in ("r0", "r10", "r25"):
        shape, dtype, layout, placement, tile, kw = B.DIRECT_ROWS[B.DIRECT_CASE_IDS.index(cid)]
        print("PLAN", cid, shape, dtype, layout, placement, tile, kw)
finally:
    ttnn.close_device(dev)
