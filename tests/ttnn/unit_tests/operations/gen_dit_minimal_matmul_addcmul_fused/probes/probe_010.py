import ttnn
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)

dev = ttnn.open_device(device_id=0)
try:
    v = lambda c: (dev.worker_core_from_logical_core(c).x, dev.worker_core_from_logical_core(c).y)
    for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
        print("W", noc, [v(c) for c in ttnn.get_optimal_dram_bank_to_logical_worker_assignment(dev, noc)])
    h = pd._bank_hops(dev, 8)
    for y in range(10):
        print(
            "C",
            y,
            " ".join(
                "%02x"
                % sum((1 << u) for u in range(8) if (lambda a: a[0] < a[1] or (a[0] == a[1] and u % 2))(h((x, y), u)))
                for x in range(11)
            ),
        )
    print("B", [v(ttnn.CoreCoord(x, 0)) for x in range(11)])
finally:
    ttnn.close_device(dev)
