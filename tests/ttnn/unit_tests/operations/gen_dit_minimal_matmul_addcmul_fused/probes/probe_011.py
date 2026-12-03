import ttnn
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)

dev = ttnn.open_device(device_id=0)
try:
    h = pd._bank_hops(dev, 8, adjacent=True)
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
finally:
    ttnn.close_device(dev)
