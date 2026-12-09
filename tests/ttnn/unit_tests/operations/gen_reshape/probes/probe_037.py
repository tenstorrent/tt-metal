# Cost of running gen_reshape without a program-cache entry (the only way a ttnn test's cache count could stay
# unchanged): host time per call, program cache on (hit) vs off (every call rebuilds the program).
import time, torch, ttnn
from ttnn.operations.gen_reshape import gen_reshape

dev = ttnn.open_device(device_id=0)
cases = [
    (
        "tile head split bf16 [1,256,4096]->[1,256,32,128]",
        [1, 256, 4096],
        [1, 256, 32, 128],
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
    ),
    (
        "Qwen relabel-sized copy [16,32,1536]->[16,32,48,32]",
        [16, 32, 1536],
        [16, 32, 48, 32],
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
    ),
    ("rm split [1,256,4096]->[1,256,32,128]", [1, 256, 4096], [1, 256, 32, 128], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
]


def run(x, s, n):
    ttnn.synchronize_device(dev)
    t = time.perf_counter()
    for _ in range(n):
        o = gen_reshape(x, s)
        o.deallocate()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t) / n * 1e6


for name, i, o, dt, lay in cases:
    x = ttnn.from_torch(torch.randn(i), dtype=dt, layout=lay, device=dev)
    dev.enable_program_cache()
    run(x, o, 3)
    hit = run(x, o, 50)
    dev.disable_and_clear_program_cache()
    run(x, o, 3)
    miss = run(x, o, 50)
    dev.enable_program_cache()
    print("RES %s: cached %.1f us/call, uncached %.1f us/call, cost %.1f us" % (name, hit, miss, miss - hit))
ttnn.close_device(dev)
