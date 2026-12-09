import time, torch, ttnn
from ttnn.operations.gen_gather import gen_gather
import ttnn.operations.gen_gather.gen_gather_program_descriptor as pdm

device = ttnn.open_device(device_id=0)
for xs, ks in (((1, 1, 32, 32768), (1, 1, 32, 128)), ((1, 1, 1024, 256), (1, 1, 1024, 256))):
    x = ttnn.from_torch(torch.randn(xs).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    i = ttnn.from_torch(
        torch.randint(0, xs[-1], ks, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device
    )
    for mode in ("cached", "rebuild"):
        gen_gather(x, 3, i)
        ttnn.synchronize_device(device)
        ts = []
        for _ in range(50):
            if mode == "rebuild":
                pdm._DESCRIPTOR_CACHE.clear()
            t0 = time.perf_counter()
            o = gen_gather(x, 3, i)
            t1 = time.perf_counter()
            ttnn.synchronize_device(device)
            ts.append((t1 - t0) * 1e6)
            o.deallocate()
        ts.sort()
        print("RES", xs, mode, "median host us", round(ts[25], 1))
ttnn.close_device(device)
