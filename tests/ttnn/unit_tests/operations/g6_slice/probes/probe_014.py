import time, torch, ttnn, importlib

m = importlib.import_module("ttnn.operations.g6_slice.g6_slice")
dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.randn(1, 128, 4160), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
s, e = [0, 0, 0], [1, 128, 2560]


def bench(f, n=300):
    for _ in range(20):
        ttnn.deallocate(f())
    ttnn.synchronize_device(dev)
    best = []
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(n):
            f()
        best.append((time.perf_counter() - t) / n * 1e6)
        ttnn.synchronize_device(dev)
    return min(best)


print("HOST impl (old public path core) us/call:", round(bench(lambda: m._g6_slice_impl(x, s, e)), 1))
print("HOST g6_slice (new entry)     us/call:", round(bench(lambda: m.g6_slice(x, s, e)), 1))
print("HOST stock ttnn.slice          us/call:", round(bench(lambda: ttnn.slice(x, s, e)), 1))
ttnn.close_device(dev)
