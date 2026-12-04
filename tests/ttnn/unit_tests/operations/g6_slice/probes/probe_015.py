import cProfile, pstats, torch, ttnn, importlib, io

m = importlib.import_module("ttnn.operations.g6_slice.g6_slice")
dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.randn(1, 128, 4160), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
s, e = [0, 0, 0], [1, 128, 2560]
for _ in range(20):
    m.g6_slice(x, s, e)
pr = cProfile.Profile()
pr.enable()
for _ in range(500):
    m.g6_slice(x, s, e)
pr.disable()
ttnn.synchronize_device(dev)
st = io.StringIO()
pstats.Stats(pr, stream=st).sort_stats("tottime").print_stats(30)
print(st.getvalue())
ttnn.close_device(dev)
