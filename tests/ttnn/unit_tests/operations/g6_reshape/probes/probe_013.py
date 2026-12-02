import torch, ttnn

dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.randn(16, 32, 1536), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
for name, f in [
    ("view2", lambda: ttnn.view(x, ttnn.Shape([16, 1, 1536]))),
    ("view3", lambda: ttnn.view(x, ttnn.Shape([16, 1, 1536]), ttnn.Shape([16, 32, 1536]))),
    ("view3list", lambda: ttnn.view(x, [16, 1, 1536], [16, 32, 1536])),
    ("treshape", lambda: x.reshape(ttnn.Shape([16, 1, 1536]))),
    ("exp_view", lambda: ttnn.experimental.view(x, ttnn.Shape([16, 1, 1536]))),
]:
    try:
        o = f()
        print("R", name, list(o.shape), list(o.padded_shape), o.buffer_address() == x.buffer_address())
    except Exception as e:
        print("ERR", name, type(e).__name__, str(e).splitlines()[0][:200])
print("R sh", [int(d) for d in ttnn.Shape([1, 2, 3])], len(ttnn.Shape([1, 2, 3])))
ttnn.close_device(dev)
