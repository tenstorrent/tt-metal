import torch, ttnn

dev = ttnn.open_device(device_id=0)
x = torch.randn(1, 1, 40, 64).bfloat16()
t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
try:
    ttnn.tilize_with_zero_padding(t, dtype=ttnn.float32)
except Exception as e:
    print(str(e))
for kw in [
    dict(output_dtype=ttnn.float32),
    dict(memory_config=None),
    dict(dtype=None),
    dict(use_multicore=True, sub_core_grids=None),
]:
    try:
        o = ttnn.tilize_with_zero_padding(t, **kw)
        print(kw, "OK", o.dtype)
    except Exception as e:
        print(kw, "ERR", str(e).splitlines()[0])
ttnn.close_device(dev)
