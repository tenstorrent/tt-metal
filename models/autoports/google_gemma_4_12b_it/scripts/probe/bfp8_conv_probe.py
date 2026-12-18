# Which device paths convert to bfloat8_b without a gain bias? (device typecast bf16->bfp8 measured +0.28%.)
import torch

import ttnn

dev = ttnn.open_device(device_id=0)
D = ttnn.DRAM_MEMORY_CONFIG
torch.manual_seed(0)


def stats(tt, ref):
    tt, ref = tt.double().flatten(), ref.double().flatten()
    g = float(tt @ ref / (ref @ ref))
    e = tt - ref
    return f"gain {g:.5f} mean_err/rms {float(e.mean() / ref.pow(2).mean().sqrt()):+.2e} rel_rms_err {float(e.norm() / ref.norm()):.2e}"


for name, ref in [
    ("gauss", torch.randn(1, 8, 512, 256)),
    ("heavy", torch.randn(1, 8, 512, 256) * torch.exp(torch.randn(1, 8, 512, 256))),
    ("positive", torch.rand(1, 8, 512, 256)),
]:
    refb = ref.bfloat16().float()
    x16 = ttnn.from_torch(refb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)
    x32 = ttnn.from_torch(ref, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)
    tries = {
        "host from_torch bfp8": lambda: ttnn.from_torch(
            refb, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev
        ),
        "typecast bf16->bfp8": lambda: ttnn.typecast(x16, ttnn.bfloat8_b),
        "typecast fp32->bfp8": lambda: ttnn.typecast(x32, ttnn.bfloat8_b),
        "clone bf16 dtype=bfp8": lambda: ttnn.clone(x16, dtype=ttnn.bfloat8_b),
        "multiply(x,1) dtype=bfp8": lambda: ttnn.multiply(x16, 1.0, dtype=ttnn.bfloat8_b),
        "add(x,0) dtype=bfp8": lambda: ttnn.add(x16, 0.0, dtype=ttnn.bfloat8_b),
        "rms_norm-like: identity via to_layout": lambda: ttnn.to_dtype(ttnn.from_device(x16), ttnn.bfloat8_b),
    }
    for k, f in tries.items():
        try:
            y = f()
            if hasattr(y, "storage_type") and y.storage_type() != ttnn.StorageType.DEVICE:
                yt = ttnn.to_torch(y).float()
            else:
                yt = ttnn.to_torch(y).float()
            print(f"{name:9s} {k:32s}: {stats(yt, refb)}", flush=True)
        except Exception as e:
            print(f"{name:9s} {k:32s}: FAIL {str(e)[:120]}", flush=True)
    # idempotence on bfp8-representable data
    h8 = ttnn.from_torch(refb, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    r8 = ttnn.to_torch(h8).float()
    back = ttnn.to_torch(ttnn.typecast(ttnn.typecast(h8, ttnn.bfloat16), ttnn.bfloat8_b)).float()
    print(
        f"{name:9s} bfp8->bf16->bfp8 roundtrip exact: {torch.equal(back, r8)} max|d| {float((back - r8).abs().max())}"
    )
ttnn.close_device(dev)
