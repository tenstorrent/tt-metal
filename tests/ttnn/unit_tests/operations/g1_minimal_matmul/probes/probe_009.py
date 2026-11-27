import math, torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul

dev = ttnn.open_device(device_id=0)


def td(t):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)


def sw(y):
    *l, n = y.shape
    t = y.reshape(*l, n // 64, 2, 32)
    return (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*l, n // 2)


cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
for a_s, b_s in [
    ((1, 512, 2048), (2048, 1024)),
    ((1, 1024, 256), (256, 512)),
    ((1, 4096, 128), (128, 128)),
    ((1, 128, 256), (256, 4096)),
    ((1, 32, 1024), (1024, 2048)),
]:
    torch.manual_seed(0)
    A = torch.randn(a_s).bfloat16().float()
    B = (torch.randn(b_s) / math.sqrt(b_s[0])).bfloat16().float()
    bias = torch.randn(1, b_s[1]).bfloat16().float()
    for bm, act in [(0, "silu"), (0, "gelu"), (1, "silu"), (1, "gelu"), (1, "swiglu")]:
        kw = {
            "silu": {"fused_activation": ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)},
            "gelu": {"fused_activation": (ttnn.UnaryOpType.GELU, 0.0)},
            "swiglu": {"fuse_swiglu": True},
        }[act]
        out = ttnn.to_torch(
            g1_minimal_matmul(td(A), td(B), td(bias) if bm else None, compute_kernel_config=cfg, **kw)
        ).float()
        y = A @ B + (bias if bm else 0)
        ref = {"silu": torch.nn.functional.silu, "gelu": torch.nn.functional.gelu, "swiglu": sw}[act](y)
        pcc = torch.corrcoef(torch.stack([out.flatten(), ref.flatten()]))[0, 1].item()
        rr = ((out - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        print("ACC", a_s, b_s, ("bias+" if bm else "") + act, f"pcc={pcc:.6f} rel_rms={rr:.5f}")
ttnn.close_device(dev)
