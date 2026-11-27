import math, torch, ttnn
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split
from eval.metrics import check_output

dev = ttnn.open_device(device_id=0)


def pcc(a, b):
    a = a.flatten().double()
    b = b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1]), float(
        ((a - b).pow(2).mean().sqrt()) / (b.pow(2).mean().sqrt())
    )


for ash, bsh, ch, bias, act in [
    ((1, 512, 1024), (1024, 1536), 3, False, "gelu"),
    ((1, 512, 1024), (1024, 1536), 3, True, "gelu"),
    ((1, 256, 1536), (1536, 3072), 3, True, "swiglu"),
    ((1, 512, 1024), (1024, 1536), 3, True, "swiglu"),
    ((1, 1, 4096, 256), (256, 384), 3, True, "gelu"),
]:
    torch.manual_seed(0)
    A = torch.randn(ash)
    B = torch.randn(bsh) / math.sqrt(bsh[0])
    r = torch.randn(1, bsh[-1]) * 0.5
    ta = ttnn.from_torch(A, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    tb = ttnn.from_torch(B, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    kw = dict(
        chunks=ch,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
        ),
    )
    y = A.bfloat16().float() @ B.bfloat16().float()
    if bias:
        kw["bias_tensor"] = ttnn.from_torch(r, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        y = y + r.bfloat16().float().reshape(-1)
    if act == "gelu":
        kw["fused_activation"] = (ttnn.UnaryOpType.GELU, False)
        y = torch.nn.functional.gelu(y)
    else:
        kw["fuse_swiglu"] = True
        *l, n = y.shape
        t = y.reshape(*l, n // 64, 2, 32)
        y = (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*l, n // 2)
    outs = g1_minimal_matmul_split(ta, tb, **kw)
    got = torch.cat([ttnn.to_torch(o).float() for o in outs], -1)
    print("RES", ash, bsh, ch, "bias" if bias else "", act, "PCC=%.6f relRMS=%.5f" % pcc(got, y))
ttnn.close_device(dev)
