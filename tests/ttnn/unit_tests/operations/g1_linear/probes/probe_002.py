import math, torch, ttnn
from ttnn.operations.g1_linear import g1_linear
from eval.metrics import compute_metrics_torch

dev = ttnn.open_device(device_id=0)


def run(a_shape, b_shape, ta=False, tb=False, adt=ttnn.bfloat16, bdt=ttnn.bfloat16, bias=None):
    torch.manual_seed(0)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(a_shape[-2] if ta else a_shape[-1])
    q = lambda t, d: ttnn.to_torch(ttnn.from_torch(t, dtype=d, layout=ttnn.TILE_LAYOUT)).float()
    a = ttnn.from_torch(A, dtype=adt, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(B, dtype=bdt, layout=ttnn.TILE_LAYOUT, device=dev)
    kw = {}
    ref_bias = None
    if bias:
        bt = torch.randn(bias) * 0.5
        kw["bias"] = ttnn.from_torch(bt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        ref_bias = q(bt, ttnn.bfloat16)
    out = ttnn.to_torch(g1_linear(a, b, transpose_a=ta, transpose_b=tb, **kw)).float()
    Aq, Bq = q(A, adt), q(B, bdt)
    if ta:
        Aq = Aq.transpose(-1, -2)
    if tb:
        Bq = Bq.transpose(-1, -2)
    exp = Aq @ Bq
    if ref_bias is not None:
        exp = exp + ref_bias
    m = compute_metrics_torch(out.reshape(exp.shape), exp, readback_dtype=ttnn.bfloat16)
    print("RES", a_shape, b_shape, "ta" if ta else "", "tb" if tb else "", adt, m)


run((1, 1024, 1024), (1024, 1024), ta=True)
run((1, 1024, 1024), (1024, 1024), tb=True)
run((1, 1, 8192, 32), (8192, 256), ta=True, bias=(256,))
run((1, 1, 32, 8192), (256, 8192), tb=True, bias=(256,))
run((2, 384, 256), (384, 512), ta=True, adt=ttnn.bfloat8_b, bdt=ttnn.bfloat8_b)
run((1, 256, 64), (256, 512), ta=True, adt=ttnn.float32)
ttnn.close_device(dev)
