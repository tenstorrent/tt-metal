import torch, ttnn
from models.common.utility_functions import comp_pcc
import sys, ttnn.operations.g1_minimal_matmul

opm = sys.modules["ttnn.operations.g1_minimal_matmul.g1_minimal_matmul"]
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul

opm.SUPPORTED["alignment"] = ["tile_aligned", "m_non_aligned", "k_non_aligned", "n_non_aligned"]
opm.SUPPORTED["bias"] = ["none", "bias"]
dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)


def T(x, dt=ttnn.bfloat16):
    return ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)


def run(a_shape, b_shape, split=None, sw=False, bias=False, wdt=ttnn.bfloat16):
    try:
        k = b_shape[-2]
        n = b_shape[-1]
        b = torch.randn(b_shape) / k**0.5
        tb = T(b, wdt)
        bd = ttnn.to_torch(tb).float()
        if split:
            p = torch.randn(*a_shape[:-1], split[0])
            s = torch.randn(*a_shape[:-1], split[1])
            tp, ts = T(p), T(s)
            pd, sd = ttnn.to_torch(tp).float(), ttnn.to_torch(ts).float()

            def padk(x):
                kk = x.shape[-1]
                return torch.nn.functional.pad(x, (0, -(-kk // 32) * 32 - kk))

            ad = torch.cat([padk(pd), padk(sd)], -1)
            A = [tp, ts]
        else:
            a = torch.randn(a_shape)
            A = T(a)
            ad = ttnn.to_torch(A).float()
        ref = ad @ bd
        tbias = None
        if bias:
            bb = torch.randn(1, n)
            tbias = T(bb)
            ref = ref + ttnn.to_torch(tbias).float()
        if sw:
            g = ref.reshape(*ref.shape[:-1], n // 64, 2, 32)
            ref = (torch.nn.functional.silu(g[..., 0, :]) * g[..., 1, :]).reshape(*ref.shape[:-1], n // 2)
        o = g1_minimal_matmul(A, tb, tbias, fuse_swiglu=sw)
        got = ttnn.to_torch(o).float()
        ok, p = comp_pcc(ref, got, 0.9999)
        print(
            "RES",
            a_shape,
            b_shape,
            split,
            "sw" if sw else "",
            "bias" if bias else "",
            wdt,
            list(got.shape),
            p,
            "OK" if ok else "BAD",
        )
    except Exception as e:
        print("ERR", a_shape, b_shape, split, sw, bias, repr(e)[:300])


run((96, 250), (250, 256))
run((96, 250), (250, 256), sw=True)
run((128, 256), (256, 200))
run((1, 384, 4000), (4000, 1000))
run((1, 200, 500), (500, 1100))
run((256, 114), (128, 128), split=(94, 20))
run((1, 256, 3000), (3072, 512), split=(1000, 2000))
run((1, 32, 8100), (8100, 500))
run((2, 3, 50, 250), (250, 520))
run((1, 4000, 100), (100, 96))
run((96, 250), (250, 256), wdt=ttnn.bfloat8_b)
run((96, 250), (250, 256), wdt=ttnn.bfloat4_b)
run((256, 256), (256, 256), bias=True)
run((1, 384, 4096), (4096, 1024), bias=True)
run((1, 1, 16384, 512), (512, 256), bias=True)
run((1, 32, 8192), (8192, 512), bias=True)
ttnn.close_device(dev)
