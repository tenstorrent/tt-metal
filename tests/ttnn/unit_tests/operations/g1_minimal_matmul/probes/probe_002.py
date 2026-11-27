import torch, ttnn
from models.common.utility_functions import comp_pcc
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
for m, k, n in [(256, 512, 384), (1024, 1536, 2048), (32, 8192, 512)]:
    a = torch.randn(1, m, k)
    b = torch.randn(k, n) / k**0.5
    ta = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    tb = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ref = ttnn.to_torch(ta).float() @ ttnn.to_torch(tb).float()
    for od in [ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b]:
        for sw in [False, True]:
            try:
                o = g1_minimal_matmul(ta, tb, dtype=od, fuse_swiglu=sw)
                r = ref
                if sw:
                    g = ref.reshape(1, m, n // 64, 2, 32)
                    r = (torch.nn.functional.silu(g[:, :, :, 0]) * g[:, :, :, 1]).reshape(1, m, n // 2)
                got = ttnn.to_torch(o).float()
                ok, p = comp_pcc(r, got, 0.99)
                print("RES", (m, k, n), od, "swiglu" if sw else "none", o.dtype, list(o.shape), p)
            except Exception as e:
                print("ERR", (m, k, n), od, sw, repr(e)[:200])
ttnn.close_device(dev)
