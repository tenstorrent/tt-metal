import torch, ttnn
from ttnn.operations.gen_gather.gen_gather import gen_gather

dev = ttnn.open_device(device_id=0)
dev.enable_program_cache()
fn = ttnn._ttnn.operations.data_movement.gather_force_native
cases = [
    ([1, 1, 32, 64], -1, [1, 1, 32, 32]),
    ([1, 1, 32, 64], -2, [1, 1, 16, 64]),
    ([1, 32, 64], -1, [1, 32, 32]),
    ([32, 64], -1, [32, 32]),
    ([1, 151936], -1, [1, 151936]),
]
for shape, dim, ishape in cases:
    x = torch.rand(shape, dtype=torch.bfloat16)
    ax = dim % len(shape)
    idx = torch.randint(0, shape[ax], ishape, dtype=torch.int32)
    idt = ttnn.uint16 if shape[ax] <= 65535 else ttnn.uint32
    xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    it = ttnn.from_torch(idx, dtype=idt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    res = {}
    for name, f in (("stock_gather", ttnn.gather), ("force_native", fn), ("gen_gather", gen_gather)):
        dev.disable_and_clear_program_cache()
        dev.enable_program_cache()
        e0 = dev.num_program_cache_entries()
        o = f(xt, dim, it)
        e1 = dev.num_program_cache_entries()
        o2 = f(xt, dim, it)
        e2 = dev.num_program_cache_entries()
        res[name] = (e1 - e0, e2 - e1, ttnn.to_torch(o))
    ok = torch.equal(res["gen_gather"][2], res["stock_gather"][2])
    print("CASE", shape, dim, ishape, {k: (v[0], v[1]) for k, v in res.items()}, "equal", ok)
ttnn.close_device(dev)
