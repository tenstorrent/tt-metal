import torch, ttnn
from ttnn.operations.gen_gather.gen_gather import gen_gather_plan
from ttnn.operations.gen_gather.gen_gather_program_descriptor import create_program_descriptor

device = ttnn.open_device(device_id=0)
torch.manual_seed(0)
for dt, tdt, bits in ((ttnn.float32, torch.float32, torch.int32), (ttnn.bfloat16, torch.bfloat16, torch.int16)):
    for xs, ks in (
        ((1, 1, 1024, 256), (1, 1, 1024, 256)),
        ((1, 1, 32, 2048), (1, 1, 32, 64)),
        ((2, 3, 64, 512), (2, 3, 64, 96)),
    ):
        x = torch.randn(xs).to(tdt)
        idx = torch.randint(0, xs[-1], ks, dtype=torch.int32)
        xd = ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
        idd = ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
        plan = gen_gather_plan(xd, 3, idd)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(ks)), dt, ttnn.TILE_LAYOUT, device, xd.memory_config())
        o = ttnn.generic_op([xd, idd, out], create_program_descriptor(plan, xd, idd, out))
        exp = torch.gather(x.view(bits), 3, idx.long())
        ok = torch.equal(ttnn.to_torch(o).to(tdt).view(bits), exp)
        print("RES", dt, xs, ks, plan.regime, plan.rows_per_group, plan.segments_per_block, plan.num_cores, ok)
ttnn.close_device(device)
