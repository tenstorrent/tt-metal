import torch, ttnn
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b as op
from ttnn.operations.groupnorm_sc_N_1_HW_C_b.groupnorm_sc_N_1_HW_C_b_program_descriptor import l1_cb_budget

device = ttnn.open_device(device_id=0)


def dump(tag):
    v = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    print("STEP", tag, "budget", l1_cb_budget(device))
    for blk in v.block_table:
        if blk.get("allocated") == "yes":
            print("BLK", tag, dict(blk))


shape = (1, 1, 1024, 1280)
C = 1280
x = torch.randn(shape).to(torch.bfloat16)
g = ttnn.from_torch(torch.randn((1, 1, 1, C)), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
b = ttnn.from_torch(torch.randn((1, 1, 1, C)), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
cfg = block_shard_memory_config(shape, (8, 8), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device)
dump("start")
for i in range(3):
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=cfg)
    dump(f"in{i}")
    o = op(t, 32, gamma=g, beta=b, eps=1e-5, in_place=True)
    ttnn.synchronize_device(device)
    dump(f"after{i}")
    t.deallocate()
    dump(f"freed{i}")
ttnn.close_device(device)
