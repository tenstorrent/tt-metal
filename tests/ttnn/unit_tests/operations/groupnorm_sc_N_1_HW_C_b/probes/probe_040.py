import torch, ttnn
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import shard_memory_config, pytorch_groupnorm_sc_N_1_HW_C
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

device = ttnn.open_device(device_id=0)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def rrms(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()


try:
    torch.manual_seed(0)
    for inputs, layout, ip in [
        (((1, 1, 131072, 32), 8, (8, 8), "HS"), ttnn.ROW_MAJOR_LAYOUT, True),
        (((1, 1, 122880, 32), 8, (5, 4), "HS"), ttnn.ROW_MAJOR_LAYOUT, True),
        (((1, 1, 30720, 64), 16, (5, 4), "HS"), ttnn.TILE_LAYOUT, False),
        (((1, 1, 4096, 1024), 32, (8, 4), "HS"), ttnn.TILE_LAYOUT, False),
        (((1, 1, 4096, 256), 1, (8, 4), "HS"), ttnn.ROW_MAJOR_LAYOUT, False),
        (((2, 1, 1024, 128), 16, (4, 2), "HS"), ttnn.ROW_MAJOR_LAYOUT, True),
        (((1, 1, 480, 512), 16, (5, 4), "COL"), ttnn.TILE_LAYOUT, False),
        (((1, 1, 480, 256), 16, (5, 4), "COL"), ttnn.ROW_MAJOR_LAYOUT, True),
        (((1, 1, 1024, 1280), 32, (8, 8), "COL"), ttnn.ROW_MAJOR_LAYOUT, True),
    ]:
        shape, G = inputs[0], inputs[1]
        C = shape[-1]
        x = torch.randn(shape).to(torch.bfloat16)
        g = torch.randn(1, 1, 1, C).to(torch.bfloat16)
        b = torch.randn(1, 1, 1, C).to(torch.bfloat16)
        exp = pytorch_groupnorm_sc_N_1_HW_C(x, G, gamma=g, beta=b)
        cfg = shard_memory_config(inputs, layout=layout, dtype=ttnn.bfloat16, device=device)
        tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=cfg)
        tg = ttnn.from_torch(g, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        tb = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        out = ttnn.to_torch(groupnorm_sc_N_1_HW_C_b(tx, G, gamma=tg, beta=tb, in_place=ip)).float()
        print(
            f"ACC {shape} G{G} {inputs[3]}{inputs[2]} {'RM' if layout==ttnn.ROW_MAJOR_LAYOUT else 'TILE'} ip={ip} PCC={pcc(out, exp.float()):.6f} rRMS={rrms(out, exp.float()):.5f}"
        )
        ttnn.deallocate(tx, force=True)
        tg.deallocate()
        tb.deallocate()
finally:
    ttnn.close_device(device)
