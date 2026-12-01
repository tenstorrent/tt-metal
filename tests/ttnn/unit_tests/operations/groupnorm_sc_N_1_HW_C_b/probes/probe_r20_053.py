# Refinement 20: accuracy on Wormhole for the changelog (PCC and relative RMS vs an fp64 reference of the quantized
# input), one representative cell per path: DRAM TILE bf16, DRAM RM bf16, Float32, bfloat8_b, block-sharded RM in place,
# block-sharded TILE, L1 interleaved in -> L1 out.
import torch, ttnn
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

device = ttnn.open_device(device_id=0)
BF16, F32, B8, TILE, RM = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT


def ref(x, G, g, b):
    N, _, HW, C = x.shape
    o = torch.nn.functional.group_norm(
        x.double().squeeze(1).permute(0, 2, 1), G, weight=g.double(), bias=b.double(), eps=1e-5
    )
    return o.permute(0, 2, 1).unsqueeze(1)


def metrics(a, e):
    a, e = a.double().flatten(), e.double().flatten()
    pcc = torch.corrcoef(torch.stack([a, e]))[0, 1].item()
    return pcc, ((a - e).pow(2).mean().sqrt() / e.std()).item()


cases = [
    ("dram_tile_bf16_512x768", (1, 1, 512, 768), 32, BF16, TILE, None, False),
    ("dram_rm_bf16_4096x320", (1, 1, 4096, 320), 32, BF16, RM, None, False),
    ("dram_tile_bf16_16384x1152", (1, 1, 16384, 1152), 32, BF16, TILE, None, False),
    ("dram_tile_fp32_1024x1280", (1, 1, 1024, 1280), 32, F32, TILE, None, False),
    ("dram_tile_bf8b_2048x512", (1, 1, 2048, 512), 32, B8, TILE, None, False),
    ("bs_rm_bf16_ip_4096x640_8x8", (1, 1, 4096, 640), 32, BF16, RM, (8, 8), True),
    ("bs_tile_bf16_1024x1280_8x8", (1, 1, 1024, 1280), 32, BF16, TILE, (8, 8), False),
    ("l1_tile_bf16_1024x1024_l1out", (1, 1, 1024, 1024), 32, BF16, TILE, "L1", False),
]
try:
    for name, shape, G, dt, layout, place, ip in cases:
        torch.manual_seed(0)
        C = shape[-1]
        x = torch.randn(shape)
        g, b = torch.randn(C).bfloat16(), torch.randn(C).bfloat16()
        if isinstance(place, tuple):
            mem = block_shard_memory_config(shape, place, layout=layout, dtype=dt, device=device)
        else:
            mem = ttnn.L1_MEMORY_CONFIG if place == "L1" else ttnn.DRAM_MEMORY_CONFIG
        tx = ttnn.from_torch(x, dtype=dt, layout=layout, device=device, memory_config=mem)
        xq = ttnn.to_torch(tx).float()
        tg = ttnn.from_torch(
            g.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        tb = ttnn.from_torch(
            b.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        out = groupnorm_sc_N_1_HW_C_b(
            tx,
            G,
            gamma=tg,
            beta=tb,
            eps=1e-5,
            in_place=ip,
            memory_config=ttnn.L1_MEMORY_CONFIG if place == "L1" else None,
        )
        pcc, rr = metrics(ttnn.to_torch(out).float(), ref(xq, G, g.float(), b.float()))
        print(f"ACC {name}: PCC={pcc:.6f} relRMS={rr:.5f}")
finally:
    ttnn.close_device(device)
