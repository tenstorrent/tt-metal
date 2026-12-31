# ttnn.sign over exhaustive / large stimuli; saves each output's raw bits for a main-vs-branch diff.
#   sign_bitexact.py <out_dir>
import sys
from pathlib import Path

import torch
import ttnn

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
gen = torch.Generator().manual_seed(1234)

EDGE_FP32 = [
    0x00000000, 0x80000000,  # +-0
    0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF,  # smallest / largest denormals
    0x00800000, 0x80800000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF,  # normals
    0x7F800000, 0xFF800000,  # +-inf
    0x7F800001, 0xFF800001, 0x7FC00000, 0xFFC00000, 0x7FFFFFFF, 0xFFFFFFFF,  # NaNs of either sign
]


def stimuli():
    # every bf16 word, interleaved (DRAM) and height-sharded (L1)
    bf16 = torch.arange(0, 2**16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(1, 1, 256, 256)
    yield "bf16_all", bf16, ttnn.bfloat16, None
    yield "bf16_all_sharded", bf16, ttnn.bfloat16, "height"
    # fp32: 1M words, the edge words first, then uniformly random words (NaNs, denormals and infinities included)
    w = torch.cat([torch.tensor(EDGE_FP32, dtype=torch.int64),
                   torch.randint(0, 2**32, (1024 * 1024 - len(EDGE_FP32),), dtype=torch.int64, generator=gen)])
    yield "fp32_1m", w.to(torch.int32).view(torch.float32).reshape(1, 1, 1024, 1024), ttnn.float32, None
    # fp32: 64K denormals of either sign, and 64K words around +-0 (|x| below the smallest normal or just above it)
    m = torch.randint(0, 2**23, (65536,), dtype=torch.int64, generator=gen)
    s = torch.randint(0, 2, (65536,), dtype=torch.int64, generator=gen) << 31
    yield "fp32_denormals", (m | s).to(torch.int32).view(torch.float32).reshape(1, 1, 256, 256), ttnn.float32, None
    # bfloat8_b: values with exact zeros and negative zeros mixed in
    x = torch.randn((1, 1, 512, 512), generator=gen)
    x[..., ::3] = 0.0
    x[..., 1::7] = -0.0
    yield "bfp8_512", x.to(torch.bfloat16), ttnn.bfloat8_b, None


device = ttnn.open_device(device_id=0)
try:
    for name, host, dtype, shard in stimuli():
        mc = ttnn.DRAM_MEMORY_CONFIG
        if shard:
            mc = ttnn.create_sharded_memory_config(tuple(host.shape), ttnn.CoreGrid(y=2, x=4), ttnn.ShardStrategy.HEIGHT,
                                                   ttnn.ShardOrientation.ROW_MAJOR)
        tin = ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
        res = ttnn.to_torch(ttnn.sign(tin))
        if res.dtype in (torch.bfloat16, torch.float16):
            bits = res.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        else:
            bits = res.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        torch.save({"dtype_in": str(dtype), "dtype_out": str(res.dtype), "bits": bits.flatten()}, out_dir / f"{name}.pt")
        vals = res.float().flatten()
        print(f"{name}: out {res.dtype} {tuple(res.shape)} +1={int((vals == 1).sum())} -1={int((vals == -1).sum())} "
              f"0={int((vals == 0).sum())} other={int(((vals != 1) & (vals != -1) & (vals != 0)).sum())}", flush=True)
finally:
    ttnn.close_device(device)
