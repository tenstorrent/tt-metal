# ttnn.logical_not over exhaustive / large stimuli; saves each output's raw bits for a main-vs-branch diff.
import sys
from pathlib import Path

import torch
import ttnn

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
gen = torch.Generator().manual_seed(1234)


def u32_words(n):
    return torch.randint(0, 2**32, (n,), dtype=torch.int64, generator=gen)


def edge_u32():
    return torch.tensor(
        [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x3F800000, 0xBF800000,
         0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7F800001, 0x7FC00000, 0xFFC00000,
         0x7FFFFFFF, 0xFFFFFFFF, 0x7FFFFFFE, 0xFFFFFFFE, 2, 5],
        dtype=torch.int64,
    )


def stimuli():
    # every bf16 word
    yield "bf16_all", torch.arange(0, 2**16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(1, 1, 256, 256), ttnn.bfloat16
    # fp32: 1M random words, edge words first
    w = torch.cat([edge_u32(), u32_words(1024 * 1024 - 22)])
    yield "fp32_1m", w.to(torch.int32).view(torch.float32).reshape(1, 1, 1024, 1024), ttnn.float32
    # int32 / uint32: 1M random words, zeros and edges first, plus a run of zeros
    w = torch.cat([edge_u32(), torch.zeros(4096, dtype=torch.int64), u32_words(1024 * 1024 - 22 - 4096)])
    yield "int32_1m", w.to(torch.int32).reshape(1, 1, 1024, 1024), ttnn.int32
    yield "uint32_1m", w.to(torch.int32).reshape(1, 1, 1024, 1024), ttnn.uint32
    # every uint16 word
    yield "uint16_all", torch.arange(0, 2**16, dtype=torch.int32).reshape(1, 1, 256, 256), ttnn.uint16
    # bfloat8_b: values with exact zeros mixed in
    x = torch.randn((1, 1, 512, 512), generator=gen)
    x[..., ::3] = 0.0
    yield "bfp8_512", x.to(torch.bfloat16), ttnn.bfloat8_b


device = ttnn.open_device(device_id=0)
try:
    for name, host, dtype in stimuli():
        tin = ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
        tout = ttnn.logical_not(tin)
        res = ttnn.to_torch(tout)
        if res.dtype in (torch.bfloat16, torch.float16):
            bits = res.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        elif res.dtype == torch.float32:
            bits = res.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        else:
            bits = res.to(torch.int64) & 0xFFFFFFFF
        torch.save({"dtype_in": str(dtype), "dtype_out": str(res.dtype), "bits": bits.flatten()}, out_dir / f"{name}.pt")
        nz = int((bits != 0).sum())
        print(f"{name}: out {res.dtype} {tuple(res.shape)} nonzero={nz} of {bits.numel()}")
finally:
    ttnn.close_device(device)
