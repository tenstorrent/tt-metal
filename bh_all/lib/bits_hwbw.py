# ttnn.hardswish_bw(grad, x) over exhaustive bf16 stimuli; saves each output's raw bits for a main-vs-branch diff
# (bitcmp_pt.py). Every bf16 word as x against each grad below, and every bf16 word as grad against each x below, in
# DRAM and height-sharded in L1. bfloat8_b runs the composite, not hardswish_bw_tile: one set checks it stays the same.
#   bits_hwbw.py <out_dir> [quick]   (#72132; the port agent's bits_hardswish_bw.py. quick: one constant set each way,
#   plus the random sets)
import sys
from pathlib import Path

import torch
import ttnn

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
gen = torch.Generator().manual_seed(1234)
SHAPE = (1, 1, 256, 256)  # 65,536 lanes: every bf16 word once

# Paired with every bf16 word as x: +-1, 0.5, 3, +-0, a subnormal, the smallest normal, +-max, +-inf, NaNs of either sign.
GRADS = {"one": 0x3F80, "neg_one": 0xBF80, "half": 0x3F00, "three": 0x4040, "pzero": 0x0000, "nzero": 0x8000,
         "denormal": 0x0001, "tiny": 0x0080, "max": 0x7F7F, "neg_max": 0xFF7F, "inf": 0x7F80, "neg_inf": 0xFF80,
         "nan": 0x7FC0, "neg_nan": 0xFFC1}
# Paired with every bf16 word as grad: each piece of hardswish', its edges (-3, 3 and their neighbours, -1.5 where
# the factor is 0), signed zeros, a subnormal, infinities and NaNs.
XS = {"m4": 0xC080, "m3": 0xC040, "m3_below": 0xC041, "m3_above": 0xC03F, "m1p5": 0xBFC0, "m0p5": 0xBF00,
      "nzero": 0x8000, "pzero": 0x0000, "p0p5": 0x3F00, "p1p5": 0x3FC0, "p3_below": 0x403F, "p3": 0x4040, "p4": 0x4080,
      "inf": 0x7F80, "neg_inf": 0xFF80, "nan": 0x7FC0, "neg_nan": 0xFFC1, "denormal": 0x0001}
if len(sys.argv) > 2 and sys.argv[2] == "quick":
    GRADS, XS = {"one": 0x3F80}, {"p0p5": 0x3F00}


def words(w):
    return torch.tensor(w, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(SHAPE)


def every_word():
    return words(list(range(1 << 16)))


def constant(word):
    return words([word] * (1 << 16))


def stimuli():
    every = every_word()
    rand_grad = torch.randn(SHAPE, generator=gen).to(torch.bfloat16)
    rand_x = (torch.rand(SHAPE, generator=gen) * 9 - 4.5).to(torch.bfloat16)
    for name, w in GRADS.items():
        yield f"x_all_grad_{name}", every, constant(w), ttnn.bfloat16
    yield "x_all_grad_rand", every, rand_grad, ttnn.bfloat16
    for name, w in XS.items():
        yield f"grad_all_x_{name}", constant(w), every, ttnn.bfloat16
    yield "grad_all_x_rand", rand_x, every, ttnn.bfloat16
    yield "bfp8_rand", rand_x, rand_grad, ttnn.bfloat8_b


device = ttnn.open_device(device_id=0)
try:
    for name, x, g, dtype in stimuli():
        for mem in ("dram", "l1_height"):
            if mem == "l1_height" and dtype != ttnn.bfloat16:
                continue
            mc = ttnn.DRAM_MEMORY_CONFIG
            if mem == "l1_height":
                mc = ttnn.create_sharded_memory_config(SHAPE, ttnn.CoreGrid(y=2, x=4), ttnn.ShardStrategy.HEIGHT,
                                                       ttnn.ShardOrientation.ROW_MAJOR)
            tx = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
            tg = ttnn.from_torch(g, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
            res = ttnn.to_torch(ttnn.hardswish_bw(tg, tx)[0])
            if res.dtype == torch.float32:  # bfloat8_b comes back as float32
                bits = res.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            else:
                bits = res.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
            torch.save({"dtype_in": str(dtype), "dtype_out": str(res.dtype), "bits": bits.flatten()},
                       out_dir / f"{name}_{mem}.pt")
            vals = res.float().flatten()
            print(f"{name}_{mem}: out {res.dtype} zero={int((vals == 0).sum())} inf={int(torch.isinf(vals).sum())} "
                  f"nan={int(torch.isnan(vals).sum())} other={int((torch.isfinite(vals) & (vals != 0)).sum())}", flush=True)
            for t in (tx, tg):
                t.deallocate()
finally:
    ttnn.close_device(device)
