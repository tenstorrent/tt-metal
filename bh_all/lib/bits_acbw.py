# ttnn.acos_bw(grad, x) over exhaustive bf16 stimuli; saves each output's raw bits for a main-vs-branch diff
# (bitcmp_pt.py). Every bf16 word as x against each grad below, and every bf16 word as grad against each x below, in
# DRAM and height-sharded in L1. bfloat8_b runs the composite, not acos_bw_tile: one set checks it stays the same.
#   bits_acbw.py <out_dir> [quick]   (#72142; the port agent's bits_acos_bw.py. quick or DRY_SHORT=1: one grad and
#   one x set, plus the random sets)
import os
import sys
from pathlib import Path

import torch
import ttnn

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
gen = torch.Generator().manual_seed(1234)
SHAPE = (1, 1, 256, 256)  # 65,536 lanes: every bf16 word once

# Paired with every bf16 word as x: +-1, 0.5, 3, +-0, a subnormal, the smallest normal, 2^-125, 2^127, +-max, +-inf,
# NaNs of either sign.
GRADS = {"one": 0x3F80, "neg_one": 0xBF80, "half": 0x3F00, "three": 0x4040, "pzero": 0x0000, "nzero": 0x8000,
         "denormal": 0x0001, "tiny": 0x0080, "tiny2": 0x0100, "big": 0x7F00, "max": 0x7F7F, "neg_max": 0xFF7F,
         "inf": 0x7F80, "neg_inf": 0xFF80, "nan": 0x7FC0, "neg_nan": 0xFFC1}
# Paired with every bf16 word as grad: 0 and -0, +-0.5, the poles +-1 with their neighbours inside and outside,
# a tiny x (1 - x * x rounds to 1), 2, 2^64 (x * x overflows), a subnormal, infinities and NaNs.
XS = {"pzero": 0x0000, "nzero": 0x8000, "p0p5": 0x3F00, "m0p5": 0xBF00, "p1": 0x3F80, "m1": 0xBF80,
      "p1_below": 0x3F7F, "m1_above": 0xBF7F, "p1_above": 0x3F81, "m1_below": 0xBF81, "tiny": 0x3380, "two": 0x4000,
      "big": 0x5F80, "denormal": 0x0001, "inf": 0x7F80, "neg_inf": 0xFF80, "nan": 0x7FC0, "neg_nan": 0xFFC1}
if os.environ.get("DRY_SHORT") == "1" or (len(sys.argv) > 2 and sys.argv[2] == "quick"):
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
    rand_x = (torch.rand(SHAPE, generator=gen) * 2.5 - 1.25).to(torch.bfloat16)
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
            res = ttnn.to_torch(ttnn.acos_bw(tg, tx)[0])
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
