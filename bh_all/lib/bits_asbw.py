# ttnn.asin_bw over exhaustive bf16 stimuli; saves each output's raw bits for a main-vs-branch diff (bitcmp_pt.py).
#   bits_asbw.py <out_dir> [quick]   (#72141; the port agent's bits_asin_bw.py. quick: one grad set and one x
#   set, for a dry run)
# BF16 tile operands of one shape and placement run the fused program, the only caller of asin_bw_tile: every bf16
# word as x against a set of grads, and every bf16 word as grad against a set of x, interleaved in DRAM and
# height-sharded in L1. float32 and bfloat8_b run the composite; one set each shows that path unchanged too.
import sys
from pathlib import Path

import torch
import ttnn

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
quick = len(sys.argv) > 2 and sys.argv[2] == "quick"
gen = torch.Generator().manual_seed(1234)
SHAPE = (1, 1, 256, 256)

# grad words for the every-x sets: signed zeros, a subnormal, the smallest normals, 2^-125, +-0.5, +-1, 5, 2^125 and
# 2^127 (products overflow), the largest finite values, infinities and NaNs of either sign (quiet and signalling)
GRADS = [0x0000, 0x8000, 0x0001, 0x0080, 0x8080, 0x0100, 0x3F00, 0xBF00, 0x3F80, 0xBF80, 0x40A0, 0x7E00, 0x7F00,
         0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFFFF]
# x words for the every-grad sets: 0, -0, a subnormal, 2^-24, +-0.5, 0.75, the bf16 words next to +-1 inside
# (0.9921875, 0.99609375) and outside (1.0078125), +-1, 2, +-inf and NaNs
XS = [0x0000, 0x8000, 0x007F, 0x3380, 0x3F00, 0xBF00, 0x3F40, 0x3F7E, 0x3F7F, 0xBF7F, 0x3F80, 0xBF80, 0x3F81,
      0xBF81, 0x4000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1]
if quick:
    GRADS, XS = GRADS[8:9], XS[4:5]


def words(t):
    return t.to(torch.int32).to(torch.int16).view(torch.bfloat16)


def every_word():
    return words(torch.arange(0, 2**16, dtype=torch.int32)).reshape(SHAPE)


def full(word):
    return words(torch.full((2**16,), word, dtype=torch.int32)).reshape(SHAPE)


def stimuli():
    for g in GRADS:
        yield f"x_all_g{g:04x}", every_word(), full(g), ttnn.bfloat16, None
    for x in XS:
        yield f"g_all_x{x:04x}", full(x), every_word(), ttnn.bfloat16, None
    if quick:
        return
    rand = torch.randn(SHAPE, generator=gen).to(torch.bfloat16)
    yield "x_all_grand", every_word(), rand, ttnn.bfloat16, None
    yield "x_all_grand_sharded", every_word(), rand, ttnn.bfloat16, "height"
    near = (torch.rand(SHAPE, generator=gen) * 2.2 - 1.1).to(torch.bfloat16)
    yield "g_all_xrand_sharded", near, every_word(), ttnn.bfloat16, "height"
    # The composite: float32 and bfloat8_b operands
    yield "fp32_rand", torch.rand((1, 1, 512, 512), generator=gen) * 2.2 - 1.1, torch.randn((1, 1, 512, 512), generator=gen), ttnn.float32, None
    yield "bfp8_rand", (torch.rand((1, 1, 512, 512), generator=gen) * 2.2 - 1.1).to(torch.bfloat16), torch.randn((1, 1, 512, 512), generator=gen).to(torch.bfloat16), ttnn.bfloat8_b, None


device = ttnn.open_device(device_id=0)
try:
    for name, x, g, dtype, shard in stimuli():
        mc = ttnn.DRAM_MEMORY_CONFIG
        if shard:
            mc = ttnn.create_sharded_memory_config(tuple(x.shape), ttnn.CoreGrid(y=2, x=4), ttnn.ShardStrategy.HEIGHT,
                                                   ttnn.ShardOrientation.ROW_MAJOR)
        tx = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
        tg = ttnn.from_torch(g, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
        res = ttnn.to_torch(ttnn.asin_bw(tg, tx)[0])
        if res.dtype in (torch.bfloat16, torch.float16):
            bits = res.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
        else:
            bits = res.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        torch.save({"dtype_in": str(dtype), "dtype_out": str(res.dtype), "bits": bits.flatten()}, out_dir / f"{name}.pt")
        vals = res.float().flatten()
        print(f"{name}: out {res.dtype} {tuple(res.shape)} zero={int((vals == 0).sum())} inf={int(torch.isinf(vals).sum())} "
              f"nan={int(torch.isnan(vals).sum())} finite_nonzero={int((torch.isfinite(vals) & (vals != 0)).sum())}", flush=True)
finally:
    ttnn.close_device(device)
