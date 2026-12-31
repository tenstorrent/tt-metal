# ttnn.hardsigmoid_bw over exhaustive / large bf16 stimuli; saves each output's raw bits for a main-vs-branch diff.
#   bits_hsbw.py <out_dir> [quick]   (#72131; the port agent's bits_hardsigmoid_bw.py. quick is accepted for run_all.sh's
#   CLI and changes nothing: the full set is small.)
# Every bf16 word as x against 17 grads, every bf16 word as grad against 10 x values (inside (-3, 3), the knees,
# infinities, NaN), 1M random (x, grad) pairs, a height-sharded run (the fused program's sharded path), and a
# bfloat8_b run (the composite, which does not reach hardsigmoid_bw_tile).
import sys
from pathlib import Path

import torch
import ttnn

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
gen = torch.Generator().manual_seed(1234)
SIDE = 256  # 256 x 256 = every bf16 word

GRAD_WORDS = [
    0x3F80, 0xBF80, 0x3F00, 0x4040,  # 1, -1, 0.5, 3
    0x0000, 0x8000, 0x0001, 0x807F, 0x0080, 0x8080,  # zeros, subnormals, smallest normals
    0x01BF, 0x01C0,  # largest grad whose product flushes, smallest that does not
    0x7F7F, 0xFF7F, 0x7F80, 0xFF80,  # largest finite, infinities
    0x7FC0, 0xFFC0, 0x7F81,  # NaNs
]
X_WORDS = [
    0x0000, 0x8000, 0x0001, 0x3F00, 0xC03F, 0x403F,  # inside (-3, 3): zeros, a subnormal, 0.5, the words next to the knees
    0xC040, 0x4040, 0x7F80, 0xFF80, 0x7FC0,  # the knees, infinities, NaN
]


def words(values):
    return torch.tensor(values, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)


def every_word():
    return torch.arange(0, 2**16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(SIDE, SIDE)


def stimuli():
    every = every_word()
    g = words(GRAD_WORDS)
    x = every.expand(len(GRAD_WORDS), SIDE, SIDE).reshape(1, len(GRAD_WORDS), SIDE, SIDE).contiguous()
    yield "x_all", x, g.reshape(1, -1, 1, 1).expand_as(x).contiguous(), ttnn.bfloat16, None
    xs = words(X_WORDS)
    grad = every.expand(len(X_WORDS), SIDE, SIDE).reshape(1, len(X_WORDS), SIDE, SIDE).contiguous()
    yield "grad_all", xs.reshape(1, -1, 1, 1).expand_as(grad).contiguous(), grad, ttnn.bfloat16, None
    # 1M random pairs: x over (-6, 6), grad any bf16 word
    xr = (torch.rand((1, 1, 1024, 1024), generator=gen) * 12 - 6).to(torch.bfloat16)
    gr = torch.randint(-(2**15), 2**15, (1, 1, 1024, 1024), dtype=torch.int32, generator=gen).to(torch.int16).view(torch.bfloat16)
    yield "random_1m", xr, gr, ttnn.bfloat16, None
    # height-sharded: every bf16 word as x against random grads
    gs = torch.randint(-(2**15), 2**15, (1, 1, SIDE, SIDE), dtype=torch.int32, generator=gen).to(torch.int16).view(torch.bfloat16)
    yield "x_all_sharded", every.reshape(1, 1, SIDE, SIDE), gs, ttnn.bfloat16, "height"
    # bfloat8_b: the composite path
    xb = (torch.rand((1, 1, 512, 512), generator=gen) * 12 - 6)
    xb[..., ::3] = 0.0
    gb = torch.randn((1, 1, 512, 512), generator=gen)
    yield "bfp8_512", xb.to(torch.bfloat16), gb.to(torch.bfloat16), ttnn.bfloat8_b, None


device = ttnn.open_device(device_id=0)
try:
    for name, x, grad, dtype, shard in stimuli():
        mc = ttnn.DRAM_MEMORY_CONFIG
        if shard:
            mc = ttnn.create_sharded_memory_config(tuple(x.shape), ttnn.CoreGrid(y=2, x=4), ttnn.ShardStrategy.HEIGHT,
                                                   ttnn.ShardOrientation.ROW_MAJOR)
        tx = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
        tg = ttnn.from_torch(grad, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
        res = ttnn.to_torch(ttnn.hardsigmoid_bw(tg, tx)[0])
        bits = res.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF if res.dtype == torch.bfloat16 else \
            res.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        torch.save({"dtype_in": str(dtype), "dtype_out": str(res.dtype), "bits": bits.flatten()}, out_dir / f"{name}.pt")
        vals = res.float().flatten()
        print(f"{name}: out {res.dtype} {tuple(res.shape)} zero={int((vals == 0).sum())} nonzero_finite="
              f"{int(((vals != 0) & torch.isfinite(vals)).sum())} inf={int(torch.isinf(vals).sum())} "
              f"nan={int(torch.isnan(vals).sum())}", flush=True)
        for t in (tx, tg):
            t.deallocate()
finally:
    ttnn.close_device(device)
