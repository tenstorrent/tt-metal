# ttnn.elu_bw (alpha = 1.0, the only alpha that reaches elu_bw_tile) and ttnn.celu_bw (alpha = 1.0, same kernel) over
# exhaustive bfloat16 stimuli; saves each output's raw bits for a main-vs-branch diff.
#   bits_elubw.py <out_dir> [quick]   (#72130; the port agent's bits_elu_bw.py)
# Every bf16 word as x against a set of grads, and every bf16 word as grad against a set of x, in DRAM interleaved and
# height-sharded L1. bfloat8_b and alpha = 2.0 run the composite (they never reach elu_bw_tile) and are kept as a check
# that the routing is unchanged.
import os
import sys
from pathlib import Path

import torch
import ttnn

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
QUICK = len(sys.argv) > 2 and sys.argv[2] == "quick"
# BITS_SAVE_INPUTS=1 also saves each run's x and grad words (three times the size), for checking a model offline.
SAVE_INPUTS = os.environ.get("BITS_SAVE_INPUTS") == "1"
gen = torch.Generator().manual_seed(1234)

N = 1 << 16
SHAPE = (1, 1, 256, 256)
ALL_WORDS = torch.arange(0, N, dtype=torch.int32).to(torch.int16)

# Grad words for the every-x runs: +-1, 0.5, 3, +-0, +-inf, NaNs of either sign and with payloads, the smallest normals,
# denormals, the largest finite values.
GRAD_WORDS = {
    "one": 0x3F80, "minus_one": 0xBF80, "half": 0x3F00, "three": 0x4040,
    "zero": 0x0000, "minus_zero": 0x8000, "inf": 0x7F80, "minus_inf": 0xFF80,
    "nan": 0x7FC0, "minus_nan": 0xFFC0, "nan_payload": 0x7F81, "minus_nan_payload": 0xFFFF,
    "min_normal": 0x0080, "minus_min_normal": 0x8080, "denormal": 0x0001, "minus_denormal": 0x807F,
    "max": 0x7F7F, "minus_max": 0xFF7F,
}
# x words for the every-grad runs: +-0, +-1, the piecewise boundaries of the kernel (the exp clamp at x * log2(e) = -191,
# x = -132.39, and the scaled path below x * log2(e) = -100, x = -69.31), +-inf, NaNs, denormals.
X_WORDS = {
    "zero": 0x0000, "minus_zero": 0x8000, "one": 0x3F80, "minus_one": 0xBF80, "minus_half": 0xBF00,
    "minus_two": 0xC000, "minus_ten": 0xC120, "minus_69": 0xC28A, "minus_69_5": 0xC28B, "minus_87": 0xC2AE,
    "minus_126": 0xC2FC, "minus_131": 0xC303, "minus_132": 0xC304, "minus_133": 0xC305,
    "minus_max": 0xFF7F, "inf": 0x7F80, "minus_inf": 0xFF80, "nan": 0x7FC0, "minus_nan": 0xFFC0,
    "denormal": 0x0001, "minus_denormal": 0x807F,
}
if QUICK:
    GRAD_WORDS = {k: GRAD_WORDS[k] for k in ("one", "nan", "minus_zero")}
    X_WORDS = {k: X_WORDS[k] for k in ("minus_one", "minus_133")}


def full(word):
    return torch.full(SHAPE, word, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)


def random_bf16(kind):
    if kind == "randn":
        return torch.randn(SHAPE, generator=gen).to(torch.bfloat16)
    return torch.randint(0, N, SHAPE, generator=gen, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)


def stimuli():
    x_all = ALL_WORDS.view(torch.bfloat16).reshape(SHAPE)
    grads = {name: full(w) for name, w in GRAD_WORDS.items()}
    grads["randn"] = random_bf16("randn")
    if not QUICK:
        grads["words"] = random_bf16("words")
    for name, g in grads.items():
        yield f"xall_g_{name}", x_all, g
    xs = {name: full(w) for name, w in X_WORDS.items()}
    xs["randn_neg"] = -random_bf16("randn").abs()
    if not QUICK:
        xs["words"] = random_bf16("words")
    g_all = ALL_WORDS.view(torch.bfloat16).reshape(SHAPE)
    for name, x in xs.items():
        yield f"gall_x_{name}", x, g_all


def words(t):
    return (t.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF).flatten()


def save(name, res, x=None, g=None, dtype_in="bfloat16"):
    record = {"dtype_in": dtype_in, "dtype_out": str(res.dtype), "bits": words(res)}
    if x is not None and SAVE_INPUTS:
        record.update(x=words(x), g=words(g))
    torch.save(record, out_dir / f"{name}.pt")
    print(f"{name}: {res.dtype} {tuple(res.shape)} nan={int(torch.isnan(res.float()).sum())}", flush=True)


device = ttnn.open_device(device_id=0)
try:
    sharded = ttnn.create_sharded_memory_config(
        SHAPE, ttnn.CoreGrid(y=2, x=4), ttnn.ShardStrategy.HEIGHT, ttnn.ShardOrientation.ROW_MAJOR
    )
    for name, x, g in stimuli():
        for place, mc in (("dram", ttnn.DRAM_MEMORY_CONFIG), ("l1sh", sharded)):
            if QUICK and place == "l1sh":
                continue
            tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
            tg = ttnn.from_torch(g, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
            save(f"{name}_{place}", ttnn.to_torch(ttnn.elu_bw(tg, tx, alpha=1.0)[0]), x, g)
    # celu_bw at alpha = 1.0 runs the same kernel; every x against random grads.
    x_all = ALL_WORDS.view(torch.bfloat16).reshape(SHAPE)
    g = random_bf16("randn")
    tx = ttnn.from_torch(x_all, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tg = ttnn.from_torch(g, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    save("celu_xall_randn_dram", ttnn.to_torch(ttnn.celu_bw(tg, tx, alpha=1.0)[0]), x_all, g)
    if not QUICK:
        # The composite paths (no elu_bw_tile): bfloat8_b operands, and alpha = 2.0.
        save("elu_alpha2_xall_randn_dram", ttnn.to_torch(ttnn.elu_bw(tg, tx, alpha=2.0)[0]))
        xb = ttnn.from_torch(-random_bf16("randn").abs(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
        gb = ttnn.from_torch(random_bf16("randn"), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
        save("elu_bfp8_dram", ttnn.to_torch(ttnn.elu_bw(gb, xb, alpha=1.0)[0]).to(torch.bfloat16), dtype_in="bfloat8_b")
finally:
    ttnn.close_device(device)
