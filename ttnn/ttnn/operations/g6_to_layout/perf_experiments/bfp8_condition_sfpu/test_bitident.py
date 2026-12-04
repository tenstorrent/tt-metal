# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""bfp8_condition_sfpu: bit identity of a candidate kernel folder against the op's CURRENT kernels.

Both run in one process on the same input tensor: the op's own program descriptor, KERNEL_DIR switched
between the op's kernels/ and the candidate folder (env G6_CAND_KERNELS, default ./kernels next to this
file), the op's program cache cleared between them. Outputs compared as the float32 bit patterns of
ttnn.to_torch (NaN payloads and -0 included).

    scripts/run_safe_pytest.sh --run-all <this file>
"""

import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

import ttnn.operations.g6_to_layout  # noqa: F401

PD = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor"]
OP = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
HERE = Path(__file__).resolve().parent
BASE_KERNELS = Path(PD.__file__).resolve().parent / "kernels"
CAND_KERNELS = Path(os.environ.get("G6_CAND_KERNELS", HERE / "kernels"))
CAND_DEFINES = [
    tuple(d.split("=", 1)) if "=" in d else (d, "1")
    for d in filter(None, os.environ.get("G6_CAND_DEFINES", "").split(";"))
]
_BASE_DEFINES = PD._kernel_defines


def _run(device, x, kernel_dir, defines):
    PD.KERNEL_DIR = kernel_dir
    PD._kernel_defines = lambda: _BASE_DEFINES() + defines
    OP._PROGRAM_CACHE.clear()
    try:
        inp = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        if not defines and kernel_dir == BASE_KERNELS:
            plan = ttnn.operations.g6_to_layout.select_plan(inp, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
            print(
                f"PLAN shape={tuple(x.shape)} regime={plan['regime']} cores={plan['num_cores']} "
                f"block={plan['block_rows_tiles']}x{plan['block_cols_tiles']}"
            )
        out = ttnn.operations.g6_to_layout.g6_to_layout(inp, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
        res = ttnn.to_torch(out).float()
        ttnn.deallocate(out)
        ttnn.deallocate(inp)
        return res
    finally:
        PD.KERNEL_DIR = BASE_KERNELS
        PD._kernel_defines = _BASE_DEFINES
        OP._PROGRAM_CACHE.clear()


def _gen(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def _bits(t):
    return t.contiguous().view(torch.int16)


def _from_bits(b, shape):
    return b.to(torch.int16).reshape(shape).view(torch.bfloat16)


def _group_scales(shape, seed, scale_seed):
    base = torch.randn(shape, generator=_gen(seed))
    k = torch.randint(-8, 9, (*shape[:-1], -(-shape[-1] // 16)), generator=_gen(scale_seed))
    scale = torch.pow(2.0, k).repeat_interleave(16, dim=-1)[..., : shape[-1]]
    return (base * scale).to(torch.bfloat16)


def _all_ones_heavy(shape, seed):
    """group_scales with ~1/3 of the datums forced to an all-ones mantissa (sign/exponent kept)."""
    x = _group_scales(shape, seed, seed + 1)
    b = _bits(x).clone().to(torch.int32) & 0xFFFF
    sel = torch.rand(shape, generator=_gen(seed + 2)) < 0.33
    b = torch.where(sel, b | 0x7F, b)
    return _from_bits(b, shape)


SPECIALS = [
    0x0000,
    0x8000,
    0x0001,
    0x8001,
    0x007F,
    0x807F,
    0x007E,
    0x00FF,
    0x7F80,
    0xFF80,
    0x7FC1,
    0x7FFF,
    0xFFFF,
    0x7FFE,
    0x7F7F,
    0xFF7F,
    0x3FFF,
    0xBFFF,
    0x3F80,
    0x017F,
]


def _specials(shape, seed):
    x = _all_ones_heavy(shape, seed)
    b = _bits(x).clone().to(torch.int32) & 0xFFFF
    n = b.numel()
    g = _gen(seed + 7)
    pos = torch.randint(0, n, (max(1, n // 20),), generator=g)
    tab = torch.tensor(SPECIALS, dtype=torch.int32)
    flat = b.reshape(-1)
    flat[pos] = tab[torch.randint(0, len(SPECIALS), (pos.numel(),), generator=g)]
    return _from_bits(flat, shape)


def _all_patterns_groups(shape_w):
    """Every bf16 pattern as a whole 16-datum group of copies (each pattern is its group's max)."""
    p = torch.arange(65536, dtype=torch.int32).repeat_interleave(16)
    n = p.numel()
    return _from_bits(p, (1, 1, n // shape_w, shape_w))


def _all_patterns_perm(shape, seed):
    n = 1
    for d in shape:
        n *= d
    reps = -(-n // 65536)
    p = torch.arange(65536, dtype=torch.int32).repeat(reps)[torch.randperm(65536 * reps, generator=_gen(seed))][:n]
    return _from_bits(p, shape)


CASES = {
    # focus and production R6 cells
    "q3": lambda: _group_scales((1, 1, 32, 256), 460, 461),
    "c16": lambda: torch.randn((1, 1, 1, 256), generator=_gen(16)).to(torch.bfloat16),
    "q3_heavy": lambda: _all_ones_heavy((1, 1, 32, 256), 5),
    "c16_heavy": lambda: _all_ones_heavy((1, 1, 1, 256), 6),
    "q3_specials": lambda: _specials((1, 1, 32, 256), 7),
    # every bf16 pattern as group max: 1024 tiles (fast tilize, 4-tile chunks)
    "allpat_groups": lambda: _all_patterns_groups(1024),
    # every pattern in random group company, block_cols 1 and >1
    "allpat_perm_w2048": lambda: _all_patterns_perm((1, 1, 32, 2048), 11),
    "allpat_perm_w32": lambda: _all_patterns_perm((1, 1, 2048, 32), 12),
    # W % 16 != 0 (group tail zeroing), partial tile-rows, several images
    "w200_h32": lambda: _specials((1, 1, 32, 200), 21),
    "w40_h64": lambda: _specials((1, 1, 64, 40), 22),
    "w24_h1": lambda: _specials((1, 1, 1, 24), 23),
    "w8_h5": lambda: _specials((1, 1, 5, 8), 24),
    "img3_h40_w40": lambda: _specials((1, 3, 40, 40), 25),
    "img6_h40_w48": lambda: _specials((2, 3, 40, 48), 26),
    "h17_w100": lambda: _specials((1, 1, 17, 100), 27),
    **{
        f"h{h}_w64": (lambda h=h: _all_ones_heavy((1, 1, h, 64), 100 + h))
        for h in (2, 3, 4, 6, 7, 9, 12, 15, 16, 18, 23, 31, 63)
    },
    # several tile-rows / blocks per core (block_cols 1), multi-row blocks
    "w32_h32768": lambda: _specials((1, 1, 32768, 32), 31),
    "w32_h133120": lambda: _all_ones_heavy((1, 1, 133120, 32), 32),
    # multi-column blocks, chunks 2 / 3 / 4+2 (fast tilize decomposition)
    "w64_h4160": lambda: _specials((1, 1, 4160, 64), 41),
    "w96_h4160": lambda: _specials((1, 1, 4160, 96), 42),
    "w192_h2080": lambda: _specials((1, 1, 2080, 192), 43),
    "w1000_h64": lambda: _specials((1, 1, 64, 1000), 44),
    "w8192_h1": lambda: _specials((1, 1, 1, 8192), 45),
    "w4096_h33": lambda: _specials((1, 1, 33, 4096), 46),
    # fast path with partial tile-rows (chunks 2+3, 4+4+2) and W % 16 != 0
    "w16384_h7": lambda: _specials((1, 1, 7, 16384), 47),
    "w8192_h40": lambda: _specials((1, 1, 40, 8192), 48),
    "w32768_h20": lambda: _specials((1, 1, 20, 32768), 49),
    "w4008_h100": lambda: _specials((1, 1, 100, 4008), 50),
    "w2056_h3": lambda: _specials((1, 1, 3, 2056 * 4), 51),
    # every pattern as group max on the standard (block_cols 1) path
    "allpat_groups_w32": lambda: _all_patterns_groups(32),
}


@pytest.mark.parametrize("case", list(CASES))
def test_bitident(device, case):
    x = CASES[case]()
    base = _run(device, x, BASE_KERNELS, [])
    cand = _run(device, x, CAND_KERNELS, CAND_DEFINES)
    bb, cb = base.view(torch.int32), cand.view(torch.int32)
    diff = bb != cb
    nd = int(diff.sum())
    if nd:
        idx = diff.reshape(-1).nonzero()[:8].reshape(-1)
        xs = _bits(x).reshape(-1).to(torch.int32) & 0xFFFF
        detail = ", ".join(
            f"@{int(i)} in=0x{int(xs[i]):04x} base=0x{int(bb.reshape(-1)[i]) & 0xFFFFFFFF:08x} "
            f"cand=0x{int(cb.reshape(-1)[i]) & 0xFFFFFFFF:08x}"
            for i in idx
        )
        print(f"BITIDENT {case} shape={tuple(x.shape)} MISMATCH {nd}/{bb.numel()}: {detail}")
    else:
        print(f"BITIDENT {case} shape={tuple(x.shape)} OK {bb.numel()} values")
    assert nd == 0
