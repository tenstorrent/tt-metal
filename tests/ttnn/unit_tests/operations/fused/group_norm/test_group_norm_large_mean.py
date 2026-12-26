# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Numerically stable variance at large mean, on every path.

Input N(mean, 1); the reference is GroupNorm in fp64 of the quantized input itself, so input quantization is not part
of the op's error. On bf16 and bfloat8_b outputs the relative RMS error must stay within FLOOR_FACTOR x the output's
own rounding floor (the error of the fp64 reference rounded to the output dtype), at every mean: a stable variance
costs nothing at large mean. That bar is also capped at 1.02x the error of the Welford implementation this op
replaced, so it is never looser than that one was.

fp32 output has no usable rounding floor (the FPU reads fp32 as tf32), so its bar stays 1.02x Welford, at every mean:
the op shifts a Float32 x by its pilot in fp32 on the SFPU before x reaches the FPU, so neither the moments nor the
centred normalize carry a term in |mean|.
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import EPS, block_shard_memory_config

pytestmark = pytest.mark.use_module_device

BF16, F32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
SLACK = 1.02
MEANS = [0.0, 10.0, 100.0, 1000.0]
# Error / rounding floor measured on Blackhole: bf16 1.06x to 1.52x (worst: sharded RM in place at mean 1000, and the
# C % 32 != 0 path at mean 0), bfloat8_b ~1.1x. The factors keep >= 30% headroom over the worst case.
FLOOR_FACTOR = {BF16: 2.0, B8: 1.4}


def _rel_rms(actual, expected):
    d = actual.double() - expected.double()
    return (d.pow(2).mean().sqrt() / expected.double().std()).item()


def _floor(expected, dtype):
    """Rel-RMS of the fp64 reference rounded to the output dtype: what a correctly rounded result would score."""
    return _rel_rms(_quantize(expected, dtype), expected)


def _reference(x, G, gamma, beta):
    out = torch.nn.functional.group_norm(
        x.double().squeeze(1).permute(0, 2, 1), G, weight=gamma.double(), bias=beta.double(), eps=EPS
    )
    return out.permute(0, 2, 1).unsqueeze(1)


def _quantize(x, dtype):
    if dtype == F32:
        return x.float()
    if dtype == B8:
        return ttnn.to_torch(ttnn.from_torch(x.float(), dtype=B8, layout=TILE)).float()
    return x.to(torch.bfloat16).float()


def _run(device, x, G, gamma, beta, *, dtype, layout, mem, grid, inplace, check_regime=None, regime=()):
    C = x.shape[-1]
    tg = ttnn.from_torch(gamma.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    tb = ttnn.from_torch(beta.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    if grid is not None:
        mem = block_shard_memory_config(tuple(x.shape), grid, layout=layout, dtype=dtype, device=device)
    x_tt = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=mem)
    if check_regime is not None:
        check_regime(regime, x_tt, G, weight=tg, bias=tb, epsilon=EPS, inplace=inplace)
    out = ttnn.group_norm(x_tt, G, weight=tg, bias=tb, epsilon=EPS, inplace=inplace)
    return ttnn.to_torch(out).float()


# Relative RMS error of ttnn.group_norm(use_welford=True) (the Welford implementation this op replaced) on exactly
# these inputs, per mean in MEANS, measured on Blackhole and on Wormhole: identical on both except dram_streaming,
# whose shape differs per architecture. Sharded paths ran Welford on the same placement where it had one, the rest on
# DRAM TILE; for bf8b it got the bf8b-quantized values in bf16 and its output was rounded to bf8b.
# Welford's own error grows with the mean on hw_non_aligned (to 0.90 at mean 1000) and peaks at mean 10 on the
# interleaved / ragged paths; there the output-rounding bar decides.
_BH, _WH = ttnn.device.Arch.BLACKHOLE, ttnn.device.Arch.WORMHOLE_B0

# id, shape, G, placement, Welford rel-RMS per mean (or per arch)
# fmt: off
PATHS = [
    ("sharded_rm_inplace_4096x640_8x8", (1, 1, 4096, 640), 32, dict(layout=RM, grid=(8, 8), inplace=True),
     (0.00332, 0.00383, 0.00409, 0.00380)),
    ("dram_tile_512x768", (1, 1, 512, 768), 32, dict(), (0.00351, 0.02599, 0.00787, 0.00680)),
    ("sharded_tile_16384x512_8x8", (1, 1, 16384, 512), 32, dict(grid=(8, 8)), (0.00248, 0.00285, 0.00358, 0.00267)),
    ("ragged_sharded_tile_1024x1280_8x7", (1, 1, 1024, 1280), 32, dict(grid=(8, 7)),
     (0.00366, 0.01882, 0.00431, 0.00434)),
    ("ragged_sharded_rm_4096x640_6x8", (1, 1, 4096, 640), 32, dict(layout=RM, grid=(6, 8)),
     (0.00328, 0.01544, 0.00410, 0.00400)),
    ("l1_interleaved_512x768", (1, 1, 512, 768), 32, dict(mem=L1), (0.00351, 0.02599, 0.00787, 0.00680)),
    # No resident tail: every chunk streamed in pass 1 and re-read in pass 2; the test asserts the planned regime.
    ("dram_streaming_2x4096x1760", (2, 1, 4096, 1760), 2, dict(regime={"stream"}),
     {_BH: (0.00220, 0.00226, 0.00381, 0.00267), _WH: (0.00217, 0.00223, 0.00377, 0.00270)}),
    ("hw_non_aligned_200x1024", (1, 1, 200, 1024), 32, dict(), (0.00555, 0.06667, 0.32971, 0.90156)),
    ("bf8b_dram_512x768", (1, 1, 512, 768), 32, dict(dtype=B8), (0.00890, 0.02724, 0.01140, 0.01095)),
    ("fp32_dram_512x768", (1, 1, 512, 768), 32, dict(dtype=F32), (0.00138, 0.00138, 0.00138, 0.00138)),
    # ROW_MAJOR Float32 is tilized on device (lossless: UnpackToDestFp32); Welford's bar is the TILE case's.
    ("fp32_dram_rm_512x768", (1, 1, 512, 768), 32, dict(dtype=F32, layout=RM), (0.00138, 0.00138, 0.00138, 0.00138)),
    # Sharded Float32 (the interleaved SFPU shift on the shard); Welford's bar is the DRAM TILE case's.
    ("fp32_sharded_tile_512x1280_8x8", (1, 1, 512, 1280), 32, dict(dtype=F32, grid=(8, 8)),
     (0.00138, 0.00138, 0.00138, 0.00138)),
    ("fp32_sharded_rm_inplace_2x1024x512_8x8", (2, 1, 1024, 512), 32,
     dict(dtype=F32, layout=RM, grid=(8, 8), inplace=True), (0.00138, 0.00138, 0.00138, 0.00138)),
]
# fmt: on


def _cases():
    for name, shape, G, placement, welford in PATHS:
        for i, mean in enumerate(MEANS):
            per_mean = {arch: errs[i] for arch, errs in welford.items()} if isinstance(welford, dict) else welford[i]
            yield pytest.param(shape, G, placement, per_mean, mean, id=f"{name}-mean{mean:g}")


# Wormhole's 8x8 grid leaves no stream plan for 1760 channels at G=2; 3328 channels streams there.
WH_SHAPES = {((2, 1, 4096, 1760), 2): ((2, 1, 4096, 3328), 2)}


@pytest.mark.parametrize("shape, G, placement, welford, mean", list(_cases()))
def test_large_mean_rel_rms_ceiling(device, assert_regime, shape, G, placement, welford, mean):
    arch = device.arch()
    if arch == _WH:
        shape, G = WH_SHAPES.get((shape, G), (shape, G))
    if isinstance(welford, dict):
        if arch not in welford:
            pytest.skip(f"no Welford reference error measured on {arch}")
        welford = welford[arch]
    C = shape[-1]
    torch.manual_seed(1)
    gamma = torch.randn(C).to(torch.bfloat16)
    beta = torch.randn(C).to(torch.bfloat16)
    dtype = placement.get("dtype", BF16)
    torch.manual_seed(0)
    x = _quantize(torch.randn(shape) + mean, dtype)
    x_in = x if dtype in (F32, B8) else x.to(torch.bfloat16)
    expected = _reference(x, G, gamma, beta)
    ceiling = SLACK * welford
    if dtype in FLOOR_FACTOR:
        ceiling = min(ceiling, FLOOR_FACTOR[dtype] * _floor(expected, dtype))

    out = _run(
        device,
        x_in,
        G,
        gamma,
        beta,
        dtype=dtype,
        layout=placement.get("layout", TILE),
        mem=placement.get("mem", DRAM),
        grid=placement.get("grid"),
        inplace=placement.get("inplace", False),
        check_regime=assert_regime if "regime" in placement else None,
        regime=placement.get("regime", ()),
    )
    err = _rel_rms(out, expected)
    print(f"\nmean={mean:g}: rel RMS {err:.5f}, ceiling {ceiling:.5f}")
    assert err <= ceiling, f"rel RMS {err:.5f} > ceiling {ceiling:.5f} (Welford {welford:.5f})"


# C % 32 != 0 exercises the COL_MASK lane select after the shift correction. Welford did not support this path, so
# the bar is the output-rounding one alone.
@pytest.mark.parametrize("mean", MEANS, ids=lambda m: f"mean{m:g}")
def test_large_mean_c_non_aligned_flat(device, mean):
    shape, G = (1, 1, 512, 200), 8  # C % 32 = 8, 25 channels per group
    C = shape[-1]
    torch.manual_seed(1)
    gamma = torch.randn(C).to(torch.bfloat16)
    beta = torch.randn(C).to(torch.bfloat16)
    torch.manual_seed(0)
    x = (torch.randn(shape) + mean).to(torch.bfloat16)
    expected = _reference(x, G, gamma, beta)
    out = _run(device, x, G, gamma, beta, dtype=BF16, layout=TILE, mem=DRAM, grid=None, inplace=False)
    err = _rel_rms(out, expected)
    ceiling = FLOOR_FACTOR[BF16] * _floor(expected, BF16)
    print(f"\nc_non_aligned 512x200 G8 mean={mean:g}: rel RMS {err:.5f}, ceiling {ceiling:.5f}")
    assert err <= ceiling, f"rel RMS {err:.5f} > ceiling {ceiling:.5f}"
