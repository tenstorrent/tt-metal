# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Numerically stable variance at large mean, on every path.

Input N(mean, 1); the reference is GroupNorm in fp64 of the quantized input itself, so input quantization is not part
of the op's error. On each path the relative RMS error must stay within a fixed ceiling: 1.02x the error of the
Welford reference implementation on the same input (2% slack: on the bf16 output-rounding floor two correct
implementations differ by rounding noise). On the C % 32 != 0 path, which the Welford reference did not support, the
bar is stability itself: the error at mean m stays within 1.5x the op's own error at mean 0 on the same shape and seed.

fp32 at mean >= 10 is a known gap: x reaches the FPU tf32-truncated, so the shift-corrected moments carry a
2^-12 * |mean| product bias and the normalize a ulp(|mean|) floor. Those cases are strict xfails.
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


def _rel_rms(actual, expected):
    d = actual.double() - expected.double()
    return (d.pow(2).mean().sqrt() / expected.double().std()).item()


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
# The Welford error itself grows with the mean on hw_non_aligned and at mean 10, so those ceilings are loose.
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
]
# fmt: on

_FP32_GAP = pytest.mark.xfail(
    strict=True,
    reason="fp32 x is tf32-truncated on srcA (moments product bias 2^-12*|mean|, ulp(|mean|) floor)",
)


def _cases():
    for name, shape, G, placement, welford in PATHS:
        for i, mean in enumerate(MEANS):
            per_mean = {arch: errs[i] for arch, errs in welford.items()} if isinstance(welford, dict) else welford[i]
            marks = [_FP32_GAP] if name.startswith("fp32") and mean >= 10 else []
            yield pytest.param(shape, G, placement, per_mean, mean, id=f"{name}-mean{mean:g}", marks=marks)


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
    ceiling = SLACK * welford
    C = shape[-1]
    torch.manual_seed(1)
    gamma = torch.randn(C).to(torch.bfloat16)
    beta = torch.randn(C).to(torch.bfloat16)
    dtype = placement.get("dtype", BF16)
    torch.manual_seed(0)
    x = _quantize(torch.randn(shape) + mean, dtype)
    x_in = x if dtype in (F32, B8) else x.to(torch.bfloat16)
    expected = _reference(x, G, gamma, beta)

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
    assert err <= ceiling, f"rel RMS {err:.5f} > ceiling {ceiling:.5f} ({SLACK} x Welford {welford:.5f})"


# C % 32 != 0 exercises the COL_MASK lane select after the shift correction.
@pytest.mark.parametrize("mean", [10.0, 100.0, 1000.0], ids=lambda m: f"mean{m:g}")
def test_large_mean_c_non_aligned_flat(device, mean):
    shape, G = (1, 1, 512, 200), 8  # C % 32 = 8, 25 channels per group
    C = shape[-1]
    torch.manual_seed(1)
    gamma = torch.randn(C).to(torch.bfloat16)
    beta = torch.randn(C).to(torch.bfloat16)
    errs = {}
    for m in (0.0, mean):
        torch.manual_seed(0)
        x = (torch.randn(shape) + m).to(torch.bfloat16)
        out = _run(device, x, G, gamma, beta, dtype=BF16, layout=TILE, mem=DRAM, grid=None, inplace=False)
        errs[m] = _rel_rms(out, _reference(x, G, gamma, beta))
    print(f"\nc_non_aligned 512x200 G8: rel RMS mean 0 {errs[0.0]:.5f}, mean {mean:g} {errs[mean]:.5f}")
    assert errs[mean] <= 1.5 * errs[0.0], f"mean {mean:g}: {errs[mean]:.5f} > 1.5 x mean-0 {errs[0.0]:.5f}"
