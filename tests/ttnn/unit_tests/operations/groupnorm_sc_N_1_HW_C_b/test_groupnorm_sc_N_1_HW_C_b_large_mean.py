# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 13: numerically stable variance at large mean, on every path.

Input N(mean, 1); the reference is GroupNorm in fp64 of the quantized input itself, so input quantization is in
neither op's error. The bar on every path is native ttnn.group_norm(use_welford=True): the generated op's relative
RMS error must be <= 1.02x native's (2% slack: on the bf16 output-rounding floor the two differ by rounding noise).
Native runs on the same placement where it has one (block-sharded RM in place, block-sharded TILE), else on DRAM
TILE. Native rejects bfloat8_b: it gets the bf16 of the bf8b-quantized values and its output is rounded to bf8b.
Native rejects C % 32 != 0 as well, so that path is held to its own mean-0 error instead (flatness across means).

fp32 at mean >= 10 is a known gap (Refinement 13b): x reaches the FPU tf32-truncated, so the shift-corrected moments
carry a 2^-12 * |mean| product bias and the normalize a ulp(|mean|) floor. Those cases are strict xfails.
"""

import pytest
import torch
import ttnn

from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

BF16, F32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
EPS = 1e-5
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


def _to_torch(t):
    return t if isinstance(t, torch.Tensor) else ttnn.to_torch(t)


def _native_dram(device, x, G, gamma, beta, dtype=BF16):
    N, _, HW, C = x.shape
    grid = ttnn.determine_expected_group_norm_dram_grid_size(
        device=device, num_channels=C, num_groups=G, input_nhw=N * HW, num_batches=N
    )
    [tg, tb], mask = ttnn.dram_group_norm_params_from_torch(
        [gamma, beta], C, G, device, core_grid=grid, return_mask=True
    )
    x_rm = ttnn.from_torch(x, dtype=dtype, layout=RM, device=device, memory_config=DRAM)
    x_tile = ttnn.tilize_with_zero_padding(x_rm, use_multicore=True)
    out = ttnn.group_norm(
        x_tile,
        num_groups=G,
        epsilon=EPS,
        input_mask=mask,
        weight=tg,
        bias=tb,
        memory_config=DRAM,
        inplace=False,
        use_welford=True,
    )
    return ttnn.to_torch(out).float()


def _native_sharded(device, x, G, gamma, beta, grid_xy, layout, inplace):
    """Native's block-sharded form (its grid is (y = channel split, x = row split), COL_MAJOR)."""
    N, _, HW, C = x.shape
    gx, gy = grid_xy
    grid = ttnn.CoreGrid(y=gy, x=gx)
    mask = ttnn.from_torch(
        _to_torch(ttnn.create_group_norm_input_mask(C, G, grid.y)),
        dtype=B8,
        layout=TILE,
        device=device,
        memory_config=DRAM,
    )
    tg = ttnn.from_torch(
        _to_torch(ttnn.create_group_norm_weight_bias_rm(gamma, C, grid.y)),
        dtype=BF16,
        layout=RM,
        device=device,
        memory_config=DRAM,
    )
    tb = ttnn.from_torch(
        _to_torch(ttnn.create_group_norm_weight_bias_rm(beta, C, grid.y)),
        dtype=BF16,
        layout=RM,
        device=device,
        memory_config=DRAM,
    )
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    spec = ttnn.ShardSpec(cores, [N * HW // grid.x, C // grid.y], ttnn.ShardOrientation.COL_MAJOR)
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)
    x_tt = ttnn.to_memory_config(ttnn.from_torch(x, dtype=BF16, layout=layout, device=device, memory_config=DRAM), mem)
    out = ttnn.group_norm(
        x_tt,
        num_groups=G,
        epsilon=EPS,
        input_mask=mask,
        weight=tg,
        bias=tb,
        memory_config=mem,
        core_grid=grid,
        inplace=inplace,
        use_welford=True,
    )
    return ttnn.to_torch(out).float()


def _bf8b_round(y):
    return ttnn.to_torch(ttnn.from_torch(y.float(), dtype=B8, layout=TILE)).float()


def _quantize(x, dtype):
    if dtype == F32:
        return x.float()
    if dtype == B8:
        return ttnn.to_torch(ttnn.from_torch(x.float(), dtype=B8, layout=TILE)).float()
    return x.to(torch.bfloat16).float()


def _generated(device, x, G, gamma, beta, *, dtype, layout, mem, grid, in_place, check_regime=None, regime=()):
    C = x.shape[-1]
    tg = ttnn.from_torch(gamma.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    tb = ttnn.from_torch(beta.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    if grid is not None:
        mem = block_shard_memory_config(tuple(x.shape), grid, layout=layout, dtype=dtype, device=device)
    x_tt = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=mem)
    if check_regime is not None:
        check_regime(regime, x_tt, G, gamma=tg, beta=tb, eps=EPS, in_place=in_place)
    out = groupnorm_sc_N_1_HW_C_b(x_tt, G, gamma=tg, beta=tb, eps=EPS, in_place=in_place)
    return ttnn.to_torch(out).float()


# id, shape, G, generated-op placement, native comparison
PATHS = [
    (
        "sharded_rm_inplace_4096x640_8x8",
        (1, 1, 4096, 640),
        32,
        dict(layout=RM, grid=(8, 8), in_place=True),
        lambda dev, x, g, b: _native_sharded(dev, x, 32, g, b, (8, 8), RM, True),
    ),
    (
        "dram_tile_512x768",
        (1, 1, 512, 768),
        32,
        dict(),
        lambda dev, x, g, b: _native_dram(dev, x, 32, g, b),
    ),
    (
        "sharded_tile_16384x512_8x8",
        (1, 1, 16384, 512),
        32,
        dict(grid=(8, 8)),
        lambda dev, x, g, b: _native_sharded(dev, x, 32, g, b, (8, 8), TILE, False),
    ),
    (
        "ragged_sharded_tile_1024x1280_8x7",
        (1, 1, 1024, 1280),
        32,
        dict(grid=(8, 7)),
        lambda dev, x, g, b: _native_dram(dev, x, 32, g, b),
    ),
    (
        "ragged_sharded_rm_4096x640_6x8",
        (1, 1, 4096, 640),
        32,
        dict(layout=RM, grid=(6, 8)),
        lambda dev, x, g, b: _native_dram(dev, x, 32, g, b),
    ),
    (
        "l1_interleaved_512x768",
        (1, 1, 512, 768),
        32,
        dict(mem=L1),
        lambda dev, x, g, b: _native_dram(dev, x, 32, g, b),
    ),
    (
        # No resident tail: every chunk streamed in pass 1 and re-read in pass 2. Sized for the default plan on a
        # 110-core Blackhole grid; the test asserts the planned regime.
        "dram_streaming_2x4096x1760",
        (2, 1, 4096, 1760),
        2,
        dict(regime={"stream"}),
        lambda dev, x, g, b: _native_dram(dev, x, 2, g, b),
    ),
    (
        "hw_non_aligned_200x1024",
        (1, 1, 200, 1024),
        32,
        dict(),
        lambda dev, x, g, b: _native_dram(dev, x, 32, g, b),
    ),
    (
        "bf8b_dram_512x768",
        (1, 1, 512, 768),
        32,
        dict(dtype=B8),
        lambda dev, x, g, b: _bf8b_round(_native_dram(dev, x, 32, g, b)),
    ),
    (
        "fp32_dram_512x768",
        (1, 1, 512, 768),
        32,
        dict(dtype=F32),
        lambda dev, x, g, b: _native_dram(dev, x, 32, g, b, F32),
    ),
]

_FP32_GAP = pytest.mark.xfail(
    strict=True,
    reason="Refinement 13b: fp32 x is tf32-truncated on srcA (moments product bias 2^-12*|mean|, ulp(|mean|) floor)",
)


def _cases():
    for name, shape, G, placement, native in PATHS:
        for mean in MEANS:
            marks = [_FP32_GAP] if name.startswith("fp32") and mean >= 10 else []
            yield pytest.param(shape, G, placement, native, mean, id=f"{name}-mean{mean:g}", marks=marks)


# Wormhole's 8x8 grid leaves no stream plan for 1760 channels at G=2; 3328 channels streams there, and the
# DRAM native reference accepts that shape on Wormhole.
WH_SHAPES = {((2, 1, 4096, 1760), 2): ((2, 1, 4096, 3328), 2)}

@pytest.mark.parametrize("shape, G, placement, native, mean", list(_cases()))
def test_large_mean_vs_native_welford(device, assert_regime, shape, G, placement, native, mean):
    if device.arch() == ttnn.device.Arch.WORMHOLE_B0:
        shape, G = WH_SHAPES.get((shape, G), (shape, G))
    C = shape[-1]
    torch.manual_seed(1)
    gamma = torch.randn(C).to(torch.bfloat16)
    beta = torch.randn(C).to(torch.bfloat16)
    dtype = placement.get("dtype", BF16)
    torch.manual_seed(0)
    x = _quantize(torch.randn(shape) + mean, dtype)
    x_in = x if dtype in (F32, B8) else x.to(torch.bfloat16)
    expected = _reference(x, G, gamma, beta)

    generated = _generated(
        device,
        x_in,
        G,
        gamma,
        beta,
        dtype=dtype,
        layout=placement.get("layout", TILE),
        mem=placement.get("mem", DRAM),
        grid=placement.get("grid"),
        in_place=placement.get("in_place", False),
        check_regime=assert_regime if "regime" in placement else None,
        regime=placement.get("regime", ()),
    )
    err_generated = _rel_rms(generated, expected)
    err_native = _rel_rms(native(device, x if dtype == F32 else x.to(torch.bfloat16), gamma, beta), expected)
    print(f"\nmean={mean:g}: rel RMS generated={err_generated:.5f} native welford={err_native:.5f}")
    assert (
        err_generated <= err_native * SLACK
    ), f"generated {err_generated:.5f} > {SLACK} x native welford {err_native:.5f}"


# C % 32 != 0 (the COL_MASK lane select after the shift correction): native rejects it (an assertion), so the bar is
# stability itself: the error at mean m stays within 1.5x the op's own error at mean 0 on the same shape and seed.
# Before Refinement 13 it grew ~3.4x per mean step (16x by mean 100).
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
        out = _generated(device, x, G, gamma, beta, dtype=BF16, layout=TILE, mem=DRAM, grid=None, in_place=False)
        errs[m] = _rel_rms(out, _reference(x, G, gamma, beta))
    print(f"\nc_non_aligned 512x200 G8: rel RMS mean 0 {errs[0.0]:.5f}, mean {mean:g} {errs[mean]:.5f}")
    assert errs[mean] <= 1.5 * errs[0.0], f"mean {mean:g}: {errs[mean]:.5f} > 1.5 x mean-0 {errs[0.0]:.5f}"
