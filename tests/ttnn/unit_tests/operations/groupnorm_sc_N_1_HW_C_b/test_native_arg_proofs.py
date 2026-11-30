# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Evidence that native ttnn.group_norm arguments the generated op does not take carry no information it needs.
Each test runs native ttnn.group_norm and groupnorm_sc_N_1_HW_C_b on the same inputs.

  * input_mask: native gets the mask models build (ttnn.dram_group_norm_params_from_torch); the generated op derives
    group membership from num_groups alone. Results must agree, and with HW % 32 != 0 whatever the pad rows hold must
    not change the generated op's output.
  * dtype: native refuses any output dtype other than the input's, so the argument can only restate the input dtype;
    the generated op returns the input dtype.
  * output_layout: native defaults it to the input layout (and requires TILE for an interleaved input); the generated
    op returns the input layout.
  * use_welford: on large-mean input the generated op's error against an fp64 reference is no worse than native's
    Welford path.
"""

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_pcc

from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

BF16, F32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
EPS = 1e-5


def _affine(C):
    torch.manual_seed(1)
    return torch.randn(C).to(torch.bfloat16), torch.randn(C).to(torch.bfloat16)


def _reference(x, num_groups, gamma, beta, *, dtype=torch.float32):
    """GroupNorm of an (N, 1, HW, C) tensor computed in `dtype`."""
    N, _, HW, C = x.shape
    out = torch.nn.functional.group_norm(
        x.to(dtype).squeeze(1).permute(0, 2, 1),
        num_groups,
        weight=gamma.to(dtype),
        bias=beta.to(dtype),
        eps=EPS,
    )
    return out.permute(0, 2, 1).unsqueeze(1)


def _native(device, x, num_groups, gamma, beta, *, use_welford=False):
    """Native DRAM group_norm the way models call it: tile-padded with zeros, packed gamma / beta and input_mask."""
    N, _, HW, C = x.shape
    grid = ttnn.determine_expected_group_norm_dram_grid_size(
        device=device, num_channels=C, num_groups=num_groups, input_nhw=N * HW, num_batches=N
    )
    [tt_g, tt_b], mask = ttnn.dram_group_norm_params_from_torch(
        [gamma, beta], C, num_groups, device, core_grid=grid, return_mask=True
    )
    x_rm = ttnn.from_torch(x, dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    x_tile = ttnn.tilize_with_zero_padding(x_rm, use_multicore=True)
    out = ttnn.group_norm(
        x_tile,
        num_groups=num_groups,
        epsilon=EPS,
        input_mask=mask,
        weight=tt_g,
        bias=tt_b,
        memory_config=DRAM,
        inplace=False,
        use_welford=use_welford,
    )
    return ttnn.to_torch(out).float()


def _generated(device, tt_x, num_groups, gamma, beta):
    C = gamma.numel()
    tt_g = ttnn.from_torch(gamma.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    tt_b = ttnn.from_torch(beta.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    return groupnorm_sc_N_1_HW_C_b(tt_x, num_groups, gamma=tt_g, beta=tt_b, eps=EPS)


def _tile_input_with_pad(device, x, pad_fill):
    """TILE tensor of logical shape x.shape whose pad rows (HW up to a multiple of 32) hold pad_fill."""
    N, _, HW, C = x.shape
    Hp = -(-HW // 32) * 32
    xp = torch.full((N, 1, Hp, C), pad_fill, dtype=x.dtype)
    xp[:, :, :HW, :] = x
    tt_x = ttnn.from_torch(xp, dtype=BF16, layout=TILE, device=device, memory_config=DRAM)
    tt_x = ttnn.reshape(tt_x, [N, 1, HW, C], [N, 1, Hp, C])
    assert tuple(tt_x.shape) == (N, 1, HW, C)
    return tt_x


def _rel_rms(actual, expected):
    d = actual.double() - expected.double()
    return (d.pow(2).mean().sqrt() / expected.double().std()).item()


# Group widths below, at and above a tile, and N > 1; shapes the native DRAM tests also run.
@pytest.mark.parametrize(
    "shape, num_groups",
    [
        pytest.param((1, 1, 512, 768), 32, id="cg24"),
        pytest.param((2, 1, 512, 768), 32, id="n2_cg24"),
        pytest.param((1, 1, 64, 480), 8, id="cg60"),
        pytest.param((1, 1, 256, 1024), 32, id="cg32"),
    ],
)
def test_input_mask_groups_from_num_groups(device, shape, num_groups):
    torch.manual_seed(0)
    x = torch.randn(shape).to(torch.bfloat16)
    gamma, beta = _affine(shape[-1])

    native = _native(device, x, num_groups, gamma, beta)
    tt_x = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=device, memory_config=DRAM)
    generated = ttnn.to_torch(_generated(device, tt_x, num_groups, gamma, beta)).float()

    # A wrong group map moves whole groups' statistics: PCC drops far below this.
    _, pcc = comp_pcc(native, generated)
    assert pcc >= 0.9995, f"generated vs native (with input_mask) PCC {pcc}"


@pytest.mark.parametrize(
    "shape, num_groups",
    [
        pytest.param((1, 1, 200, 1024), 32, id="hw200"),
        pytest.param((2, 1, 80, 1024), 32, id="n2_hw80"),
    ],
)
def test_input_mask_pad_rows_ignored(device, shape, num_groups):
    torch.manual_seed(0)
    x = torch.randn(shape).to(torch.bfloat16)
    gamma, beta = _affine(shape[-1])

    # Paired by position, not keyed by fill: a dict keyed by float("nan") cannot be looked up with another NaN object
    # (NaN != NaN), which raised KeyError on every arch.
    fills = (0.0, 1.0e4, float("nan"))
    outs = [
        ttnn.to_torch(_generated(device, _tile_input_with_pad(device, x, fill), num_groups, gamma, beta))
        for fill in fills
    ]
    for fill, out in zip(fills[1:], outs[1:]):
        assert torch.equal(outs[0], out), f"pad rows holding {fill} changed the output"

    native = _native(device, x, num_groups, gamma, beta)
    _, pcc = comp_pcc(native, outs[0].float())
    assert pcc >= 0.9995, f"generated vs native (zero pad + input_mask) PCC {pcc}"


@pytest.mark.parametrize("dtype", [BF16, F32, B8], ids=["bf16", "fp32", "bf8b"])
def test_output_dtype_is_input_dtype(device, dtype):
    torch.manual_seed(0)
    shape, num_groups = (1, 1, 64, 256), 8
    tt_x = ttnn.from_torch(torch.randn(shape), dtype=dtype, layout=TILE, device=device, memory_config=DRAM)
    out = groupnorm_sc_N_1_HW_C_b(tt_x, num_groups)
    assert out.dtype == dtype


def test_native_dtype_must_equal_input_dtype(device, expect_error):
    torch.manual_seed(0)
    shape, num_groups = (1, 1, 64, 256), 8
    gamma, beta = _affine(shape[-1])
    N, _, HW, C = shape
    grid = ttnn.determine_expected_group_norm_dram_grid_size(
        device=device, num_channels=C, num_groups=num_groups, input_nhw=N * HW, num_batches=N
    )
    [tt_g, tt_b], mask = ttnn.dram_group_norm_params_from_torch(
        [gamma, beta], C, num_groups, device, core_grid=grid, return_mask=True
    )
    tt_x = ttnn.from_torch(torch.randn(shape), dtype=BF16, layout=TILE, device=device, memory_config=DRAM)
    with expect_error(RuntimeError, "output dtype must match input dtype"):
        ttnn.group_norm(
            tt_x,
            num_groups=num_groups,
            input_mask=mask,
            weight=tt_g,
            bias=tt_b,
            memory_config=DRAM,
            inplace=False,
            dtype=F32,
        )


def test_output_layout_dram(device):
    """Interleaved: native accepts only TILE in and out; the generated op returns TILE for a TILE input."""
    torch.manual_seed(0)
    shape, num_groups = (1, 1, 256, 512), 32
    x = torch.randn(shape).to(torch.bfloat16)
    gamma, beta = _affine(shape[-1])
    tt_x = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=device, memory_config=DRAM)
    out = _generated(device, tt_x, num_groups, gamma, beta)
    assert out.layout == TILE


@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
def test_output_layout_sharded(device, layout):
    """Block sharded: native's output_layout defaults to the input layout; the generated op keeps it."""
    torch.manual_seed(0)
    shape, num_groups, grid = (1, 1, 256, 640), 32, (4, 4)
    x = torch.randn(shape).to(torch.bfloat16)
    gamma, beta = _affine(shape[-1])
    mem = block_shard_memory_config(shape, grid, layout=layout, dtype=BF16, device=device)
    tt_x = ttnn.from_torch(x, dtype=BF16, layout=layout, device=device, memory_config=mem)
    out = _generated(device, tt_x, num_groups, gamma, beta)
    assert out.layout == layout


@pytest.mark.parametrize("mean", [10.0, 100.0], ids=["mean10", "mean100"])
def test_large_mean_vs_native_welford(device, mean):
    torch.manual_seed(0)
    shape, num_groups = (1, 1, 512, 768), 32
    x = (torch.randn(shape) + mean).to(torch.bfloat16)
    gamma, beta = _affine(shape[-1])
    # Reference from the bf16 input itself, so input quantization is not part of either op's error.
    expected = _reference(x, num_groups, gamma, beta, dtype=torch.float64)

    native = _native(device, x, num_groups, gamma, beta, use_welford=True)
    tt_x = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=device, memory_config=DRAM)
    generated = ttnn.to_torch(_generated(device, tt_x, num_groups, gamma, beta))

    err_native = _rel_rms(native, expected)
    err_generated = _rel_rms(generated, expected)
    print(f"\nmean={mean}: rel RMS generated={err_generated:.5f} native welford={err_native:.5f}")
    # 2% slack: when both ops sit on the bf16 output-rounding floor their errors differ by rounding noise alone.
    assert err_generated <= err_native * 1.02, f"generated {err_generated:.5f} > native welford {err_native:.5f}"
