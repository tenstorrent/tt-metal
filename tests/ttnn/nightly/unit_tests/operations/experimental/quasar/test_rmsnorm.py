# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0


import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

QUASAR_ONLY = "Quasar-native kernels (DFB implicit sync, multi-hart DM / compute-unit threading)"


# bf16 output against an fp32 reference: one bf16 ulp of the largest outputs (|out| < 8) is 0.03. With 16-bit DST
# the x * rstd intermediate is also bf16 and gets scaled by gamma, so those cases get a wider absolute band.
BF16_ATOL = 0.03
BF16_DEST_ATOL = 0.05


def _check(ref, out, atol=BF16_ATOL):
    assert_with_pcc(ref, out, 0.999)
    # PCC is blind to a uniform scale (e.g. a wrong 1 / W), so also bound the error.
    torch.testing.assert_close(out, ref, rtol=0.02, atol=atol)


def _run_rms_norm(device, x, affine, compute_kernel_config=None, eps=1e-5):
    W = x.shape[-1]
    gamma = torch.randn((1, 1, 1, W), dtype=torch.bfloat16) if affine in ("gamma", "gamma_beta") else None
    beta = torch.randn((1, 1, 1, W), dtype=torch.bfloat16) if affine in ("beta", "gamma_beta") else None

    xf = x.float()
    ref = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if gamma is not None:
        ref = ref * gamma.float().reshape(W)
    if beta is not None:
        ref = ref + beta.float().reshape(W)

    tx = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
    tg = ttnn.from_torch(gamma, layout=ttnn.TILE_LAYOUT, device=device) if gamma is not None else None
    tb = ttnn.from_torch(beta, layout=ttnn.TILE_LAYOUT, device=device) if beta is not None else None

    out = ttnn.experimental.quasar.rms_norm(
        tx, epsilon=eps, weight=tg, bias=tb, compute_kernel_config=compute_kernel_config
    )
    return ref, ttnn.to_torch(out).float()


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 32, 64),  # Wt=2: fused kernel
        (1, 1, 32, 256),  # Wt=8: a row split across the 4 compute units
        (1, 1, 96, 1024),  # 3 rows, split
        (2, 3, 64, 2048),  # many rows, split, 16 tiles per compute unit
        (1, 1, 256, 512),  # more rows than clusters need one each: several rows per compute unit
        (1, 1, 32, 100),  # ragged W: the last tile's padding must not enter the sum of squares
        (1, 1, 32, 96),  # Wt=3 (odd tile count)
        (1, 1, 32, 192),  # Wt=6: not a multiple of 4, fused
        (1, 1, 32, 160),  # Wt=5 (prime): the tightest ring
        (1, 1, 40, 64),  # ragged H: the padded rows are normalised and discarded
        (100,),  # rank 1: implicit tile-height dim ([100] pads to [32, 128])
    ],
)
# "beta" (a bias and no weight) is the one call whose kernels apply the bias on their own, not after a gamma multiply.
@pytest.mark.parametrize("affine", ["none", "gamma", "beta", "gamma_beta"])
def test_quasar_rms_norm(device, shape, affine):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    _check(*_run_rms_norm(device, x, affine))


# Five tile rows per core: the rows of a node do not divide evenly over its compute units.
@pytest.mark.parametrize("affine", ["none", "gamma_beta"])
@pytest.mark.parametrize("fp32_dest_acc_en", [True, False])
def test_quasar_rms_norm_multiple_rounds(device, affine, fp32_dest_acc_en):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=fp32_dest_acc_en
    )
    x = torch.randn((1, 1, 32 * 5 * grid.x * grid.y, 96), dtype=torch.bfloat16)
    _check(
        *_run_rms_norm(device, x, affine, compute_kernel_config=cfg),
        atol=BF16_ATOL if fp32_dest_acc_en else BF16_DEST_ATOL,
    )


# Inputs away from zero: RMS norm must NOT cancel the offset (a layer norm would), so a kernel that subtracted the
# mean fails here.
@pytest.mark.parametrize("shape", [(1, 1, 32, 100), (1, 1, 40, 64), (1, 1, 64, 256)])
@pytest.mark.parametrize("affine", ["none", "gamma_beta"])
def test_quasar_rms_norm_offset_input(device, shape, affine):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    x = (torch.randn(shape) * 0.5 + 5).to(torch.bfloat16)
    _check(*_run_rms_norm(device, x, affine))


# A large epsilon: it is added to the mean of squares, inside the rsqrt.
@pytest.mark.parametrize("shape", [(1, 1, 32, 96), (1, 1, 32, 256)])
def test_quasar_rms_norm_epsilon(device, shape):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    _check(*_run_rms_norm(device, x, "gamma_beta", eps=0.5))


# fp32_dest_acc_en=False: bf16 statistics rings and 16-bit DST; a row is not split across the compute units.
@pytest.mark.parametrize("shape", [(1, 1, 32, 256), (1, 1, 32, 96), (1, 1, 32, 100)])
@pytest.mark.parametrize("affine", ["none", "gamma_beta"])
def test_quasar_rms_norm_bf16_dest(device, shape, affine):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False
    )
    x = torch.randn(shape, dtype=torch.bfloat16)
    _check(*_run_rms_norm(device, x, affine, compute_kernel_config=cfg), atol=BF16_DEST_ATOL)


def test_quasar_rms_norm_program_cache_reuse(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    for _ in range(2):
        x = torch.randn((1, 1, 64, 256), dtype=torch.bfloat16)
        _check(*_run_rms_norm(device, x, "gamma_beta"))


# rms_norm and layer_norm share a program factory: the same call shape must not reuse the other's program.
def test_quasar_rms_norm_and_layer_norm_do_not_share_a_program(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    x = (torch.randn((1, 1, 32, 256)) * 0.5 + 3).to(torch.bfloat16)
    tx = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
    ln = ttnn.to_torch(ttnn.experimental.quasar.layer_norm(tx, epsilon=1e-5)).float()
    rms = ttnn.to_torch(ttnn.experimental.quasar.rms_norm(tx, epsilon=1e-5)).float()
    xf = x.float()
    _check(torch.nn.functional.layer_norm(xf, (256,), eps=1e-5), ln)
    _check(xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5), rms)


# ---- contract rejections (host-side validation, run on every arch) ----


def test_quasar_rms_norm_rejects_empty_input(device, expect_error):
    x = ttnn.from_torch(torch.zeros((1, 1, 32, 0), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    # The validator is shared with layer_norm: the message names the op that was called.
    with expect_error(RuntimeError, "Quasar rms_norm does not support empty tensors"):
        ttnn.experimental.quasar.rms_norm(x)


# Wider than the fused kernel's row-sized rings allow even with one compute unit per node (672 tiles with
# gamma and beta): rejected. The per-stage kernel that would take such a row has no rms_norm form.
def test_quasar_rms_norm_rejects_row_too_wide(device, expect_error):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    x = torch.zeros((1, 1, 32, 21504), dtype=torch.bfloat16)
    with expect_error(RuntimeError, "Quasar rms_norm: a row of 672 tiles is too wide"):
        _run_rms_norm(device, x, "gamma_beta")


def test_quasar_rms_norm_rejects_residual(device, expect_error):
    x = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "does not support residual_input_tensor"):
        ttnn.experimental.quasar.rms_norm(x, residual_input_tensor=x)


def test_quasar_rms_norm_rejects_fp32_input(device, expect_error):
    x = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "input must be BFLOAT16"):
        ttnn.experimental.quasar.rms_norm(x)


def test_quasar_rms_norm_rejects_narrow_affine(device, expect_error):
    # Both pad to 128 columns, but gamma covers only 97 of the 100 valid input columns.
    x = ttnn.from_torch(torch.randn((1, 1, 32, 100), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    g = ttnn.from_torch(torch.randn((1, 1, 1, 97), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "must cover the input logical width"):
        ttnn.experimental.quasar.rms_norm(x, weight=g)


def test_quasar_rms_norm_rejects_bad_thread_plan(device, expect_error, monkeypatch):
    monkeypatch.setenv("TTNN_QSR_RMSNORM_THREADS", "2,4,3")
    x = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "must be a multiple of writer threads"):
        ttnn.experimental.quasar.rms_norm(x)


@pytest.mark.parametrize("plan", ["1,4,1", "2,4,4", "1,1,1"])
def test_quasar_rms_norm_thread_plan_override(device, monkeypatch, plan):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    monkeypatch.setenv("TTNN_QSR_RMSNORM_THREADS", plan)
    torch.manual_seed(0)
    x = torch.randn((1, 1, 96, 256), dtype=torch.bfloat16)
    _check(*_run_rms_norm(device, x, "none"))
