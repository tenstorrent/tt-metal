# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

QUASAR_ONLY = "Quasar-native kernels (DFB implicit sync, multi-hart DM / NEO threading)"


def _run_softmax(device, shape, numeric_stable):
    x = torch.randn(shape, dtype=torch.bfloat16)
    if not numeric_stable:
        x = x.clamp(-4, 4)  # keep exp(x) in range without the max subtraction
    ref = torch.softmax(x.float(), dim=-1)

    tx = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.experimental.quasar.softmax(tx, dim=-1, numeric_stable=numeric_stable)
    out = ttnn.to_torch(out).float()
    assert_with_pcc(ref, out, 0.999)
    # PCC is blind to a uniform scale (e.g. a wrong row-sum), so also bound the error.
    torch.testing.assert_close(out, ref, rtol=0.02, atol=0.002)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 32, 64),  # Wt=2: one block
        (1, 1, 32, 256),  # Wt=8: several blocks, partial sums
        (1, 1, 96, 1024),  # 3 rows: uneven across 4 NEOs
        (2, 3, 64, 2048),  # many rows, Wt=64
        (1, 1, 32, 96),  # Wt=3: batch 3, block 2 + 1
        (1, 1, 32, 160),  # Wt=5 (prime): batch 1, window 2, block 1 -- the tightest ring
        (1, 1, 40, 64),  # ragged H: the padded rows are normalised and discarded
        (64,),  # rank 1: implicit tile-height dim ([64] pads to [32, 64])
    ],
)
@pytest.mark.parametrize("numeric_stable", [True, False])
def test_quasar_softmax(device, shape, numeric_stable):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    _run_softmax(device, shape, numeric_stable)


def _compute_config(device, approx=False, fp32_dest_acc_en=True):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=False,
    )


def _max_error_fp32(device, x, numeric_stable=True, compute_kernel_config=None):
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.experimental.quasar.softmax(
        tx, dim=-1, numeric_stable=numeric_stable, compute_kernel_config=compute_kernel_config
    )
    return (ttnn.to_torch(out).double() - torch.softmax(x.double(), dim=-1)).abs().max().item()


# FP32 input runs on the SFPU in an FP32 Dest, so softmax(x + shift) keeps FP32 accuracy for any shift; through the
# FPU's TF32 source registers the error grows with the shift (about 4e-2 at 4096).
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 32, 64),  # Wt=2: one block
        (1, 1, 32, 96),  # Wt=3: block 2 + 1
        (1, 1, 32, 160),  # Wt=5: block 1, running row sum over five blocks
        (1, 1, 64, 1024),
        (2, 3, 64, 256),
    ],
)
@pytest.mark.parametrize("numeric_stable, shift", [(True, 0.0), (True, 4096.0), (False, 0.0)])
def test_quasar_softmax_fp32(device, shape, numeric_stable, shift):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    assert _max_error_fp32(device, torch.randn(shape) + shift, numeric_stable) < 1e-6


# Logits near 2**17 one 1/32 step apart: TF32 keeps 10 mantissa bits there and rounds the steps away.
def test_quasar_softmax_fp32_large_logits(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    r = torch.arange(32).reshape(32, 1)
    c = torch.arange(32).reshape(1, 32)
    x = (131072.0 + ((r % 4) + c) / 32.0).reshape(1, 1, 32, 32)
    assert _max_error_fp32(device, x) < 1e-6


# Approximate exp sets the error floor, which stays flat across the shift.
@pytest.mark.parametrize("shift", [0.0, 4096.0])
def test_quasar_softmax_fp32_approx(device, shift):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    x = torch.randn((1, 1, 64, 1024)) + shift
    assert _max_error_fp32(device, x, compute_kernel_config=_compute_config(device, approx=True)) < 5e-3


# Second round per core: with the default 4 NEOs, five tile rows per core leave the second round partially
# occupied (3 of 4 NEOs recompute NEO 0's row), which exercises the lock-step duplicate path and the reuse
# of the per-NEO stat rings / scaler tile across rounds.
@pytest.mark.parametrize("numeric_stable", [True, False])
def test_quasar_softmax_multiple_rounds(device, numeric_stable):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    _run_softmax(device, (1, 1, 32 * 5 * grid.x * grid.y, 96), numeric_stable)


def test_quasar_softmax_fp32_multiple_rounds(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    assert _max_error_fp32(device, torch.randn((1, 1, 32 * 5 * grid.x * grid.y, 96)) + 4096.0) < 1e-6


def test_quasar_softmax_program_cache_reuse(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    for _ in range(2):
        _run_softmax(device, (1, 1, 64, 256), numeric_stable=True)


# ---- contract rejections (host-side validation, run on every arch) ----


def test_quasar_softmax_rejects_empty_input(device, expect_error):
    x = ttnn.from_torch(torch.zeros((1, 1, 32, 0), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "does not support empty tensors"):
        ttnn.experimental.quasar.softmax(x, dim=-1)


def test_quasar_softmax_rejects_unaligned_width(device, expect_error):
    x = ttnn.from_torch(torch.randn((1, 1, 32, 100), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "must be a multiple of 32 with no padded columns"):
        ttnn.experimental.quasar.softmax(x, dim=-1)


def test_quasar_softmax_rejects_non_last_dim(device, expect_error):
    x = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "only implements the last dimension"):
        ttnn.experimental.quasar.softmax(x, dim=2)


def test_quasar_softmax_rejects_fp32_input_without_fp32_dest(device, expect_error):
    x = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "FLOAT32 input requires fp32_dest_acc_en"):
        ttnn.experimental.quasar.softmax(
            x, dim=-1, compute_kernel_config=_compute_config(device, fp32_dest_acc_en=False)
        )


def test_quasar_softmax_rejects_row_major_input(device, expect_error):
    x = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "must have TILE layout"):
        ttnn.experimental.quasar.softmax(x, dim=-1)


@pytest.mark.parametrize(
    "plan, message",
    [
        ("3,4,2", "must be a multiple of reader threads"),
        ("2,4,3", "must be a multiple of writer threads"),
        ("4,8,2", "exceed the 4 NEOs"),
        ("4,4,4", "exceed the 6 free DM harts"),
        ("-1,4,2", 'must be "R,C,W"'),
        ("4,4,2x", 'must be "R,C,W"'),
    ],
)
def test_quasar_softmax_rejects_bad_thread_plan(device, expect_error, monkeypatch, plan, message):
    monkeypatch.setenv("TTNN_QSR_SOFTMAX_THREADS", plan)
    x = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, message):
        ttnn.experimental.quasar.softmax(x, dim=-1)


@pytest.mark.parametrize("plan", ["1,4,1", "2,4,4", "1,1,1"])
def test_quasar_softmax_thread_plan_override(device, monkeypatch, plan):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    monkeypatch.setenv("TTNN_QSR_SOFTMAX_THREADS", plan)
    torch.manual_seed(0)
    _run_softmax(device, (1, 1, 96, 256), numeric_stable=True)
