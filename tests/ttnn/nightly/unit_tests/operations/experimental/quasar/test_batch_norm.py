# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

QUASAR_ONLY = "Quasar-native kernels (DFB implicit sync, multi-hart DM / NEO threading)"


def _run_batch_norm(device, shape, affine, eps=1e-5, compute_kernel_config=None, atol=0.02):
    N, C, H, W = shape
    x = torch.randn(shape, dtype=torch.bfloat16)
    mean = torch.randn((1, C, 1, 1), dtype=torch.bfloat16)
    var = torch.rand((1, C, 1, 1), dtype=torch.bfloat16) + 0.5
    weight = torch.randn((1, C, 1, 1), dtype=torch.bfloat16) if affine != "none" else None
    bias = torch.randn((1, C, 1, 1), dtype=torch.bfloat16) if affine == "weight_bias" else None

    ref = torch.nn.functional.batch_norm(
        x.float(),
        mean.float().reshape(C),
        var.float().reshape(C),
        weight=weight.float().reshape(C) if weight is not None else None,
        bias=bias.float().reshape(C) if bias is not None else None,
        training=False,
        eps=eps,
    )

    to_dev = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device) if t is not None else None
    out = ttnn.experimental.quasar.batch_norm(
        to_dev(x),
        running_mean=to_dev(mean),
        running_var=to_dev(var),
        eps=eps,
        weight=to_dev(weight),
        bias=to_dev(bias),
        compute_kernel_config=compute_kernel_config,
    )
    out = ttnn.to_torch(out).float()
    assert_with_pcc(ref, out, 0.999)
    # PCC is blind to a uniform scale (e.g. a wrong eps fold), so also bound the error.
    torch.testing.assert_close(out, ref, rtol=0.02, atol=atol)


# The op deals tiles, not planes: every node gets a multiple of its compute units, each unit a run of
# consecutive tiles, and the tiles left over go to one more node with a single unit. The thread plan of a node
# follows from the planes it holds (see the factory's work split), so the shapes below reach one, two and four
# units per node on the full grid.
@pytest.mark.parametrize(
    "shape",
    [
        (1, 4, 32, 64),  # 4 planes of 2 tiles: a tile per node
        (2, 3, 64, 128),  # N > 1, 6 planes of 8 tiles
        (1, 2, 32, 32),  # 2 planes of 1 tile
        (1, 1, 96, 96),  # 1 plane of 9 tiles
    ],
)
@pytest.mark.parametrize("affine", ["none", "weight", "weight_bias"])
def test_quasar_batch_norm(device, shape, affine):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    _run_batch_norm(device, shape, affine)


@pytest.mark.parametrize(
    "shape, affine",
    [
        ((1, 1, 256, 256), "weight_bias"),  # one large plane: its tiles spread over the nodes, one fold each
        ((1, 1, 256, 256), "none"),
        ((1, 3, 160, 160), "weight"),  # 75 tiles: nodes of 2 and of 3 tiles, runs that cross a plane
        ((1, 301, 32, 32), "weight_bias"),  # many 1-tile planes: 4 units per node, a fold per tile, 1 tile left over
        ((1, 301, 32, 32), "none"),
        ((2, 67, 32, 64), "weight_bias"),  # N > 1: channels repeat, 268 tiles in planes of 2
        ((2, 67, 32, 64), "weight"),
        ((1, 70, 64, 64), "weight_bias"),  # planes of 4 on nodes of 8 - 10 tiles: 2 units, runs that cross a plane
        ((1, 40, 96, 96), "none"),  # planes of 9 on nodes of 11 - 12 tiles: 1 unit, a fold mid-run
        ((1, 150, 96, 96), "weight"),  # planes of 9, 4 units per node whose runs cross planes, 2 tiles left over
        ((1, 71, 96, 160), "weight_bias"),  # planes of 15: 2 units per node, 1 tile left over
    ],
)
def test_quasar_batch_norm_work_split(device, shape, affine):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    _run_batch_norm(device, shape, affine)


# Several folds per compute unit on any grid: five planes per node, so the per-plane parameter fetch, the reuse
# of the scale / shift rings and the eps tile retention across folds are all exercised (each plane has its own
# channel statistics).
# Both DEST widths. With fp32_dest_acc_en=False the intermediates stay bf16 (16-bit DEST, bf16 rings); the
# shape gives every compute unit full blocks, a window that wraps and several folds, on one unit per node.
@pytest.mark.parametrize("fp32_dest_acc_en", [True, False])
@pytest.mark.parametrize("affine", ["none", "weight_bias"])
def test_quasar_batch_norm_dest_width(device, monkeypatch, affine, fp32_dest_acc_en):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    monkeypatch.setenv("TTNN_QSR_BATCH_NORM_THREADS", "1,1,1")
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32_dest_acc_en
    )
    # 16-bit DEST rounds the intermediates to bf16 before the scale, so its absolute band is wider.
    _run_batch_norm(
        device,
        (1, 2 * grid.x * grid.y, 96, 160),
        affine,
        compute_kernel_config=config,
        atol=0.02 if fp32_dest_acc_en else 0.05,
    )


@pytest.mark.parametrize("affine", ["none", "weight_bias"])
def test_quasar_batch_norm_multiple_rounds(device, affine):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    _run_batch_norm(device, (1, 5 * grid.x * grid.y, 32, 64), affine)


# ---- contract rejections (host-side validation, run on every arch) ----


def test_quasar_batch_norm_rejects_empty_input(device, expect_error):
    to_dev = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device)
    x = to_dev(torch.zeros((0, 2, 32, 32), dtype=torch.bfloat16))
    mean = to_dev(torch.zeros((1, 2, 1, 1), dtype=torch.bfloat16))
    var = to_dev(torch.ones((1, 2, 1, 1), dtype=torch.bfloat16))
    with expect_error(RuntimeError, "does not support empty tensors"):
        ttnn.experimental.quasar.batch_norm(x, running_mean=mean, running_var=var)


def _bn_operands(device, C=2, param_hw=(1, 1), dtype=torch.bfloat16):
    to_dev = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device)
    x = to_dev(torch.randn((1, C, 32, 32), dtype=dtype))
    mean = to_dev(torch.randn((1, C, *param_hw), dtype=dtype))
    var = to_dev(torch.rand((1, C, *param_hw), dtype=dtype) + 0.5)
    return x, mean, var


def test_quasar_batch_norm_rejects_training(device, expect_error):
    x, mean, var = _bn_operands(device)
    with expect_error(RuntimeError, "only implements inference"):
        ttnn.experimental.quasar.batch_norm(x, running_mean=mean, running_var=var, training=True)


def test_quasar_batch_norm_requires_running_stats(device, expect_error):
    x, mean, _ = _bn_operands(device)
    with expect_error(RuntimeError, "requires running_mean and running_var"):
        ttnn.experimental.quasar.batch_norm(x, running_mean=mean)


def test_quasar_batch_norm_rejects_non_scalar_params(device, expect_error):
    x, mean, var = _bn_operands(device, param_hw=(2, 1))
    with expect_error(RuntimeError, r"must be \[1, C, 1, 1\]"):
        ttnn.experimental.quasar.batch_norm(x, running_mean=mean, running_var=var)


def test_quasar_batch_norm_rejects_channel_mismatch(device, expect_error):
    x, _, _ = _bn_operands(device, C=2)
    _, mean, var = _bn_operands(device, C=3)
    with expect_error(RuntimeError, "must match the input's channel count"):
        ttnn.experimental.quasar.batch_norm(x, running_mean=mean, running_var=var)


def test_quasar_batch_norm_rejects_fp32_input(device, expect_error):
    x, mean, var = _bn_operands(device, dtype=torch.float32)
    with expect_error(RuntimeError, "input must be BFLOAT16"):
        ttnn.experimental.quasar.batch_norm(x, running_mean=mean, running_var=var)


def test_quasar_batch_norm_rejects_bad_thread_plan(device, expect_error, monkeypatch):
    monkeypatch.setenv("TTNN_QSR_BATCH_NORM_THREADS", "3,4,2")
    x, mean, var = _bn_operands(device)
    with expect_error(RuntimeError, "must be a multiple of reader threads"):
        ttnn.experimental.quasar.batch_norm(x, running_mean=mean, running_var=var)


# An explicit plan replaces the one the op picks. 48 tiles of planes of 8: a hart that feeds several units
# (R < C) makes them fold together; 1-tile planes with 4 units leave tiles over for the single-unit node.
@pytest.mark.parametrize("plan", ["1,4,1", "2,4,4", "1,1,1", "4,4,2", "2,2,2"])
@pytest.mark.parametrize("shape", [(2, 3, 64, 128), (1, 150, 32, 32), (2, 7, 96, 96)])
def test_quasar_batch_norm_thread_plan_override(device, monkeypatch, plan, shape):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    monkeypatch.setenv("TTNN_QSR_BATCH_NORM_THREADS", plan)
    torch.manual_seed(0)
    _run_batch_norm(device, shape, "weight_bias")
