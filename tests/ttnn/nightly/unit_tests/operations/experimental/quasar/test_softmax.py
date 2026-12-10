# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

QUASAR_ONLY = "Quasar-native kernels (DFB implicit sync, multi-hart DM / NEO threading)"


def _assert_rows_sum_to_one(out, tol):
    # Catches padded columns leaking into the row-sum, which the elementwise bounds can miss when only one or a
    # few columns are padded (one leaked column moves a W=31 row-sum by ~2%, a W=100 row-sum by ~0.7%).
    err = (out.sum(dim=-1) - 1).abs().max().item()
    assert err <= tol, f"row-sum off by {err} (tolerance {tol})"


def _run_softmax(
    device, shape, numeric_stable, offset=0.0, compute_kernel_config=None, rtol=0.02, atol=0.002, sum_tol=None
):
    x = torch.randn(shape, dtype=torch.bfloat16) + offset
    if not numeric_stable:
        x = x.clamp(-4, 4)  # keep exp(x) in range without the max subtraction
    ref = torch.softmax(x.float(), dim=-1)

    tx = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.experimental.quasar.softmax(
        tx, dim=-1, numeric_stable=numeric_stable, compute_kernel_config=compute_kernel_config
    )
    out = ttnn.to_torch(out).float()
    assert_with_pcc(ref, out, 0.999)
    # PCC is blind to a uniform scale (e.g. a wrong row-sum), so also bound the error.
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)
    if sum_tol is None:
        # Default config (fp32 statistics): measured row-sum error <= 0.003 up to W=256, ~0.007 at W=2048.
        sum_tol = 0.005 if shape[-1] <= 256 else 0.012
    _assert_rows_sum_to_one(out, sum_tol)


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
        # Last dim not tile-aligned: the padded columns of the last tile are masked to -inf.
        (1, 1, 32, 4),  # Wt=1, 28 padded columns
        (1, 1, 32, 31),  # Wt=1, 1 padded column
        (1, 30, 8, 16),  # VAD deformable-attention weights: ragged H and W
        (1, 1, 64, 40),  # Wt=2: padded tile streamed first, then tile 0
        (1, 1, 32, 100),  # Wt=4: one block of 2 or 4 tiles starting from the masked tile
        (1, 1, 32, 200),  # Wt=7 (prime): block 1
        (40,),  # rank 1, unaligned
    ],
)
@pytest.mark.parametrize("numeric_stable", [True, False])
def test_quasar_softmax(device, shape, numeric_stable):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    _run_softmax(device, shape, numeric_stable)


# Non-default compute configs. fp32 accumulation off / approx exp on (the VAD model's config) takes the hardware
# exp path, which must turn the -inf padding into 0. bf16 statistics need a looser bound.
@pytest.mark.parametrize("fp32_dest_acc_en, math_approx_mode", [(False, True), (False, False), (True, True)])
@pytest.mark.parametrize("width", [4, 100])
@pytest.mark.parametrize("numeric_stable", [True, False])
def test_quasar_softmax_unaligned_compute_config(device, width, fp32_dest_acc_en, math_approx_mode, numeric_stable):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=math_approx_mode,
        fp32_dest_acc_en=fp32_dest_acc_en,
    )
    # bf16 statistics: measured row-sum error ~0.01, so the row-sum check still catches a leak at W=4 (0.25).
    _run_softmax(
        device, (1, 1, 32, width), numeric_stable, compute_kernel_config=cfg, rtol=0.05, atol=0.01, sum_tol=0.02
    )


# MX input with padded columns: the masked tile is packed back as bf16. The output is MX too, so compare
# against the exact answer rounded to the same MX format.
@pytest.mark.parametrize("width", [4, 100])
def test_quasar_softmax_unaligned_mx_input(device, width):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    x = torch.randn((1, 1, 64, width), dtype=torch.bfloat16)
    tx = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.mxfp8_e4m3)
    ref = torch.softmax(ttnn.to_torch(tx).float(), dim=-1)
    ref_mx = ttnn.to_torch(ttnn.from_torch(ref, layout=ttnn.TILE_LAYOUT, dtype=ttnn.mxfp8_e4m3)).float()
    out = ttnn.to_torch(ttnn.experimental.quasar.softmax(tx, dim=-1)).float()
    assert_with_pcc(ref, out, 0.998)
    torch.testing.assert_close(out, ref_mx, rtol=0.13, atol=0.002)
    # MX rounding moves the row-sum by up to ~0.065 (W=4); one leaked column at W=4 moves it by ~0.25.
    _assert_rows_sum_to_one(out, 0.1)


# Second round per node: rows are dealt in groups of four (one per NEO), so five tile rows per node of the
# grid give some nodes two groups, which exercises the reuse of the per-NEO stat rings / scaler tile across
# rounds. With more than 32 NEOs at work the factory also keeps the input row resident (one DRAM read).
@pytest.mark.parametrize("width", [96, 100])  # 100: the mask tile is reused across rounds
@pytest.mark.parametrize("numeric_stable", [True, False])
def test_quasar_softmax_multiple_rounds(device, numeric_stable, width):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    _run_softmax(device, (1, 1, 32 * 5 * grid.x * grid.y, width), numeric_stable)


# Work split. A node of the main work unit takes whole groups of four tile rows, one row per NEO, and the rows
# left over go to extra nodes with exactly as many NEOs as rows (3 rows = a 2-NEO node and a 1-NEO node), so
# no NEO repeats another's row. 1..3: leftover only; 4, 8, 12: whole groups; 5..7: a group plus each leftover.
# The plan is the default or the same one through the TTNN_QSR_SOFTMAX_THREADS override.
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8, 12])
@pytest.mark.parametrize("width", [96, 100])  # 100: one pad-mask tile per NEO of every work unit
@pytest.mark.parametrize("plan", [None, "4,4,2"])
def test_quasar_softmax_row_split(device, monkeypatch, rows, width, plan):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    if plan is not None:
        monkeypatch.setenv("TTNN_QSR_SOFTMAX_THREADS", plan)
    torch.manual_seed(0)
    _run_softmax(device, (1, 1, 32 * rows, width), numeric_stable=True)


# Every node of the grid busy: whole groups of four rows per node, with and without leftover rows.
@pytest.mark.parametrize("rows_per_node, extra", [(2, 0), (2, -1), (4, 0), (4, -3)])
def test_quasar_softmax_row_split_full_grid(device, rows_per_node, extra):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    _run_softmax(device, (1, 1, 32 * (rows_per_node * grid.x * grid.y + extra), 64), numeric_stable=True)


# What stays in L1 per row (TTNN_QSR_SOFTMAX_RESIDENT): "none" is the streamed kernel (exp twice per tile),
# "exps" the staged kernel with the row read twice, "row" the staged kernel with the input row resident.
# Seven rows under a fixed 4-NEO plan: a 4-NEO node, a 2-NEO node and a 1-NEO node.
@pytest.mark.parametrize("resident", ["none", "exps", "row"])
@pytest.mark.parametrize("width", [256, 100, 160])  # 160: Wt=5, block 1
@pytest.mark.parametrize("numeric_stable", [True, False])
def test_quasar_softmax_resident_modes(device, monkeypatch, resident, width, numeric_stable):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    monkeypatch.setenv("TTNN_QSR_SOFTMAX_RESIDENT", resident)
    monkeypatch.setenv("TTNN_QSR_SOFTMAX_THREADS", "4,4,2")
    torch.manual_seed(0)
    _run_softmax(device, (1, 1, 32 * 7, width), numeric_stable)


# Every field of the compute config reaches the kernel: math_approx_mode picks the hardware exp table,
# fp32_dest_acc_en the DEST width (and, in a config the caller passes, Float32 intermediates).
@pytest.mark.parametrize(
    "fp32_dest_acc_en, math_approx_mode", [(True, True), (True, False), (False, True), (False, False)]
)
@pytest.mark.parametrize("resident", ["none", "auto"])
@pytest.mark.parametrize("numeric_stable", [True, False])
def test_quasar_softmax_compute_config(
    device, monkeypatch, fp32_dest_acc_en, math_approx_mode, resident, numeric_stable
):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    monkeypatch.setenv("TTNN_QSR_SOFTMAX_RESIDENT", resident)
    torch.manual_seed(0)
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=math_approx_mode,
        fp32_dest_acc_en=fp32_dest_acc_en,
    )
    tol = {} if fp32_dest_acc_en else dict(rtol=0.05, atol=0.01, sum_tol=0.02)
    _run_softmax(device, (1, 1, 160, 256), numeric_stable, compute_kernel_config=cfg, **tol)


# The defaults are ttnn.softmax's: the same compute config for the same input (fp32 accumulation, the hardware
# exp table for a non-FLOAT32 input, 16-bit exps with an fp32 row sum and reciprocal), the input's dtype and
# memory config for the output. Today the two ops agree bit for bit on these calls; the bound leaves one bf16
# ulp for a change of summation order on either side.
@pytest.mark.parametrize("shape", [(1, 1, 32, 256), (2, 3, 64, 2048), (1, 1, 96, 100), (1, 30, 8, 16)])
@pytest.mark.parametrize("numeric_stable", [True, False])
def test_quasar_softmax_default_matches_ttnn_softmax(device, shape, numeric_stable):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    if not numeric_stable:
        x = x.clamp(-4, 4)
    tx = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
    native = ttnn.experimental.quasar.softmax(tx, dim=-1, numeric_stable=numeric_stable)
    legacy = ttnn.softmax(tx, dim=-1, numeric_stable=numeric_stable)
    assert native.dtype == legacy.dtype
    assert native.memory_config() == legacy.memory_config()
    torch.testing.assert_close(ttnn.to_torch(native).float(), ttnn.to_torch(legacy).float(), rtol=0.008, atol=1e-6)


# All-negative rows: zero padding would win the max if it were not masked. W=31 puts the real/padded edge in
# the last column of the right half of the tile, W=20 inside it.
@pytest.mark.parametrize("shape", [(1, 1, 32, 4), (1, 1, 32, 20), (1, 1, 32, 31), (1, 1, 32, 40)])
def test_quasar_softmax_unaligned_negative_input(device, shape):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    _run_softmax(device, shape, numeric_stable=True, offset=-100.0)


# Widths 4 and 8 have the same padded width (32) but need different masks, so they must not share a program.
def test_quasar_softmax_unaligned_program_cache(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    for w in (4, 8, 4):
        _run_softmax(device, (1, 1, 32, w), numeric_stable=True)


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


def test_quasar_softmax_rejects_non_last_dim(device, expect_error):
    x = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "only implements the last dimension"):
        ttnn.experimental.quasar.softmax(x, dim=2)


def test_quasar_softmax_rejects_fp32_input(device, expect_error):
    x = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "input must be BFLOAT16"):
        ttnn.experimental.quasar.softmax(x, dim=-1)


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


def test_quasar_softmax_rejects_bad_resident_mode(device, expect_error, monkeypatch):
    monkeypatch.setenv("TTNN_QSR_SOFTMAX_RESIDENT", "all")
    x = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "must be auto, none, exps or row"):
        ttnn.experimental.quasar.softmax(x, dim=-1)


@pytest.mark.parametrize("width", [256, 100])  # 100: padded tile streamed first, per-NEO mask tiles
@pytest.mark.parametrize("plan", ["1,4,1", "2,4,4", "1,1,1"])
def test_quasar_softmax_thread_plan_override(device, monkeypatch, plan, width):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    monkeypatch.setenv("TTNN_QSR_SOFTMAX_THREADS", plan)
    torch.manual_seed(0)
    # Nine rows: two whole groups under a 4-NEO plan (two rounds on one node, or two nodes) and one left over.
    _run_softmax(device, (1, 1, 32 * 9, width), numeric_stable=True)
