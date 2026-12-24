# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

QUASAR_ONLY = "Quasar-native kernels (DFB implicit sync, multi-hart DM / NEO threading)"


def _assert_rows_sum_to_one(out, tol, dim=-1):
    # Catches padded columns leaking into the row-sum, which the elementwise bounds can miss when only one or a
    # few columns are padded (one leaked column moves a W=31 row-sum by ~2%, a W=100 row-sum by ~0.7%).
    err = (out.sum(dim=dim) - 1).abs().max().item()
    assert err <= tol, f"row-sum off by {err} (tolerance {tol})"


def _run_softmax(
    device,
    shape,
    numeric_stable,
    offset=0.0,
    compute_kernel_config=None,
    rtol=0.02,
    atol=0.002,
    sum_tol=None,
    dim=-1,
):
    x = torch.randn(shape, dtype=torch.bfloat16) + offset
    if not numeric_stable:
        x = x.clamp(-4, 4)  # keep exp(x) in range without the max subtraction
    ref = torch.softmax(x.float(), dim=dim)

    tx = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.experimental.quasar.softmax(
        tx, dim=dim, numeric_stable=numeric_stable, compute_kernel_config=compute_kernel_config
    )
    out = ttnn.to_torch(out).float()
    assert_with_pcc(ref, out, 0.999)
    # PCC is blind to a uniform scale (e.g. a wrong row-sum), so also bound the error.
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)
    if sum_tol is None:
        # Default config (fp32 statistics): measured row-sum error <= 0.003 up to W=256, ~0.007 at W=2048.
        sum_tol = 0.005 if shape[dim] <= 256 else 0.012
    _assert_rows_sum_to_one(out, sum_tol, dim)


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


def _compute_config(device, approx=False, fp32_dest_acc_en=True):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=False,
    )


def _max_error_fp32(device, x, numeric_stable=True, compute_kernel_config=None, dim=-1, **kwargs):
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.experimental.quasar.softmax(
        tx, dim=dim, numeric_stable=numeric_stable, compute_kernel_config=compute_kernel_config, **kwargs
    )
    return (ttnn.to_torch(out).double() - torch.softmax(x.double(), dim=dim)).abs().max().item()


# FP32 input runs on the SFPU in an FP32 Dest, so softmax(x + shift) keeps FP32 accuracy for any shift; through the
# FPU's TF32 source registers the error grows with the shift (about 4e-2 at 4096).
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 32, 64),  # Wt=2: one block of 2
        (1, 1, 32, 160),  # Wt=5: five blocks of 1, row sum carried across them
        (1, 1, 64, 1024),  # Wt=32: sixteen blocks of 2, two rows
    ],
)
@pytest.mark.parametrize("numeric_stable, shift", [(True, 4096.0), (False, 0.0)])
@pytest.mark.parametrize("fast_and_approximate_mode", [False, True])
def test_quasar_softmax_fp32(device, shape, numeric_stable, shift, fast_and_approximate_mode):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    err = _max_error_fp32(
        device, torch.randn(shape) + shift, numeric_stable, fast_and_approximate_mode=fast_and_approximate_mode
    )
    # The fast mode keeps x - max exact but sums and normalizes through TF32: two truncations of an output up to 1,
    # a floor that does not grow with the shift.
    assert err < (2e-3 if fast_and_approximate_mode else 1e-6)


# Approximate exp sets the error floor; the shift does not raise it.
def test_quasar_softmax_fp32_approx(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    x = torch.randn((1, 1, 64, 1024)) + 4096.0
    assert _max_error_fp32(device, x, compute_kernel_config=_compute_config(device, approx=True)) < 5e-3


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


def test_quasar_softmax_fp32_multiple_rounds(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    assert _max_error_fp32(device, torch.randn((1, 1, 32 * 5 * grid.x * grid.y, 96)) + 4096.0) < 1e-6


# 16-bit Dest: exp blocks and row statistics in Float16_b; Wt=8 gives two blocks of four tiles.
@pytest.mark.parametrize("numeric_stable", [True, False])
def test_quasar_softmax_bf16_dest(device, numeric_stable):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False
    )
    # bf16 statistics: main measured a row-sum error of ~0.01, above the fp32 default of 0.005.
    _run_softmax(device, (1, 1, 64, 256), numeric_stable, compute_kernel_config=compute_kernel_config, sum_tol=0.02)


def test_quasar_softmax_program_cache_reuse(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    for _ in range(2):
        _run_softmax(device, (1, 1, 64, 256), numeric_stable=True)


# The staged kernel reduces the max a block at a time, and the reduce unpack does not wrap its tile index at the
# end of the ring. With a padded last dim the masked tile is consumed first, so the blocks behind it must stay
# aligned to the ring: 383 wide is 12 tiles in blocks of 4 on an 8-tile ring, 319 is 10 in blocks of 2 on 4, 257
# is 9 in blocks of 3 on 6. A read past the ring's end corrupts the max; with inputs near -100 a wrong max of 0 or
# more underflows every exp.
@pytest.mark.parametrize("width", [383, 319, 257])
@pytest.mark.parametrize("rows", [1, 4])  # one compute unit, and four on strided rings
def test_quasar_softmax_staged_masked_max_stays_in_ring(device, monkeypatch, width, rows):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    monkeypatch.setenv("TTNN_QSR_SOFTMAX_RESIDENT", "exps")
    torch.manual_seed(0)
    for _ in range(2):  # the second row group starts half a ring further on
        _run_softmax(device, (1, 1, 32 * rows, width), numeric_stable=True, offset=-100.0)


# Long rows through the staged kernel: its row sum accumulates in a 32-bit Dest past 64 tiles whatever the config
# asks for (see test_quasar_softmax_long_row_sum for what a bf16 sum does).
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True])
@pytest.mark.parametrize("spread", [0.0, 0.1])
def test_quasar_softmax_staged_long_row_sum(device, monkeypatch, fp32_dest_acc_en, spread):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    monkeypatch.setenv("TTNN_QSR_SOFTMAX_RESIDENT", "exps")
    torch.manual_seed(0)
    x = (torch.randn((1, 1, 32, 9600)) * spread).bfloat16()
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=True, fp32_dest_acc_en=fp32_dest_acc_en
    )
    tx = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.experimental.quasar.softmax(tx, dim=-1, numeric_stable=True, compute_kernel_config=cfg)
    _assert_rows_sum_to_one(ttnn.to_torch(out).float(), 0.01)


# ---- L1 budget of the staged kernel's row-sized rings ----

_L1_MARGIN_BYTES = 64 * 1024  # the factory's margin for L1 users that are not rings


# Tiles per row (a multiple of 4) for which the rings of a four-compute-unit node that keeps the exps resident
# take about `ring_bytes` of L1 under the default config. Per compute unit: Nt exps tiles, 18 more bf16 tiles
# (in 8, scaler 1, max 1, out 8) and five Float32 accumulator tiles.
def _staged_row_tiles(ring_bytes):
    per_unit_tiles = ring_bytes // (4 * 2048)
    return (per_unit_tiles - 18 - 2 * 5) // 4 * 4


def _softmax_four_rows(device, tiles, x=None):
    if x is None:
        x = torch.randn((1, 1, 128, 32 * tiles), dtype=torch.bfloat16)
    tx = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.to_torch(ttnn.experimental.quasar.softmax(tx, dim=-1)).float()
    torch.testing.assert_close(out, torch.softmax(x.float(), dim=-1), rtol=0.02, atol=0.002)
    return x


# The reserved L1_SMALL region is not L1 the rings may use, whether or not it holds tensors. The row here is
# sized so that its resident exps fit below the physical end of L1 but not below the L1_SMALL region: the op must
# fall back to the streamed kernel, i.e. resolve "exps" to the program that "none" asks for.
@pytest.mark.parametrize("device_params", [{"l1_small_size": 262144}], indirect=True)
def test_quasar_softmax_l1_budget_excludes_l1_small(device, device_params, monkeypatch):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    bank_bytes = ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_per_bank
    tiles = _staged_row_tiles(bank_bytes - _L1_MARGIN_BYTES + device_params["l1_small_size"] // 2)
    assert tiles > 64
    entries = device.num_program_cache_entries()
    monkeypatch.setenv("TTNN_QSR_SOFTMAX_RESIDENT", "exps")
    x = _softmax_four_rows(device, tiles)
    monkeypatch.setenv("TTNN_QSR_SOFTMAX_RESIDENT", "none")
    _softmax_four_rows(device, tiles, x)
    assert device.num_program_cache_entries() == entries + 1


# The residency a call resolves to depends on the L1 that is free when it is made, so it is part of the cache
# key: once an L1 tensor takes the space the resident exps needed, the same call must build the streamed
# program instead of reusing the cached rings.
def test_quasar_softmax_program_cache_follows_l1_pressure(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    bank_bytes = ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_per_bank
    pressure_bytes = 512 * 1024  # per bank
    tiles = _staged_row_tiles(bank_bytes - _L1_MARGIN_BYTES - pressure_bytes // 2)
    assert tiles > 64
    entries = device.num_program_cache_entries()
    x = _softmax_four_rows(device, tiles)
    assert device.num_program_cache_entries() == entries + 1
    _softmax_four_rows(device, tiles, x)
    assert device.num_program_cache_entries() == entries + 1  # nothing changed: a cache hit

    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks
    pressure = ttnn.from_torch(
        torch.zeros((1, 1, 32, 32 * (pressure_bytes * num_banks // 2048)), dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    assert ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_free_per_bank <= bank_bytes - pressure_bytes
    _softmax_four_rows(device, tiles, x)
    assert device.num_program_cache_entries() == entries + 2
    ttnn.deallocate(pressure)


# ---- contract rejections (host-side validation, run on every arch) ----


def test_quasar_softmax_rejects_empty_input(device, expect_error):
    x = ttnn.from_torch(torch.zeros((1, 1, 32, 0), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "does not support empty tensors"):
        ttnn.experimental.quasar.softmax(x, dim=-1)


def test_quasar_softmax_rejects_outer_dim(device, expect_error):
    x = ttnn.from_torch(torch.randn((1, 2, 32, 64), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "only implements the last two dimensions"):
        ttnn.experimental.quasar.softmax(x, dim=1)


def test_quasar_softmax_rejects_unaligned_fp32_input_dim_h(device, expect_error):
    x = ttnn.from_torch(torch.randn((1, 1, 40, 64), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "FLOAT32 input over dim -2 requires"):
        ttnn.experimental.quasar.softmax(x, dim=-2)


@pytest.mark.parametrize("fast_and_approximate_mode", [False, True])
def test_quasar_softmax_rejects_fp32_input_without_fp32_dest(device, expect_error, fast_and_approximate_mode):
    x = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "FLOAT32 input requires fp32_dest_acc_en"):
        ttnn.experimental.quasar.softmax(
            x,
            dim=-1,
            compute_kernel_config=_compute_config(device, fp32_dest_acc_en=False),
            fast_and_approximate_mode=fast_and_approximate_mode,
        )


def test_quasar_softmax_rejects_unaligned_fp32_input(device, expect_error):
    x = ttnn.from_torch(torch.randn((1, 1, 32, 100), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "FLOAT32 input requires the last dimension"):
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


# ---- softmax over dim -2 (SOFTMAX_DIM_H): each tile-column is reduced down its Ht tiles ----


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 32, 32),  # Ht=1, one column
        (1, 1, 64, 96),  # Ht=2, three columns
        (1, 1, 256, 64),  # Ht=8: several blocks, partial sums
        (2, 3, 128, 64),  # several matrices: column u is column u % Wt of matrix u / Wt
        (1, 1, 96, 32),  # Ht=3: batch 3, block 2 + 1
        (1, 1, 160, 32),  # Ht=5 (prime): batch 1, block 1
        (64, 96),  # rank 2
        (1, 1, 64, 40),  # ragged W: padded columns are normalised and discarded
        # dim -2 not tile-aligned: the padded rows of the last tile are masked to -inf.
        (1, 1, 4, 32),  # Ht=1, 28 padded rows
        (1, 1, 31, 64),  # Ht=1, 1 padded row
        (1, 1, 40, 64),  # Ht=2: padded tile streamed first, then tile 0
        (1, 1, 100, 96),  # Ht=4
        (1, 1, 200, 32),  # Ht=7 (prime)
        (1, 30, 8, 16),  # ragged H and W
        (2, 3, 40, 64),  # ragged H with several matrices and columns
        (40, 32),  # rank 2, unaligned
    ],
)
@pytest.mark.parametrize("numeric_stable", [True, False])
def test_quasar_softmax_dim_h(device, shape, numeric_stable):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    _run_softmax(device, shape, numeric_stable, dim=-2)


# The VAD BEV softmax: 10000 rows (Ht=313, prime, 16 padded rows), fp32 accumulation off and approximate exp.
# 16 leaked padded rows would move a column sum by only ~0.1%, so this checks the long column; the small-height
# cases above check the mask.
def test_quasar_softmax_dim_h_vad_bev(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=True, fp32_dest_acc_en=False
    )
    # Over 10000 rows each output is ~1e-4, so atol carries the check and the column sum catches a leak.
    _run_softmax(device, (1, 1, 10000, 32), True, compute_kernel_config=cfg, rtol=0.05, atol=1e-4, sum_tol=0.05, dim=-2)


# Long rows with equal or near-equal inputs, where every exp is close to 1 and the running sum gets large. A bf16
# running sum stops growing at 8192 (columns summed to 1.22), and a Float32 one read back through the TF32 source
# registers lost a little on every block (near-equal inputs summed to 1.07). PCC cannot see either.
@pytest.mark.parametrize("fp32_dest_acc_en", [False, True])
@pytest.mark.parametrize("shape, dim", [((1, 1, 10000, 32), -2), ((1, 1, 32, 10000), -1)])
@pytest.mark.parametrize("spread", [0.0, 0.1])
def test_quasar_softmax_long_row_sum(device, shape, dim, fp32_dest_acc_en, spread):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    x = (torch.randn(shape) * spread).bfloat16()
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=True, fp32_dest_acc_en=fp32_dest_acc_en
    )
    tx = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.experimental.quasar.softmax(tx, dim=dim, numeric_stable=True, compute_kernel_config=cfg)
    out = ttnn.to_torch(out).float()
    _assert_rows_sum_to_one(out, 0.01, dim)


@pytest.mark.parametrize("fp32_dest_acc_en, math_approx_mode", [(False, True), (False, False), (True, True)])
@pytest.mark.parametrize("height", [4, 100])
@pytest.mark.parametrize("numeric_stable", [True, False])
def test_quasar_softmax_dim_h_unaligned_compute_config(
    device, height, fp32_dest_acc_en, math_approx_mode, numeric_stable
):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=math_approx_mode,
        fp32_dest_acc_en=fp32_dest_acc_en,
    )
    _run_softmax(
        device,
        (1, 1, height, 64),
        numeric_stable,
        compute_kernel_config=cfg,
        rtol=0.05,
        atol=0.01,
        sum_tol=0.02,
        dim=-2,
    )


# MX input with padded rows: the masked tile is packed back as bf16.
@pytest.mark.parametrize("height", [4, 100])
def test_quasar_softmax_dim_h_unaligned_mx_input(device, height):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    x = torch.randn((1, 1, height, 64), dtype=torch.bfloat16)
    tx = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.mxfp8_e4m3)
    ref = torch.softmax(ttnn.to_torch(tx).float(), dim=-2)
    ref_mx = ttnn.to_torch(ttnn.from_torch(ref, layout=ttnn.TILE_LAYOUT, dtype=ttnn.mxfp8_e4m3)).float()
    out = ttnn.to_torch(ttnn.experimental.quasar.softmax(tx, dim=-2)).float()
    assert_with_pcc(ref, out, 0.998)
    torch.testing.assert_close(out, ref_mx, rtol=0.13, atol=0.002)
    _assert_rows_sum_to_one(out, 0.1, dim=-2)


# All-negative columns: zero padding would win the max if it were not masked.
@pytest.mark.parametrize("shape", [(1, 1, 4, 32), (1, 1, 20, 32), (1, 1, 31, 32), (1, 1, 40, 32)])
def test_quasar_softmax_dim_h_unaligned_negative_input(device, shape):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    _run_softmax(device, shape, numeric_stable=True, offset=-100.0, dim=-2)


@pytest.mark.parametrize("shape", [(1, 1, 64, 32), (1, 1, 160, 64)])
@pytest.mark.parametrize("fast_and_approximate_mode", [False, True])
def test_quasar_softmax_dim_h_fp32(device, shape, fast_and_approximate_mode):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    err = _max_error_fp32(
        device, torch.randn(shape) + 4096.0, dim=-2, fast_and_approximate_mode=fast_and_approximate_mode
    )
    assert err < (2e-3 if fast_and_approximate_mode else 1e-6)


# Five tile-columns per core: the second round is partly made of duplicates of NEO 0's column.
@pytest.mark.parametrize("height", [64, 40])
def test_quasar_softmax_dim_h_multiple_rounds(device, height):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    _run_softmax(device, (1, 5 * grid.x * grid.y, height, 32), numeric_stable=True, dim=-2)


# The same input over dim -1 and dim -2 must not share a program, nor heights 4 and 8 (same padded height).
def test_quasar_softmax_dim_h_program_cache(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    torch.manual_seed(0)
    for dim in (-1, -2, -1):
        _run_softmax(device, (1, 1, 64, 64), numeric_stable=True, dim=dim)
    for h in (4, 8, 4):
        _run_softmax(device, (1, 1, h, 32), numeric_stable=True, dim=-2)


@pytest.mark.parametrize("plan", ["1,4,1", "2,4,4", "1,1,1"])
def test_quasar_softmax_dim_h_thread_plan_override(device, monkeypatch, plan):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip(QUASAR_ONLY)
    monkeypatch.setenv("TTNN_QSR_SOFTMAX_THREADS", plan)
    torch.manual_seed(0)
    _run_softmax(device, (1, 1, 100, 96), numeric_stable=True, dim=-2)
