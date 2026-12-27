# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
from helpers import constraints
from helpers.chip_architecture import ChipArchitecture
from helpers.constraints import (
    get_valid_dest_accumulation_modes,
    get_valid_dest_accumulation_modes_unpack_to_dest,
    is_valid_quasar_dest_mode_conversion,
)
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation, DestSync, format_dict
from helpers.param_config import quasar_dest_sync_modes
from helpers.test_variant_parameters import fp32_bits
from helpers.utils import calculate_pcc, passed_test, result_tensor


@pytest.mark.parametrize(
    "value, bits",
    [(1.0, 0x3F800000), (-2.0, 0xC0000000), (0.0, 0), (float("inf"), 0x7F800000)],
)
def test_fp32_bits(value, bits):
    assert fp32_bits(value) == bits


@pytest.mark.parametrize(
    "in_fmt, out_fmt",
    [
        (DataFormat.Int32, DataFormat.Int32),
        (DataFormat.UInt32, DataFormat.UInt8),
    ],
)
def test_get_valid_dest_accumulation_modes_32bit_int_input(in_fmt, out_fmt):
    formats = InputOutputFormat(in_fmt, out_fmt)
    assert get_valid_dest_accumulation_modes(formats) == [DestAccumulation.Yes]


@pytest.mark.parametrize(
    "arch, out_fmt, modes",
    [
        (
            ChipArchitecture.WORMHOLE,
            DataFormat.Float16_b,
            [DestAccumulation.No, DestAccumulation.Yes],
        ),
        (
            ChipArchitecture.WORMHOLE,
            DataFormat.Float32,
            [DestAccumulation.No, DestAccumulation.Yes],
        ),
        (
            ChipArchitecture.BLACKHOLE,
            DataFormat.Float16,
            [DestAccumulation.No, DestAccumulation.Yes],
        ),
        (
            ChipArchitecture.QUASAR,
            DataFormat.Float16_b,
            [DestAccumulation.No, DestAccumulation.Yes],
        ),
        (ChipArchitecture.QUASAR, DataFormat.Float32, [DestAccumulation.Yes]),
    ],
)
def test_get_valid_dest_accumulation_modes_float32_input(
    monkeypatch, arch, out_fmt, modes
):
    # The unpacker converts Float32 to a 16-bit Src format, so a 16-bit Dest is valid.
    # Quasar still needs a 32-bit Dest for a 32-bit output.
    monkeypatch.setattr(constraints, "get_chip_architecture", lambda: arch)
    formats = InputOutputFormat(DataFormat.Float32, out_fmt)
    assert get_valid_dest_accumulation_modes(formats) == modes


def test_get_valid_dest_accumulation_modes_unpack_to_dest_float32_input():
    formats = InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b)
    assert get_valid_dest_accumulation_modes_unpack_to_dest(formats) == [
        DestAccumulation.Yes
    ]


def test_quasar_dest_sync_modes():
    assert quasar_dest_sync_modes() == [DestSync.Half, DestSync.Full]
    assert quasar_dest_sync_modes(is_perf=True) == [DestSync.Half]


@pytest.mark.parametrize(
    "in_fmt, out_fmt",
    [
        (DataFormat.Float16_b, DataFormat.Float32),
        (DataFormat.Int8, DataFormat.UInt8),
        (DataFormat.Int4, DataFormat.Int4),
        (DataFormat.UInt8, DataFormat.Int32),
    ],
)
def test_dest_mode_conversion_any_pair_with_dest_acc(in_fmt, out_fmt):
    assert is_valid_quasar_dest_mode_conversion(in_fmt, out_fmt, DestAccumulation.Yes)


@pytest.mark.parametrize(
    "in_fmt, out_fmt, valid",
    [
        (DataFormat.Float16_b, DataFormat.Float16_b, True),
        (DataFormat.Float16_b, DataFormat.Float16, True),
        (DataFormat.Float32, DataFormat.Float32, True),
        (DataFormat.Float32, DataFormat.Float16_b, True),
        (DataFormat.Float16_b, DataFormat.Float32, False),
        (DataFormat.Int8, DataFormat.Int32, False),
        (DataFormat.Int8, DataFormat.Int8, True),
        (DataFormat.UInt8, DataFormat.UInt8, True),
        (DataFormat.Int8, DataFormat.UInt8, False),
        (DataFormat.UInt8, DataFormat.Int8, False),
        (DataFormat.Int8, DataFormat.Float16, False),
        (DataFormat.Int4, DataFormat.Int8, True),
        (DataFormat.UInt4, DataFormat.UInt8, True),
        (DataFormat.Int4, DataFormat.Int4, False),
        (DataFormat.UInt4, DataFormat.Int8, False),
    ],
)
def test_dest_mode_conversion_without_dest_acc(in_fmt, out_fmt, valid):
    assert (
        is_valid_quasar_dest_mode_conversion(in_fmt, out_fmt, DestAccumulation.No)
        == valid
    )


@pytest.mark.parametrize("output_format", [DataFormat.Float16_b, DataFormat.Float32])
def test_result_tensor_dtype(output_format):
    res = result_tensor([1.0, 2.5, -3.0], output_format)
    assert res.dtype == format_dict[output_format]
    assert res.tolist() == [1.0, 2.5, -3.0]


def test_result_tensor_without_golden_skips_length_check():
    assert result_tensor([1.0, 2.0], DataFormat.Float32).numel() == 2


def test_result_tensor_matching_golden_length():
    golden = torch.zeros(3)
    assert result_tensor([1.0, 2.0, 3.0], DataFormat.Float32, golden).numel() == 3


def test_result_tensor_rejects_length_mismatch():
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        AssertionError, match="result has 2 datums, golden has 3"
    ):
        result_tensor([1.0, 2.0], DataFormat.Float32, torch.zeros(3))


_PCC_DTYPES = [torch.float32, torch.bfloat16, torch.float16]
_PCC_NUM_ELEMENTS = 1024


@pytest.mark.parametrize("dtype", _PCC_DTYPES, ids=str)
@pytest.mark.parametrize("constant_side", ["golden", "input"])
def test_calculate_pcc_one_constant_tensor_is_uncorrelated(dtype, constant_side):
    """A constant tensor has zero standard deviation; it cannot track a varying one."""
    varying = torch.linspace(-4.0, 4.0, _PCC_NUM_ELEMENTS).to(dtype)
    constant = torch.full((_PCC_NUM_ELEMENTS,), 3.0, dtype=dtype)
    golden, input = (
        (constant, varying) if constant_side == "golden" else (varying, constant)
    )
    assert calculate_pcc(golden, input) == 0.0


def test_calculate_pcc_constant_plus_one_outlier_is_still_low():
    """One lane off a constant golden is a real (weak) correlation, not a degenerate one."""
    golden = torch.full((_PCC_NUM_ELEMENTS,), 3.0)
    golden[0] = 4.0
    input = torch.linspace(-4.0, 4.0, _PCC_NUM_ELEMENTS)
    pcc = calculate_pcc(golden, input)
    assert pcc != 0.0
    assert pcc == pytest.approx(np.corrcoef(golden.numpy(), input.numpy())[0, 1])
    assert pcc < 0.99


def test_calculate_pcc_both_constant_is_degenerate_match():
    """Neither side varies, so there is no shape to disagree about; magnitude is the
    tolerance check's job."""
    assert (
        calculate_pcc(
            torch.full((_PCC_NUM_ELEMENTS,), 1.0),
            # One bf16 step above 1.0: a different constant, within tolerance.
            torch.full((_PCC_NUM_ELEMENTS,), 1.0 + 2.0**-7),
        )
        == 1.0
    )


def test_calculate_pcc_varying_tensors_unchanged():
    golden = torch.linspace(-4.0, 4.0, _PCC_NUM_ELEMENTS)
    assert calculate_pcc(golden, golden * 2.0 + 1.0) == pytest.approx(1.0)
    assert calculate_pcc(golden, -golden) == pytest.approx(-1.0)


@pytest.mark.parametrize("dtype", _PCC_DTYPES + [torch.int32], ids=str)
@pytest.mark.parametrize("num_elements", [1024, 8192])
def test_calculate_pcc_matches_masked_numpy_corrcoef(dtype, num_elements):
    """Same value as np.ma.corrcoef on masked arrays of the zeroed inputs."""
    gen = torch.Generator().manual_seed(num_elements)
    golden = torch.randn(num_elements, generator=gen) * 100
    input = golden + 10 * torch.randn(num_elements, generator=gen)
    golden, input = golden.to(dtype), input.to(dtype)
    if dtype.is_floating_point:
        golden[::7] = float("nan")
        golden[::13] = float("-inf")
        input[::11] = float("inf")
        input[3::17] = float("nan")

    def zeroed(x):
        x = x.double().numpy().copy()
        x[~np.isfinite(x)] = 0
        return np.ma.masked_invalid(x)

    expected = np.min(np.ma.corrcoef(zeroed(golden), zeroed(input)))
    assert calculate_pcc(golden, input) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "golden, input, expected",
    [
        ([], [], 1.0),
        ([float("nan")] * 4, [float("nan")] * 4, 1.0),
        ([float("nan")] * 4, [1.0, 2.0, 3.0, 4.0], 0.0),
        ([float("inf")] * 4, [1.0, 2.0, 3.0, 4.0], 0.0),
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1.0),
        ([1.0, float("nan"), 3.0], [1.0, float("nan"), 3.0], 1.0),
        ([1.0, 2.0, float("nan"), 4.0], [1.0, float("inf"), 3.0, float("-inf")], None),
        # Not computable in float64 (true r = 0.5), falls back to 1.0.
        ([1e200, -1e200, 3e200], [1.0, 2.0, 3.0], 1.0),
    ],
    ids=[
        "empty",
        "all_nan",
        "one_all_nan",
        "one_all_inf",
        "equal",
        "equal_with_nan",
        "masked_lanes",
        "variance_overflow",
    ],
)
def test_calculate_pcc_edge_cases(golden, input, expected):
    golden = torch.tensor(golden, dtype=torch.float64)
    input = torch.tensor(input, dtype=torch.float64)
    if expected is None:
        # Zeroed lanes: [1, 2, 0, 4] vs [1, 0, 3, 0].
        expected = np.corrcoef([1.0, 2.0, 0.0, 4.0], [1.0, 0.0, 3.0, 0.0])[0, 1]
    assert calculate_pcc(golden, input) == pytest.approx(expected, abs=1e-12)


def _bf16_steps_around_one(n=_PCC_NUM_ELEMENTS):
    """Distinct bf16 values just above 1.0, all within Float16_b tolerance of 1.0."""
    steps = torch.arange(n) % 4
    return (1.0 + steps * 2.0**-7).to(torch.bfloat16)


def test_passed_test_a_constant_result_does_not_track_a_varying_golden():
    """Within tolerance lane by lane, but it ignores the golden's variation entirely:
    the PCC check is there to catch exactly this."""
    golden = _bf16_steps_around_one()
    result = torch.ones(golden.shape, dtype=torch.bfloat16)
    assert not passed_test(golden, result, DataFormat.Float16_b, print_errors=False)


def test_passed_test_a_constant_golden_is_judged_by_tolerance():
    """A constant golden gives PCC nothing to measure, so lane noise within tolerance
    still passes and noise beyond it still fails."""
    golden = torch.ones(_PCC_NUM_ELEMENTS, dtype=torch.bfloat16)
    assert passed_test(golden, _bf16_steps_around_one(), DataFormat.Float16_b)
    assert not passed_test(
        golden, _bf16_steps_around_one() * 2, DataFormat.Float16_b, print_errors=False
    )


def test_passed_test_a_zero_result_fails_a_small_constant_golden():
    """Every lane of a stuck-at-zero output is within atol of a 0.03 golden; the
    all-zero check in calculate_pcc must still fail it."""
    golden = torch.full((_PCC_NUM_ELEMENTS,), 0.03, dtype=torch.bfloat16)
    result = torch.zeros(_PCC_NUM_ELEMENTS, dtype=torch.bfloat16)
    assert not passed_test(golden, result, DataFormat.Float16_b, print_errors=False)


@pytest.mark.parametrize("non_finite", [float("-inf"), float("nan")], ids=str)
def test_passed_test_a_zero_result_fails_a_small_constant_golden_with_non_finite_lanes(
    non_finite,
):
    """Matching -Inf/NaN lanes on both sides defeat calculate_pcc's all-zero check, and
    both sides are constant on their finite lanes; the stuck-at-zero result must still
    fail."""
    golden = torch.full((_PCC_NUM_ELEMENTS,), 0.03, dtype=torch.bfloat16)
    result = torch.zeros(_PCC_NUM_ELEMENTS, dtype=torch.bfloat16)
    golden[::4] = non_finite
    result[::4] = non_finite
    assert not passed_test(golden, result, DataFormat.Float16_b, print_errors=False)


@pytest.mark.parametrize("data_format", [DataFormat.Bfp4_b, DataFormat.Bfp2_b], ids=str)
def test_passed_test_a_constant_golden_bfp_accepts_a_reshaped_result(data_format):
    """The Bfp block compares flatten both sides, so equal numel is enough; the
    constant-golden shortcut has to pair lanes the same way."""
    golden = torch.ones((32, 32), dtype=torch.bfloat16)
    result = torch.ones(32 * 32, dtype=torch.bfloat16)
    result[::2] = -1.0
    assert not passed_test(golden, result, data_format, print_errors=False)
    assert passed_test(golden, torch.ones(32 * 32, dtype=torch.bfloat16), data_format)


def test_passed_test_a_zero_result_fails_a_constant_golden_through_broadcast():
    """Equal element counts, but torch.isclose broadcasts a (2, 2, 1) golden against a
    (1, 2, 2) result, pairing every finite golden lane with a zero. Flattening would pair
    one with Inf instead and let the stuck-at-zero output through."""
    golden = torch.tensor([[[0.03], [float("inf")]]] * 2, dtype=torch.bfloat16)
    result = torch.tensor(
        [[[0.0, 0.0], [float("inf"), float("inf")]]], dtype=torch.bfloat16
    )
    assert golden.numel() == result.numel()
    assert not passed_test(golden, result, DataFormat.Float16_b, print_errors=False)


def test_passed_test_a_constant_golden_with_non_finite_lanes_is_judged_by_tolerance():
    """Like log over {0, 1}: the finite golden lanes are all 0 next to -Inf/NaN lanes.
    Those lanes are zeroed for PCC, so the golden is constant there and the tolerance
    check decides."""
    golden = torch.zeros(_PCC_NUM_ELEMENTS, dtype=torch.bfloat16)
    golden[::4] = float("-inf")
    golden[1::4] = float("nan")
    result = (torch.arange(_PCC_NUM_ELEMENTS) % 3 * 2.0**-10).to(torch.bfloat16)
    result[::4] = float("-inf")
    result[1::4] = float("nan")
    assert passed_test(golden, result, DataFormat.Float16_b)
    result[2] = 1.0
    assert not passed_test(golden, result, DataFormat.Float16_b, print_errors=False)


def test_passed_test_a_constant_golden_is_judged_on_a_broadcast_result():
    """The tolerance check broadcasts a (1, N) result against an (N,) golden, so the
    constant-golden shortcut has to accept the same shapes."""
    golden = torch.ones(_PCC_NUM_ELEMENTS, dtype=torch.bfloat16)
    assert passed_test(
        golden, _bf16_steps_around_one().unsqueeze(0), DataFormat.Float16_b
    )
    assert not passed_test(
        golden,
        (_bf16_steps_around_one() * 2).unsqueeze(0),
        DataFormat.Float16_b,
        print_errors=False,
    )


def test_calculate_pcc_constant_with_matching_nan_lanes_is_uncorrelated():
    """Zeroing the shared NaN lanes must not make a constant result look like it
    tracks a varying golden."""
    golden = _bf16_steps_around_one()
    golden[::4] = float("nan")
    result = torch.ones(_PCC_NUM_ELEMENTS, dtype=torch.bfloat16)
    result[::4] = float("nan")
    assert calculate_pcc(golden, result) == 0.0
    assert not passed_test(golden, result, DataFormat.Float16_b, print_errors=False)
