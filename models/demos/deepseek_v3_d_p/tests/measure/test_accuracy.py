# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of measure/accuracy.py."""

import dataclasses
import math
import subprocess
import sys

import pytest
import torch

from models.demos.common.prefill.long_context_accuracy.windowed_errors import nrmse_floor
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import (
    Accuracy,
    assert_accurate,
    assert_equal,
    gain,
    measure_accuracy,
    nrmse,
    pcc,
)


def _ungated_accurate(expected: torch.Tensor, actual: torch.Tensor) -> None:
    assert_accurate(expected, actual, name="t", pcc_threshold=0.0, nrmse_threshold=None)


def _equal(expected: torch.Tensor, actual: torch.Tensor) -> None:
    assert_equal(expected, actual, name="t")


def _bitwise_equal(expected: torch.Tensor, actual: torch.Tensor) -> None:
    assert_equal(expected, actual, name="t", bitwise=True)


ASSERTIONS = [_ungated_accurate, _equal, _bitwise_equal]


def test_module_needs_no_ttnn() -> None:
    code = (
        "import sys; import models.demos.deepseek_v3_d_p.tests.measure.accuracy; "
        "assert 'ttnn' not in sys.modules, 'ttnn was imported'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# --- metadata and finiteness ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,label",
    [(float("nan"), "nan=1"), (float("inf"), r"\+inf=1"), (-float("inf"), "-inf=1")],
)
@pytest.mark.parametrize("assertion", ASSERTIONS)
def test_assertions_reject_nonfinite_values(assertion, value: float, label: str, expect_error) -> None:
    tensor = torch.tensor([value])
    with expect_error(AssertionError, label):
        assertion(tensor, tensor.clone())


@pytest.mark.parametrize("assertion", ASSERTIONS)
def test_assertions_reject_shape_metadata_mismatch(assertion, expect_error) -> None:
    with expect_error(AssertionError, "shape"):
        assertion(torch.zeros(2), torch.zeros(1, 2))


@pytest.mark.parametrize("assertion", ASSERTIONS)
def test_assertions_reject_dtype_metadata_mismatch(assertion, expect_error) -> None:
    with expect_error(AssertionError, "dtype"):
        assertion(torch.zeros(2, dtype=torch.float32), torch.zeros(2, dtype=torch.bfloat16))


def test_measure_accuracy_reports_metadata_failure_with_nan_metrics() -> None:
    result = measure_accuracy(
        torch.zeros(2), torch.tensor([0.0, math.nan]), name="t", pcc_threshold=0.0, nrmse_threshold=None
    )
    assert not result.ok
    assert math.isnan(result.pcc) and math.isnan(result.nrmse) and math.isnan(result.gain) and math.isnan(result.linf)
    assert result.failures == ("t actual finiteness: non_finite=1/2, nan=1/2, +inf=0/2, -inf=0/2",)


# --- the Accuracy result -----------------------------------------------------------------------------------------


def test_measure_accuracy_returns_metrics_and_does_not_raise_on_failed_gates() -> None:
    expected = torch.arange(8.0)
    actual = expected.flip(0)
    result = measure_accuracy(expected, actual, name="t", pcc_threshold=0.99, nrmse_threshold=0.05, linf_threshold=0.1)
    assert not result.ok
    assert result.pcc == pytest.approx(-1.0)
    assert [failure.split()[1] for failure in result.failures] == ["PCC", "NRMSE", "relative"]


def test_measure_accuracy_passes_a_close_result() -> None:
    expected = torch.arange(8.0)
    actual = expected + torch.linspace(0.0, 1e-4, 8)
    result = measure_accuracy(expected, actual, name="t", pcc_threshold=0.999999, nrmse_threshold=1e-4)
    assert result.ok and result.failures == ()
    assert 0.999999 <= result.pcc <= 1.0


def test_accuracy_is_frozen(expect_error) -> None:
    result = Accuracy(pcc=1.0, nrmse=0.0, gain=1.0, linf=0.0, failures=("failed",))
    with expect_error(dataclasses.FrozenInstanceError, "pcc"):
        result.pcc = 0.0
    assert not result.ok


def test_assert_accurate_returns_none_and_raises_every_failure(expect_error) -> None:
    expected = torch.arange(8.0)
    assert assert_accurate(expected, expected, name="t", pcc_threshold=0.999, nrmse_threshold=0.0) is None
    with expect_error(AssertionError, r"t PCC -1.000000 < 0.99\nt NRMSE"):
        assert_accurate(expected, expected.flip(0), name="t", pcc_threshold=0.99, nrmse_threshold=0.05)


@pytest.mark.parametrize("missing", ["name", "pcc_threshold", "nrmse_threshold"])
@pytest.mark.parametrize("function", [measure_accuracy, assert_accurate])
def test_accuracy_arguments_are_required(function, missing: str, expect_error) -> None:
    arguments = {"name": "t", "pcc_threshold": 0.999, "nrmse_threshold": None}
    del arguments[missing]
    with expect_error(TypeError, missing):
        function(torch.ones(2), torch.ones(2), **arguments)


def test_assert_equal_name_is_required(expect_error) -> None:
    with expect_error(TypeError, "name"):
        assert_equal(torch.ones(2), torch.ones(2))


def test_measure_accuracy_of_empty_tensors_passes() -> None:
    result = measure_accuracy(torch.zeros(0, 4), torch.zeros(0, 4), name="t", pcc_threshold=1.0, nrmse_threshold=0.0)
    assert result == Accuracy(pcc=1.0, nrmse=0.0, gain=1.0, linf=0.0, failures=())


# --- PCC ---------------------------------------------------------------------------------------------------------


def test_assert_accurate_rejects_pcc_below_threshold(expect_error) -> None:
    with expect_error(AssertionError, "PCC"):
        assert_accurate(
            torch.arange(8.0), torch.arange(7, -1, -1.0), name="t", pcc_threshold=0.99, nrmse_threshold=None
        )


def test_pcc_is_a_0d_tensor_without_slice_dim() -> None:
    value = pcc(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 4.0]))
    assert value.ndim == 0 and value.dtype == torch.float64
    assert value.item() == pytest.approx(9 / math.sqrt(84), rel=1e-15)  # centred [-1, 0, 1] . [-4, -1, 5] / 3


def test_pcc_per_slice() -> None:
    signal = torch.linspace(-1.0, 1.0, 8)
    expected = torch.stack([signal, signal])
    actual = torch.stack([signal, -signal])
    torch.testing.assert_close(pcc(expected, actual, slice_dim=0), torch.tensor([1.0, -1.0], dtype=torch.float64))
    torch.testing.assert_close(pcc(expected.T, actual.T, slice_dim=-1), torch.tensor([1.0, -1.0], dtype=torch.float64))


def test_pcc_rejects_non_finite_and_mismatched_shapes(expect_error) -> None:
    with expect_error(ValueError, "1 non-finite"):
        pcc(torch.tensor([1.0, 2.0]), torch.tensor([1.0, math.inf]))
    with expect_error(ValueError, "shape"):
        pcc(torch.zeros(2, 3), torch.zeros(3, 2))


def test_slice_dim_gates_the_worst_pcc_slice(expect_error) -> None:
    signal = torch.linspace(-1.0, 1.0, 8)
    expected = torch.stack([100.0 * signal, signal])  # a large correct head next to a small one
    actual = torch.stack([100.0 * signal, -signal])  # the small head is anti-correlated
    assert measure_accuracy(expected, actual, name="t", pcc_threshold=0.999, nrmse_threshold=None).pcc > 0.999
    with expect_error(AssertionError, "t PCC -1.000000 at slice 1 of 2 along dim 0 < 0.999"):
        assert_accurate(expected, actual, name="t", pcc_threshold=0.999, nrmse_threshold=None, slice_dim=0)


def test_pcc_threshold_none_skips_the_pcc_gate() -> None:
    expected = torch.arange(8.0)
    result = measure_accuracy(expected, expected.flip(0), name="t", pcc_threshold=None, nrmse_threshold=None)
    assert result.ok and result.pcc == pytest.approx(-1.0)  # still measured


def test_two_calls_gate_pcc_and_nrmse_at_different_granularities(expect_error) -> None:
    # PCC per row and NRMSE per (row, head): one call per granularity, each skipping the other metric.
    expected = torch.ones(2, 4, 16)
    expected[..., ::2] = -1.0  # every head the same pattern of +-1
    actual = expected.clone()
    actual[1, 3] *= 1.05  # one head of row 1 is 5% off: its row keeps PCC > 0.999
    assert_accurate(expected, actual, name="per row", pcc_threshold=0.999, nrmse_threshold=None, slice_dim=0)
    with expect_error(AssertionError, "per \\(row, head\\) NRMSE 5.000e-02 at slice 7 of 8 along dim 0 > 2.000e-02"):
        assert_accurate(
            expected.flatten(0, 1),
            actual.flatten(0, 1),
            name="per (row, head)",
            pcc_threshold=None,
            nrmse_threshold=0.02,
            slice_dim=0,
        )


def test_failure_names_the_worst_slice_for_a_negative_slice_dim(expect_error) -> None:
    expected = torch.ones(3, 4)
    actual = expected.clone()
    actual[:, 2] = 2.0
    with expect_error(AssertionError, "NRMSE 1.000e\\+00 at slice 2 of 4 along dim -1"):
        assert_accurate(expected, actual, name="t", pcc_threshold=None, nrmse_threshold=0.5, slice_dim=-1)


# --- NRMSE -------------------------------------------------------------------------------------------------------


def test_nrmse_gate_fails_a_scale_error_that_passes_pcc(expect_error) -> None:
    expected = torch.arange(1024, dtype=torch.float32)
    actual = expected * 2
    assert_accurate(expected, actual, name="t", pcc_threshold=0.999999, nrmse_threshold=None)
    with expect_error(AssertionError, "NRMSE 1.000e\\+00 > 5.000e-02"):
        assert_accurate(expected, actual, name="t", pcc_threshold=0.999, nrmse_threshold=0.05)


def test_slice_dim_gates_the_worst_nrmse_slice(expect_error) -> None:
    expected = torch.ones(8, 64)
    expected[:, ::2] = -1.0  # every head the same pattern of +-1, norm 8
    actual = expected.clone()
    actual[5] *= 1.2  # one head 20% off: whole-tensor NRMSE 0.2 * 8 / sqrt(8 * 64) = 0.0707
    assert_accurate(expected, actual, name="t", pcc_threshold=0.99, nrmse_threshold=0.1)
    with expect_error(AssertionError, "t NRMSE 2.000e-01 at slice 5 of 8 along dim 0 > 1.000e-01"):
        assert_accurate(expected, actual, name="t", pcc_threshold=0.99, nrmse_threshold=0.1, slice_dim=0)


def test_nrmse_is_error_norm_over_expected_norm() -> None:
    expected = torch.tensor([3.0, 4.0])  # norm 5
    actual = torch.tensor([3.0, 5.0])  # error norm 1
    value = nrmse(expected, actual)
    assert value.ndim == 0 and value.item() == pytest.approx(0.2, rel=1e-15)


def test_nrmse_sees_a_uniform_scale_error_that_pcc_does_not() -> None:
    expected = torch.linspace(-1.0, 1.0, 64)
    actual = expected * 0.95
    assert pcc(expected, actual).item() == pytest.approx(1.0, abs=1e-12)
    assert nrmse(expected, actual).item() == pytest.approx(0.05, rel=1e-6)


def test_nrmse_is_reported_per_slice() -> None:
    expected = torch.tensor([[3.0, 4.0], [6.0, 8.0]])  # row norms 5, 10
    actual = expected + torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    torch.testing.assert_close(
        nrmse(expected, actual, slice_dim=0), torch.tensor([0.2, 0.1], dtype=torch.float64), rtol=1e-15, atol=0
    )
    torch.testing.assert_close(
        nrmse(expected, actual, slice_dim=1),
        torch.tensor([0.0, math.sqrt(2 / 80)], dtype=torch.float64),  # column 1: error norm sqrt(2), expected sqrt(80)
    )


def test_nrmse_slicing_a_vector_is_per_element() -> None:
    expected = torch.tensor([2.0, 4.0])
    actual = torch.tensor([2.0, 5.0])
    torch.testing.assert_close(
        nrmse(expected, actual, slice_dim=0), torch.tensor([0.0, 0.25], dtype=torch.float64), rtol=1e-15, atol=0
    )


def test_nrmse_floor_belongs_to_the_whole_golden() -> None:
    expected = torch.tensor([[3.0, 4.0], [0.0, 0.0], [6.0, 8.0], [30.0, 40.0]], dtype=torch.float64)  # 5, 0, 10, 50
    actual = expected + torch.tensor([[0.0, 0.0], [0.0, 0.01], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    floor = nrmse_floor(expected.norm(dim=1))
    assert floor == pytest.approx(0.05, rel=1e-15)  # 1% of the lower median, 5

    whole = nrmse(expected, actual, slice_dim=0)
    window = nrmse(expected[1:], actual[1:], slice_dim=0, floor=floor)

    assert whole[1].item() == window[0].item() == pytest.approx(0.2, rel=1e-12)
    assert whole[0].item() == whole[2].item() == whole[3].item() == 0.0
    # The window's own floor (1% of median(0, 10, 50) = 0.1) would have scored the same token 0.1.
    assert nrmse(expected[1:], actual[1:], slice_dim=0)[0].item() == pytest.approx(0.1, rel=1e-12)


def test_nrmse_of_an_all_zero_golden_is_zero_only_when_exact() -> None:
    assert nrmse(torch.zeros(4), torch.zeros(4)).item() == 0.0
    assert nrmse(torch.zeros(4), torch.full((4,), 1e-6)).item() == math.inf


def test_nrmse_arithmetic_is_float64() -> None:
    expected = torch.tensor([1.0], dtype=torch.float32)
    actual = torch.tensor([1.0 + 2**-23], dtype=torch.float32)  # one FP32 ulp above 1
    assert nrmse(expected, actual).item() == 2**-23


def test_nrmse_rejects_non_finite_and_mismatched_shapes(expect_error) -> None:
    with expect_error(ValueError, "1 non-finite"):
        nrmse(torch.tensor([1.0, 1.0]), torch.tensor([1.0, math.nan]))
    with expect_error(ValueError, "shape"):
        nrmse(torch.zeros(2, 3), torch.zeros(3, 2))


@pytest.mark.parametrize("metric", [pcc, nrmse, gain])
@pytest.mark.parametrize("slice_dim", [2, -3])
def test_metrics_reject_an_out_of_range_slice_dim(metric, slice_dim: int, expect_error) -> None:
    with expect_error(ValueError, "slice_dim"):
        metric(torch.ones(2, 3), torch.ones(2, 3), slice_dim=slice_dim)


@pytest.mark.parametrize("shape", [(2,), (0, 4)], ids=["vector", "empty"])
def test_measure_accuracy_rejects_an_out_of_range_slice_dim(shape: tuple[int, ...], expect_error) -> None:
    with expect_error(ValueError, "slice_dim"):
        measure_accuracy(
            torch.zeros(shape),
            torch.zeros(shape),
            name="t",
            pcc_threshold=0.9,
            nrmse_threshold=None,
            slice_dim=len(shape),
        )


# --- fitted gain ---------------------------------------------------------------------------------------------------


def test_gain_is_the_fitted_scale() -> None:
    assert gain(torch.tensor([1.0, 2.0]), torch.tensor([2.0, 4.0])).item() == pytest.approx(2.0, rel=1e-15)
    # <[3, 5], [3, 4]> / <[3, 4], [3, 4]> = 29 / 25
    assert gain(torch.tensor([3.0, 4.0]), torch.tensor([3.0, 5.0])).item() == pytest.approx(1.16, rel=1e-15)


def test_gain_gate_fails_a_scale_error_that_passes_pcc_and_nrmse(expect_error) -> None:
    expected = torch.linspace(-1.0, 1.0, 64)
    actual = expected * 0.97  # NRMSE 0.03, inside a 0.05 bar
    assert_accurate(expected, actual, name="t", pcc_threshold=0.999999, nrmse_threshold=0.05)
    with expect_error(AssertionError, r"^t gain 0.970000 outside \[0.98, 1.02\]$"):
        assert_accurate(
            expected, actual, name="t", pcc_threshold=0.999999, nrmse_threshold=0.05, gain_band=(0.98, 1.02)
        )


def test_gain_band_names_the_slices_below_and_above_it() -> None:
    expected = torch.ones(4, 8)
    actual = expected * torch.tensor([[1.0], [1.01], [0.95], [1.03]])
    torch.testing.assert_close(
        gain(expected, actual, slice_dim=0), torch.tensor([1.0, 1.01, 0.95, 1.03], dtype=torch.float64)
    )
    result = measure_accuracy(
        expected, actual, name="t", pcc_threshold=None, nrmse_threshold=None, gain_band=(0.98, 1.02), slice_dim=0
    )
    assert result.gain == pytest.approx(0.95)  # the slice farthest from 1
    assert result.failures == (
        "t gain 0.950000 at slice 2 of 4 along dim 0 outside [0.98, 1.02]",
        "t gain 1.030000 at slice 3 of 4 along dim 0 outside [0.98, 1.02]",
    )


def test_gain_band_need_not_contain_one(expect_error) -> None:
    expected = torch.linspace(-1.0, 1.0, 64)
    assert_accurate(
        expected, expected * 0.97, name="t", pcc_threshold=None, nrmse_threshold=None, gain_band=(0.96, 0.98)
    )
    with expect_error(AssertionError, r"^t gain 1.000000 outside \[0.96, 0.98\]$"):
        assert_accurate(expected, expected, name="t", pcc_threshold=None, nrmse_threshold=None, gain_band=(0.96, 0.98))
    with expect_error(ValueError, "gain_band"):
        measure_accuracy(expected, expected, name="t", pcc_threshold=None, nrmse_threshold=None, gain_band=(1.1, 0.9))


def test_gain_of_an_all_zero_golden_is_one_only_when_exact() -> None:
    assert gain(torch.zeros(3), torch.zeros(3)).item() == 1.0
    assert gain(torch.zeros(3), torch.tensor([0.0, 1.0, 0.0])).item() == math.inf


# --- relative L-inf ------------------------------------------------------------------------------------------------


def test_relative_linf_gate_detects_a_local_carry_fault(expect_error) -> None:
    expected = torch.linspace(-1, 1, 1280 * 32).reshape(1280, 32)
    actual = expected.clone()
    actual[640, :] += 0.2
    assert_accurate(expected, actual, name="t", pcc_threshold=0.999, nrmse_threshold=0.05)
    with expect_error(AssertionError, "relative L-inf"):
        assert_accurate(expected, actual, name="t", pcc_threshold=0.999, nrmse_threshold=0.05, linf_threshold=0.25)


def test_relative_linf_is_peak_error_over_expected_rms_in_float64() -> None:
    expected = torch.tensor([3.0, 4.0], dtype=torch.float32)  # RMS sqrt(12.5)
    actual = torch.tensor([3.0, 4.0 + 2**-21], dtype=torch.float32)
    result = measure_accuracy(expected, actual, name="t", pcc_threshold=0.0, nrmse_threshold=None)
    assert result.linf == 2**-21 / math.sqrt(12.5)


def test_relative_linf_honours_slice_dim() -> None:
    expected = torch.tensor([[1.0, -1.0], [10.0, -10.0]])  # row RMS 1 and 10
    actual = expected + torch.tensor([[0.5, 0.0], [1.0, 0.0]])
    whole = measure_accuracy(expected, actual, name="t", pcc_threshold=0.0, nrmse_threshold=None)
    sliced = measure_accuracy(expected, actual, name="t", pcc_threshold=0.0, nrmse_threshold=None, slice_dim=0)
    assert whole.linf == pytest.approx(1.0 / math.sqrt(50.5))
    assert sliced.linf == pytest.approx(0.5)  # row 0: 0.5 / 1, worse than row 1: 1 / 10


def test_relative_linf_of_an_all_zero_golden_is_zero_only_when_exact() -> None:
    def linf(actual: torch.Tensor) -> float:
        return measure_accuracy(torch.zeros(4), actual, name="t", pcc_threshold=0.0, nrmse_threshold=None).linf

    assert linf(torch.zeros(4)) == 0.0
    assert linf(torch.full((4,), 1e-6)) == math.inf


# --- assert_equal --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bitwise", [False, True])
def test_assert_equal_rejects_value_mismatch(bitwise: bool, expect_error) -> None:
    with expect_error(AssertionError, "values differ"):
        assert_equal(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 3.0]), name="t", bitwise=bitwise)


def test_assert_equal_rejects_a_one_ulp_difference(expect_error) -> None:
    expected = torch.tensor([1.0], dtype=torch.float32)
    actual = torch.nextafter(expected, torch.tensor([2.0]))
    with expect_error(AssertionError, "values differ"):
        assert_equal(expected, actual, name="t", bitwise=True)


def test_assert_equal_compares_signed_zeros_by_value_unless_bitwise(expect_error) -> None:
    assert_equal(torch.tensor([0.0]), torch.tensor([-0.0]), name="t")
    with expect_error(AssertionError, "bit patterns differ"):
        assert_equal(torch.tensor([0.0]), torch.tensor([-0.0]), name="t", bitwise=True)


def test_assert_equal_accepts_identical_integer_tensors() -> None:
    assert_equal(torch.arange(4), torch.arange(4), name="t", bitwise=True)
