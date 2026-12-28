# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Regression tests for the comp_pcc constant-tensor false-pass fix.

Before the fix, np.ma.corrcoef on a constant tensor returned a masked matrix
and np.min returned the diagonal 1.0 instead of the undefined off-diagonal
value, causing a silent false-pass for one-constant-vs-random comparisons.
"""

import math
import pytest
import torch

from tt_py_test_utils_common.utility_functions import comp_pcc


class TestCompPccConstantTensor:
    """comp_pcc must not return 1.0 when one tensor is constant and the other varies."""

    def test_one_constant_vs_random_fails(self):
        """Golden is constant, calculated is random: should fail (not silently pass at 1.0)."""
        golden = torch.ones(32, 32)
        calculated = torch.randn(32, 32)
        passing, pcc_val = comp_pcc(golden, calculated, pcc=0.99)
        assert not passing, f"Expected failure but got passing=True, pcc={pcc_val}"
        # pcc_val is the allclose result (0.0), not the false 1.0
        assert pcc_val != 1.0, f"pcc_val should not be 1.0 for non-matching constant vs random"

    def test_random_vs_one_constant_fails(self):
        """Calculated is constant, golden is random: should fail."""
        golden = torch.randn(32, 32)
        calculated = torch.ones(32, 32) * 5.0
        passing, pcc_val = comp_pcc(golden, calculated, pcc=0.99)
        assert not passing, f"Expected failure but got passing=True, pcc={pcc_val}"

    def test_both_constant_same_value_passes(self):
        """Both tensors identical constants: should pass (allclose is True)."""
        golden = torch.full((16, 16), 3.14)
        calculated = torch.full((16, 16), 3.14)
        passing, pcc_val = comp_pcc(golden, calculated, pcc=0.99)
        assert passing, f"Expected pass for identical constants but got passing=False, pcc={pcc_val}"

    def test_both_constant_different_values_fails(self):
        """Both tensors constant but different values: should fail (allclose is False)."""
        golden = torch.full((16, 16), 1.0)
        calculated = torch.full((16, 16), 2.0)
        passing, pcc_val = comp_pcc(golden, calculated, pcc=0.99)
        assert not passing, f"Expected failure for mismatched constants but got passing=True, pcc={pcc_val}"

    def test_normal_nonconstant_tensors_pass(self):
        """Sanity: normal correlated tensors should still pass."""
        golden = torch.linspace(0, 1, 1024)
        calculated = golden + torch.randn(1024) * 0.001
        passing, pcc_val = comp_pcc(golden, calculated, pcc=0.99)
        assert passing, f"Expected high-PCC tensors to pass but got passing=False, pcc={pcc_val}"
        assert pcc_val > 0.99, f"Expected pcc > 0.99, got {pcc_val}"

    def test_rtol_atol_forwarded_for_close_constants(self):
        """Caller-supplied rtol/atol must reach the allclose fallback for constant tensors."""
        golden = torch.full((32,), 1.0)
        calculated = torch.full((32,), 1.0 + 5e-4)  # within atol=1e-3 but outside default atol=1e-4
        # With tight defaults it should fail
        passing_tight, _ = comp_pcc(golden, calculated, pcc=0.99, rtol=1e-05, atol=1e-04)
        assert not passing_tight, "Expected failure with tight atol"
        # With relaxed atol it should pass
        passing_relaxed, _ = comp_pcc(golden, calculated, pcc=0.99, rtol=1e-05, atol=1e-03)
        assert passing_relaxed, "Expected pass with relaxed atol"

    def test_nan_pcc_returns_float_not_masked(self):
        """pcc_val must be a plain Python float in all cases (no MaskedConstant)."""
        golden = torch.ones(64)
        calculated = torch.ones(64) * 2.0
        passing, pcc_val = comp_pcc(golden, calculated, pcc=0.99)
        assert isinstance(pcc_val, float), f"Expected float, got {type(pcc_val)}: {pcc_val}"
        assert not math.isnan(pcc_val), "pcc_val should not be NaN"

    def test_large_magnitude_float32_tensors_use_float64_correlation(self):
        """ldexp-scale outputs overflow float32 sum-of-squares; PCC must not fall back to allclose."""
        torch.manual_seed(0)
        golden = torch.randn(64, 128, dtype=torch.float32) * 1e19
        calculated = golden + torch.randn(64, 128, dtype=torch.float32) * 1e15
        passing, pcc_val = comp_pcc(golden, calculated, pcc=0.99)
        assert passing, f"Expected high-PCC large-magnitude tensors to pass, got pcc={pcc_val}"
        assert pcc_val > 0.99, f"Expected pcc > 0.99, got {pcc_val}"


def _bf16(*values):
    return torch.tensor(values, dtype=torch.bfloat16)


class TestCompPccLowPrecisionConstantTensor:
    """PCC is undefined for constant tensors (every single-element tensor included), so comp_pcc
    falls back to allclose. For 16-bit floats that fallback must accept a result a few ULP from the
    golden -- the default rtol is float32-grade -- while still rejecting wrong results, including
    small-magnitude ones, which only the caller's atol may absorb."""

    @pytest.mark.parametrize(
        "golden, calculated",
        [
            pytest.param(_bf16(-0.63671875), _bf16(-0.6328125), id="bf16_single_1ulp"),
            pytest.param(_bf16(0.99609375), _bf16(0.98828125), id="bf16_single_2ulp_near_one"),
            pytest.param(_bf16(*[0.5] * 8), _bf16(*[0.50390625] * 8), id="bf16_constant_1ulp"),
            pytest.param(
                torch.tensor([0.6367], dtype=torch.float16),
                torch.tensor([0.6362], dtype=torch.float16),
                id="fp16_single_1ulp",
            ),
            # The common ttnn pairing: a float32 torch golden against a bfloat16 device result.
            # 3.7 has no exact bfloat16 form; 3.703125 is its correctly rounded value.
            pytest.param(
                torch.full((1, 1, 32, 32), 3.7),
                torch.full((1, 1, 32, 32), 3.703125).bfloat16(),
                id="fp32_golden_bf16_result_constant",
            ),
            pytest.param(torch.tensor([-0.6363]), _bf16(-0.6328125), id="fp32_golden_bf16_result_single"),
            pytest.param(_bf16(-0.63671875), torch.tensor([-0.6328125]), id="bf16_golden_fp32_result_single"),
        ],
    )
    def test_few_ulp_constant_result_passes(self, golden, calculated):
        passing, pcc_val = comp_pcc(golden, calculated, pcc=0.999)
        assert passing, f"a {golden.dtype} result a few ULP from the golden must pass, got pcc={pcc_val}"

    @pytest.mark.parametrize(
        "golden, calculated",
        [
            pytest.param(_bf16(0.63671875), _bf16(-0.63671875), id="wrong_sign"),
            pytest.param(_bf16(0.5), _bf16(0.0), id="golden_nonzero_result_zero"),
            pytest.param(_bf16(0.5), _bf16(0.55), id="ten_percent_off"),
            pytest.param(_bf16(0.001), _bf16(0.02), id="small_magnitude_wrong"),
            pytest.param(_bf16(0.0), _bf16(0.01), id="golden_zero_result_small"),
            pytest.param(torch.tensor([0.5]), _bf16(0.55), id="fp32_golden_bf16_result_ten_percent_off"),
            pytest.param(torch.tensor([0.001]), _bf16(0.02), id="fp32_golden_bf16_result_small_magnitude_wrong"),
            pytest.param(
                torch.full((1, 1, 32, 32), 3.7),
                torch.full((1, 1, 32, 32), -3.703125).bfloat16(),
                id="fp32_golden_bf16_result_wrong_sign",
            ),
        ],
    )
    def test_wrong_constant_result_fails(self, golden, calculated):
        passing, pcc_val = comp_pcc(golden, calculated, pcc=0.999)
        assert not passing, f"a wrong {golden.dtype} result must fail, got pcc={pcc_val}"

    def test_float32_tolerance_unchanged(self):
        """float32 keeps the caller's float32-grade tolerance: a bfloat16-sized error fails."""
        passing, _ = comp_pcc(torch.tensor([0.5]), torch.tensor([0.5039]), pcc=0.999)
        assert not passing
        passing, _ = comp_pcc(torch.tensor([0.123456]), torch.tensor([0.1234565]), pcc=0.999)
        assert passing


class TestCompPccTinyValues:
    """The products of tiny values must not underflow and turn the PCC into inf (#70818)."""

    # 9e-39 is subnormal in float32; the square of 1e-21 is.
    @pytest.mark.parametrize("scale", [9e-39, 1e-21])
    @pytest.mark.parametrize("tiny_golden", [False, True])
    def test_unrelated_tiny_tensor_fails(self, scale, tiny_golden):
        big = torch.rand(32, 32, generator=torch.Generator().manual_seed(0)) * 20 + 0.6
        tiny = torch.rand(32, 32, generator=torch.Generator().manual_seed(1)) * scale
        golden, calculated = (tiny, big) if tiny_golden else (big, tiny)
        expected = torch.corrcoef(torch.stack([golden.flatten(), calculated.flatten()]).double())[0, 1].item()

        passing, pcc_val = comp_pcc(golden, calculated, pcc=0.99)
        assert not passing, f"Expected failure but got passing=True, pcc={pcc_val}"
        assert pcc_val == pytest.approx(expected, abs=1e-6)

    @pytest.mark.parametrize("scale", [9e-39, 1e-21])
    def test_same_tiny_data_passes(self, scale):
        golden = torch.rand(32, 32, generator=torch.Generator().manual_seed(0))
        passing, pcc_val = comp_pcc(golden, golden * scale, pcc=0.99)
        assert passing, f"Expected pass but got passing=False, pcc={pcc_val}"
        assert pcc_val == pytest.approx(1.0, abs=1e-6)

    def test_proportional_smallest_subnormals_pass(self):
        """The mean of these values isn't representable in float32, so centering must be done in float64."""
        golden = torch.tensor([1.0, 1.0, 1.0, 2.0])
        passing, pcc_val = comp_pcc(golden, golden * 2**-149, pcc=0.99)
        assert passing, f"Expected pass but got passing=False, pcc={pcc_val}"
        assert pcc_val == pytest.approx(1.0, abs=1e-6)

    def test_unrelated_tiny_float16_fails(self):
        """float16 squares of values near 1e-6 underflow too."""
        golden = (torch.rand(32, 32, generator=torch.Generator().manual_seed(0)) * 2e-6).half()
        calculated = (torch.rand(32, 32, generator=torch.Generator().manual_seed(1)) * 2e-6).half()
        expected = torch.corrcoef(torch.stack([golden.flatten(), calculated.flatten()]).double())[0, 1].item()

        passing, pcc_val = comp_pcc(golden, calculated, pcc=0.99)
        assert not passing, f"Expected failure but got passing=True, pcc={pcc_val}"
        assert pcc_val == pytest.approx(expected, abs=1e-6)

    def test_float64_inputs_unchanged(self):
        """The float64 retry must not center the caller's float64 tensors in place."""
        # Squares of 1e-170 underflow in float64, so this takes the retry.
        golden = torch.tensor([1.0, -1.0, 1.0, 3.0], dtype=torch.float64) * 1e-170
        calculated = torch.tensor([1.0, -1.0, 1.0, 2.9], dtype=torch.float64) * 1e-170
        golden_before, calculated_before = golden.clone(), calculated.clone()

        passing, pcc_val = comp_pcc(golden, calculated, pcc=0.99)
        assert torch.equal(golden, golden_before)
        assert torch.equal(calculated, calculated_before)
        assert passing, f"Expected pass but got passing=False, pcc={pcc_val}"
