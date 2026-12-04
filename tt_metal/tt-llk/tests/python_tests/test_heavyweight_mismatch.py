# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side guards for the heavyweight golden's mismatch report.

The report has to agree with ``passed_test`` about which datums fail, and
non-finite values are where that is easiest to get wrong.
"""

import math
import re

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.golden_generator.heavyweight.mismatch import describe_mismatch
from helpers.utils import (
    MXFP_COMPARE_PARAMS,
    mxfp_block_aware_compare,
    passed_test,
    pcc_threshold,
)

N = 64
SUMMARY = re.compile(
    r"(\d+) / (\d+) datums differ(?:, of which (\d+) (?:exceed|are outside))?"
)
#: A row of the worst-datums table, found by its shape rather than a line index,
#: so adding a line to the report's header does not break every test here.
ROW = re.compile(r"^ {4,}(\d+) +(\d+) ", re.MULTILINE)


def _summary(golden, actual, output_format=DataFormat.MxFp8R):
    report = describe_mismatch(golden, actual, output_format=output_format)
    differ, _, over = SUMMARY.search(report).groups()
    return report, int(differ), None if over is None else int(over)


def _pair(golden_value, actual_value):
    golden = torch.ones(N)
    actual = torch.ones(N)
    golden[5], actual[5] = golden_value, actual_value
    return golden, actual


NAN, INF = math.nan, math.inf


@pytest.mark.parametrize(
    "golden_value, actual_value",
    [(NAN, 1.0), (1.0, NAN), (INF, 1.0), (INF, -INF), (NAN, INF)],
    ids=["nan_golden", "nan_device", "inf_vs_finite", "inf_vs_minus_inf", "nan_vs_inf"],
)
def test_a_non_finite_mismatch_is_counted_and_listed(golden_value, actual_value):
    report, differ, over = _summary(*_pair(golden_value, actual_value))
    assert (differ, over) == (1, 1)
    assert ROW.search(report).group(1) == "5"


@pytest.mark.parametrize("value", [NAN, INF, -INF], ids=["nan", "inf", "minus_inf"])
def test_matching_non_finites_agree(value):
    _, differ, over = _summary(*_pair(value, value))
    assert (differ, over) == (0, 0)


def test_a_non_mx_format_counts_non_finite_mismatches_too():
    """A NaN golden against a finite device value is a failure, not just a
    difference: isclose rejects it and the both-NaN carve-out does not apply."""
    _, differ, over = _summary(*_pair(NAN, 1.0), output_format=DataFormat.Float16_b)
    assert (differ, over) == (1, 1)


@pytest.mark.parametrize(
    "output_format", list(MXFP_COMPARE_PARAMS), ids=lambda f: f.name
)
def test_the_failure_count_matches_the_comparator(output_format):
    """Finite noise of a few steps plus planted non-finite pairs, both matching and not."""
    g = torch.Generator().manual_seed(0)
    golden = torch.randn(1024, generator=g) * 4
    actual = golden * (1 + torch.randn(1024, generator=g) * 0.2)
    golden[[3, 40, 77]] = torch.tensor([NAN, INF, INF])
    actual[[3, 40, 77]] = torch.tensor([NAN, INF, -INF])  # match, match, mismatch
    golden[100], actual[100] = 2.0, NAN

    mantissa_bits, max_steps, max_normal, min_subnormal = MXFP_COMPARE_PARAMS[
        output_format
    ]
    valid = mxfp_block_aware_compare(
        golden, actual, mantissa_bits, max_steps, max_normal, min_subnormal
    )
    _, _, over = _summary(golden, actual, output_format)
    assert over == int((~valid).sum())


# ---------------------------------------------------------------------------
# The no-lattice branch: Float16/Float16_b, which is what the device tests use


def test_a_format_without_a_lattice_counts_the_datums_that_actually_fail():
    """Differing is not failing. `passed_test` judges these formats with
    torch.isclose at the format's tolerance, so the report has to count the
    same thing or the top of its table reads as the cause when it is noise."""
    golden = torch.ones(N, dtype=torch.bfloat16)
    actual = golden.clone()
    actual[0] = 2.0  # outside atol=0.05
    actual[1] = 1.0 + 2**-7  # one bf16 ULP: differs, but passes
    report, differ, over = _summary(golden, actual, output_format=DataFormat.Float16_b)
    assert (differ, over) == (2, 1)
    assert "atol=0.05" in report and "rtol=0.05" in report
    assert f"threshold {pcc_threshold(DataFormat.Float16_b)}" in report


def test_the_no_lattice_branch_says_the_ranking_can_mislead():
    """With rtol in play a large passing datum can outrank a small failing one,
    so the report says so rather than letting the order imply a verdict."""
    golden = torch.ones(N, dtype=torch.bfloat16)
    actual = golden.clone()
    actual[0] = 1.5
    report, _, _ = _summary(golden, actual, output_format=DataFormat.Float16_b)
    assert "by absolute error" in report
    assert "can outrank" in report


# ---------------------------------------------------------------------------
# What the ranking and the Dest column are for


def test_the_table_ranks_by_lattice_steps_not_absolute_error():
    """The two orders disagree here, which is the whole reason for the column.

    Index 10 is off by 16 and index 20 by 1, but at MxFp8R the step at magnitude
    80 is 16 and at magnitude 2 it is 0.5, so the small error is the worse one.
    """
    golden, actual = torch.ones(N), torch.ones(N)
    golden[10], actual[10] = 64.0, 80.0
    golden[20], actual[20] = 1.0, 2.0
    report, differ, _ = _summary(golden, actual)
    assert differ == 2
    assert [row[0] for row in ROW.findall(report)] == ["20", "10"]


@pytest.mark.parametrize(
    "dest_above_floor, verdict",
    [(True, "does not explain them"), (False, "consistent with Dest FTZ")],
    ids=["above_floor", "below_floor"],
)
def test_device_zeros_are_judged_against_the_dest_format_s_floor(
    dest_above_floor, verdict
):
    """A device zero against a nonzero golden is the one case the golden's Dest
    settles. Hardware writes no denormal, so a golden Dest at or above the Dest
    format's smallest normal rules Dest flush-to-zero out as the explanation."""
    golden, actual, dest = torch.zeros(N), torch.zeros(N), torch.zeros(N)
    golden[3] = dest[3] = 1e-30 if dest_above_floor else 1e-40
    golden[7] = dest[7] = 1e-40
    report = describe_mismatch(
        golden,
        actual,
        output_format=DataFormat.Float16_b,
        dest=dest,
        dest_format=DataFormat.Float16_b,
    )
    assert "golden dest" in report
    assert f"for {1 if dest_above_floor else 0} of them" in report
    assert verdict in report


def test_a_dest_of_the_wrong_length_says_so_instead_of_vanishing():
    """The column is dropped either way, but silently dropping it leaves the
    caller who collected the Dest wondering where it went."""
    golden, actual = torch.ones(N), torch.zeros(N)
    report = describe_mismatch(
        golden, actual, output_format=DataFormat.Float16_b, dest=torch.zeros(N // 2)
    )
    assert "golden dest ignored" in report
    assert f"{N // 2} datums against {N} compared" in report


@pytest.mark.parametrize(
    "output_format",
    [DataFormat.Float16_b, DataFormat.Bfp8_b, DataFormat.Bfp4_b, DataFormat.Bfp2_b],
    ids=lambda f: f.name,
)
def test_the_report_quotes_the_pcc_gate_that_actually_ran(output_format):
    """Three formats do not take the default, and they are the block floats,
    which is the branch this line sits in. Quoting 0.99 at someone debugging a
    Bfp4_b disagreement points them at a gate that was never applied."""
    golden = torch.ones(N, dtype=torch.bfloat16)
    actual = golden.clone()
    actual[0] = 2.0
    report = describe_mismatch(golden, actual, output_format=output_format)
    assert f"threshold {pcc_threshold(output_format)}" in report


def _three_ulp_out(count=20, scale=0.001):
    """Lanes a step budget fails and the tolerance it replaces passes.

    Small magnitudes, where one representable step is ~1e-5 against an atol of
    0.05, so the two gates reach opposite verdicts on the same tensors.
    """
    golden = (torch.randn(N, generator=torch.Generator().manual_seed(1)) * scale).to(
        torch.bfloat16
    )
    actual = golden.clone()
    actual.view(torch.int16)[:count] += 3
    return golden, actual


def test_a_step_budget_report_counts_the_lanes_the_budget_failed():
    """Without the budget the report described the tolerance instead, and said
    zero datums failed on a run that failed."""
    golden, actual = _three_ulp_out()
    assert not passed_test(
        golden.clone(), actual.clone(), DataFormat.Float16_b, max_ulp=1
    )
    report = describe_mismatch(
        golden, actual, output_format=DataFormat.Float16_b, max_ulp=1
    )
    assert "20 are more than 1 representable step" in report
    # Naming them as skipped is the point. Quoting a number for either is not.
    assert "atol=" not in report and "threshold" not in report


def test_a_step_budget_report_names_no_gate_that_did_not_run():
    """`max_ulp` skips the tolerance check and PCC in passed_test, so a report
    quoting either sends someone to a gate that never ran."""
    golden, actual = _three_ulp_out()
    report = describe_mismatch(
        golden, actual, output_format=DataFormat.Float16_b, max_ulp=1
    )
    assert "replaces the tolerance and PCC gates" in report
    assert "rtol=" not in report and "threshold" not in report


def test_without_a_budget_the_report_is_unchanged():
    """The budget is opt-in, so the tolerance wording has to survive its absence."""
    golden, actual = _three_ulp_out()
    report = describe_mismatch(golden, actual, output_format=DataFormat.Float16_b)
    assert "atol=0.05" in report and "rtol=0.05" in report
    assert "representable step" not in report


@pytest.mark.parametrize("iterations", [1, 2, 4])
def test_the_report_compounds_the_gate_over_l1_to_l1_iterations(iterations):
    """Bfp8_b's gate is pow(0.99, n). Quoting the uncompounded 0.99 after an
    iterated run overstates the bar the comparator actually applied."""
    golden = torch.ones(N, dtype=torch.bfloat16)
    actual = golden.clone()
    actual[0] = 2.0
    report = describe_mismatch(
        golden,
        actual,
        output_format=DataFormat.Bfp8_b,
        L1_to_L1_iterations=iterations,
    )
    assert f"threshold {pcc_threshold(DataFormat.Bfp8_b, iterations)}" in report
