# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import csv

import pytest

from tt_py_test_utils_common.perf.device_perf_utils import check_device_perf, check_device_perf_results


THROUGHPUT = "AVG DEVICE KERNEL SAMPLES/S"


def test_run_allows_improved_throughput():
    bounds = check_device_perf({THROUGHPUT: 120}, 0.1, {THROUGHPUT: 100}, assert_on_fail=True)
    assert bounds[f"Lower Threshold {THROUGHPUT}"] == pytest.approx(90)
    assert bounds[f"Upper Threshold {THROUGHPUT}"] == pytest.approx(110)


@pytest.mark.parametrize("column, measured", [(THROUGHPUT, 80), ("AVG DEVICE KERNEL DURATION [ns]", 120)])
def test_run_still_rejects_regressions(expect_error, column, measured):
    with expect_error(AssertionError, "outside of expected range"):
        check_device_perf({column: measured}, 0.1, {column: 100}, assert_on_fail=True)


def write_report(path, measurements):
    columns = ["Model", "Setting", THROUGHPUT, f"Lower Threshold {THROUGHPUT}", f"Upper Threshold {THROUGHPUT}"]
    with path.open("w", newline="") as report:
        writer = csv.writer(report)
        writer.writerows([["branch"], ["commit"], columns])
        for index, measured in enumerate(measurements):
            writer.writerow([f"model{index}", "decode", measured, 90, 110])
    return columns


def test_report_allows_improved_throughput(tmp_path):
    path = tmp_path / "perf.csv"
    columns = write_report(path, [120, 100])
    check_device_perf_results(path, columns, [THROUGHPUT])


def test_report_rejects_slow_model_alongside_fast_model(tmp_path, expect_error):
    path = tmp_path / "perf.csv"
    columns = write_report(path, [120, 80])
    with expect_error(AssertionError, "too slow"):
        check_device_perf_results(path, columns, [THROUGHPUT])
