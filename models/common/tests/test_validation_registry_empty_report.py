# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from models.common.validation_tools import ValidationRegistry


def test_empty_registry_report_and_summary(capsys):
    registry = ValidationRegistry()

    registry.print_report()

    report = capsys.readouterr().out
    assert "Passed: 0 (0.0%)" in report
    assert "Average speedup: 0.00x" in report
    assert registry.get_summary() == {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "pass_rate": 0.0,
        "avg_speedup": 0.0,
    }
