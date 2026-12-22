# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the tt-train log step summary parser."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
ANALYZE_STEPS = REPO_ROOT / "tt-train" / "scripts" / "analyze_steps.py"


def test_find_step_summaries_parses_scientific_mfu():
    log = "Step: 1, Loss: 1.234567, Time: 12.34 ms, TPS: 100, TFLOPS: 0.001, MFU: 1.23e-05%\n"
    find_step_summaries = runpy.run_path(str(ANALYZE_STEPS))["find_step_summaries"]
    [row] = find_step_summaries(log)
    assert row["mfu"] == pytest.approx(1.23e-05)
