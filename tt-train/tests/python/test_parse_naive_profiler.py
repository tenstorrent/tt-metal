# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host tests for tt-train/tools/profiling/parse_naive_profiler.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MODULE_PATH = _REPO_ROOT / "tt-train" / "tools" / "profiling" / "parse_naive_profiler.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("parse_naive_profiler", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _log(events):
    return [f"[NAIVE_PROFILER] {marker} timestamp_us={ts}\n" for marker, ts in events]


def test_parse_sums_every_micro_step_with_gradient_accumulation():
    module = _load_module()
    lines = _log(
        [
            ("dataloader_step_done", 0),
            ("unrelated_marker", 500),
            ("forward_pass_done", 1000),
            ("backward_pass_done", 3000),
            ("dataloader_step_done", 4000),
            ("forward_pass_done", 5000),
            ("backward_pass_done", 7000),
            ("gradient_sync_done", 8000),
            ("optimizer_step_done", 9000),
            ("iteration_1", 10000),
            ("dataloader_step_done", 12000),
            ("forward_pass_done", 13000),
            ("backward_pass_done", 15000),
            ("dataloader_step_done", 16000),
            ("forward_pass_done", 17000),
            ("backward_pass_done", 19000),
            ("gradient_sync_done", 20000),
            ("optimizer_step_done", 21000),
            ("iteration_2", 22000),
        ]
    )

    steps = module.parse(lines)

    assert steps[0]["forward_ms"] == 2.0
    assert steps[0]["backward_ms"] == 4.0
    assert steps[0]["gradient_sync_ms"] == 1.0
    assert steps[0]["optimizer_ms"] == 1.0
    assert steps[0]["other_ms"] == 1.0
    assert steps[0]["total_ms"] == 9.0
    assert steps[1]["forward_ms"] == 2.0
    assert steps[1]["backward_ms"] == 4.0
    assert steps[1]["gradient_sync_ms"] == 1.0
    assert steps[1]["optimizer_ms"] == 1.0
    assert steps[1]["other_ms"] == 4.0
    assert steps[1]["total_ms"] == 12.0


def test_parse_single_micro_step_timings_unchanged():
    module = _load_module()
    lines = _log(
        [
            ("dataloader_step_done", 0),
            ("forward_pass_done", 1000),
            ("backward_pass_done", 3000),
            ("gradient_sync_done", 4000),
            ("optimizer_step_done", 5000),
            ("iteration_1", 6000),
            ("dataloader_step_done", 8000),
            ("forward_pass_done", 9000),
            ("backward_pass_done", 11000),
            ("gradient_sync_done", 12000),
            ("optimizer_step_done", 13000),
            ("iteration_2", 14000),
        ]
    )

    steps = module.parse(lines)

    assert steps[0]["forward_ms"] == 1.0
    assert steps[0]["backward_ms"] == 2.0
    assert steps[0]["gradient_sync_ms"] == 1.0
    assert steps[0]["optimizer_ms"] == 1.0
    assert "other_ms" not in steps[0]
    assert steps[0]["total_ms"] == 5.0
    assert steps[1]["other_ms"] == 3.0
    assert steps[1]["total_ms"] == 8.0
