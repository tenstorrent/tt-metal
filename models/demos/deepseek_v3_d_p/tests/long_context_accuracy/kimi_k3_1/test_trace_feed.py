# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 deep layers teacher-fed from the 1M vLLM trace (``trace_cases.TRACE_CASES``: DSA layer 92, MoE layers 12,
48, 84, 92), each on one 4x4 stage, every row scored against the GPU (``run.run_case``: ``LC_STAGE`` / ``LC_CHUNK`` /
``LC_INPUT_CHECK`` progress lines, then one ``LONG_CONTEXT_RESULT=`` line). A local study, not a CI test: it skips
unless ``$TT_K31_TRACE_FEED`` is ``1``, since it reads the 852 GB trace from Weka (~1-2 min a case at 1M on one tray half).

Each case runs on one Galaxy tray half (a [4, 4] mesh, SP on axis 1), as ``run_4x4_stage_tests.sh`` narrows it:

    TT_K31_TRACE_FEED=1 models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh --half top -- \\
        models/demos/deepseek_v3_d_p/tests/long_context_accuracy/kimi_k3_1/test_trace_feed.py \\
        -k "k31-l92-dsa-trace-1044480" -s -vv
"""

from __future__ import annotations

import os

import pytest

from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.long_context_accuracy.run import run_case
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.trace_cases import TRACE_CASES

pytestmark = [
    pytest.mark.skipif(not is_blackhole(), reason="Kimi-K3.1 runs on Blackhole only"),
    pytest.mark.skipif(os.environ.get("TT_K31_TRACE_FEED") != "1", reason="a local study: set TT_K31_TRACE_FEED=1"),
    pytest.mark.timeout(3600),
]


def _params() -> list:
    params = []
    for case in TRACE_CASES:
        mesh_shape, device_params = case.placement.values
        params += [
            pytest.param(case, rows, mesh_shape, device_params, marks=case.placement.marks, id=f"{case.id}-{rows}")
            for rows in case.context_lengths
        ]
    return params


@pytest.mark.parametrize(
    "case, context_len, mesh_device, device_params", _params(), indirect=["mesh_device", "device_params"]
)
def test_k31_trace_feed(case, context_len, mesh_device, device_params) -> None:
    result = run_case(case, context_len, mesh_device, case.checkpoint())
    assert result.passed, result.violations
