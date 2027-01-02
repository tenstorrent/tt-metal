# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys

import pytest

ENV_NAMES = (
    "TT_METAL_TRACE_ALLOC_TRACKING",
    "TT_METAL_TRACE_ALLOC_TRACEBACKS",
    "TT_METAL_TRACE_ALLOC_REFERRER_DEPTH",
    "TT_METAL_TRACE_ALLOC_SKIP_PROGRAM_CACHE",
)

READ_CONFIG_SCRIPT = """
import json
from ttnn.tools.trace_allocation_tracker import (
    TRACE_ALLOC_DIAGNOSTICS,
    TRACE_ALLOC_OVERLAP,
    TRACE_ALLOC_REFERRER_DEPTH,
    TRACE_ALLOC_TRACKING,
)
print(json.dumps({
    'tracking': TRACE_ALLOC_TRACKING,
    'diagnostics': TRACE_ALLOC_DIAGNOSTICS,
    'depth': TRACE_ALLOC_REFERRER_DEPTH,
    'overlap': TRACE_ALLOC_OVERLAP,
}))
"""


def run_config_script(env_overrides, check=True):
    env = os.environ.copy()
    for name in ENV_NAMES:
        env.pop(name, None)
    env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-c", READ_CONFIG_SCRIPT], env=env, text=True, capture_output=True, check=check
    )


def read_config(env_overrides):
    return json.loads(run_config_script(env_overrides).stdout.splitlines()[-1])


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, {"tracking": False, "diagnostics": False, "depth": 10, "overlap": False}),
        (
            {"TT_METAL_TRACE_ALLOC_TRACEBACKS": "1"},
            {"tracking": False, "diagnostics": False, "depth": 10, "overlap": False},
        ),
        (
            {"TT_METAL_TRACE_ALLOC_TRACKING": "1"},
            {"tracking": True, "diagnostics": False, "depth": 10, "overlap": False},
        ),
        (
            {"TT_METAL_TRACE_ALLOC_TRACKING": "1", "TT_METAL_TRACE_ALLOC_TRACEBACKS": "1"},
            {"tracking": True, "diagnostics": True, "depth": 10, "overlap": False},
        ),
        (
            {
                "TT_METAL_TRACE_ALLOC_TRACKING": "1",
                "TT_METAL_TRACE_ALLOC_TRACEBACKS": "1",
                "TT_METAL_TRACE_ALLOC_REFERRER_DEPTH": "4",
            },
            {"tracking": True, "diagnostics": True, "depth": 4, "overlap": False},
        ),
        (
            {"TT_METAL_TRACE_ALLOC_TRACKING": "0"},
            {"tracking": False, "diagnostics": False, "depth": 10, "overlap": False},
        ),
        (
            {"TT_METAL_TRACE_ALLOC_TRACKING": "all"},
            {"tracking": True, "diagnostics": False, "depth": 10, "overlap": False},
        ),
        (
            {"TT_METAL_TRACE_ALLOC_TRACKING": "overlap"},
            {"tracking": True, "diagnostics": False, "depth": 10, "overlap": True},
        ),
        (
            {"TT_METAL_TRACE_ALLOC_TRACKING": "Overlap", "TT_METAL_TRACE_ALLOC_TRACEBACKS": "1"},
            {"tracking": True, "diagnostics": True, "depth": 10, "overlap": True},
        ),
    ],
)
def test_trace_allocation_tracker_config_is_captured_at_startup(env, expected):
    assert read_config(env) == expected


# A value is a whole word: "1typo" or "10" is not 1, and "overlapping" is not overlap.
@pytest.mark.parametrize("mode", ["overlapping", "1typo", "10", "allx", "yes"])
def test_unknown_tracking_mode_is_rejected(mode):
    result = run_config_script({"TT_METAL_TRACE_ALLOC_TRACKING": mode}, check=False)
    assert result.returncode != 0
    assert f"TT_METAL_TRACE_ALLOC_TRACKING={mode} is not a tracking mode" in result.stderr


def test_invalid_referrer_depth_uses_default():
    assert (
        read_config(
            {
                "TT_METAL_TRACE_ALLOC_TRACKING": "1",
                "TT_METAL_TRACE_ALLOC_TRACEBACKS": "1",
                "TT_METAL_TRACE_ALLOC_REFERRER_DEPTH": "invalid",
            }
        )["depth"]
        == 10
    )


def test_disabled_tracking_uses_direct_execute_trace_binding():
    env = os.environ.copy()
    for name in ENV_NAMES:
        env.pop(name, None)
    result = subprocess.run(
        [sys.executable, "-c", "import ttnn; print(ttnn.execute_trace is ttnn._ttnn_execute_trace)"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.strip().endswith("True")
