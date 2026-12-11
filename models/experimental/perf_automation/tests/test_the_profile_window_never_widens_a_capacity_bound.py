# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The depth bridge's token window may narrow a profile, never widen one something already narrowed.

GLM-5.3-Flash on a 32-chip BH Galaxy, 2026-12-08: the capacity bridge measured too many op invocations
per step and scaled the profiled OSL to 2, then the depth bridge's PERF_MCP_PROFILE_ENV (token_window
of coverage depth 4) was laid over it with a plain update and the capture ran 4 decode passes. Both are
upper bounds on the same capture, so the smaller one is the one that holds. Every run where the bridge
was already the smaller bound (the remeasure loop's declared 128, or no window at all) is unchanged.
"""

import json
from pathlib import Path

import pytest

from agent import probes
from agent.layer_depth import TOKENS_ENV, apply_profile_env


@pytest.mark.parametrize(
    "earlier, bridge, expected",
    [
        ("2", "4", "2"),  # a capacity bound below the bridge's window holds
        ("128", "4", "4"),  # the declared OSL is wider: the bridge narrows it, as before
        (None, "4", "4"),  # nothing earlier: the bridge's window, as before
        ("2", None, "2"),  # the bridge carries no window: the earlier one stays
        ("abc", "4", "4"),  # not a number: overlaid exactly as a plain update did
        ("0", "4", "4"),  # 0 is no window, not a window of zero passes
    ],
)
def test_the_smaller_window_wins(earlier, bridge, expected):
    env = {} if earlier is None else {TOKENS_ENV: earlier}
    overlay = {"SOME_DEPTH_VAR": "3"} | ({} if bridge is None else {TOKENS_ENV: bridge})
    apply_profile_env(env, overlay)
    assert env[TOKENS_ENV] == expected
    assert env["SOME_DEPTH_VAR"] == "3", "a non-window key was not overlaid"


def test_the_overlay_itself_is_not_modified():
    overlay = {TOKENS_ENV: "4"}
    apply_profile_env({TOKENS_ENV: "2"}, overlay)
    assert overlay == {TOKENS_ENV: "4"}


def _profiled_env(tmp_path, monkeypatch, collect, process_window, bridge_window):
    if process_window is None:
        monkeypatch.delenv(TOKENS_ENV, raising=False)
    else:
        monkeypatch.setenv(TOKENS_ENV, process_window)
    monkeypatch.setenv("PERF_MCP_PROFILE_ENV", json.dumps({TOKENS_ENV: bridge_window}))
    seen = []

    def execute(cmd, cwd, env, timeout_s, log_path):
        seen.append(dict(env))
        d = Path(cmd[cmd.index("-o") + 1]) / "reports" / "ts"
        d.mkdir(parents=True, exist_ok=True)
        (d / "ops_perf_results_x.csv").write_text("OP CODE\nMatmul\n")
        Path(log_path).write_text("1 passed\n")
        return 0

    rp = probes.make_run_profiled(
        tmp_path, "t.py", "S128", execute=execute, collect_runner=collect, device_reset=lambda **kw: True
    )
    rp("e2e", 1, 128, tmp_path / "profiles", 0)
    return seen[0][TOKENS_ENV]


@pytest.mark.usefixtures("quiet_profiler_probes")
def test_the_profiled_run_keeps_the_capacity_bound(tmp_path, monkeypatch, one_collected_test):
    """The baseline path: the capacity bridge set the window in the process, the depth bridge's is wider."""
    assert _profiled_env(tmp_path, monkeypatch, one_collected_test, "2", "4") == "2"


@pytest.mark.usefixtures("quiet_profiler_probes")
def test_the_profiled_run_still_takes_a_narrower_bridge_window(tmp_path, monkeypatch, one_collected_test):
    assert _profiled_env(tmp_path, monkeypatch, one_collected_test, "128", "4") == "4"
    assert _profiled_env(tmp_path, monkeypatch, one_collected_test, None, "4") == "4"
