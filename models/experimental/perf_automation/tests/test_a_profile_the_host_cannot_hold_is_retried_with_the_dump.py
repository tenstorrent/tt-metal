# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A profiled run the kernel OOM-killed is re-run once with the device markers dumped as read.

GLM-5.3-Flash on a 32-chip BH Galaxy, 2026-12-07: three profiles were killed at ~408 GB resident (the
host holds every marker of every chip until exit) and left no CSV, so the run measured nothing. The
remedy existed (tracy's mid-run dump) but is off by default because it is slow, and the old automatic
retry keyed on an exit code that cannot tell an OOM from a reaper's SIGKILL. The kernel's own per-
cgroup OOM-kill count can: a reaper never moves it. These pin the retry on that count, and that every
run that did not need it is unchanged.
"""

import subprocess
from pathlib import Path

import pytest

from agent import device_recovery as dr
from agent import probes

_MID_RUN_FLAG = "--dump-device-data-mid-run"


def _collect_one(cmd, cwd, env=None, capture_output=None, text=None, timeout=None):
    return subprocess.CompletedProcess(cmd, 0, "t.py::test_full[S128]\n1 test collected in 0.1s\n", "")


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    probes._NODE_ID_CACHE.clear()
    monkeypatch.setattr(probes, "_await_cool", lambda *a, **k: None)
    monkeypatch.setenv(dr.DEVICES_ENV, "all")
    monkeypatch.delenv(probes._MID_RUN_DUMP_ENV, raising=False)
    # a temp root holds no tool tree, so the real lookup answers None; the dump needs a drain loaded
    monkeypatch.setattr(probes, "profiler_drain_plugin", lambda root: "perf_drain_stub")
    yield
    probes._NODE_ID_CACHE.clear()


def _run(tmp_path, monkeypatch, first_code, oom_on_first, extra_env=None):
    """Attempt 1 exits `first_code` (and, if oom_on_first, the kernel counts an OOM kill during it);
    attempt 2 finishes with a CSV. Returns the commands run, the resets, and the result."""
    count = [7]
    monkeypatch.setattr(probes, "oom_kill_count", lambda: count[0])
    cmds, resets = [], []

    def execute(cmd, cwd, env, timeout_s, log_path):
        cmds.append(list(cmd))
        n = len(cmds)
        if n == 1:
            if oom_on_first:
                count[0] += 1
            Path(log_path).write_text("Killed\nAssertionError: device log missing\n")
            return first_code
        d = Path(cmd[cmd.index("-o") + 1]) / "reports" / ("ts%d" % n)
        d.mkdir(parents=True, exist_ok=True)
        (d / "ops_perf_results_x.csv").write_text("OP CODE\nMatmul\n")
        Path(log_path).write_text("1 passed\n")
        return 0

    rp = probes.make_run_profiled(
        tmp_path,
        "t.py",
        "S128",
        execute=execute,
        collect_runner=_collect_one,
        device_reset=lambda **kw: resets.append(kw) or True,
        extra_env=dict(extra_env or {}),
    )
    try:
        out = rp("e2e", 1, 128, tmp_path / "profiles", 0)
    except Exception as exc:  # noqa: BLE001 -- the caller's view of a run that is not retried
        out = exc
    return cmds, resets, out


def test_an_oom_killed_profile_is_rerun_with_the_dump(tmp_path, monkeypatch):
    cmds, resets, out = _run(tmp_path, monkeypatch, first_code=1, oom_on_first=True)
    assert len(cmds) == 2, "the killed profile was not retried"
    assert _MID_RUN_FLAG not in cmds[0], "the default changed: the first attempt already paid for the dump"
    assert _MID_RUN_FLAG in cmds[1], "the retry did not turn the dump on"
    assert len(resets) == 1, "the board was not reset before the retry"
    assert not isinstance(out, Exception) and str(out[0]).endswith(".csv"), out
    logs = list((tmp_path / "profiles").glob("run0_tracy.log.attempt*"))
    assert logs and "Killed" in logs[0].read_text(), "the killed attempt's log was not kept"


def test_a_failure_the_kernel_did_not_count_is_not_retried(tmp_path, monkeypatch):
    """A reaper's SIGKILL, or any other failure: exit -9 / 1 alone is no evidence about memory."""
    for code in (-9, 1):
        probes._NODE_ID_CACHE.clear()
        cmds, _, out = _run(tmp_path / str(abs(code)), monkeypatch, first_code=code, oom_on_first=False)
        assert len(cmds) == 1 and isinstance(out, probes.TracyRunError), (code, cmds, out)


def test_an_operators_explicit_off_wins(tmp_path, monkeypatch):
    cmds, _, out = _run(
        tmp_path, monkeypatch, first_code=1, oom_on_first=True, extra_env={probes._MID_RUN_DUMP_ENV: "0"}
    )
    assert len(cmds) == 1 and isinstance(out, probes.TracyRunError)


def test_the_dump_is_retried_at_most_once(tmp_path, monkeypatch):
    count = [0]
    monkeypatch.setattr(probes, "oom_kill_count", lambda: count[0])
    cmds = []

    def execute(cmd, cwd, env, timeout_s, log_path):
        cmds.append(list(cmd))
        count[0] += 1  # every attempt is OOM-killed
        Path(log_path).write_text("Killed\n")
        return 1

    rp = probes.make_run_profiled(
        tmp_path, "t.py", "S128", execute=execute, collect_runner=_collect_one, device_reset=lambda **kw: True
    )
    with pytest.raises(probes.TracyRunError):  # allow-pytest.raises: no expect_error fixture
        rp("e2e", 1, 128, tmp_path / "profiles", 0)
    assert len(cmds) == 2, "an OOM with the dump already on looped instead of reporting"


def test_the_count_is_read_from_the_kernel_and_none_when_unreadable(tmp_path, monkeypatch):
    d = tmp_path / "cg"
    d.mkdir()
    (d / "memory.events").write_text("low 0\nhigh 0\nmax 0\noom 1\noom_kill 3\noom_group_kill 0\n")
    monkeypatch.setattr(probes, "_own_pressure_cgroup_path", lambda leaf=False: d if leaf else None)
    assert probes.oom_kill_count() == 3
    assert probes.oom_killed_since(2) is True and probes.oom_killed_since(3) is False
    assert probes.oom_killed_since(None) is False, "an unread 'before' must decide nothing"

    monkeypatch.setattr(probes, "_own_pressure_cgroup_path", lambda leaf=False: tmp_path / "missing")
    assert probes.oom_kill_count() is None and probes.oom_killed_since(0) is False


def test_the_pressure_reader_still_prefers_the_user_service(monkeypatch):
    """leaf is additive: the existing caller's answer (the unit systemd-oomd polices) is unchanged."""
    monkeypatch.setattr(
        probes.Path,
        "read_text",
        lambda self, *a, **k: "0::/user.slice/user-1.slice/user@1.service/app.slice/run-x.scope",
    )
    assert str(probes._own_pressure_cgroup_path()).endswith("user@1.service")
    assert str(probes._own_pressure_cgroup_path(leaf=True)).endswith("run-x.scope")


def test_without_a_drain_nothing_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(probes, "profiler_drain_plugin", lambda root: None)
    cmds, _, out = _run(tmp_path, monkeypatch, first_code=1, oom_on_first=True)
    assert len(cmds) == 1 and isinstance(out, probes.TracyRunError)


_RAW_LOG_OFF = "--disable-device-data-dump-to-files"


def test_the_dumped_retry_does_not_write_the_raw_device_log(tmp_path, monkeypatch):
    """The same run that could not be held in RAM is that size again as a raw per-marker CSV on disk
    (316 GB on the incident); the ops report reads the C++ post-processor's report instead."""
    cmds, _, out = _run(tmp_path, monkeypatch, first_code=1, oom_on_first=True)
    assert _RAW_LOG_OFF not in cmds[0], "a run that fits now loses its raw device log"
    assert _RAW_LOG_OFF in cmds[1], "the dumped retry still writes every marker to disk"
    assert "--no-runtime-analysis" not in cmds[1], "the report the ops CSV is built from was turned off"


def test_the_raw_log_switch_travels_only_with_the_dump():
    off = probes.build_tracy_command("t.py", None, "/tmp/out", mid_run_dump=False)
    on = probes.build_tracy_command("t.py", None, "/tmp/out", mid_run_dump=True)
    assert _RAW_LOG_OFF not in off and _RAW_LOG_OFF in on
    assert on.index(_RAW_LOG_OFF) < on.index("-m", 3), "a tracy option, before -m pytest"
