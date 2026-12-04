# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks that sim_host.py stops when its simulator process dies.

No simulator: a stand-in tt_umd module starts the simulator directory's run.sh the
way UMD does (detached, never waited on) and serves nothing.
"""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

_SIM_HOST = (
    Path(__file__).resolve().parents[2] / "python_tests" / "helpers" / "sim_host.py"
)
_EXIT_DEADLINE_S = 5
_READY_DEADLINE_S = 30
_ALIVE_CHECK_S = 1

_FAKE_TT_UMD = """
import os
from enum import Enum
from types import SimpleNamespace


class ARCH(Enum):
    BLACKHOLE = 1
    QUASAR = 2


class SimulationBackendType(Enum):
    RTL = 1
    TTSIM = 2


class SimulationConnectorOptions:
    simulator_directory = None
    serve_over_sockets = False


class SimulationConnector:
    class Role(Enum):
        HOST = 1
        CLIENT = 2

    @staticmethod
    def discover(options):
        run_sh = options.simulator_directory / "run.sh"
        backend = SimulationBackendType.TTSIM
        if run_sh.exists():
            backend = SimulationBackendType.RTL
            pid = os.posix_spawn(str(run_sh), [str(run_sh)], os.environ, setpgroup=0)
            (options.simulator_directory / "child.pid").write_text(str(pid))
        connection = SimpleNamespace(
            role=SimulationConnector.Role.HOST,
            backend=backend,
            arch=ARCH.QUASAR,
            server_directory=str(options.simulator_directory / "server"),
        )
        return connection, {}, None
"""


@pytest.fixture
def sim_dir(tmp_path):
    fake_pkg = tmp_path / "fake"
    fake_pkg.mkdir()
    (fake_pkg / "tt_umd.py").write_text(_FAKE_TT_UMD)
    simulator = tmp_path / "simulator"
    simulator.mkdir()
    return fake_pkg, simulator


def _write_run_sh(simulator: Path) -> None:
    run_sh = simulator / "run.sh"
    run_sh.write_text("#!/usr/bin/env bash\nsleep 600 &\nwait $!\n")
    run_sh.chmod(0o755)


def _start(fake_pkg: Path, simulator: Path) -> subprocess.Popen:
    env = dict(os.environ, PYTHONPATH=str(fake_pkg))
    proc = subprocess.Popen(
        [sys.executable, str(_SIM_HOST), str(simulator)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )
    ready = b""
    ok = False
    try:
        # the simulator child can hold the pipes open after the host dies, so bound every read
        fd = proc.stdout.fileno()
        deadline = time.monotonic() + _READY_DEADLINE_S
        while b"\n" not in ready and proc.poll() is None:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                break
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            ready += chunk
        ok = ready.startswith(b"SIM_HOST_READY")
    finally:
        if not ok:
            _cleanup(proc, simulator)
    assert ok, f"sim_host not ready: {ready.decode(errors='replace')!r}"
    return proc


def _kill_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _cleanup(proc: subprocess.Popen, simulator: Path) -> None:
    child_pid = simulator / "child.pid"
    if child_pid.exists():
        _kill_group(int(child_pid.read_text()))
    _kill_group(proc.pid)
    proc.wait(timeout=_EXIT_DEADLINE_S)
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        stream.close()


def _wait_exit(proc: subprocess.Popen) -> int:
    try:
        return proc.wait(timeout=_EXIT_DEADLINE_S)
    except subprocess.TimeoutExpired:
        pytest.fail(f"sim_host still running {_EXIT_DEADLINE_S}s later")


@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGTERM])
def test_exits_with_simulator_exited_code_when_simulator_dies(sim_dir, sig):
    fake_pkg, simulator = sim_dir
    _write_run_sh(simulator)
    proc = _start(fake_pkg, simulator)
    try:
        child_pid = int((simulator / "child.pid").read_text())
        os.killpg(child_pid, sig)
        returncode = _wait_exit(proc)
        assert returncode == 3
        assert "Simulator process exited" in proc.stderr.read().decode()
    finally:
        _cleanup(proc, simulator)


def test_exits_zero_on_exit_command(sim_dir):
    fake_pkg, simulator = sim_dir
    _write_run_sh(simulator)
    proc = _start(fake_pkg, simulator)
    try:
        proc.stdin.write(b"exit\n")
        proc.stdin.flush()
        returncode = _wait_exit(proc)
        assert returncode == 0
    finally:
        _cleanup(proc, simulator)


def test_exits_zero_on_stdin_eof_without_simulator_child(sim_dir):
    fake_pkg, simulator = sim_dir
    proc = _start(fake_pkg, simulator)
    try:
        # a host that exits right after READY must not pass as a clean stdin-EOF exit
        with pytest.raises(subprocess.TimeoutExpired):
            proc.wait(timeout=_ALIVE_CHECK_S)
        proc.stdin.close()
        returncode = _wait_exit(proc)
        assert returncode == 0
    finally:
        _cleanup(proc, simulator)
