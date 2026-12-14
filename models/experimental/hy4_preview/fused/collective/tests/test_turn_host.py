# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host only: kernels/collective_turn.hpp, the turn logic the collective's sender runs under
HY4_COLLECTIVE_INTERLEAVE, compiled on the host against a model of ops, routes and connections (tests/host_turn.cpp
says what is checked for every schedule).

    python -m pytest models/experimental/hy4_preview/fused/collective/tests/test_turn_host.py
"""

import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).parent


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    exe = tmp_path_factory.mktemp("turn") / "host_turn"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Werror", "-o", str(exe), str(HERE / "host_turn.cpp")], check=True
    )
    return exe


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_schedules(binary, seed):
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    out = subprocess.run([str(binary), "25000", str(seed)], capture_output=True, text=True)
    assert out.returncode == 0, (out.returncode, out.stdout, out.stderr)
    schedules, packets, longest = (int(v) for v in out.stdout.split())
    print(
        f"HY4_TURN host seed {seed}: {schedules} schedules, {packets} packets, the longest {longest} passes: as wanted"
    )


@pytest.mark.parametrize("seed", [5, 6])
def test_stuck_connection(binary, seed):
    """A connection that never gives a slot back: serve() ends by its bound and names exactly the ops on it."""
    # bearer:disable python_lang_os_command_injection
    out = subprocess.run([str(binary), "5000", str(seed), "stuck"], capture_output=True, text=True)
    assert out.returncode == 0, (out.returncode, out.stdout, out.stderr)
