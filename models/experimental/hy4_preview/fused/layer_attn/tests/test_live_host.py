# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host only: X4 of an 8-row pass cut to the rows in use (AttnLayer(live=True)). tests/host_live.cpp includes the
kernels' own header (kernels/attn_live.hpp) and runs the coordinator's fill against the merge cores' reads for all 256
live masks (what it checks is in its head comment); here it is compiled and run for 7, 3 and 1 sources, and the
header's functions are compared with a model written independently in Python.

    python -m pytest models/experimental/hy4_preview/fused/layer_attn/tests/test_live_host.py
"""

import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).parent


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    exe = tmp_path_factory.mktemp("live") / "host_live"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Werror", "-o", str(exe), str(HERE / "host_live.cpp")], check=True
    )
    return exe


@pytest.mark.parametrize("sources", [7, 3, 1])
def test_live_host(binary, sources):
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    out = subprocess.run([str(binary), str(sources)], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    # every live row reads one partial from every source; a pass without a live row sends row 0
    want = sum(max(bin(mask).count("1"), 1) for mask in range(256)) * sources
    assert out.stdout.split() == ["masks", "256", "sources", str(sources), "read", str(want)], out.stdout
