# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tests/host/draft_blocks.cpp: the drafter's kernel code for the placement of context blocks, compiled for the host."""
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("rows", (32, 16, 8))
def test_no_core_gets_more_blocks_than_it_holds(tmp_path, rows):
    exe = tmp_path / "draft_blocks"
    src = Path(__file__).parent / "host/draft_blocks.cpp"
    subprocess.run(["g++", "-std=c++20", "-O2", f"-DROWS={rows}", "-o", exe, src], check=True)
    out = subprocess.run([exe], capture_output=True, text=True)
    print(out.stdout)
    assert out.returncode == 0, out.stdout
