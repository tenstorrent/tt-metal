# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tests/host/decode_blocks.cpp: the decode program's code for the placement of KV blocks, compiled for the host."""
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("rows, joint", ((32, 0), (16, 0), (16, 4), (16, 8), (16, 16), (8, 8)))  # joint: rows of a group that share blocks (decode.py)
def test_every_block_has_one_core(tmp_path, rows, joint):
    exe = tmp_path / "decode_blocks"
    src = Path(__file__).parent / "host/decode_blocks.cpp"
    subprocess.run(["g++", "-std=c++20", "-O2", f"-DROWS={rows}", f"-DJOINT={joint}", "-o", exe, src], check=True)
    out = subprocess.run([exe], capture_output=True, text=True)
    print(out.stdout)
    assert out.returncode == 0, out.stdout
