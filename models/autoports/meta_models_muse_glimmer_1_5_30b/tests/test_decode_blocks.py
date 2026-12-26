# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tests/host/decode_blocks.cpp: the decode program's code for the placement of KV blocks, compiled for the host."""
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("rows", (32, 16, 8))
def test_every_block_has_one_core(tmp_path, rows):
    exe = tmp_path / "decode_blocks"
    src = Path(__file__).parent / "host/decode_blocks.cpp"
    subprocess.run(["g++", "-std=c++20", "-O2", f"-DROWS={rows}", "-o", exe, src], check=True)
    out = subprocess.run([exe], capture_output=True, text=True)
    print(out.stdout)
    assert out.returncode == 0, out.stdout
