# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


@pytest.mark.parametrize("script", ["run_aloha_sim_demo.py", "run_libero_demo.py", "visualize_demo.py"])
def test_demo_imports_outside_checkout(script, tmp_path):
    repo = Path(os.environ["TT_METAL_HOME"])
    demo = repo / "models/experimental/pi0/tests/demo" / script
    env = dict(os.environ, PYTHONPATH=str(repo / "ttnn"))
    result = subprocess.run(
        [sys.executable, __file__, str(demo)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    # Editable installs may add the checkout to sys.path through a .pth file.
    repo = Path(os.environ["TT_METAL_HOME"]).resolve()
    sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != repo]
    runpy.run_path(sys.argv[1])
