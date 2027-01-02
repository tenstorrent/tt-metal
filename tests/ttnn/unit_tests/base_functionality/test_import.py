# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys

import pytest


def test_import_without_torch():
    # A fresh interpreter must import TTNN even when optional PyTorch is unavailable.
    result = subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['torch'] = None; import ttnn"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_import_does_not_load_torch():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import ttnn; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", ["tracer", "torch_tracer"])
def test_tracer_modules_load_on_first_use(name):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys; import ttnn; assert ttnn.{name} is sys.modules['ttnn.{name}']",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
