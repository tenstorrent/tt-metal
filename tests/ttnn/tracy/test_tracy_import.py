# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys


def test_import_does_not_load_pandas():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import ttnn; assert 'pandas' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
