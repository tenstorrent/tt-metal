# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Import this first in a host-only process: `ttnn` becomes the fake one, so nothing opens the boards.

Importing vLLM loads the TT plugin, which imports ttnn: without this a plain unit test takes the boards.
"""
import os
import sys
from pathlib import Path

FAKE = str(Path(__file__).parent / "fake_ttnn")
if "ttnn" in sys.modules and not getattr(sys.modules["ttnn"], "IS_FAKE", False):
    raise RuntimeError("the real ttnn is already imported in a host-only process")
sys.path.insert(0, FAKE)
os.environ["PYTHONPATH"] = FAKE + os.pathsep + os.environ.get("PYTHONPATH", "")
import ttnn  # noqa: E402

assert ttnn.IS_FAKE
