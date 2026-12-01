#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Start the window's worker with this directory as the package ``hy4_fast``, whatever tree is on the path: a window
may run ANOTHER tree's Python (a line's worktree: window.sh's HY4_FAST_TREE), and that tree need not hold this
package.    boot.py <fd of the socket to the dispatcher>"""

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "hy4_fast", os.path.join(HERE, "__init__.py"), submodule_search_locations=[HERE]
)
package = importlib.util.module_from_spec(spec)
sys.modules["hy4_fast"] = package
spec.loader.exec_module(package)
from hy4_fast import worker  # noqa: E402

sys.exit(worker.main())
