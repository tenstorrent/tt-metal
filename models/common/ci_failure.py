# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Re-export shim. Implementation lives in tt_py_test_utils_common.ci_failure."""

import importlib
import sys
from pathlib import Path

# Script execution puts models/common on sys.path, so the repo root has to be added first.
if __name__ == "__main__":
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

_impl = importlib.import_module("tt_py_test_utils_common.ci_failure")

if __name__ == "__main__":
    raise SystemExit(_impl.main())

sys.modules[__name__] = _impl
