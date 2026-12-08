# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Re-export shim. Implementation lives in tt_py_test_utils_common.ci_failure."""

import sys

from tt_py_test_utils_common import ci_failure as _impl

if __name__ == "__main__":
    raise SystemExit(_impl.main())

sys.modules[__name__] = _impl
