# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The op's golden suite (eval/golden_tests/aten_typecast: test_golden + test_regression) through dyn_claim_v2's
descriptor (dcv2_patch: DCV2_GOLDEN=rec|dyn). Run: CHIP=N scripts/run_safe_pytest.sh --run-all <this file>
--import-mode=prepend"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dcv2_patch import assert_dcv2_used  # noqa: E402,F401  (autouse: the patch is in effect)

from eval.golden_tests.aten_typecast.test_golden import *  # noqa: E402,F401,F403
from eval.golden_tests.aten_typecast.test_regression import *  # noqa: E402,F401,F403
