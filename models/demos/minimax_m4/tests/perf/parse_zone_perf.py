# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Roll a MiniMax-M4 tracy ops CSV up into prefill zones (shim over common/prefill/profiling/parse_zone_perf.py).

    python3 models/demos/minimax_m4/tests/perf/parse_zone_perf.py <ops_perf_results_*.csv> [--json out.json]
"""

import sys

from models.demos.common.prefill.profiling.parse_zone_perf import main
from models.demos.minimax_m4.tt.profiling import SPEC

if __name__ == "__main__":
    sys.exit(main(SPEC))
