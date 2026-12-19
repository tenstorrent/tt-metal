# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Collection-time pruning rules for the deepseek_prefill nightly suites.

Every rule lives here so a change to what CI covers is one edit instead of one
edit per decorator; `conftest.py` owns the `uncollect_if` marker that applies
them. Predicates only prune in CI - a local run still collects everything.
"""

import ttnn


def _ci_only(pred):
    """Wrap `pred` so it prunes in CI and is a no-op everywhere else."""

    def uncollect_if(**params):
        if not (params["is_ci_env"] or params["is_ci_v2_env"]):
            return False
        return pred(**params)

    return uncollect_if


# Whole module: the op has no production counterpart.
no_production_counterpart = _ci_only(lambda **params: True)

# Blackhole prefill always hands the cast a tile-layout input.
bh_row_major_input = _ci_only(lambda **params: params["is_bh"] and params["input_layout"] == ttnn.ROW_MAJOR_LAYOUT)

# The routed expert is always fed a row-major activation in production.
tiled_x_input = _ci_only(lambda **params: not params["x_row_major"])
