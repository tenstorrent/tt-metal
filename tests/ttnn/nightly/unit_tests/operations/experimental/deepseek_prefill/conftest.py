# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import os

from tt_py_test_utils_common.utility_functions import is_blackhole

# Standalone MoE and legacy expert ops are local only. Quasar imports some of these modules.
if os.getenv("CI") == "true" or "TT_GH_CI_INFRA" in os.environ:
    collect_ignore = [
        "test_deepseek_moe_post_combine_reduce.py",
        "test_deepseek_prefill_extract.py",
        "test_deepseek_prefill_insert.py",
        "test_masked_bincount.py",
        "test_moe_fused_swiglu.py",
        "test_moe_fused_swiglu_perf.py",
        "test_moe_grouped_topk.py",
        "test_moe_grouped_topk_row_major_weights.py",
        "test_moe_grouped_topk_stable.py",
        "test_moe_grouped_topk_state.py",
        "test_moe_grouped_topk_ties.py",
        "test_moe_hash_gate.py",
        "test_post_combine_reduce_row_index.py",
        "test_post_combine_reduce_row_index_perf.py",
        "test_routed_expert_bias.py",
        "test_routed_expert_hybrid.py",
        "test_routed_expert_tile_transposed.py",
        "test_single_routed_expert.py",
        "test_single_routed_expert_perf.py",
        "test_swigluoai_routed_expert.py",
        "test_unified_routed_expert_row_index.py",
        "test_unified_routed_expert_row_index_perf.py",
        "test_zero_divisor_guards.py",
    ]


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "uncollect_if(pred): deselect parametrized cases for which pred(**params) returns True. "
        "pred receives the test's collection-time param values as keyword args, plus "
        "is_ci_env / is_ci_v2_env / is_bh. Rules live in ci_pruning.py.",
    )


def pytest_collection_modifyitems(config, items):
    is_ci_env = os.getenv("CI") == "true"
    is_ci_v2_env = "TT_GH_CI_INFRA" in os.environ
    is_bh = is_blackhole()
    kept = []
    deselected = []
    for item in items:
        marker = item.get_closest_marker("uncollect_if")
        if marker is None:
            kept.append(item)
            continue
        params = dict(getattr(getattr(item, "callspec", None), "params", {}))
        params.setdefault("is_ci_env", is_ci_env)
        params.setdefault("is_ci_v2_env", is_ci_v2_env)
        params.setdefault("is_bh", is_bh)
        if marker.kwargs["pred"](**params):
            deselected.append(item)
        else:
            kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = kept
