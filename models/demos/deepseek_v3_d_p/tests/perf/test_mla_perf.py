# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import os

import pytest

from models.demos.deepseek_v3_d_p.utils.perf_utils import (
    _is_galaxy_env,
    adjust_margin_for_ddr_speed,
    run_model_device_perf_test_with_merge,
)
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import is_high_power

# Chunked prefill: 50k cache + one 5k chunk. The 50k prefix is preloaded before the
# MLA_START signpost, so only the single forward is timed.
_CHUNKED_TEST_PATH = "models/demos/deepseek_v3_d_p/tests/test_mla.py::test_mla_chunked_prefill"


_IGNORE_POWER = os.environ.get("DS_PERF_IGNORE_POWER") == "1"
_REQUIRE_HIGH_POWER = pytest.mark.skipif(
    not (is_high_power() or _IGNORE_POWER),
    reason="galaxy perf baselines are cut on a >=130W TDP host; an 8kW galaxy measures differently. "
    "DS_PERF_IGNORE_POWER=1 runs it anyway, for bring-up only",
)


def _require_certified_torus_xy():
    if os.getenv("PREFILL_TORUS_XY_CERTIFIED") != "1" or not os.getenv("TT_MESH_GRAPH_DESC_PATH"):
        pytest.fail("TorusXY perf requires a certified Galaxy and explicit mesh graph descriptor")


# Select the scalar path so the signpost filter measures a single forward.
_CMD_K3_CHUNKED_8X4 = (
    f"pytest {_CHUNKED_TEST_PATH} " "-k 'deep-50k+5k and k3 and func and torus-xy-8x4 and scalar and sp_only'"
)


@_REQUIRE_HIGH_POWER
@pytest.mark.timeout(0)
def test_kimi_k3_mla_chunked_perf_galaxy():
    """Kimi-K3 chunked-prefill MLA perf on the 8x4 Galaxy: 50k KV-cache prefix + one fresh 5k chunk
    (640 tokens/chip, H_loc=24).

    This stays a ground-truth 8x4 measurement; a local 2x4 extrapolation would ignore g_proj and its
    all-gather and read optimistic.
    """
    if not _is_galaxy_env():
        pytest.skip("This test requires 8x4 mesh - galaxy. (set MESH_DEVICE=TG)")
    _require_certified_torus_xy()

    margin = adjust_margin_for_ddr_speed(0.03)

    run_model_device_perf_test_with_merge(
        command=_CMD_K3_CHUNKED_8X4,
        # Migration starting threshold: measured 2026-08-04 on bh-glx-b06u08 with unwrapped FABRIC_2D.
        # The first certified TorusXY result must be used to recalibrate it.
        expected_device_perf_ns_per_iteration=11_562_468,
        subdir="kimi_k3_mla",
        model_name="kimi_k3_mla_chunked_glx_8x4",
        num_iterations=1,
        batch_size=1,
        margin=margin,
        between_signposts=("MLA_START", "MLA_END"),
        comments="kimi_k3_chunked_50k+5k_glx_8x4_ground_truth",
    )
