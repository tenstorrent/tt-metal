# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device-perf wrappers for dense prefill blocks on 4x4 and 8x4 meshes."""

import os

import pytest

from models.demos.deepseek_v3_d_p.utils.perf_utils import _is_galaxy_env, run_model_device_perf_test_with_merge
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import is_high_power

_TEST_PATH = "models/demos/deepseek_v3_d_p/tests/test_prefill_block_loop.py"

_IGNORE_POWER = os.environ.get("DS_PERF_IGNORE_POWER") == "1"

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))
_SUBTORUS_Y4_ENV = {
    "TT_VISIBLE_DEVICES": "2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31",
    "TT_MESH_GRAPH_DESC_PATH": os.path.join(
        _REPO_ROOT,
        "models/demos/deepseek_v3_d_p/experimental_descriptors/"
        "single_bh_galaxy_subtorus_y4_graph_descriptor.textproto",
    ),
}


@pytest.mark.parametrize(
    "command, expected_device_perf_ns_per_iteration, subdir, model_name, num_iterations, batch_size, margin, comments",
    [
        pytest.param(
            f"pytest {_TEST_PATH} -k 'torus-xy-8x4 and layer0 and gate_device and no_ref and isl_5120'",
            5_435_504,  # Measured 2026-08-22 on the 14kW BH galaxy bh-glx-110-c04u02, 8x4 TorusXY certified
            # (DDR 16000 nominal, high power).
            # Two runs 5.421 / 5.450 ms, spread 0.54% -- well inside the 3% band.
            "deepseek_v3_prefill_block",
            "deepseek_v3_prefill_block_8x4_layer0_dense_torus_xy",
            1,
            1,
            0.03,
            "glx_8x4_layer0_dense_real_weights_torus_xy",
        ),
        pytest.param(
            f"pytest {_TEST_PATH} -k 'torus-y-4x4 and layer0 and gate_device and no_ref and isl_2560'",
            4_913_214,  # Re-measured 2026-08-27 at 640 tokens/chip on the 14kW galaxy bh-glx-120-d08u02
            # (is_high_power). Mean of 2 runs, 4.9120-4.9144 ms, 0.05% peak to peak.
            "deepseek_v3_prefill_block",
            "deepseek_v3_prefill_block_4x4_layer0_dense_torus_y",
            1,
            1,
            0.03,
            "subtorus_4x4_layer0_dense_real_weights_torus_y",
        ),
    ],
    ids=[
        "block_8x4_layer0_dense_torus_xy",
        "block_4x4_layer0_dense_torus_y",
    ],
)
@pytest.mark.timeout(0)
def test_deepseek_v3_prefill_block_perf(
    command,
    expected_device_perf_ns_per_iteration,
    subdir,
    model_name,
    num_iterations,
    batch_size,
    margin,
    comments,
):
    if not (is_high_power() or _IGNORE_POWER):
        pytest.skip(
            "galaxy perf baselines are cut on a >=130W TDP host; an 8kW galaxy measures differently. "
            "DS_PERF_IGNORE_POWER=1 runs it anyway, for bring-up only"
        )

    if "_8x4_" in model_name and "torus_xy" in model_name:
        if not _is_galaxy_env():
            pytest.skip("This test requires 8x4 mesh - galaxy. (set MESH_DEVICE=TG)")
        if os.getenv("PREFILL_TORUS_XY_CERTIFIED") != "1" or not os.getenv("TT_MESH_GRAPH_DESC_PATH"):
            pytest.fail("TorusXY perf requires a certified Galaxy and explicit mesh graph descriptor")

    extra_env = {**_SUBTORUS_Y4_ENV, "DS_4X4_FULL_EXPERTS": ""} if "_4x4_" in model_name else None

    run_model_device_perf_test_with_merge(
        command=command,
        expected_device_perf_ns_per_iteration=expected_device_perf_ns_per_iteration,
        subdir=subdir,
        model_name=model_name,
        num_iterations=num_iterations,
        batch_size=batch_size,
        margin=margin,
        comments=comments,
        extra_env=extra_env,
    )
