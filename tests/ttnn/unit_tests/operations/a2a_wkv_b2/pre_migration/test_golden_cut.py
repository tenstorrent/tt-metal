# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut for a2a_wkv_b2, through the acceptance suite's route fixture.

SUPPORTED has one value per axis (bfloat16 / ROW_MAJOR attn, bfloat8_b W, fp32_dest_acc_en False) and the golden
INPUTS hold one shape, so the cartesian cell and the LOOSE_CASES perf cell are the same problem: the smallest and
the largest golden input are this one case. It is built and checked with the golden suite's own helpers
(make_inputs, create_ttnn_input_tensor, expected_outputs, check_mesh_output) and tolerance, on the golden
feature spec's mesh and fabric.
"""

from __future__ import annotations

import pytest
import ttnn

from eval.golden_tests.a2a_wkv_b2.feature_spec import CLUSTER_AXIS, FABRIC_CONFIG, INPUTS, LOOSE_CASES, MESH_SHAPE
from eval.golden_tests.a2a_wkv_b2.helpers import (
    TOLERANCES,
    Tolerance,
    check_mesh_output,
    compute_config,
    create_ttnn_input_tensor,
    device_weight,
    expected_outputs,
    make_inputs,
)
from ttnn.operations.a2a_wkv_b2 import SUPPORTED

from tests.ttnn.unit_tests.operations.a2a_wkv_b2.pre_migration.test_acceptance import a2a_wkv_b2_op  # noqa: F401

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": FABRIC_CONFIG}], indirect=True),
    pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True),
]

_LOOSE = LOOSE_CASES[0]
_CELL = {axis: values[0] for axis, values in SUPPORTED.items()}
assert all(len(v) == 1 for v in SUPPORTED.values()), "SUPPORTED widened: extend the cut to every value"
assert len(INPUTS) == 1 and _LOOSE["inputs"] == INPUTS[0], "golden INPUTS changed: re-cut smallest/largest"


@pytest.mark.parametrize(
    "seed, pcc, num_links",
    [
        pytest.param(0, TOLERANCES[(_CELL["weight_dtype"], _CELL["fp32_dest_acc_en"])], None, id="golden_cell"),
        pytest.param(_LOOSE["extras"]["seed"], _LOOSE["extras"]["pcc_threshold"], 2, id="loose_perf_cell"),
    ],
)
def test_golden_cut(mesh_device, a2a_wkv_b2_op, seed, pcc, num_links):
    attn_shape, w_shape = INPUTS[0]
    chips, w = make_inputs(
        mesh_device, attn_shape, w_shape, dtype=_CELL["dtype"], weight_dtype=_CELL["weight_dtype"], seed=seed
    )
    attn = create_ttnn_input_tensor(chips, mesh_device, dtype=_CELL["dtype"], layout=_CELL["layout"])
    w_tt = create_ttnn_input_tensor(w, mesh_device, dtype=_CELL["weight_dtype"], layout=ttnn.TILE_LAYOUT)
    expected = expected_outputs(mesh_device, chips, device_weight(w_tt), cluster_axis=CLUSTER_AXIS)
    kwargs = {"cluster_axis": CLUSTER_AXIS}
    if num_links is not None:
        kwargs["num_links"] = num_links
    out = a2a_wkv_b2_op(
        attn,
        w_tt,
        compute_kernel_config=compute_config(
            _LOOSE["extras"]["math_fidelity"], fp32_dest_acc_en=_CELL["fp32_dest_acc_en"]
        ),
        **kwargs,
    )
    n = mesh_device.shape[CLUSTER_AXIS]
    check_mesh_output(
        out,
        expected,
        mesh_device=mesh_device,
        shape=[1, attn_shape[1] // n, attn_shape[2] * n, w_shape[-1]],
        tolerance=Tolerance(pcc=pcc),
        tokens_per_chip=attn_shape[2],
        cluster_axis=CLUSTER_AXIS,
    )
