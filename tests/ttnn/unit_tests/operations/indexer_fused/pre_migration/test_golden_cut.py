# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut for indexer_fused: every value of every SUPPORTED axis in at least one case (combined across
cases, not their product), the smallest (Kimi K3.1, 128 rows) and largest (Kimi K3.1, 2560 rows) golden INPUTS on
each topology, and the 64-head DeepSeek-V3.2 shape. Each case runs the golden three-chunk schedule and is graded with
the golden suite's own reference (pytorch_indexer_fused + the block-cyclic cache model) and TOLERANCES.

Placement on a 4-chip box without wrap links (QuietBox 2, a 2 x 2 system mesh): Linear runs on the system mesh (TP
group of 2, SP 2) along either axis; Ring and a TP group of 4 run on the box's snake ring opened as 1 x 4 (sp_axis 0)
or 4 x 1 (sp_axis 1), as the golden test_ring_mock.py does.

Called through the acceptance suite's ``indexer_fused_op`` route fixture.
"""

from __future__ import annotations

import pytest
import ttnn
from eval.golden_tests.indexer_fused.feature_spec import INPUTS
from ttnn.operations.indexer_fused import SUPPORTED

from tests.ttnn.unit_tests.operations.indexer_fused.pre_migration.helpers import (
    DS,
    GLM,
    K31,
    RING_1X4,
    RING_4X1,
    inputs_of,
    make_case,
    run_schedule,
)
from tests.ttnn.unit_tests.operations.indexer_fused.pre_migration.test_acceptance import indexer_fused_op  # noqa: F401

BF8, BF16 = ttnn.bfloat8_b, ttnn.bfloat16
LINEAR, RING = ttnn.Topology.Linear, ttnn.Topology.Ring
SMALLEST, LARGEST = inputs_of(128, K31), inputs_of(2560, K31)
assert SMALLEST in INPUTS and LARGEST in INPUTS

# (id, mesh_shape (None = system), inputs, axes)
CUT = [
    (
        "system-k31_128-sp0-linear-l1-nope-bf8-bf16dest",
        None,
        SMALLEST,
        dict(sp_axis=0, topology=LINEAR, num_links=1, variant="nope", weight_dtype=BF8, fp32_dest_acc_en=False),
    ),
    (
        "system-k31_128-sp1-linear-l2-rope-bf16-fp32dest",
        None,
        SMALLEST,
        dict(
            sp_axis=1, topology=LINEAR, num_links=2, variant="rope_hadamard", weight_dtype=BF16, fp32_dest_acc_en=True
        ),
    ),
    (
        "system-k31_2560-sp0-linear-l2-nope-bf8-fp32dest",
        None,
        LARGEST,
        dict(sp_axis=0, topology=LINEAR, num_links=2, variant="nope", weight_dtype=BF8, fp32_dest_acc_en=True),
    ),
    (
        "1x4-k31_2560-sp0-ring-l2-nope-bf8-bf16dest",
        RING_1X4,
        LARGEST,
        dict(sp_axis=0, topology=RING, num_links=2, variant="nope", weight_dtype=BF8, fp32_dest_acc_en=False),
    ),
    (
        "1x4-k31_128-sp0-ring-l1-rope-bf16-fp32dest",
        RING_1X4,
        SMALLEST,
        dict(sp_axis=0, topology=RING, num_links=1, variant="rope_hadamard", weight_dtype=BF16, fp32_dest_acc_en=True),
    ),
    (
        "1x4-ds_640-sp0-ring-l2-rope-bf8-bf16dest",
        RING_1X4,
        inputs_of(640, DS),
        dict(sp_axis=0, topology=RING, num_links=2, variant="rope_hadamard", weight_dtype=BF8, fp32_dest_acc_en=False),
    ),
    (
        "1x4-k31_1280-sp0-linear-l1-nope-bf16-fp32dest",
        RING_1X4,
        inputs_of(1280, K31),
        dict(sp_axis=0, topology=LINEAR, num_links=1, variant="nope", weight_dtype=BF16, fp32_dest_acc_en=True),
    ),
    (
        "4x1-glm_640-sp1-ring-l1-rope-bf16-bf16dest",
        RING_4X1,
        inputs_of(640, GLM),
        dict(sp_axis=1, topology=RING, num_links=1, variant="rope_hadamard", weight_dtype=BF16, fp32_dest_acc_en=False),
    ),
    (
        "4x1-k31_2560-sp1-linear-l2-nope-bf8-fp32dest",
        RING_4X1,
        LARGEST,
        dict(sp_axis=1, topology=LINEAR, num_links=2, variant="nope", weight_dtype=BF8, fp32_dest_acc_en=True),
    ),
]


def test_cut_covers_supported():
    for axis, values in SUPPORTED.items():
        if axis in ("dtype", "layout"):  # bfloat16 / TILE in every case (the BASE_AXES)
            continue
        seen = {axes[axis] for _, _, _, axes in CUT}
        assert set(values) <= seen, f"{axis}: {set(values) - seen} not in the cut"


@pytest.mark.timeout(1200)
@pytest.mark.parametrize(("mesh_shape", "inputs", "axes"), [pytest.param(*c[1:], id=c[0]) for c in CUT])
def test_golden_cut(indexer_mesh, indexer_fused_op, mesh_shape, inputs, axes):  # noqa: F811
    case = make_case(indexer_mesh, inputs, indexer_fused_op, **axes)
    run_schedule(case, indexer_fused_op)
