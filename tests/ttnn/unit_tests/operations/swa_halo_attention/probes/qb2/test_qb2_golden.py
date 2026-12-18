# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run the pinned suite's computations on two columns. This is a separate trial from its 2x4 run."""

import pytest
import ttnn

from eval.golden_tests.swa_halo_attention import feature_spec as spec
from eval.golden_tests.swa_halo_attention import test_golden as golden
from eval.golden_tests.swa_halo_attention import test_regression as regression

pytestmark = pytest.mark.parametrize(
    "mesh_device,device_params",
    [pytest.param((2, 2), {"fabric_config": ttnn.FabricConfig.FABRIC_2D, "trace_region_size": 8 << 20}, id="qb2")],
    indirect=True,
)

AXES = {key: choices[0] for key, choices in spec.TARGET.items()}


def test_registry(mesh_device):
    golden.test_op(spec.INPUTS[0], AXES, mesh_device)


def test_loose(mesh_device):
    golden.test_op_loose(spec.INPUTS[0], AXES, spec.LOOSE_CASES[0]["extras"], mesh_device)


def test_sequence(mesh_device):
    regression.test_chunk_sequence(mesh_device)


def test_repeated_calls(mesh_device):
    regression.test_back_to_back_calls_bit_identical(mesh_device)


def test_trace(mesh_device):
    regression.test_trace_replay_follows_staged_chunks(mesh_device)


@pytest.mark.parametrize(
    "heads",
    [{"num_q_heads": 16, "num_kv_heads": 3}, {"head_dim": 128}, {"v_head_dim": 192}],
    ids=["grouping", "head", "value"],
)
def test_shape_contract(mesh_device, heads):
    regression.test_shape_contract_refused(mesh_device, heads)
