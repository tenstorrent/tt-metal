# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""ttnn.transformer.fused_recurrent_gated_delta_rule on a mesh of devices. Every device gets its own batch rows, and its
o and state must match the golden of those rows.

The 1x2 mesh needs two Blackhole chips: it runs in the multi-card job ("ttnn ops fast unit tests" in
tests/pipeline_reorg/blackhole_multi_card_sanity_tests.yaml) and skips on single-card runners. The 1x1 mesh runs where
the sanity job runs on hardware."""

import zlib

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.unit_tests.operations.transformers.gdn_decode_test_utils import (
    K,
    OP,
    SHAPES,
    V,
    assert_accuracy,
    hw_only,
    make_inputs,
)

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="fused_recurrent_gated_delta_rule is Blackhole-only")

ROWS_PER_DEVICE = 2
INPUTS = ("q", "k", "v", "g", "beta")


@hw_only
@pytest.mark.parametrize("mesh_device", [(1, 1), (1, 2)], ids=["1x1", "1x2"], indirect=True)
@pytest.mark.parametrize(
    "dtype, norm", [pytest.param(ttnn.float32, False, id="fp32"), pytest.param(ttnn.bfloat16, True, id="bf16-norm")]
)
@pytest.mark.parametrize("T", [1, 4], ids=["decode", "verify"])
def test_every_device_runs_its_own_rows(mesh_device, dtype, norm, T):
    sh = SHAPES["qwen27b_tp4"]
    devices = mesh_device.get_num_devices()
    x = make_inputs(
        devices * ROWS_PER_DEVICE,
        T,
        sh.num_key_heads,
        sh.num_value_heads,
        K,
        V,
        seed=zlib.crc32(f"mesh-{devices}-{T}".encode()),
        normalize_qk=not norm,
    )
    # The golden takes the values the devices get: bf16 inputs are rounded first.
    ref = {name: x[name].to(torch.bfloat16).float() if dtype == ttnn.bfloat16 else x[name] for name in INPUTS}

    # Device d gets rows [d * ROWS_PER_DEVICE, (d + 1) * ROWS_PER_DEVICE) of every tensor.
    def on_mesh(t, tensor_dtype):
        return ttnn.from_torch(
            t,
            dtype=tensor_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
        )

    per_token = T > 1
    o, state = OP(
        *[on_mesh(ref[name], dtype) for name in INPUTS],
        initial_state=on_mesh(x["initial_state"], ttnn.float32),
        output_final_state=not per_token,
        output_per_token_state=per_token,
        use_qk_l2norm_in_kernel=norm,
    )
    o_ref, state_ref = ttnn.get_golden_function(OP)(
        *[ref[name] for name in INPUTS],
        initial_state=x["initial_state"],
        output_final_state=not per_token,
        output_per_token_state=per_token,
        use_qk_l2norm_in_kernel=norm,
    )
    concat = ttnn.ConcatMeshToTensor(mesh_device, dim=0)
    o = ttnn.to_torch(o, mesh_composer=concat).float()
    state = ttnn.to_torch(state, mesh_composer=concat)
    assert o.shape == o_ref.shape and state.shape == state_ref.shape
    for d in range(devices):
        rows = slice(d * ROWS_PER_DEVICE, (d + 1) * ROWS_PER_DEVICE)
        assert_accuracy(o_ref[rows], o[rows], f"device {d}: o")
        assert_accuracy(state_ref[rows], state[rows], f"device {d}: state")
