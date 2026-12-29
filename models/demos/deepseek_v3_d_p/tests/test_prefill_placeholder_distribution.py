# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The distribution of the input a downstream pipeline rank's forward starts from.

A rank past the first one starts its forward from TtPrefillRuntime.make_placeholder_activation: the D2D socket
overwrites that tensor in place and a traced forward captures it. Its first layer's norm gathers on the TP mesh axis
and can take the high-bandwidth gather only when the input's distribution represents that axis; TP is mesh axis 1.

No weights and no forward: the test reads the realized distribution of the uploaded tensor, so it also runs on a mock
cluster.
"""

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import _supports_high_bw_all_gather
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime, TtPrefillRuntimeConfig

CHUNK = 2560  # a 4x4 stage's chunk: 640 rows a chip


@pytest.mark.parametrize("mesh_device", [(4, 4)], indirect=True, ids=["4x4"])
@pytest.mark.parametrize("forward_chunks", [1, 2], ids=["one-chunk", "packed-2"])
def test_downstream_placeholder_is_distributed_over_both_mesh_axes(mesh_device, forward_chunks, monkeypatch):
    # The placeholder depends on the stage geometry only, so the runtime is constructed without its model.
    monkeypatch.setattr(TtPrefillRuntime, "_build_model", lambda self, state_dict: None)
    mesh_shape = tuple(mesh_device.shape)
    config = TtPrefillRuntimeConfig(
        num_layers=1,
        max_seq_len=4 * CHUNK,
        mesh_shape=mesh_shape,
        sp_axis=0,
        tp_axis=1,
        chunk_size=CHUNK,
        forward_tokens_budget=forward_chunks * CHUNK,
        model_cfg=GLM53Config,
        first_layer_idx=1,
        is_first_rank=False,
    )
    runtime = TtPrefillRuntime(mesh_device, SimpleNamespace(hidden_size=GLM53Config.EMB_SIZE), {}, config)

    placeholder = runtime.make_placeholder_activation()

    rows, width = forward_chunks * CHUNK // mesh_shape[0], GLM53Config.EMB_SIZE // mesh_shape[1]
    assert tuple(placeholder.shape) == (1, 1, rows, width)
    # The norm's own selector decides the gather; the distribution shape is asserted for the diagnostic on failure.
    assert tuple(placeholder.tensor_topology().distribution_shape()) == mesh_shape
    assert _supports_high_bw_all_gather(placeholder, config.tp_axis)
    ttnn.deallocate(placeholder)
