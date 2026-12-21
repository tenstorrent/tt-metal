# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Grammar-masked decode sampling on the TP4 mesh, replayed from a trace as in serving."""

import pytest
import torch

import ttnn
from models.common.sampling.tt_sampling import TTSampling
from models.common.tt_ccl import TT_CCL
from models.demos.qwen38_27b_qb2.tt.decoder_tp import validate_qb2_mesh
from models.demos.qwen38_27b_qb2.tt.generator import fabric_router_config, sampling_args

VOCAB = 248320
ROWS = 32
# One hot token per vocab shard, hottest first; the mask must cut the better ones on every device.
HOT = {5: 10.0, 70000: 9.0, 130000: 8.0, 248000: 7.0}


def _mask(allowed):
    mask = torch.zeros(ROWS, VOCAB // 32, dtype=torch.int64)
    for token in allowed:
        mask[:, token // 32] |= 1 << (token % 32)
    return mask.to(torch.int32)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING,
            "fabric_router_config": fabric_router_config(),
            "l1_small_size": 24576,
            "trace_region_size": 16 * 1024 * 1024,
        }
    ],
    indirect=True,
)
def test_traced_grammar_sampling_draws_only_the_staged_mask(mesh_device):
    validate_qb2_mesh(mesh_device)
    sampler = TTSampling(mesh_device, TT_CCL(mesh_device), sampling_args(VOCAB))
    sampler.enable_device_grammar()
    logits_cpu = torch.randn(1, 1, ROWS, VOCAB) * 0.1
    for token, value in HOT.items():
        logits_cpu[..., token] = value
    mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=(None, 3), mesh_shape=(1, 4))
    logits_host = ttnn.from_torch(logits_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
    logits = ttnn.from_torch(
        logits_cpu, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper
    )
    tokens = ttnn.from_torch(
        torch.zeros(1, 1, 1, ROWS, dtype=torch.int32),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )

    def step():
        sampler(logits, tt_out_tok=tokens, apply_grammar=True)
        ttnn.plus_one(sampler.seeds_tt_tensor)

    def replay(allowed):
        # The model trace rewrites the logits buffer before every sample.
        ttnn.copy_host_to_device_tensor(logits_host, logits)
        sampler.update_grammar_bitmask(_mask(allowed))
        ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
        return set(ttnn.to_torch(ttnn.get_device_tensors(tokens)[0]).reshape(-1)[:ROWS].tolist())

    sampler.reset_params([1] * ROWS, [0.0] * ROWS, [1.0] * ROWS)
    step()
    ttnn.synchronize_device(mesh_device)
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    step()
    ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        assert replay([130000, 248000]) == {130000}
        assert replay([248000]) == {248000}

        sampler.reset_params([32] * ROWS, [1.0] * ROWS, [1.0] * ROWS)
        allowed = [70000, 248000]
        seen = set().union(*(replay(allowed) for _ in range(8)))
        assert seen <= set(allowed), f"drew {sorted(seen - set(allowed))} outside {allowed}"
    finally:
        ttnn.release_trace(mesh_device, trace)
