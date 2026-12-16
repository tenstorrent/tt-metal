# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""post_combine_reduce_scatter against post_combine_reduce + reduce_scatter (TtReduceModule), bit for bit.

Ergo's MoE shapes on a 4x8 galaxy: 1,280 rows x 8,192 hidden per chip, top-8 of 256 experts, one dispatch group per
mesh column, and a TP8 ring reduce-scatter along mesh axis 1 on FABRIC_1D_RING with Ergo's link count. The unfused
side is Ergo's previous call, TtReduceModule with one weight per page; the fused side gets one token's weights per
page, as Ergo's MoE now passes them. The dispatch table comes from the production builders, and the last rows of every
chip carry only the pad sentinel, so the no-local-expert zero fill is covered. Every row-batch count that splits the
rows is a different producer/consumer schedule over the same data, so each must match the unfused output exactly; a
torch reference checks that both are the weighted top-k sum reduce-scattered over the ring.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping
from models.demos.deepseek_v3_d_p.tt.moe.tt_dispatch import TtDispatchModule
from models.demos.deepseek_v3_d_p.tt.moe.tt_reduce import TtReduceModule
from models.demos.gpt_oss_d_p.utils.general_utils import get_default_num_links

MESH_SHAPE = (4, 8)
ROWS = 1280
HIDDEN = 8192
TOP_K = 8
NUM_EXPERTS = 256
PAD_ROWS = 96
EXPERT_DIM = 3
TP_AXIS = 1
PCC_THRESHOLD = 0.999


def _column_tensors(cols):
    """Per-column combine output, gate weights and expert ids; pad rows route only to the sentinel."""
    combine = torch.empty(cols, 1, ROWS, TOP_K, HIDDEN, dtype=torch.bfloat16)
    for c in range(cols):
        combine[c] = torch.randn(1, ROWS, TOP_K, HIDDEN)
    weights = torch.rand(cols, ROWS, TOP_K).to(torch.bfloat16)
    indices = torch.rand(cols, ROWS, NUM_EXPERTS).argsort(dim=-1)[..., :TOP_K]
    indices[:, ROWS - PAD_ROWS :, :] = NUM_EXPERTS
    return combine, weights, indices.to(torch.int32)


def _reference(combine, weights, indices, dispatch_table, ring_size):
    """Weighted sum of each column's local slots, summed over the ring and split along hidden."""
    total = torch.zeros(ROWS, HIDDEN)
    for c in range(combine.shape[0]):
        local = (dispatch_table[c][indices[c].long()] != -1).float()
        total += (combine[c, 0].float() * (weights[c].float() * local).unsqueeze(-1)).sum(dim=1)
    return total.chunk(ring_size, dim=-1)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}], indirect=True)
@pytest.mark.parametrize("num_row_batches", [1, 2, 4, 5])
def test_post_combine_reduce_scatter_matches_unfused(mesh_device, device_params, num_row_batches):
    torch.manual_seed(0)
    rows, cols = tuple(mesh_device.shape)
    num_links = get_default_num_links(mesh_device)
    column_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=(None, 0))

    combine, weights, indices = _column_tensors(cols)
    dispatch_table = ExpertMapping.create_dispatch_table(NUM_EXPERTS, rows, cols)

    def to_mesh(t, dtype):
        return ttnn.from_torch(
            t,
            device=mesh_device,
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=column_mapper,
        )

    tt_combine = to_mesh(combine, ttnn.bfloat16)
    tt_weights = to_mesh(weights, ttnn.bfloat16)
    tt_indices = to_mesh(indices, ttnn.uint16)
    tt_table = TtDispatchModule.shard_expert_dispatch_table(mesh_device, dispatch_table, dispatch_axis=0)

    unfused = TtReduceModule(
        mesh_device=mesh_device,
        topk_dim=EXPERT_DIM,
        cluster_axis=TP_AXIS,
        num_links=num_links,
        topology=ttnn.Topology.Ring,
    )(tt_combine, weights=tt_weights, indices=tt_indices, expert_dispatch_table=tt_table)
    fused = ttnn.experimental.deepseek_prefill.post_combine_reduce_scatter(
        tt_combine,
        ttnn.unsqueeze(tt_weights, dim=0),
        tt_indices,
        tt_table,
        cluster_axis=TP_AXIS,
        expert_dim=EXPERT_DIM,
        num_links=num_links,
        topology=ttnn.Topology.Ring,
        num_row_batches=num_row_batches,
    )
    assert tuple(fused.shape) == tuple(unfused.shape), f"{tuple(fused.shape)} != {tuple(unfused.shape)}"

    expected = _reference(combine, weights, indices, dispatch_table, cols)
    fused_shards = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(fused)]
    unfused_shards = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(unfused)]
    mismatched = [i for i, (f, u) in enumerate(zip(fused_shards, unfused_shards)) if not torch.equal(f, u)]
    assert not mismatched, f"fused output differs from the unfused one on devices {mismatched}"

    for i, shard in enumerate(fused_shards):
        reference = expected[i % cols]
        pcc = torch.corrcoef(torch.stack([shard.flatten().float(), reference.flatten()]))[0, 1].item()
        assert pcc > PCC_THRESHOLD, f"device {i}: PCC {pcc:.6f} below {PCC_THRESHOLD}"
    logger.info(f"{num_row_batches} row batches: bit-identical to the unfused path on all {len(fused_shards)} devices")
