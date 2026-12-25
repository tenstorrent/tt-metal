# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Check signed Flash index scores, causal masking and block maxima against independently decoded inputs."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.trace import recorded_call
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(trace_region_size=64 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_transposed_index_score(mesh_device):
    mesh = mesh_device
    rng = torch.Generator().manual_seed(1799)
    width = 6144
    query = torch.randn((1, 32, 160, 128), generator=rng)
    keys = torch.randn((width, 128), generator=rng)
    weights = torch.randn((1, 1, 160, 32), generator=rng).bfloat16()
    tiled = dict(layout=ttnn.TILE_LAYOUT)
    # Decode the actual packed operands on the host, independent of the device score implementation.
    q_host = ttnn.from_torch(query, dtype=ttnn.bfloat4_b, **tiled)
    query = ttnn.to_torch(q_host).float()[0]
    keys = ttnn.to_torch(ttnn.from_torch(keys, dtype=ttnn.bfloat8_b, **tiled)).float()
    ordered = keys.reshape(-1, 32, 32, 128).transpose(0, 1).reshape(1, 1, width, 128)
    local = ttnn.from_torch(
        ordered, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2), dtype=ttnn.bfloat8_b, **tiled
    )
    q = ttnn.from_torch(query[None], dtype=ttnn.bfloat4_b, device=mesh, **tiled)
    w = ttnn.from_torch(weights, device=mesh, **tiled)
    ccl = get_tt_ccl(mesh)
    gathered = ccl.get_indexer_ring_k_buffer(local_k=local, sp_axis=None)
    maxima = ttnn.zeros((1, 1, 160, width // 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)

    def metadata(value):
        return ttnn.from_torch(
            torch.tensor([[[[value]]]]), dtype=ttnn.uint32, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )

    start, end = [ttnn.to_device(metadata(i), mesh) for i in (0, 5120)]

    def run():
        return ttnn.experimental.ring_indexer_score_dsa(
            q,
            gathered,
            w,
            local,
            ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=None),
            cluster_axis=None,
            num_links=2,
            topology=ttnn.Topology.Linear,
            key_compression_ratio=2,
            block_cyclic_chunk_local=64,
            full_mesh_outer_axis=0,
            chunk_start_idx_tensor=start,
            valid_end_tensor=end,
            program_config=ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=32),
            compute_kernel_config=ttnn.types.BlackholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
            ),
            block_max_output=maxima,
        )

    run()
    with recorded_call(mesh, run) as (trace, scores):
        for pos in (0, 5120):
            ttnn.copy_host_to_device_tensor(metadata(pos), start)
            ttnn.copy_host_to_device_tensor(metadata(pos + 5120), end)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            # Both the first and a remote chip consume the independently packed keys.
            for rank in (0, 5):
                row_base = pos + rank * 160
                extent = ((row_base + 160) // 2 + 31) // 32 * 32
                got = ttnn.to_torch(ttnn.get_device_tensors(scores)[rank])[0, 0, :, :extent].float()
                mx = ttnn.to_torch(ttnn.get_device_tensors(maxima)[rank])[0, 0, :, : extent // 32].float()
                ref = (torch.einsum("hqd,kd->qkh", query, keys[:extent]).relu() * weights[0, 0].float()[:, None]).sum(
                    -1
                )
                valid = torch.arange(extent) < ((row_base + torch.arange(160) + 1) // 2)[:, None]
                assert (got[valid] - ref[valid]).norm() <= 0.012 * ref[valid].norm()
                # The ranker may ignore whole tiles beyond the active group's prefix.
                last_block = ((row_base + torch.arange(160) + 1) // 2) // 32
                written = torch.arange(extent) // 32 <= last_block[:, None]
                assert torch.isneginf(got[written & ~valid]).all()
                for block in range(extent // 32):
                    used = block < last_block
                    assert torch.equal(mx[used, block], got[used, 32 * block : 32 * (block + 1)].amax(-1))
