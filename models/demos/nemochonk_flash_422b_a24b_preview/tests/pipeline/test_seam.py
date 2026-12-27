# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reuse the three-stream boundary between the two physical 4x4 meshes."""

import torch

import ttnn
from models.demos.common.prefill.packed_activations import live_chunks
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk, forward_metadata_words
from models.demos.common.prefill.runners import prefill_runner as runner
from models.demos.common.prefill.runners.runner_utils import open_mesh_device
from models.demos.common.prefill.runners.stage_layout import StageLayout
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig


def test_seam():
    assert runner.ADAPTER.name == "mistral_5_flash"
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    assert int(ttnn.distributed_context_get_size()) == 2
    rank = int(ttnn.distributed_context_get_rank())
    width = runner.FORWARD_CHUNKS
    rows = 2560 * width
    assert width in (1, 4)
    assert runner.MAX_SEQ_LEN == 1064960
    assert runner._FABRIC_PAYLOAD_SIZE == FlashConfig.FABRIC_PAYLOAD_SIZE
    mesh = open_mesh_device((4, 4), runner._FABRIC_PAYLOAD_SIZE, runner._L1_SMALL_SIZE)
    try:
        planes = runner.ADAPTER.pipeline_activation_planes(26)
        incoming, outgoing = runner.build_d2d_pipeline_endpoints(
            mesh, StageLayout.single_host(2), rank, rows, FlashConfig.EMB_SIZE, planes, planes
        )
        inbound = runner.D2DBoundary(incoming)
        outbound = runner.D2DBoundary(outgoing)
        # Reuse credits and staging buffers with different metadata and bytes on every transfer.
        batches = (
            [PrefillChunk(slot, 0, 2560) for slot in (1, 2, 3, 4)],
            [PrefillChunk(15, 672, 3232), PrefillChunk(15, 3232, 3297), PrefillChunk(0, 0, 123), EMPTY_CHUNK],
            [PrefillChunk(0, 1048575, 1048576), EMPTY_CHUNK, EMPTY_CHUNK, EMPTY_CHUNK],
        )
        gen = torch.Generator().manual_seed(317)
        for index, batch in enumerate(batches):
            meta = runner._meta_from_words(forward_metadata_words(batch[:width], width))
            sent = torch.randint(
                -127, 128, (1, planes, rows, FlashConfig.EMB_SIZE), dtype=torch.int8, generator=gen
            ).bfloat16()
            ttnn.distributed_context_barrier()
            runner._lease_grant_receive(inbound)
            if rank == 0:
                x = ttnn.from_torch(
                    sent,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    dtype=ttnn.bfloat16,
                )
                runner._d2d_send(outgoing, x, rank, meta)
                outgoing.release_fabric_links()
            else:
                activation, extras, received = runner._d2d_recv(incoming, runner.SocketBuffers(None))
            runner._lease_reclaim(inbound, outbound)
            ttnn.synchronize_device(mesh)
            valid = True
            if rank == 1:
                result = ttnn.to_torch(
                    activation, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))
                )
                # As in test_d2d_packed_plane_prefix, a shorter pack leaves
                # the previous tail of each SP shard and plane untouched.
                live = live_chunks(meta["chunks"])
                if live == width:
                    expected = sent
                else:
                    expected.view(planes, 4, width, -1)[:, :, :live] = sent.view(planes, 4, width, -1)[:, :, :live]
                valid = not extras and received == meta and torch.equal(result, expected)
            # Both ranks must leave the loop on a failed comparison before another receive is granted.
            assert all(ttnn.distributed_context_allgather_int(int(valid))), f"Transfer {index} mismatch"
            if rank == 1:
                print(f"Flash D2D {live} live of {width} chunks exact transfer={index}")
    finally:
        ttnn.distributed_context_barrier()
        # Each D2D service enqueues its shutdown while the mesh queues are live.
        inbound = outbound = incoming = outgoing = None
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
