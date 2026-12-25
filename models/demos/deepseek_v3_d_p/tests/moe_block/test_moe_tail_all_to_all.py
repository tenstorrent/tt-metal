# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Replay one all-to-all tail with changing live rows, including reuse of worker L1 slots."""

from dataclasses import replace

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import MESHES, MODELS
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_dims, moe_block_utils, moe_block_words_slab


class UnevenConfig(MODELS["mistral_large_4"].cfg):
    # 44 tiles per destination. Some banks have one more tile than the others.
    EMB_SIZE = 5632


def cases():
    glm = MODELS["glm53"]
    uneven = replace(MODELS["mistral_large_4"], name="uneven", cfg=UnevenConfig)
    for stage, model, chunk, parts, blocks, shared in [
        ("xy4", glm, 2560, 2, 1, True),
        ("xy4", glm, 2560, 4, 2, True),  # fills the 20 L1 slots
        ("xy4", glm, 4096, 3, 3, True),  # wraps in the last block
        ("xy4", glm, 4096, 3, 3, False),  # no shared input
        ("xy4", glm, 7168, 3, 1, True),  # restart after a gap within an owner's 42 tiles
        ("xy4", glm, 8192, 4, 1, True),  # all 64 bits of the live mask
        ("4x2", MODELS["minimax_m3"], 2048, 3, 1, True),
        ("8x4", glm, 5120, 2, 1, True),
        ("xy4", MODELS["dsv41_flash"], 2560, 2, 1, True),
        ("xy4", MODELS["mistral_large_4"], 2560, 4, 2, True),
        ("xy4", MODELS["minimax_m4"], 2560, 3, 3, True),
        ("xy4", uneven, 2560, 2, 1, True),
        ("4x4-y", glm, 4096, 3, 3, True),  # TP line with a recycled worker window
    ]:
        shape, device_config, topology = MESHES[stage]
        yield pytest.param(
            shape,
            device_config(**model.mesh_params()),
            model,
            chunk,
            parts,
            blocks,
            shared,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=shape, topology=topology),
            id=f"{model.name}-{stage}-{chunk}x{parts}-shared{int(shared)}",
        )


@pytest.mark.parametrize(
    "mesh_device,device_params,model,chunk,parts,blocks,shared",
    list(cases()),
    indirect=["mesh_device", "device_params"],
)
def test_moe_tail_packed_replay(mesh_device, device_params, model, chunk, parts, blocks, shared, request):
    mesh = mesh_device
    sp, tp = mesh.shape
    width = model.cfg.EMB_SIZE
    tokens = chunk * parts
    cfg = moe_block_utils.MoEBlockConfig(chunk_tokens=tokens, num_links=2, persist_l1_small=True)
    cfg.sp_axis = 0
    cfg.forward_chunks = parts
    cfg.words_slab_bytes = moe_block_words_slab(model.cfg)
    res = moe_block_utils.MoEBlockResources(mesh, moe_block_dims(model.cfg)[0], cfg, moe_block_utils.MoEDtypes())
    request.addfinalizer(res.release)
    generator = torch.Generator().manual_seed(42)

    def owner(layout):
        # Small integers keep the BF16 addition exact.
        host = torch.randint(-8, 9, (1, 1, tokens, width), generator=generator, dtype=torch.bfloat16)
        return host, ttnn.from_torch(host, device=mesh, layout=layout, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2))

    expected, y = owner(ttnn.ROW_MAJOR_LAYOUT)
    se = None
    if shared:
        addend, se = owner(ttnn.TILE_LAYOUT)
        expected = expected + addend
    # Each input shard contains its owner's piece of every block. Output shards own columns.
    expected = expected.reshape(sp, tp, blocks, -1, width).transpose(1, 2).reshape(sp, tokens // sp, width)

    def metadata(lengths):
        words = forward_words([(i, i * chunk, i * chunk + n) for i, n in enumerate(lengths)], parts)
        return torch.tensor([[[words]]], dtype=torch.int64)

    full = [chunk] * parts
    meta = ttnn.from_torch(
        metadata(full),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )

    def step():
        return ttnn.experimental.moe_block.moe_tail(y, se, resources=res, row_blocks=blocks, metadata=meta)

    def check(output, lengths):
        shards = ttnn.get_device_tensors(ttnn.from_device(output))
        assert len(shards) == sp * tp
        for r in range(sp):
            # Tail skips a whole tile only when none of its 32 rows is live.
            row = torch.arange(chunk // sp).div(32, rounding_mode="floor") * 32 + r * (chunk // sp)
            live = torch.cat([row < n for n in lengths])
            reference = expected[r].masked_fill(~live[:, None], 0)
            for c, columns in enumerate(reference.chunk(tp, dim=1)):
                actual = ttnn.to_torch(shards[r * tp + c]).reshape_as(columns)
                assert torch.equal(actual, columns), (r, c, lengths)

    eager = step()
    check(eager, full)
    # Rebind the output on a cache hit and check the dense entry point as well.
    dense = ttnn.experimental.moe_block.moe_tail(y, se, resources=res, row_blocks=blocks)
    check(dense, full)
    empty = [0] * parts
    empty_meta = ttnn.from_torch(
        metadata(empty),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    ttnn.experimental.moe_block.moe_tail(y, se, resources=res, row_blocks=blocks, metadata=empty_meta, output=dense)
    check(dense, empty)
    check(eager, full)
    ttnn.deallocate(dense)
    ttnn.deallocate(eager)
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    output = step()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    try:
        # At 7168 x 3 the first SP row's second owner sees 5 live, 9 dead, then 28 live tiles.
        # Restart the shared read after the gap and recycle the output window mid-run.
        for lengths in (full, [1500] + full[1:], [1] + full[1:], [chunk - 33] + [0] * (parts - 1), empty, full):
            host = ttnn.from_torch(metadata(lengths), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            ttnn.copy_host_to_device_tensor(host, meta)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            check(output, lengths)
    finally:
        ttnn.release_trace(mesh, tid)
