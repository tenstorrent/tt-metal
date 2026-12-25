# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Compare a rotated, multi-user packed layer against independent F1 calls."""

import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.chunk_layout import pack_forward_tokens
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.layer import FlashLayer
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, FlashStage


@stage_mesh
@pytest.mark.parametrize("layer", [0, 2, 3, 4])
def test_packed_layer(mesh_device, device_params, layer):
    mesh = mesh_device
    golden = load_file(Path(os.environ["M5_GOLDEN"]) / f"0-L{layer}.safetensors")
    x = golden["in"].reshape(-1, 3, 4, 1408).transpose(1, 2).reshape(-1, 16896)
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[layer]
    )
    try:
        stage = FlashStage.build(ref.cfg, 0, forward_chunks=4, users=2)
        state = StageState.allocate(mesh, stage)
        model = FlashLayer(mesh, ref.cfg, stage, layer, ref.w[layer])

        def forward(chunks, prefix, offset):
            starts = [c.actual_start for c in chunks]
            order = torch.tensor(
                pack_forward_tokens([list(range(i * CHUNK, (i + 1) * CHUNK)) for i in range(len(chunks))], starts, 4)
            )
            # Vary the repeated reference rows independently on each lane.
            source = (order + order // CHUNK + offset * (CHUNK + 1)) % len(x)
            rows = x[source].reshape(1, 1, len(order), -1)
            dev = ttnn.from_torch(
                rows,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                dtype=ttnn.bfloat16,
            )
            out = model(dev, state, chunks=chunks, prefix_lengths=prefix)
            values = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))
            live = torch.cat([torch.arange(c.actual_end - c.actual_start) + i * CHUNK for i, c in enumerate(chunks)])
            return values.reshape(len(order), -1)[order.argsort()[live]].float()

        initial = [PrefillChunk(0, 0, 672)]
        chunks = [PrefillChunk(0, 672, 3232), PrefillChunk(0, 3232, 3297), PrefillChunk(1, 0, 123), EMPTY_CHUNK]
        forward(initial, {0: 0}, 3)
        actual = forward(chunks, {0: 672, 1: 0}, 0)
        # Reuse dirty slots to exercise the zero-start path in both cache types.
        forward(initial, {0: 0}, 3)
        expected = torch.cat(
            [forward([c], {c.slot_id: c.actual_start}, i) for i, c in enumerate(chunks) if not c.is_empty]
        )
        for i, (a, b) in enumerate(zip(actual.split([2560, 65, 123]), expected.split([2560, 65, 123]), strict=True)):
            error = ((a - b).norm() / b.norm()).item()
            print(f"Flash packed layer={layer} lane={i} error={error:.6f}")
            assert error <= 0.01
    finally:
        release_blocks(mesh)
        ref.ckpt.close()
