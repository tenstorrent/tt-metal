# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run F1 against the original stage boundary on a single physical 4×4 mesh."""

import torch
from safetensors import safe_open

import ttnn
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK


def first_chunk_streams(composed, width, live):
    """Undo the row and TP packing for independent users starting at token zero.

    Each SP row holds 640 tokens per lane. Each TP column holds one 1,408-wide
    slice of each of three residual streams. An offset chunk needs a rotation
    and must use its position map instead.
    """
    if width not in (1, 4) or not 0 < live <= CHUNK or composed.numel() != width * CHUNK * 3 * 5632:
        raise ValueError("Expected one or four complete device chunks and a nonempty live prefix")
    return (
        composed.reshape(4, width, CHUNK // 4, 4, 3, 1408)
        .transpose(0, 1)
        .reshape(width, CHUNK, 4, 3, 1408)[:, :live]
        .transpose(2, 3)
        .reshape(width, live, 3, 5632)
    )


def replay_input(mesh, rows, *, dtype=ttnn.bfloat16):
    n = rows.shape[0] // 3
    # Only the live prefix is scored. A causal layer cannot use the repeated suffix.
    rows = rows.reshape(n, 3, 4, 1408).repeat((CHUNK + n - 1) // n, 1, 1, 1)[:CHUNK]
    packed = rows.transpose(1, 2).reshape(1, 1, CHUNK, -1)
    return ttnn.from_torch(
        packed,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, 3)),
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        dtype=dtype,
    )


def run_stage_chunk(mesh, model, state, root, chunk, tokens, observe):
    """Enter at tokens on stage 0 and the recorded BF16 residual on stage 1. Keep state between chunks."""
    start, end, slot = chunk.actual_start, chunk.actual_end, chunk.slot_id
    if not 0 < end - start == len(tokens) <= CHUNK:
        raise ValueError("Expected one nonempty stage chunk and its token IDs")
    stage = model.stage
    if stage.layout.layers[0] == 0:
        ids = torch.tensor((tokens * ((CHUNK + len(tokens) - 1) // len(tokens)))[:CHUNK], dtype=torch.int32)
        x = ttnn.from_torch(
            ids.view(1, 1, -1),
            device=mesh,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, None)),
        )
    else:
        assert stage.layout.layers[0] == 26
        with safe_open(str(root / f"{start}-L26.safetensors"), framework="pt") as record:
            rows = record.get_tensor("in")
            assert rows.shape == (3 * len(tokens), 5632)
            x = replay_input(mesh, rows)
    completed = []

    def receive(i, configs, streams):
        completed.append((i, configs))
        observe(i, streams)

    out, offsets = model.forward(x, state, chunks=[chunk], prefix_lengths={slot: start}, after_layer=receive)
    assert offsets == {slot: end}
    assert completed == [stage.completion(i) for i in range(26)]
    return out
