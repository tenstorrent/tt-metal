# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run F1 against the original stage boundary on a single physical 4×4 mesh."""

import torch
from safetensors import safe_open

import ttnn
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers.resident_handoff import ResidentHandoff
from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.replay import (
    ReplayCase,
    check_prompt_layers,
    held_out_case,
)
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


def run_stage_chunk(mesh, model, state, root, chunk, tokens, observe, *, handoff=None):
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
    elif handoff is not None:
        assert stage.layout.layers[0] == 26
        x = handoff.upload(mesh, start)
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
    if handoff is not None and stage.layout.layers[0] == 0:
        handoff.capture(mesh, start, out)
    return out


def stage_replays(root, prompt, cfg, *, rank, conversion, directory=None, held_out=None):
    """The lower stage also gets a short control starting at the original layer 26 input."""
    primary = ReplayCase(root, prompt)
    if not directory:
        if held_out:
            raise ValueError("The long recording needs a stage handoff for the earlier layer 26 inputs")
        return [(primary, None)]
    cases = [primary]
    if held_out:
        cases.append(held_out_case(primary, held_out, None, cfg))
    runs = [(primary, None)] if rank == 1 else []
    runs.extend((case, ResidentHandoff(directory, case, conversion, rank)) for case in cases)
    return runs


def check_resident_case(mesh, model, ref, state, case, *, handoff=None):
    """Keep independent lower-stage, joined short and joined held-out streams in distinct slots."""
    from_handoff = handoff is not None and handoff.rank == 1
    slot = 9 if from_handoff and not case.held_out else case.slot

    def run(chunks, inputs, observe):
        (chunk,), (ids,) = chunks, inputs
        run_stage_chunk(mesh, model, state, case.root, chunk, ids, observe, handoff=handoff)

    failures = check_prompt_layers(
        mesh,
        model,
        ref,
        state,
        case.root,
        case.tokens,
        run,
        slot=slot,
        layer_tail_chunks=case.tail or len(case.tokens) // CHUNK,
        held_out=case.held_out,
        from_handoff=from_handoff,
    )
    if handoff is not None:
        handoff.finish()
    return [("handoff", *error) for error in failures] if from_handoff else failures
