# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Separate per-layer state error over three chunks from error arriving through earlier layers."""

import json
import os
from pathlib import Path

import pytest
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_inputs import check_checkpoint
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.compare_replays import checked_record, within_tolerance
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import ORIGINAL_PROFILE, metrics
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers.resident_replay import (
    first_chunk_streams,
    replay_input,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers.test_trace import resident_stack
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.stage_cost import routing_ids
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK


def _prefix(mesh, layer, state, read, width, records):
    """Keep this layer's own KV or carry live, substituting only the recorded residual at each boundary."""
    i, slot = layer.layer, 15
    composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))
    errors = []
    writes = []

    def score(start, field, value, expected):
        result = metrics(value, expected)
        pcc, error = result["pcc"], result["nrmse"]
        print(f"Flash prefix F{width} layer={i} start={start} field={field} PCC={pcc:.7f} NRMSE={error:.7f}")
        if not within_tolerance(pcc, error):
            errors.append((i, start, field, pcc, error))

    def on_write(index, lane, chunk):
        # Read through the same table as the producer before the next lane overwrites recurrent state.
        assert index == i and chunk.slot_id == slot and chunk.actual_start == len(writes) * CHUNK
        writes.append(chunk.actual_start)
        actual = read(index, slot, chunk.actual_end)
        source = records[chunk.actual_start]
        assert actual.keys() == {key.removeprefix("post.") for key in source if key.startswith("post.")}
        for field, value in actual.items():
            score(chunk.actual_start, field, value, source["post." + field])

    starts = list(records)
    for offset in range(0, len(starts), width):
        active = starts[offset : offset + width]
        chunks = [PrefillChunk(slot, s, s + CHUNK) for s in active]
        parts = [replay_input(mesh, records[s]["in"]) for s in active]
        if width == 4:
            chunks.append(EMPTY_CHUNK)
            parts.append(ttnn.zeros_like(parts[0]))
        streams = parts[0] if width == 1 else ttnn.concat(parts, dim=2)
        out = layer(streams, state, chunks=chunks, prefix_lengths={slot: active[0]}, on_write=on_write)
        full = ttnn.to_torch(out, mesh_composer=composer)
        lanes = first_chunk_streams(full, width, CHUNK)
        routes = routing_ids(layer, width) if layer.ffn == "moe" else None
        for lane, start in enumerate(active):
            record = records[start]
            expected = record["out"].reshape(CHUNK, 3, 5632)
            for j in range(3):
                score(start, f"stream{j}", lanes[lane, :, j], expected[:, j])
            if routes is not None:
                logical = layer.feed_forward.checkpoint_ids[routes[lane]]
                matched = int((record["router"].gather(1, logical) > 0).sum())
                print(f"Flash prefix picks F{width} layer={i} start={start} matched={matched} picks={logical.numel()}")
    assert writes == starts
    return errors


@stage_mesh(trace_region_size=256 << 20)
@pytest.mark.parametrize("width", [1, 4], ids=["F1", "F4"])
@pytest.mark.timeout(5400)
def test_isolated_prefix(mesh_device, device_params, monkeypatch, width):
    """Use the serving stage on both halves with the same 7,680-token fixture as Blaze."""
    rank = int(os.environ["M5_RANK"])
    root = Path(os.environ["M5_GOLDEN"])
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["profile"] == ORIGINAL_PROFILE and manifest["chunk_size"] == CHUNK
    assert len(manifest["tokens"]) == 3 * CHUNK
    check_checkpoint(Path(os.environ["M5_CHECKPOINT"]), manifest["inputs"])
    errors = []
    with resident_stack(mesh_device, monkeypatch, 16, full_rank=rank, width=width) as (runtime, state, read):
        assert [layer.layer for layer in runtime.model.layers] == list(range(rank * 26, rank * 26 + 26))
        for layer in runtime.model.layers:
            records = {}
            for start in range(0, 3 * CHUNK, CHUNK):
                key = f"{start}-L{layer.layer}"
                records[start] = load_file(checked_record(root, manifest, key))
            errors.extend(_prefix(mesh_device, layer, state, read, width, records))
    assert not errors, errors
