# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Single-stage layer checks with resident weights, isolated prefixes and sequential replay."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import (
    ORIGINAL_PROFILE,
    check_checkpoint,
    checked_record,
)
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.weights import FlashWeights
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.layers.resident_replay import (
    first_chunk_streams,
    replay_input,
    replay_layer,
    run_stage_chunk,
)
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.mesh import (
    check_dsa_workspace,
    isolated_layers,
    metrics,
    resident_stack,
)
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.moe_reference import (
    checkpoint_ids,
    routing_ids,
    within_tolerance,
)
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import flash_stage_mesh
from models.demos.deepseek_v3_d_p.tests.test_kv_chunk_table import flash_stage_reader
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, LAYERS_PER_STAGE
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.transformer import FlashDecoderStage
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_5_flash import FlashAdapter


@pytest.fixture(scope="module")
def stage_records():
    rank = int(os.environ["M5_RANK"])
    root = Path(os.environ["M5_GOLDEN"])
    checkpoint = Path(os.environ["M5_CHECKPOINT"])
    manifest = json.loads((root / "manifest.json").read_text())
    check_checkpoint(checkpoint, manifest["inputs"])
    layers = range(rank * LAYERS_PER_STAGE, (rank + 1) * LAYERS_PER_STAGE)
    return rank, layers, root, checkpoint, manifest


def _memory(mesh, label):
    ttnn.synchronize_device(mesh)
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    print(
        f"Flash DRAM {label} banks={v.num_banks} allocated={v.total_bytes_allocated_per_bank} free={v.total_bytes_free_per_bank} contiguous={v.largest_contiguous_bytes_free_per_bank}"
    )


def _isolate(mesh, model, state, cfg):
    read = flash_stage_reader(mesh, model.stage, state, cfg)
    failures = []
    packed = os.environ.get("M5_CHECK_F4_LAYERS") == "1"
    for layer in model.layers:
        try:
            replay_layer(mesh, layer, state, read, slot=state.kda_states.num_slots - 1, packed=packed)
        except AssertionError as error:
            failures.append((layer.layer, str(error)))
            print("Flash parity failure", layer.layer, str(error)[:200])
        if layer.ffn == "moe":
            # Materialize the F4 head and prove that it shares routed storage.
            moe = layer.feed_forward
            moe._weights(moe._block(4 * CHUNK, 4))
            assert len(moe._routed_w) == 1
        _memory(mesh, f"layer_{layer.layer}")
    check_dsa_workspace(model)
    return failures


@flash_stage_mesh
@pytest.mark.timeout(5400)
def test_resident_stage(mesh_device, device_params, stage_records):
    mesh = mesh_device
    rank, layers, root, checkpoint, manifest = stage_records
    for i in layers:
        checked_record(root, manifest, f"0-L{i}")
    ref = FlashWeights(checkpoint)
    model = None
    try:
        _memory(mesh, "empty")
        folder = FlashAdapter().weight_cache_path(tuple(mesh.shape))
        model = FlashDecoderStage(mesh, ref, rank, users=16, forward_chunks=4, cache_path=folder)
        state = model.stage.allocate_caches(mesh)
        _memory(mesh, "before_experts")
        failures = _isolate(mesh, model, state, ref.cfg)
        assert not failures, failures

        # Exercise the sequential path only after every independent check passes.
        tokens = manifest["tokens"][:CHUNK]
        out = run_stage_chunk(mesh, model, state, root, PrefillChunk(15, 0, len(tokens)), tokens, lambda *_: None)
        actual = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))
        actual = first_chunk_streams(actual, 1, len(tokens)).reshape(-1, 5632).float()
        expected = load_file(root / f"0-L{layers[-1]}.safetensors")["out"].float()
        error = ((actual - expected).norm() / expected.norm()).item()
        pcc = torch.corrcoef(torch.stack([actual.flatten(), expected.flatten()]))[0, 1].item()
        print(f"Flash stage={rank} PCC={pcc:.7f} NRMSE={error:.7f}")
        _memory(mesh, "resident")
        assert pcc >= 0.99 and error <= 0.10
    finally:
        if model is not None:
            model.release_sub_device_managers()
        release_blocks(mesh)
        ref.ckpt.close()


@flash_stage_mesh
@pytest.mark.timeout(600)
def test_mixed_width_warmup(mesh_device, device_params):
    """Warm F1 and all packed prefix shapes with both MoE word slabs resident."""
    mesh = mesh_device
    with isolated_layers(mesh, range(4), width=4, users=16) as (layers, state, cfg):
        read = flash_stage_reader(mesh, layers[0].stage, state, cfg)
        for layer in layers:
            replay_layer(mesh, layer, state, read, slot=15)
        moe = layers[-1].feed_forward
        moe._weights(moe._block(4 * CHUNK, 4))
        x = replay_input(mesh, load_file(Path(os.environ["M5_GOLDEN"]) / "0-L0.safetensors")["in"])
        x = ttnn.concat([x] * 4, dim=2)
        first_free = None
        for pattern in ("AAAA", "AAAB", "AABB", "AABC", "ABCD", "AAAA"):
            chunks = []
            for lane, letter in enumerate(pattern):
                start = pattern[:lane].count(letter) * CHUNK
                chunks.append(PrefillChunk(ord(letter) - ord("A"), start, start + CHUNK))
            streams = x
            for layer in layers:
                streams = layer(streams, state, chunks=chunks, prefix_lengths={i: 0 for i in range(4)})
            ttnn.synchronize_device(mesh)
            view = ttnn.get_memory_view(mesh, ttnn.BufferType.L1_SMALL)
            print(
                f"Flash warmup {pattern} allocated={view.total_bytes_allocated_per_bank} free={view.total_bytes_free_per_bank}"
            )
            if first_free is None:
                first_free = view.total_bytes_free_per_bank
            assert view.total_bytes_free_per_bank == first_free
            assert torch.isfinite(ttnn.to_torch(ttnn.get_device_tensors(streams)[0])).all()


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
                logical = checkpoint_ids(layer.feed_forward)[routes[lane]]
                matched = int((record["router"].gather(1, logical) > 0).sum())
                print(f"Flash prefix picks F{width} layer={i} start={start} matched={matched} picks={logical.numel()}")
    assert writes == starts
    return errors


@flash_stage_mesh(trace_region_size=256 << 20)
@pytest.mark.parametrize("width", [1, 4], ids=["F1", "F4"])
@pytest.mark.timeout(5400)
def test_isolated_prefix(mesh_device, device_params, monkeypatch, width, stage_records):
    """Use the serving stage on both halves with the same 7,680-token fixture as Blaze."""
    rank, layers, root, _, manifest = stage_records
    assert manifest["profile"] == ORIGINAL_PROFILE and manifest["chunk_size"] == CHUNK
    assert len(manifest["tokens"]) == 3 * CHUNK
    errors = []
    with resident_stack(mesh_device, monkeypatch, 16, full_rank=rank, width=width) as (runtime, state, read):
        assert [layer.layer for layer in runtime.model.layers] == list(layers)
        for layer in runtime.model.layers:
            records = {}
            for start in range(0, 3 * CHUNK, CHUNK):
                key = f"{start}-L{layer.layer}"
                records[start] = load_file(checked_record(root, manifest, key))
            errors.extend(_prefix(mesh_device, layer, state, read, width, records))
    assert not errors, errors
