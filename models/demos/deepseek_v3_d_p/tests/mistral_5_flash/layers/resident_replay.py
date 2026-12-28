# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Replay F1 and F4 against recorded layer boundaries on one physical 4×4 mesh."""

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.chunk_layout import pack_forward_tokens
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import (
    ORIGINAL_PROFILE,
    check_checkpoint,
    checked_record,
)
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.weights import FlashWeights
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.mesh import check_dsa_workspace, isolated_layers, resident_stack
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.moe_reference import (
    checkpoint_ids,
    packed_route_rows,
    routing_ids,
)
from models.demos.deepseek_v3_d_p.tests.moe_block.checkpoint import check_placement
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import flash_stage_reader
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, LAYERS_PER_STAGE
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.transformer import FlashDecoderStage
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_5_flash import FlashAdapter


def first_chunk_streams(composed, width, live):
    """Restore each lane from the four SP rows for chunks starting at zero."""
    if width not in (1, 4) or not 0 < live <= CHUNK or composed.shape != (1, 3, width * CHUNK, 5632):
        raise ValueError("Expected one or four complete device chunks and a nonempty live prefix")
    rows = composed.reshape(3, 4, width, CHUNK // 4, 5632)
    return rows.permute(2, 1, 3, 0, 4).reshape(width, CHUNK, 3, 5632)[:, :live]


def replay_input(mesh, rows):
    rows = rows.reshape(-1, 3, 5632)
    if len(rows) < CHUNK:
        # A causal layer cannot use the suffix outside the scored prefix.
        rows = rows.repeat((CHUNK + len(rows) - 1) // len(rows), 1, 1)[:CHUNK]
    return chunk_to_device(mesh, rows.transpose(0, 1).unsqueeze(0).contiguous(), (2, 3))


def run_stage_chunk(mesh, model, state, root, chunk, tokens):
    """Enter at tokens on stage 0 and the recorded BF16 residual on stage 1. Keep state between chunks."""
    start, end, slot = chunk.actual_start, chunk.actual_end, chunk.slot_id
    if not 0 < end - start == len(tokens) <= CHUNK:
        raise ValueError("Expected one nonempty stage chunk and its token IDs")
    stage = model.stage
    if stage.layout.layers[0] == 0:
        from models.demos.deepseek_v3_d_p.tt.runners.input_prep import prepare_prefill_input_tensor

        ids = (tokens * ((CHUNK + len(tokens) - 1) // len(tokens)))[:CHUNK]
        x = prepare_prefill_input_tensor(ids, mesh, 4, False, tuple(mesh.shape), 0, chunk_start=start)
    else:
        first = stage.layout.layers[0]
        assert first == LAYERS_PER_STAGE
        with safe_open(str(root / f"{start}-L{first}.safetensors"), framework="pt") as record:
            rows = record.get_tensor("in")
            assert rows.shape == (3 * len(tokens), 5632)
            x = replay_input(mesh, rows)
    completed = []

    out, offsets = model.forward(
        x, state, chunks=[chunk], prefix_lengths={slot: start}, after_layer=lambda i, _: completed.append(i)
    )
    assert offsets == {slot: end}
    assert completed == stage.layout.layers
    return out


def packed_layer(mesh, layer, compare):
    """Cross an SP boundary, then reuse dirty slots for the F1 control."""
    golden = load_file(Path(os.environ["M5_GOLDEN"]) / f"0-L{layer}.safetensors")
    x = golden["in"].reshape(-1, 3, golden["in"].shape[-1])
    with isolated_layers(mesh, [layer], width=4, users=2) as ((model,), state, _):

        def forward(chunks, prefix, offset):
            starts = [c.actual_start for c in chunks]
            order = torch.tensor(
                pack_forward_tokens([list(range(i * CHUNK, (i + 1) * CHUNK)) for i in range(len(chunks))], starts, 4)
            )
            # Vary the repeated reference rows independently on each lane.
            source = (order + order // CHUNK + offset * (CHUNK + 1)) % len(x)
            dev = replay_input(mesh, x[source])
            out = model(dev, state, chunks=chunks, prefix_lengths=prefix)
            values = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))
            live = torch.cat([torch.arange(c.actual_end - c.actual_start) + i * CHUNK for i, c in enumerate(chunks)])
            return values[0].transpose(0, 1)[order.argsort()[live]].float()

        initial = [PrefillChunk(0, 0, 672)]
        chunks = [PrefillChunk(0, 672, 3232), PrefillChunk(0, 3232, 3297), PrefillChunk(1, 0, 123), EMPTY_CHUNK]
        forward(initial, {0: 0}, 3)
        actual = forward(chunks, {0: 672, 1: 0}, 0)
        # Reuse dirty slots to exercise the zero-start path in both cache types.
        forward(initial, {0: 0}, 3)
        expected = torch.cat(
            [forward([c], {c.slot_id: c.actual_start}, i) for i, c in enumerate(chunks) if not c.is_empty]
        )
        lengths = [c.actual_end - c.actual_start for c in chunks if not c.is_empty]
        for lane, (a, b) in enumerate(zip(actual.split(lengths), expected.split(lengths), strict=True)):
            compare(f"L{layer} packed lane {lane}", b, a, 0.99, 0.01)


def _check_packed_first_chunk(mesh, model, state, read, record, serial, slot, score, serial_routes):
    """Use a disjoint slot for each lane and retain the serial user's state for comparison."""
    if serial.shape[0] != CHUNK or slot < 4 or model.stage.forward_chunks != 4:
        raise ValueError("F4 parity requires a complete first chunk, four fresh slots and a serial control")
    previous = read(model.layer, slot, CHUNK)
    slots = [slot - i for i in range(1, 5)]
    chunks = [PrefillChunk(s, 0, CHUNK) for s in slots]
    x = replay_input(mesh, record["in"])
    out = model(ttnn.concat([x] * 4, dim=2), state, chunks=chunks, prefix_lengths=dict.fromkeys(slots, 0))
    full = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))
    lanes = first_chunk_streams(full, 4, CHUNK)
    if serial_routes is not None:
        head = model.feed_forward._block(4 * CHUNK, 4).last_head
        ids, weights = serial_routes
        for lane, route in enumerate(packed_route_rows(head)):
            assert torch.equal(route[:, :10], ids), (model.layer, lane)
            # Positive BF16 scores are stored as unsigned words. Grouping can change the last bit.
            assert (route[:, 10:] - weights).abs().max() <= 1, (model.layer, lane)
    torch.testing.assert_close(read(model.layer, slot, CHUNK), previous, atol=0, rtol=0)
    expected = record["out"].reshape(CHUNK, 3, 5632)
    for i, (user, lane) in enumerate(zip(slots, lanes, strict=True)):
        for j in range(3):
            score(f"packed={i} checkpoint=stream{j}", lane[:, j], expected[:, j])
            score(f"packed={i} serial=stream{j}", lane[:, j], serial[:, j], limit=0.01)
        live = read(model.layer, user, CHUNK)
        assert live.keys() == previous.keys()
        for key, value in live.items():
            score(f"packed={i} checkpoint={key}", value, record["post." + key])
            score(f"packed={i} serial={key}", value, previous[key])


def replay_layer(mesh, model, state, read, compare, *, slot=0, packed=False):
    layer = model.layer
    record = load_file(Path(os.environ["M5_GOLDEN"]) / f"0-L{layer}.safetensors")
    expected = record["out"].float().reshape(-1, 3, 5632)
    n = len(expected)
    assert 0 < n <= CHUNK
    x = replay_input(mesh, record["in"])
    y = model(x, state, chunks=[PrefillChunk(slot, 0, CHUNK)], prefix_lengths={slot: 0})
    full = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))
    assert torch.isfinite(full).all()
    actual = first_chunk_streams(full, 1, n)[0].float()
    ok = True

    def score(name, a, b, *, limit=0.10):
        nonlocal ok
        ok &= compare(f"L{layer} {name}", b.float(), a.float(), 0.99, limit)

    for i in range(3):
        score(f"stream={i}", actual[:, i], expected[:, i])
    serial_routes = None
    # With repeated padding the last written carry is past the reference prefix.
    if n == CHUNK:
        for key, value in read(layer, slot, n).items():
            score(f"state={key}", value, record["post." + key])
        if model.ffn == "moe":
            ffn = model.feed_forward
            serial_routes = check_placement(ffn._block(CHUNK).last_head, ffn.dims, CHUNK)
            picks, _ = serial_routes
            matched = int((record["router"].gather(1, checkpoint_ids(model.feed_forward)[picks]) > 0).sum())
            print(f"Flash placement layer={layer} matched={matched} picks={picks.numel()}")
    if packed:
        _check_packed_first_chunk(mesh, model, state, read, record, actual, slot, score, serial_routes)
    return ok


def isolated_layer(mesh, layer, compare):
    with isolated_layers(mesh, [layer], width=1, users=1) as ((model,), state, cfg):
        replay_layer(mesh, model, state, flash_stage_reader(mesh, model.stage, state, cfg), compare)


def stage_records():
    rank = int(os.getenv("M5_RANK", "0"))
    root = Path(os.environ["M5_GOLDEN"])
    checkpoint = Path(os.environ["M5_CHECKPOINT"])
    manifest = json.loads((root / "manifest.json").read_text())
    check_checkpoint(checkpoint, manifest["inputs"])
    layers = range(rank * LAYERS_PER_STAGE, (rank + 1) * LAYERS_PER_STAGE)
    return rank, layers, root, checkpoint, manifest


def _isolate(mesh, model, state, cfg, compare):
    read = flash_stage_reader(mesh, model.stage, state, cfg)
    packed = os.environ.get("M5_CHECK_F4_LAYERS") == "1"
    ok = True
    for layer in model.layers:
        ok &= replay_layer(mesh, layer, state, read, compare, slot=state.kda_states.num_slots - 1, packed=packed)
        if layer.ffn == "moe":
            # Materialize the F4 head and prove that it shares routed storage.
            moe = layer.feed_forward
            moe._weights(moe._block(4 * CHUNK, 4))
            assert len(moe._routed_w) == 1

    check_dsa_workspace(model)
    return ok


def resident_stage(mesh, compare):
    rank, layers, root, checkpoint, manifest = stage_records()
    for i in layers:
        checked_record(root, manifest, f"0-L{i}")
    ref = FlashWeights(checkpoint)
    model = None
    try:
        folder = FlashAdapter().weight_cache_path(tuple(mesh.shape))
        model = FlashDecoderStage(mesh, ref, rank, users=16, forward_chunks=4, cache_path=folder)
        state = model.stage.allocate_caches(mesh)

        if not _isolate(mesh, model, state, ref.cfg, compare):
            return

        # Exercise the sequential path only after every independent check passes.
        tokens = manifest["tokens"][:CHUNK]
        out = run_stage_chunk(mesh, model, state, root, PrefillChunk(15, 0, len(tokens)), tokens)
        actual = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))
        actual = first_chunk_streams(actual, 1, len(tokens)).reshape(-1, 5632).float()
        expected = load_file(root / f"0-L{layers[-1]}.safetensors")["out"].float()
        compare(f"rank {rank} stage output", expected, actual, 0.99, 0.10)

    finally:
        if model is not None:
            model.release_sub_device_managers()
        release_blocks(mesh)
        ref.ckpt.close()


def _prefix(mesh, layer, state, read, width, records, compare):
    """Keep this layer's own KV or carry live, substituting only the recorded residual at each boundary."""
    i, slot = layer.layer, 15
    composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))
    writes = []

    def score(start, field, value, expected):
        compare(f"L{i} F{width} {start} {field}", expected.float(), value.float(), 0.99, 0.10)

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


def isolated_prefix(mesh_device, monkeypatch, width, compare):
    """Replay a three-chunk prefix with live per-layer caches on the serving stage."""
    rank, layers, root, _, manifest = stage_records()
    assert manifest["profile"] == ORIGINAL_PROFILE and manifest["chunk_size"] == CHUNK
    assert len(manifest["tokens"]) == 3 * CHUNK
    with resident_stack(mesh_device, monkeypatch, 16, full_rank=rank, width=width) as (runtime, state, read):
        assert [layer.layer for layer in runtime.model.layers] == list(layers)
        for layer in runtime.model.layers:
            records = {}
            for start in range(0, 3 * CHUNK, CHUNK):
                key = f"{start}-L{layer.layer}"
                records[start] = load_file(checked_record(root, manifest, key))
            _prefix(mesh_device, layer, state, read, width, records, compare)


def mixed_width_warmup(mesh_device, compare):
    """Warm F1 and all packed prefix shapes with both MoE word slabs resident."""
    mesh = mesh_device
    with isolated_layers(mesh, range(4), width=4, users=16) as (layers, state, cfg):
        read = flash_stage_reader(mesh, layers[0].stage, state, cfg)
        for layer in layers:
            replay_layer(mesh, layer, state, read, compare, slot=15)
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
