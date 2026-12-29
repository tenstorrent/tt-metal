# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Inputs, stage construction and state readers for the common replay tests."""

import json
import os
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.adapter import get_adapter
from models.demos.common.prefill.prefill_chunk import PrefillChunk, pad_chunks
from models.demos.deepseek_v3_d_p.tests.prefill_cases.execution import (
    LayerReplay,
    StreamBar,
    TraceSchedule,
    TraceSequence,
    compiled_stage,
    paired_forwards,
    traced_norm_resources,
)
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import (
    CHUNK,
    LAYERS_PER_STAGE,
    SPARSE_DISPATCH_FROM,
    FlashStage,
)


def replay_input(mesh, rows):
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device

    rows = rows.reshape(-1, 3, 5632)
    if len(rows) < CHUNK:
        # A causal layer cannot use the suffix outside the scored prefix.
        rows = rows.repeat((CHUNK + len(rows) - 1) // len(rows), 1, 1)[:CHUNK]
    return chunk_to_device(mesh, rows.transpose(0, 1).unsqueeze(0).contiguous(), (2, 3))


def read(t):
    return torch.stack([ttnn.to_torch(c) for c in ttnn.get_device_tensors(t)])


def load_only(monkeypatch, ids):
    """Limit checkpoint reads without changing stage numbering or state strides."""
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.transformer import FlashDecoderStage

    load = FlashDecoderStage._load_layers

    def subset(model, weights, layers, cache):
        if not set(ids) <= set(layers):
            raise ValueError(f"Requested layers {ids} outside stage {layers}")
        return load(model, weights, ids, cache)

    monkeypatch.setattr(FlashDecoderStage, "_load_layers", subset)


@contextmanager
def checkpoint_block(mesh, layer, width=1):
    """Share the stage, checkpoint lifetime and program teardown across block and layer cases."""
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.weights import FlashWeights
    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.moe_reference import routed_cache
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.block import FlashLayer
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks

    with ExitStack() as stack:
        weights = FlashWeights(os.environ["PREFILL_HF_MODEL"])
        stack.callback(weights.ckpt.close)
        stage = FlashStage.build(weights.cfg, layer // LAYERS_PER_STAGE, forward_chunks=width, users=16)
        stack.callback(release_blocks, mesh)
        block = FlashLayer(
            mesh, weights.cfg, stage, layer, weights.layer(layer), cache_path=routed_cache(mesh, weights.ckpt)
        )
        if block.dsa:
            stack.callback(block.attention.release_sparse_mla_overlap_manager)
        yield stage, block, weights.cfg


@contextmanager
def recorded_layer(mesh, device, request, layer, width, tokens):
    """Supply all three residual streams and the post-write state from the unrounded reference."""
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import ORIGINAL_PROFILE, checked_record
    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.state import stage_reader

    root = Path(os.environ["PREFILL_TRACE_DIR"])
    manifest = _recording(root)
    if (manifest["profile"], manifest["chunk_size"], len(manifest["tokens"])) != (ORIGINAL_PROFILE, CHUNK, tokens):
        raise ValueError(f"Expected a {tokens}-token {ORIGINAL_PROFILE} trace with {CHUNK}-token chunks")
    records = {s: load_file(checked_record(root, manifest, f"{s}-L{layer}")) for s in range(0, tokens, CHUNK)}
    reference = {}
    for s, record in records.items():
        for i, value in enumerate(record["out"].reshape(CHUNK, 3, -1).unbind(1)):
            reference[f"{s}/stream{i}"] = value.float()
        reference.update({f"{s}/{k[5:]}": v.float() for k, v in record.items() if k.startswith("post.")})

    with checkpoint_block(mesh, layer, width) as (stage, block, cfg):
        state = stage.allocate_caches(mesh)
        read = stage_reader(mesh, stage, state, cfg)

        def inputs(batch, on_write):
            parts = []
            for item in batch:
                parts.append(
                    ttnn.zeros_like(parts[0]) if item.is_empty else replay_input(mesh, records[item.actual_start]["in"])
                )
            x = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
            return (x, state), dict(
                chunks=batch, prefix_lengths={batch[0].slot_id: batch[0].actual_start}, on_write=on_write
            )

        def read_output(result, batch):
            full = ttnn.to_torch(
                result, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=tuple(mesh.shape), dims=(2, 3))
            )
            # Each SP shard stores all packed lanes contiguously.
            rows = full.reshape(3, mesh.shape[0], len(batch), CHUNK // mesh.shape[0], -1).transpose(1, 2)
            return {
                f"{c.actual_start}/stream{i}": rows[i, lane].reshape(CHUNK, -1).float()
                for lane, c in enumerate(batch)
                if not c.is_empty
                for i in range(3)
            }

        def read_write(item):
            # As in the reference, compare both BF16 history and FP32 carry in FP32.
            return {k: v.float() for k, v in read(layer, item.slot_id, item.actual_end).items()}

        yield LayerReplay(
            block,
            inputs,
            read_output,
            reference,
            dict.fromkeys(reference, StreamBar(0.99, 0.10)),
            read_write=read_write,
            slot=15,
            serial_control=(14, StreamBar(0.99, 0.01)),
        )


def _paired_rows(width, before):
    """Slot IDs, initial offsets, final chunk length and distance to the eager controls."""
    if width == 1:
        for slot, control_slot, start, length in [
            (1, 3, 0, CHUNK),
            (0, 2, 0, CHUNK),
            (1, 3, CHUNK, CHUNK),
            (0, 2, CHUNK, 32),
            (0, 2, CHUNK + 32, CHUNK),
            (0, 2, 2 * CHUNK + 32, 17),
            (1, 3, 2 * CHUNK, CHUNK - 1),
            # Recycle a longer history and compare the new prompt plus one decode token with a fresh slot.
            (0, 4, 0, CHUNK),
            (0, 4, CHUNK, 1),
            *((0, 2, 0, n) for n in (1, 159, 128, 193, 1360)),
            (1, 3, 0, CHUNK),
            (0, 2, 0, CHUNK),
        ]:
            yield [slot], start, length, control_slot - slot, True
    else:
        for slots, start, tail in (
            ([0, 1, 2, 3], 0, CHUNK),
            ([0, 0, 1], CHUNK, CHUNK),
            ([3], CHUNK, CHUNK),
            ([1, 1, 1, 1], 0, CHUNK),
            ([0, 0, 2, 2], 0, CHUNK),
            ([0, 2], 2 * CHUNK, 32),
            ([2], 2 * CHUNK + 32, CHUNK),
            ([0], 3 * CHUNK, 1),
            ([2, 3, 0, 1], 0, CHUNK),
            ([3, 3, 3, 3], 0, CHUNK - 1),
            ([1, 1, 1, 1], 0, 1360),
            ([1, 1, 1], 0, 159),
            ([0, 1], 0, 128),
            ([0], 0, 1360),
            ([3, 3, 3, 1], 0, CHUNK),
            ([0, 0, 2, 3], 0, CHUNK),
        ):
            yield slots, start, tail, width, True
    # Cross the single cutoff in both modes, then resume a short dispatch at a rotated offset.
    offset = max(2, width)
    for start in range(0, before, width * CHUNK):
        yield [1] * min(width, (before - start) // CHUNK), start, CHUNK, offset, start == 0
    if width == 1:
        yield [1], before, CHUNK, offset, True
    else:
        # Only later lanes cross the cutoff.
        yield [0, 1, 1, 1], {0: 0, 1: before}, CHUNK, offset, True
    start = before + (1 if width == 1 else 3) * CHUNK
    yield [1], start, 32, offset, True
    yield [1], start + 32, 1, offset, True


def _recording(root):
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import check_checkpoint

    manifest = json.loads((root / "manifest.json").read_text())
    check_checkpoint(Path(os.environ["PREFILL_HF_MODEL"]), manifest["inputs"])
    return manifest


def _token_inputs(rt, tokens=None):
    """Draw once per batch so the control and replay receive identical producer words."""
    from models.demos.common.prefill.tests.producer_inputs import input_row

    rng = torch.Generator().manual_seed(37880 + rt.config.forward_chunks)

    def row(c):
        if tokens is not None:
            return [] if c.is_empty else tokens[c.actual_start : c.actual_end]
        return torch.randint(2, rt.weights.cfg["vocab_size"], (c.actual_end - c.actual_start,), generator=rng).tolist()

    def inputs(i, chunks):
        rows = [input_row(row(c)) for c in chunks]
        return lambda: rt.make_forward_input(rows, [c.actual_start for c in chunks])

    return inputs


def _interleaved(mesh, name):
    from models.demos.common.prefill.tests.producer_inputs import STAGE_LENGTHS, boundary_forwards, stage_wire
    from models.demos.deepseek_v3_d_p.tt.runners.input_prep import _upload_ids

    with stage_wire(name, 1, len(STAGE_LENGTHS)) as wire:
        batches = list(boundary_forwards(wire, STAGE_LENGTHS, os.getenv("PREFILL_PRODUCER_SLOT_TRACES")))
    chunks = [list(batch) for batch, _ in batches]
    words = tuple(torch.from_numpy(rows.view("int32")) for _, rows in batches)

    def inputs(i, batch):
        return lambda: _upload_ids(words[i], mesh, tuple(mesh.shape), 0)

    sequence = TraceSequence(chunks, (("trace", 0), ("eager", 0)), samples=(16, len(chunks) - 1))
    return inputs, TraceSchedule([sequence], wire_words=words)


def _tail_inputs(rt):
    tokens = _recording(Path(os.environ["M5_REAL_REPLAY"]))["tokens"]
    if len(tokens) < 4 * CHUNK:
        raise ValueError("Packed replay requires at least four full chunks")
    chunks = [PrefillChunk(3, i * CHUNK, (i + 1) * CHUNK) for i in range(4)]
    batches = [pad_chunks(chunks[:n], 4) for n in range(1, 5)]
    return _token_inputs(rt, tokens), TraceSchedule(full_loop_batches=batches, state_fields=58)


@contextmanager
def trace_stage(mesh, request, *, profile, scenario):
    """Provide stage state and input schedules to the shared trace driver."""
    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.state import stage_reader
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks

    monkeypatch = request.getfixturevalue("monkeypatch")
    width, users = {1: (1, 5), 4: (4, 8), "F1-interleaved": (1, 16), "F4-tail": (4, 16)}[scenario]
    adapter = get_adapter(profile.name)
    cfg = adapter.load_hf_config()
    params = profile.params(
        0, width, use_trace=True, num_users=users, weight_cache_path=adapter.weight_cache_path(tuple(mesh.shape))
    )
    if scenario != "F4-tail":
        load_only(monkeypatch, range(4))

    def release(rt, state):
        release_blocks(mesh)
        rt.weights.ckpt.close()

    with compiled_stage(adapter, mesh, cfg, params, release) as (rt, state, stack):
        read_state = stage_reader(mesh, rt.model.stage, state, rt.weights.cfg)
        layers = rt.model.layers
        sparse = [layer.attention for layer in layers if layer.dsa]
        scans = [layer.attention.scan for layer in layers if not layer.dsa]
        scratch = sparse[0]._sparse_kv_gather_buffer
        resources = {
            "cache binding": (id(rt._compiled_cache()), id(state)),
            "initial prefixes": (rt.live_prefixes.copy(), {}),
            "updates per token": ({scan.updates_per_token for scan in scans}, {3}),
            "heads per group": ({scan.heads_per_group for scan in scans}, {3}),
            "dispatch planners": ({id(b._dispatch) for b in sparse}, {id(sparse[0]._dispatch)} - {id(None)}),
            "gather buffers": ({id(b._sparse_kv_gather_buffer) for b in sparse}, {id(scratch)}),
            "gather reallocation": (len(sparse[0].tt_ccl.mla_sparse_kv_gather_outgrown), 0),
            "gather shape": (tuple(scratch.shape), (1, 1, 160 * 2048, 656)),
            "gather bytes": (scratch.shape[2] * scratch.buffer_aligned_page_size(), 220 << 20),
        }

        def snapshot(slot, start, end):
            return {layer.layer: read_state(layer.layer, slot, end, start=start) for layer in layers}

        if scenario == "F4-tail":
            inputs, schedule = _tail_inputs(rt)
        elif scenario == "F1-interleaved":
            inputs, schedule = _interleaved(mesh, profile.name)
        else:
            if width > 1:
                ccl = rt.model.layers[0].before.distributed.tt_ccl
                stack.enter_context(traced_norm_resources(rt, ccl, CHUNK // mesh.shape[0], monkeypatch))
            before = SPARSE_DISPATCH_FROM - CHUNK
            inputs = _token_inputs(rt)
            groups = paired_forwards(_paired_rows(width, before), CHUNK, width, state_from=before)
            schedule = TraceSchedule(groups, completion_layers=tuple(range(4)) if width == 1 else ())

        yield rt, state, inputs, snapshot, replace(
            schedule, resources=resources, dispatch_from=SPARSE_DISPATCH_FROM, trace_alignment=CHUNK
        )
