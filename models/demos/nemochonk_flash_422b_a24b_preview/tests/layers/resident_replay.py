# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run F1 against the original stage boundary on a single physical 4×4 mesh."""

import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.compare_replays import metrics
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import check_placement, packed_route_rows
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

    def receive(i, streams):
        completed.append(i)
        observe(i, streams)

    out, offsets = model.forward(x, state, chunks=[chunk], prefix_lengths={slot: start}, after_layer=receive)
    assert offsets == {slot: end}
    assert completed == stage.layout.layers
    return out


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
        head = model.feed_forward._block(4 * CHUNK, 4)
        assert head.row_blocks == len(chunks), (model.layer, head.row_blocks)
        rows = ttnn.get_device_tensors(head.last_head.routing_rows)
        routes = packed_route_rows(torch.stack([ttnn.to_torch(t).reshape(-1, 20) for t in rows]), head.row_blocks)
        ids, weights = serial_routes
        for lane, route in enumerate(routes):
            changed_ids = int((route[:, :10] != ids).sum())
            changed_weights = int((route[:, 10:] != weights).sum())
            print(
                f"Flash routing layer={model.layer} lane={lane} blocks={head.row_blocks} "
                f"changed_ids={changed_ids} changed_weights={changed_weights}"
            )
            assert not (changed_ids or changed_weights), (model.layer, lane, changed_ids, changed_weights)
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


def replay_layer(mesh, model, state, read, *, slot=0, packed=False):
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
    failures = []

    def score(name, a, b, *, limit=0.10):
        assert a.shape == b.shape, (layer, name, a.shape, b.shape)
        result = metrics(a, b)
        pcc, error = result["pcc"], result["nrmse"]
        print(f"Flash layer={layer} {name} rows={n} PCC={pcc:.7f} NRMSE={error:.7f}")
        if not (pcc >= 0.99 and error <= limit):
            failures.append((name, pcc, error))

    for i in range(3):
        score(f"stream={i}", actual[:, i], expected[:, i])
    serial_routes = None
    # With repeated padding the last written carry is past the reference prefix.
    if n == CHUNK:
        for key, value in read(layer, slot, n).items():
            score(f"state={key}", value, record["post." + key])
        if model.ffn == "moe":
            serial_routes = check_placement(model.feed_forward._block(CHUNK).last_head, return_weights=True)
            picks, _ = serial_routes
            matched = int((record["router"].gather(1, model.feed_forward.checkpoint_ids[picks]) > 0).sum())
            print(f"Flash placement layer={layer} matched={matched} picks={picks.numel()}")
    if packed:
        _check_packed_first_chunk(mesh, model, state, read, record, actual, slot, score, serial_routes)
    assert not failures, failures
