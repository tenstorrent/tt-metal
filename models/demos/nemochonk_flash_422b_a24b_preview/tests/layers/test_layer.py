# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Replay independent per-layer reference inputs through the full 4x4 layer."""

import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import metrics
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layer_state import live_table
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers.resident_replay import (
    first_chunk_streams,
    replay_input,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import check_placement, packed_route_rows
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.layer import FlashLayer
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, FlashStage

RANK = int(os.getenv("M5_RANK", 0))
FAMILIES = ((0, 2, 3, 4), (50, 26, 27, 28))[RANK]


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


@stage_mesh
@pytest.mark.parametrize(
    "layer",
    [pytest.param(i, id=f"{'family' if i in FAMILIES else 'layer'}{i:02d}") for i in range(26 * RANK, 26 * (RANK + 1))],
)
def test_isolated_layer(mesh_device, device_params, layer):
    mesh = mesh_device
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[layer]
    )
    model = None
    try:
        stage = FlashStage.build(ref.cfg, RANK, forward_chunks=1, users=1)
        state = StageState.allocate(mesh, stage)
        model = FlashLayer(mesh, ref.cfg, stage, layer, ref.w[layer])
        replay_layer(mesh, model, state, live_table(mesh, stage, state, ref.cfg))
    finally:
        if model is not None and model.dsa:
            model.attention.release_sparse_mla_overlap_manager()
        release_blocks(mesh)
        ref.ckpt.close()


def _terminal_state_paths(mesh, monkeypatch, *, compare_state):
    """Same input on disjoint slots. Verify the writes via the producer's view of the migration table."""
    from models.demos.nemochonk_flash_422b_a24b_preview.tt import gdp_block

    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[51]
    )
    try:
        stage = FlashStage.build(ref.cfg, 1, forward_chunks=4, users=8)
        state = StageState.allocate(mesh, stage)
        last = FlashLayer(mesh, ref.cfg, stage, 51, ref.w[51])
        read = live_table(mesh, stage, state, ref.cfg) if compare_state else None
        rng = torch.Generator().manual_seed(516)
        parts = [replay_input(mesh, torch.randn((3 * 97, 5632), generator=rng)) for _ in range(4)]
        packed = ttnn.concat(parts, dim=2)
        cases = [
            [PrefillChunk(0, 0, CHUNK)],
            [PrefillChunk(0, CHUNK, CHUNK + 1)],
            [PrefillChunk(0, 0, 32)],
            [PrefillChunk(0, 32, CHUNK + 32)],
            [PrefillChunk(0, i * CHUNK, (i + 1) * CHUNK) for i in range(4)],
            [PrefillChunk(i, 0, CHUNK) for i in range(4)],
            [
                PrefillChunk(1, CHUNK, 2 * CHUNK),
                PrefillChunk(1, 2 * CHUNK, 2 * CHUNK + 7),
                PrefillChunk(2, CHUNK, CHUNK + 1),
                EMPTY_CHUNK,
            ],
        ]

        def unexpected(*args, **kwargs):
            pytest.fail("Executed an unused terminal output operation")

        for request in cases:
            expected = {}
            for c in request:
                if not c.is_empty:
                    expected[c.slot_id] = c.actual_end
            for only in (False, True):
                chunks = [
                    PrefillChunk(c.slot_id + 4, c.actual_start, c.actual_end) if only and not c.is_empty else c
                    for c in request
                ]
                prefixes = {}
                for c in chunks:
                    if not c.is_empty:
                        prefixes.setdefault(c.slot_id, c.actual_start)
                acks = []
                with monkeypatch.context() as patch:
                    if only:
                        patch.setattr(gdp_block, "gate_and_norm", unexpected)
                        patch.setattr(gdp_block, "output_projection", unexpected)
                        patch.setattr(last, "after", unexpected)
                        patch.setattr(last, "feed_forward", unexpected)
                    out = last(
                        parts[0] if len(request) == 1 else packed,
                        state,
                        chunks=chunks,
                        prefix_lengths=prefixes,
                        on_write=lambda *args: acks.append(args),
                        state_only=only,
                    )
                assert (out is None) == only
                assert acks == [(51, lane, c) for lane, c in enumerate(chunks) if not c.is_empty]
            if compare_state:
                for slot, end in expected.items():
                    full, just_state = read(51, slot, end), read(51, slot + 4, end)
                    assert set(full) == set(just_state) == {"gdp_state", "conv_state"}
                    for name, value in full.items():
                        assert torch.isfinite(value).all() and torch.count_nonzero(value)
                        torch.testing.assert_close(just_state[name], value, atol=0, rtol=0)
        ttnn.synchronize_device(mesh)
    finally:
        release_blocks(mesh)
        ref.ckpt.close()


@stage_mesh
@pytest.mark.skipif(os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") is not None, reason="Requires device state readback")
def test_terminal_state_matches_full_layer(mesh_device, device_params, monkeypatch):
    _terminal_state_paths(mesh_device, monkeypatch, compare_state=True)


@stage_mesh
@pytest.mark.skipif(not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"), reason="Compile-only mock mesh regression")
def test_mock_terminal_state_commands(mesh_device, device_params, monkeypatch):
    _terminal_state_paths(mesh_device, monkeypatch, compare_state=False)
