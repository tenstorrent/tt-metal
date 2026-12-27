# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The slice-order GDN state lifecycle (QWEN38_GDN_SLICE_STATE=1) against the tile state on the same inputs, layer 0:
teacher-forced decode, a chunked-rows pass with its commit (the prefill hand-off: tile copy in, slice order out),
decode after it, snapshot capture / restore, reset; plus the layout converter's round trip (bitwise)."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE, pcc, upload
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_state_layout as layout
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import Qwen38TTNNGDN, Qwen38TTNNGDNWeights

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

DIES = MESH_SHAPE[1]
CHUNK = gdn_module.CHUNK_SIZE
PCC_MIN = 0.999


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_state_layout_round_trip(mesh_device):
    host = torch.randn(1, DIES * 12, 128, 128) * 0.1
    tile = upload(mesh_device, host, ttnn.float32, shard_dim=1)
    slice_ = upload(
        mesh_device, torch.zeros(1, DIES, 192, 1024), ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, shard_dim=1
    )
    back = upload(mesh_device, torch.zeros(1, DIES * 12, 128, 128), ttnn.float32, shard_dim=1)
    layout.tile_to_slice(tile, slice_)
    layout.slice_to_tile(slice_, back)
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_sfpu_rows as sr

    got_slice = ttnn.to_torch(ttnn.get_device_tensors(slice_)[0]).reshape(192, 1024)
    assert torch.equal(got_slice, sr.to_sfpu_layout(host[:, :12]).reshape(192, 1024)), "tile -> slice order"
    got_back = torch.cat([ttnn.to_torch(t) for t in ttnn.get_device_tensors(back)], dim=1)
    assert torch.equal(got_back, host), "slice -> tile round trip"
    print("RESULT slice_state round_trip bitwise=1")
    for t in (tile, slice_, back):
        ttnn.deallocate(t)


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_slice_state_lifecycle_matches_tile_state(tp_harness, monkeypatch):
    harness = tp_harness
    weights = Qwen38TTNNGDNWeights.from_checkpoint(
        harness.checkpoint,
        harness.mesh_device,
        harness.contract,
        harness.component_cache_root,
        layer_index=0,
        tt_metal_sha=harness.tt_metal_sha,
    )
    module = Qwen38TTNNGDN(harness.mesh_device, harness.contract, weights, collective_topology=harness.topology)
    generator = torch.Generator().manual_seed(4242)
    hidden = (torch.randn((1, 64, HIDDEN_SIZE), generator=generator) * 0.5).to(torch.bfloat16)

    monkeypatch.setenv("QWEN38_GDN_SLICE_STATE", "0")
    tile_state = module.allocate_state()
    monkeypatch.setenv("QWEN38_GDN_SLICE_STATE", "1")
    slice_state = module.allocate_state()
    assert (
        slice_state.recurrent_slice is not None and tuple(slice_state.recurrent.shape) == gdn_module.SLICE_STATE_SHAPE
    )
    constants = module.allocate_rows_constants(CHUNK)
    rows = {"tile": module.allocate_rows_state(constants), "slice": module.allocate_rows_state(constants)}
    states = {"tile": tile_state, "slice": slice_state}
    scores = []

    def decode(position):
        token = harness.upload_sharded(hidden[:, position : position + 1].reshape(1, 1, 1, HIDDEN_SIZE))
        outs = {}
        for name, state in states.items():
            result = module.forward_decode(token, state)
            outs[name] = harness.download_sharded(result.hidden_sharded).float()
            ttnn.deallocate(result.hidden_sharded)
        ttnn.deallocate(token)
        return outs

    def check(label, outs):
        score = pcc(outs["slice"], outs["tile"])
        scores.append(score)
        print(f"RESULT slice_state {label} pcc={score:.6f}")
        assert score >= PCC_MIN, f"{label}: pcc {score:.6f}"

    try:
        for position in range(3):  # teacher-forced decode
            check(f"decode{position}", decode(position))
        # one chunked-rows pass of 9 real rows (accepted 8) and its commit: the prefill hand-off path
        chunk = torch.cat([hidden[:, 3:12], hidden[:, 12:13].expand(1, CHUNK - 9, HIDDEN_SIZE)], dim=1)
        device_chunk = harness.upload_sharded(chunk.reshape(1, 1, CHUNK, HIDDEN_SIZE))
        for name, state in states.items():
            module.sync_rows_history_from_state(state, rows[name])
            result = module.forward_rows(device_chunk, state, rows[name])
            accepted = upload(harness.mesh_device, torch.full((1, 1, 1, 1), 8.0), ttnn.float32)
            selectors = gdn_module.build_rows_selectors(accepted, constants)
            module.commit_rows(state, rows[name], selectors)
            state.conv_phase = 12 % gdn_module.CONV_KERNEL_SIZE
            module.sync_state_from_rows_history(rows[name], state)
            if result.final_state is not None:
                ttnn.deallocate(result.final_state)
            ttnn.deallocate(accepted)
            selectors.deallocate()
        ttnn.deallocate(device_chunk)
        assert slice_state.recurrent is slice_state.recurrent_slice, "commit_rows must end in the slice order"
        for position in range(12, 14):
            check(f"after_rows{position}", decode(position))
        # snapshot capture, one step, restore, the same step again: equal within each layout
        snapshots = {name: state.allocate_snapshot() for name, state in states.items()}
        for name, state in states.items():
            state.capture_into(snapshots[name])
        first = decode(14)
        for name, state in states.items():
            state.restore_from(snapshots[name])
        again = decode(14)
        for name in states:
            assert torch.equal(first[name], again[name]), f"{name}: snapshot restore"
        check("restored", again)
        for snapshot in snapshots.values():
            snapshot.deallocate()
        # reset, then decode from zero
        for state in states.values():
            state.reset_inplace()
        check("after_reset", decode(20))
        print(f"RESULT slice_state lifecycle min_pcc={min(scores):.6f}")
    finally:
        for state in states.values():
            state.deallocate()
        for rows_state in rows.values():
            rows_state.deallocate()
        constants.deallocate()
        weights.deallocate()
