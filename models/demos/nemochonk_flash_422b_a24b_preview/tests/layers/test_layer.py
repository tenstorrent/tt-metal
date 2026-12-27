# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Replay independent per-layer reference inputs through the full 4x4 layer."""

import os

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.reference.weights import FlashWeights
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layer_state import live_table
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers.resident_replay import replay_input, replay_layer
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import load_only, stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.decoder import FlashDecoderStage
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.layer import FlashLayer
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, FlashStage

RANK = int(os.getenv("M5_RANK", 0))
FAMILIES = ((0, 2, 3, 4), (50, 26, 27, 28))[RANK]


@stage_mesh
@pytest.mark.parametrize(
    "layer",
    [pytest.param(i, id=f"{'family' if i in FAMILIES else 'layer'}{i:02d}") for i in range(26 * RANK, 26 * (RANK + 1))],
)
def test_isolated_layer(mesh_device, device_params, layer):
    mesh = mesh_device
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[layer])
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

    ref = FlashWeights(os.environ["M5_CHECKPOINT"])
    try:
        load_only(monkeypatch, [51])
        decoder = FlashDecoderStage(mesh, ref, 1, users=8, forward_chunks=4, kv_only_last_layer=True)
        stage, (last,) = decoder.stage, decoder.layers
        state = StageState.allocate(mesh, stage)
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
                    taps = []
                    out, updated = decoder.forward(
                        parts[0] if len(request) == 1 else packed,
                        state,
                        chunks=chunks,
                        prefix_lengths=prefixes,
                        on_write=lambda *args: acks.append(args),
                        after_layer=None if only else lambda layer, _: taps.append(layer),
                    )
                assert taps == ([] if only else [51])
                assert updated == {slot + (4 if only else 0): end for slot, end in expected.items()}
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
