# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""QSA decode on the 1xTP_SIZE mesh against the torch reference: one checkpoint layer, positions 0..5 with the KV and index
caches carried on both sides, the checkpoint's RoPE at each position, PCC per position.  Position 3 closes the first
four-token index block (the device needs the block's first-token RoPE for that) and positions 4 and 5 attend across
the block boundary.  At this length the 2,048-token budget covers every causal token, so the device's sparse selection
and the reference's dense attention see the same keys.

test_qsa_component.py proves ``Qwen38QSA`` against the pinned Transformers module on the CPU; this is the device side.

Run:  pytest models/demos/blackhole/qwen38_flash_next/tests/test_qsa_tp.py -v -s
Env:  HF_MODEL, MESH_DEVICE (P150x4 default, P150x8); TT_CACHE_PATH optional (component cache reuse)
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE, pcc
from models.demos.blackhole.qwen38_flash_next.tt.model import text_rope
from models.demos.blackhole.qwen38_flash_next.tt.qsa import Qwen38QSA, Qwen38QSAWeights
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import RESIDENT_DEFAULT_QSA_CACHE_CAPACITY
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import COMPRESS_RATIO, Qwen38TTNNQSA, Qwen38TTNNQSAWeights

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held TP_SIZE-die line (the no-device sets are masked)",
)

POSITIONS = 6


@run_for_blackhole()
@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("layer_index", [3, 47])  # the first and the last QSA layer
def test_qsa_tp(tp_harness, layer_index, pcc_thresholds):
    harness = tp_harness
    weights = Qwen38TTNNQSAWeights.from_checkpoint(
        harness.checkpoint,
        harness.placement,
        harness.mesh_device,
        harness.contract,
        harness.component_cache_root,
        layer_index=layer_index,
        tt_metal_sha=harness.tt_metal_sha,
    )
    module = Qwen38TTNNQSA(
        harness.mesh_device,
        harness.contract,
        weights,
        layer_index=layer_index,
        rms_norm_eps=harness.config.rms_norm_eps,
        max_context=harness.config.max_position_embeddings,
        allocated_context=RESIDENT_DEFAULT_QSA_CACHE_CAPACITY,
        collective_topology=harness.topology,
    )
    reference = Qwen38QSA(Qwen38QSAWeights.from_checkpoint(harness.checkpoint, layer_index))
    generator = torch.Generator().manual_seed(2000 + layer_index)
    hidden = torch.randn((1, POSITIONS, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    cos_table, sin_table = text_rope(harness.config, batch=1, length=POSITIONS)

    state = module.allocate_state()
    reference_state = None
    try:
        for position in range(POSITIONS):
            token = hidden[:, position : position + 1]
            device_token = harness.upload_sharded(token.reshape(1, 1, 1, HIDDEN_SIZE))
            # The production uploader (ttnn/model.py Qwen38TTNNRoPE.for_position, passed through by ttnn/layer.py
            # forward_decode): block_start_cos/sin are the block's first-token RoPE at positions 3 mod 4, else None.
            rope = harness.rope.for_position(position)
            result = module.forward_decode(
                device_token,
                state,
                cos=rope.cos,
                sin=rope.sin,
                block_start_cos=rope.block_start_cos,
                block_start_sin=rope.block_start_sin,
                position=position,
            )
            state = result.state
            got = harness.download_sharded(result.hidden_sharded).reshape(1, 1, HIDDEN_SIZE)
            ttnn.deallocate(device_token)
            ttnn.deallocate(result.hidden_sharded)
            rope.deallocate()

            expected, reference_state, selected = reference.forward(
                token,
                (cos_table[:, : position + 1], sin_table[:, : position + 1]),
                torch.zeros((1, 1, 1, position + 1), dtype=torch.float32),
                state=reference_state,
            )
            assert bool(selected.all()), "the reference's token budget must cover every causal token at this length"
            assert state.next_position == position + 1
            assert (state.compressed_blocks, state.raw_tail_count) == divmod(position + 1, COMPRESS_RATIO)
            score = pcc(got, expected)
            logger.info(
                f"layer {layer_index} position {position}: PCC {score:.6f}, "
                f"device selected {result.selection.valid_token_count} tokens"
            )
            assert score >= pcc_thresholds["test_qsa_tp"], f"position {position}: PCC {score:.6f}"
    finally:
        module.release_state(state)
        module.deallocate()
        weights.deallocate()


@run_for_blackhole()
@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_qsa_verify_handoff_device_position_matches_host(tp_harness):
    """The MTP draft's in-trace hand-off (``handoff_verify_state_device``, P read on device) writes the same staging
    tile and raw-key ring, bitwise, as the eager host-P hand-off, at positions across block and ring boundaries."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper

    harness = tp_harness
    layer_index = 47
    weights = Qwen38TTNNQSAWeights.from_checkpoint(
        harness.checkpoint,
        harness.placement,
        harness.mesh_device,
        harness.contract,
        harness.component_cache_root,
        layer_index=layer_index,
        tt_metal_sha=harness.tt_metal_sha,
    )
    module = Qwen38TTNNQSA(
        harness.mesh_device,
        harness.contract,
        weights,
        layer_index=layer_index,
        rms_norm_eps=harness.config.rms_norm_eps,
        max_context=harness.config.max_position_embeddings,
        allocated_context=RESIDENT_DEFAULT_QSA_CACHE_CAPACITY,
        collective_topology=harness.topology,
    )
    mesh, contract = harness.mesh_device, harness.contract
    replicate = replicate_tensor_2d_mesh_mapper(mesh)
    state = module.allocate_generic_state()
    verify_state = module.allocate_verify_state()
    constants = qsa_module.Qwen38TTNNQSAPositionConstants.build(
        mesh, contract, RESIDENT_DEFAULT_QSA_CACHE_CAPACITY // COMPRESS_RATIO
    )
    lanes = qsa_module._upload_uint32(
        mesh, contract, torch.arange(32).reshape(1, 1, 1, 32), layout=ttnn.ROW_MAJOR_LAYOUT
    )
    table = ttnn.from_torch(
        qsa_module.verify_handoff_ring_select_table(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate,
    )
    generator = torch.Generator().manual_seed(4100)
    history = torch.zeros(1, 1, 32, qsa_module.INDEX_HEAD_DIM)
    rows = COMPRESS_RATIO - 1
    history[:, :, :rows] = torch.randn(1, 1, rows, qsa_module.INDEX_HEAD_DIM, generator=generator)
    host_history = ttnn.from_torch(
        history.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate,
    )
    ttnn.copy(host_history, verify_state.raw_history)

    def read(tensor):
        return torch.cat([ttnn.to_torch(t).to(torch.float32) for t in ttnn.get_device_tensors(tensor)], dim=1)

    try:
        for position in (5, 30, 31, 32, 33, 62, 101, 130, 131):
            module.handoff_verify_state(state, verify_state, position=position)
            want_staging, want_ring = read(state.kv_staging), read(state.raw_key_ring)
            module.reset_generic_state_inplace(state)
            scalar = qsa_module._upload_uint32(
                mesh, contract, torch.full((1, 1, 1, 1), position), layout=ttnn.ROW_MAJOR_LAYOUT
            )
            module.handoff_verify_state_device(
                state,
                verify_state,
                position_scalar=scalar,
                constants=constants,
                arange32_lanes=lanes,
                ring_select_table=table,
            )
            got_staging, got_ring = read(state.kv_staging), read(state.raw_key_ring)
            ttnn.deallocate(scalar)
            assert torch.equal(got_staging, want_staging), f"P={position}: staging differs"
            assert torch.equal(got_ring, want_ring), f"P={position}: raw-key ring differs"
            logger.info(f"P={position}: device hand-off equals the host hand-off (staging and ring)")
    finally:
        for tensor in (lanes, table, host_history):
            ttnn.deallocate(tensor)
        constants.deallocate()
        module.release_verify_state(verify_state)
        module.release_generic_state(state)
        module.deallocate()
        weights.deallocate()
