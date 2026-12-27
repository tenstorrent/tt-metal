# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check isolated layer parity while retaining the whole stage on one mesh."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.reference.golden import fingerprint
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layer_state import live_table
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers.resident_replay import (
    first_chunk_streams,
    replay_input,
    run_stage_chunk,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers.test_layer import replay_layer
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.adapter import FlashAdapter
from models.demos.nemochonk_flash_422b_a24b_preview.tt.decoder import FlashDecoderStage
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache


def _memory(mesh, label):
    ttnn.synchronize_device(mesh)
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    print(
        f"Flash DRAM {label} banks={v.num_banks} allocated={v.total_bytes_allocated_per_bank} free={v.total_bytes_free_per_bank} contiguous={v.largest_contiguous_bytes_free_per_bank}"
    )


def isolate(mesh, model, state, cfg, *, prepare_packed=True):
    read = live_table(mesh, model.stage, state, cfg)
    failures = []
    packed = os.environ.get("M5_CHECK_F4_LAYERS") == "1"
    if packed and not prepare_packed:
        raise ValueError("F4 layer controls require the packed stage")
    for layer in model.layers:
        try:
            replay_layer(mesh, layer, state, read, slot=state.kda.num_slots - 1, packed=packed)
        except AssertionError as error:
            failures.append((layer.layer, str(error)))
            print("Flash parity failure", layer.layer, str(error)[:200])
        if prepare_packed and layer.ffn == "moe":
            # Materialize the F4 head and prove that it shares routed storage.
            moe = layer.feed_forward
            moe._weights(moe._block(4 * CHUNK, 4))
            assert len(moe._routed_w) == 1
        _memory(mesh, f"layer_{layer.layer}")
    return failures


@stage_mesh
@pytest.mark.timeout(5400)
def test_resident_stage(mesh_device, device_params):
    mesh = mesh_device
    rank = int(os.environ["M5_RANK"])
    root = Path(os.environ["M5_GOLDEN"])
    manifest = json.loads((root / "manifest.json").read_text())
    checkpoint = Path(os.environ["M5_CHECKPOINT"])
    for name, digest in manifest["inputs"].items():
        assert fingerprint(checkpoint / name) == digest
    layers = range(26 * rank, 26 * (rank + 1))
    for i in layers:
        assert fingerprint(root / f"0-L{i}.safetensors") == manifest["records"][f"0-L{i}"]
    ref = NemoChonkReference({"paths.hf": str(checkpoint), "reference.weight_dtype": "bfloat16"}, layers=layers)
    model = None
    try:
        _memory(mesh, "empty")
        model = FlashDecoderStage(mesh, ref, rank, users=16, forward_chunks=4)
        folder = FlashAdapter().weight_cache_path(tuple(mesh.shape))
        if folder is not None:
            model.set_routed_cache(claim_routed_cache(folder, ref.ckpt, mesh.arch()))
        state = StageState.allocate(mesh, model.stage)
        _memory(mesh, "before_experts")
        failures = isolate(mesh, model, state, ref.cfg)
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


@stage_mesh
@pytest.mark.timeout(600)
def test_mixed_width_warmup(mesh_device, device_params):
    """Warm F1 and all packed prefix shapes with both MoE word slabs resident."""
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.layer import FlashLayer
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import FlashStage

    mesh = mesh_device
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=range(4)
    )
    layers = []
    try:
        stage = FlashStage.build(ref.cfg, 0, forward_chunks=4, users=16)
        state = StageState.allocate(mesh, stage)
        layers = [FlashLayer(mesh, ref.cfg, stage, i, ref.w[i]) for i in range(4)]
        read = live_table(mesh, stage, state, ref.cfg)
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
    finally:
        if layers:
            layers[-1].attention.release_sparse_mla_overlap_manager()
        release_blocks(mesh)
        ref.ckpt.close()
