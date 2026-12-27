# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One profile for both physical 4x4 tray halves."""


import os
from contextlib import contextmanager
from dataclasses import replace

import pytest
import torch

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_x_device_params
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.reference.weights import FlashWeights
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layer_state import live_table
from models.demos.nemochonk_flash_422b_a24b_preview.tt import decoder
from models.demos.nemochonk_flash_422b_a24b_preview.tt.adapter import FlashAdapter
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.layer import FlashLayer
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import LAYERS_PER_STAGE, FlashStage
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache
from tt_py_test_utils_common.measure.accuracy import assert_accurate


def routed_cache(mesh, checkpoint):
    folder = FlashAdapter().weight_cache_path(tuple(mesh.shape))
    return None if folder is None else claim_routed_cache(folder, checkpoint, mesh.arch())


@contextmanager
def isolated_layers(mesh, indices, *, width, users):
    """Exercise only the selected layers, using the same routed tensorbins as the stage."""
    weights = FlashWeights(os.environ["M5_CHECKPOINT"])
    layers = []
    try:
        stage = FlashStage.build(weights.cfg, indices[0] // LAYERS_PER_STAGE, forward_chunks=width, users=users)
        state = StageState.allocate(mesh, stage)
        cache = routed_cache(mesh, weights.ckpt)
        for i in indices:
            layers.append(FlashLayer(mesh, weights.cfg, stage, i, weights.layer(i), cache_path=cache))
        yield layers, state, weights.cfg
    finally:
        for layer in layers:
            if layer.dsa:
                layer.attention.release_sparse_mla_overlap_manager()
        release_blocks(mesh)
        weights.ckpt.close()


def stage_mesh(test=None, **overrides):
    size = model_fabric_payload("mistral_5_flash")
    decorate = pytest.mark.parametrize(
        "mesh_device,device_params",
        [
            pytest.param(
                (4, 4),
                torus_x_device_params(fabric_payload_size=size, l1_small_size=FlashConfig.L1_SMALL_SIZE, **overrides),
                id="4x4-line-ring",
                marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            )
        ],
        indirect=True,
    )
    return decorate(test) if test is not None else decorate


def check_worker_l1(mesh):
    """Verify the effective per-core split once, outside the timed window."""
    main, small = (
        ttnn.get_memory_view(mesh, kind).total_bytes_per_bank for kind in (ttnn.BufferType.L1, ttnn.BufferType.L1_SMALL)
    )
    print(f"Flash worker L1 main={main} small={small} total={main + small}", flush=True)
    assert small == FlashConfig.L1_SMALL_SIZE


def stage_params(rank, width):
    return PrefillRunParams(
        mesh_shape=(4, 4),
        num_layers=26,
        first_layer_idx=rank * 26,
        is_first_rank=rank == 0,
        is_last_rank=rank == 1,
        max_seq_len=1064960,
        chunk_size=2560,
        num_users=16,
        capacity_factor=2,
        num_links=2,
        gate_mode_name="DEVICE_FP32",
        kv_only_last_layer=rank == 1,
        weight_cache_path=None,
        tp_shard_kv=True,
        forward_chunks=width,
    )


def check_dsa_workspace(model):
    """All local DSA layers share one planner and one bounded buffer, including packed lanes."""
    blocks = [layer.attention for layer in model.layers if layer.dsa]
    planner = blocks[0]._dispatch
    scratch = blocks[0]._sparse_kv_gather_buffer
    assert planner is not None and not blocks[0].tt_ccl.mla_sparse_kv_gather_outgrown
    assert all(b._dispatch is planner and b._sparse_kv_gather_buffer is scratch for b in blocks)
    assert tuple(scratch.shape) == (1, 1, 160 * 2048, 528)
    assert scratch.shape[2] * scratch.buffer_aligned_page_size() == 180 << 20


def allocation(mesh):
    ttnn.synchronize_device(mesh)
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return (view.total_bytes_allocated_per_bank, view.total_bytes_free_per_bank, mesh.num_program_cache_entries())


def check_block(name, actual, expected, *, pcc=0.99, slice_dim=None):
    assert_accurate(
        expected.float(), actual.float(), name=name, pcc_threshold=pcc, nrmse_threshold=0.10, slice_dim=slice_dim
    )


def read(t):
    return torch.stack([ttnn.to_torch(c) for c in ttnn.get_device_tensors(t)])


def load_only(monkeypatch, ids):
    """Limit checkpoint reads without changing stage numbering or state strides."""
    load = decoder.FlashDecoderStage._load_layers

    def subset(model, weights, layers, cache):
        assert set(ids) <= set(layers)
        return load(model, weights, ids, cache)

    monkeypatch.setattr(decoder.FlashDecoderStage, "_load_layers", subset)


@contextmanager
def resident_stack(mesh, monkeypatch, users, *, full_rank=None, width=1, packed_trace=False):
    check_worker_l1(mesh)
    monkeypatch.setenv("PREFILL_HF_MODEL", os.environ["M5_CHECKPOINT"])
    adapter = get_adapter("mistral_5_flash")
    cfg = adapter.load_hf_config()
    folder = adapter.weight_cache_path(tuple(mesh.shape))
    p = replace(
        stage_params(0 if full_rank is None else full_rank, width),
        use_trace=width == 1 or packed_trace,
        num_users=users,
        weight_cache_path=folder,
    )
    if full_rank is None:
        # GDP, dense, DSA and MoE on the production cache geometry.
        load_only(monkeypatch, range(4))
    rt = adapter.build_runtime(mesh_device=mesh, hf_config=cfg, params=p)
    try:
        for layer in rt.model.layers:
            if not layer.dsa:
                assert layer.attention.scan.updates_per_token == 3
                grid = mesh.compute_with_storage_grid_size()
                single = (grid.x, grid.y) == (12, 10)
                assert layer.attention.scan._affine_relay.heads_per_relay_core == (1 if single else 2)
        state = adapter.allocate_kv_cache(mesh_device=mesh, hf_config=cfg, params=p)
        read_state = live_table(mesh, rt.model.stage, state, rt.weights.cfg)
        rt.compile(state)
        check_dsa_workspace(rt.model)
        assert rt._state is state and not state.live_prefixes
        yield rt, state, read_state
    finally:
        rt.release_trace()
        release_blocks(mesh)
        rt.weights.ckpt.close()
