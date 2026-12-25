# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Measure native Blaze stages with the same 2,560-token chunk size as Flash."""
import os
from dataclasses import replace
from statistics import median
from time import perf_counter

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
from models.demos.deepseek_v3_d_p.tests.kimi_k3.k31_stage import ADAPTER, PLACEMENT, stage_params
from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_k3_prefill_multiuser import _metadata_msg
from models.demos.deepseek_v3_d_p.tests.ml4_cases import ML4_FABRIC_PAYLOAD, MistralLarge4Config
from models.demos.deepseek_v3_d_p.tests.ml4_cases import stage_params as ml4_params
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter


@pytest.mark.parametrize("mesh_device,device_params", PLACEMENT, indirect=["mesh_device", "device_params"])
@pytest.mark.parametrize("width", [1, 4], ids=["F1", "F4"])
@pytest.mark.timeout(3600)
def test_k31_stage(mesh_device, device_params, width):
    mesh = mesh_device
    cfg, base = stage_params(tuple(mesh.shape), 0, 40960)
    params = replace(base, num_users=16, forward_chunks=width, use_trace=True)
    _measure(mesh, "K3.1", ADAPTER, cfg, params)


def _placement(payload, l1):
    return pytest.mark.parametrize(
        "mesh_device,device_params",
        [
            pytest.param(
                (4, 4),
                torus_x_device_params(fabric_payload_size=payload, l1_small_size=l1, trace_region_size=256 << 20),
                marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
                id="torus-x-4x4",
            )
        ],
        indirect=["mesh_device", "device_params"],
    )


@_placement(ML4_FABRIC_PAYLOAD, MistralLarge4Config.L1_SMALL_SIZE)
@pytest.mark.timeout(3600)
def test_ml4_stage(mesh_device, device_params, monkeypatch):
    adapter = MistralLarge4Adapter()

    if not os.environ.get(adapter.ttnn_cache_env):
        pytest.skip(f"set {adapter.ttnn_cache_env} for a prepared ML4 checkpoint")
    monkeypatch.setenv("PREFILL_TTNN_CACHE", os.environ[adapter.ttnn_cache_env])
    cfg = adapter.load_hf_config()
    params = ml4_params(
        weight_cache_path=adapter.weight_cache_path((4, 4), 0),
        sparse_kv_cache_format=adapter.default_sparse_kv_cache_format,
    )
    cfg.max_seq_len = params.max_seq_len
    _measure(mesh_device, "ML4", adapter, cfg, params)


def _measure(mesh, name, adapter, cfg, params):
    width = params.forward_chunks
    assert params.use_trace and params.chunk_size == 2560
    runtime = adapter.build_runtime(mesh_device=mesh, hf_config=cfg, params=params)
    cache = adapter.allocate_kv_cache(mesh_device=mesh, hf_config=cfg, params=params)
    try:
        runtime.compile(cache)
        runtime.capture_trace(cache)
        g = torch.Generator().manual_seed(838)
        ids = torch.randint(cfg.vocab_size, (width, params.chunk_size), generator=g).tolist()
        for mode in ["A"] if width == 1 else ["AAAA", "ABCD"]:
            chunks = []
            for i, letter in enumerate(mode):
                start = mode[:i].count(letter) * params.chunk_size
                chunks.append(PrefillChunk(ord(letter) - 65, start, start + params.chunk_size))
            times = []
            meta = _metadata_msg(mesh, (0, 0, params.chunk_size)) if width == 1 else None
            for _ in range(6):
                x = (
                    runtime.make_chunk_input(ids[0])
                    if width == 1
                    else runtime.make_forward_input(ids, [c.actual_start for c in chunks])
                )
                ttnn.synchronize_device(mesh)
                t = perf_counter()
                y = (
                    runtime.prefill_chunk(x, cache, 0, 0, params.chunk_size, metadata_msg=meta)
                    if width == 1
                    else runtime.prefill_forward(x, cache, chunks)
                )
                ttnn.synchronize_device(mesh)
                times.append(1000 * (perf_counter() - t))
                del y
            print(
                "Flash reference", name, mode, "layers", params.num_layers, "trace_ms", median(times[1:]), "all", times
            )
    finally:
        runtime.release_trace()
        release_blocks(mesh)
