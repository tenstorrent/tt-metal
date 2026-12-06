# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Scratch probe: why 5 users x 419,840 hung PF-CAP-1M, and the real ~1M-token prefill on one user.

The hang came in compile's first warm-up chunk (slot 0, positions 0-5,119) with 5 users' K and V allocated: one
4.57 GB cache tensor per chip each (> 4 GiB) and 60.7 MiB per DRAM bank left. Three cases separate the causes:

- ``users``: 5 users at a 40,960-token cache (small tensors, DRAM mostly free) -> a hang means a user-count bug.
- ``pressure``: 4 users at 419,840 (3.65 GB tensors) plus one user's K and V at 409,600 as separate ballast tensors,
  ~65 MiB per bank free (a full fifth user leaves the split layout too fragmented to warm up) -> a hang means DRAM
  pressure.
- ``tensor``: the first 8 layers only, 5 users at 3,276,800 (4.46 GB tensors, DRAM mostly free) -> a hang means
  a > 4 GiB tensor.

Each case warms up as the runner does and runs one real chunk at the deepest position of the last slot.
``test_document_1m`` builds the shipped runtime at 1,049,600 with one user and prefills ERGO_DOC_1M through it.
"""

import json
import time
from dataclasses import replace

import pytest
from loguru import logger

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.ergo_d_p.tests.common import CHUNK_SIZE, DEVICE_PARAMS, MESH_SHAPE, TTFT_DOC
from models.demos.ergo_d_p.tests.test_ergo_capacity_probe import DOC, RESULTS, _chunk, _document, _dram, _free, _runtime

RUNTIME_DEPTH = 419_840
TENSOR_LAYERS = 8
TENSOR_DEPTH = 3_276_800
DOC_DEPTH = 1_049_600
BALLAST_DEPTH = 409_600


def _params(adapter, num_layers: int, depth: int, users: int) -> PrefillRunParams:
    return PrefillRunParams(
        mesh_shape=MESH_SHAPE,
        num_layers=num_layers,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=depth,
        chunk_size=CHUNK_SIZE,
        num_users=users,
        capacity_factor=8,
        num_links=2,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=True,
        weight_cache_path=adapter.weight_cache_path(MESH_SHAPE),
    )


def _case(name, mesh_device, adapter, hf_config, runtime, params, ballast_depth=0) -> dict:
    """Allocate ``params.num_users`` users at ``params.max_seq_len``, warm up, run the deepest chunk of the last slot."""
    tokens = json.loads(TTFT_DOC.read_text())["ids"][:CHUNK_SIZE]
    n, depth = params.num_users, params.max_seq_len
    logger.info(f"[ergo-users] {name}: {n} users at {depth}, {params.num_layers} layers, ballast depth {ballast_depth}")
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    ballast = (
        adapter.allocate_kv_cache(
            mesh_device=mesh_device, hf_config=hf_config, params=replace(params, num_users=1, max_seq_len=ballast_depth)
        )
        if ballast_depth
        else None
    )
    row = {"case": name, "users": n, "depth": depth, "layers": params.num_layers, "ballast_depth": ballast_depth}
    row["k_tensor_bytes_per_chip"] = n * params.num_layers * (depth // MESH_SHAPE[0]) * 128 * 1088 // 1024
    row["after_kv"] = _dram(mesh_device)
    logger.info(f"[ergo-users] {name}: allocated, {row['after_kv']}")
    t = time.perf_counter()
    runtime.compile(kv)
    ttnn.synchronize_device(mesh_device)
    row["warmup_s"] = round(time.perf_counter() - t, 1)
    logger.info(f"[ergo-users] {name}: warm-up done in {row['warmup_s']} s")
    t = time.perf_counter()
    _chunk(runtime, tokens, depth - CHUNK_SIZE, depth, n - 1, kv)
    ttnn.synchronize_device(mesh_device)
    row["deep_chunk_s"] = round(time.perf_counter() - t, 2)
    row["after_chunk"] = _dram(mesh_device)
    logger.info(f"[ergo-users] {name}: PASS deep chunk in {row['deep_chunk_s']} s, {row['after_chunk']}")
    _free(kv)
    if ballast:
        _free(ballast)
    (RESULTS / f"users-{name}.json").write_text(json.dumps(row, indent=1))
    return row


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(3600)
def test_users_then_pressure(mesh_device, device_params):
    adapter = get_adapter("ergo_d_p")
    params = _params(adapter, 64, RUNTIME_DEPTH, 1)
    hf_config, runtime = _runtime(mesh_device, adapter, params)
    logger.info(f"[ergo-users] runtime built at {RUNTIME_DEPTH}: {_dram(mesh_device)}")
    _case("users", mesh_device, adapter, hf_config, runtime, replace(params, num_users=5, max_seq_len=40_960))
    _case(
        "pressure", mesh_device, adapter, hf_config, runtime, replace(params, num_users=4), ballast_depth=BALLAST_DEPTH
    )


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(3600)
def test_tensor_over_four_gib(mesh_device, device_params):
    adapter = get_adapter("ergo_d_p")
    params = _params(adapter, TENSOR_LAYERS, TENSOR_DEPTH, 1)
    hf_config, runtime = _runtime(mesh_device, adapter, params)
    logger.info(f"[ergo-users] runtime built at {TENSOR_DEPTH} with {TENSOR_LAYERS} layers: {_dram(mesh_device)}")
    _case("tensor", mesh_device, adapter, hf_config, runtime, replace(params, num_users=5))


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(5400)
def test_document_1m(mesh_device, device_params):
    assert DOC, "ERGO_DOC_1M names the prompt"
    adapter = get_adapter("ergo_d_p")
    params = _params(adapter, 64, DOC_DEPTH, 1)
    hf_config, runtime = _runtime(mesh_device, adapter, params)
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    logger.info(f"[ergo-users] 1 user at {DOC_DEPTH}: {_dram(mesh_device)}")
    runtime.compile(kv)
    _document(mesh_device, runtime, kv, 0, DOC_DEPTH)
