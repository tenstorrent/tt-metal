# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Production geometry, synthetic zero prefix. NOT evidence of real routes/locality/power.

One user, four layers, 5120-token traced replay, fixed 1,064,960 capacity,
scaled-FP8 KV. The original eager/BF16 harness remains a separate diagnostic.
"""

import copy
import os
from pathlib import Path

import pytest
import torch
import ttnn

from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_transformer_state_dict
from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime, TtPrefillRuntimeConfig
from models.demos.deepseek_v3_d_p.utils.glm_profile import HostLedger, write_json
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_kvpe_cache, init_mla_kv_cache
from models.demos.deepseek_v3_d_p.tests.perf.test_glm_packed_forward_perf import _metadata_msg


CAPACITY = 1_064_960
CHUNK = 5120


@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.parametrize("prefix", [66_560, 512_000, 1_044_480], ids=["p66560", "p512000", "p1044480"])
@pytest.mark.parametrize(
    "mesh_device,device_params",
    [pytest.param((8, 4), torus_xy_device_params(
        fabric_payload_size=moe_fabric_payload(GLM53Config),
        l1_small_size=GLM53Adapter.l1_small_size, trace_region_size=512*1024*1024),
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"), id="galaxy-8x4")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("variant", ["glm_5_3"], indirect=True, ids=["glm53"])
def test_glm_production_depth_profile(variant, config_only, mesh_device, device_params, prefix, monkeypatch):
    monkeypatch.setenv("GLM_PROFILE_REQUIRE_PRODUCTION", "1")
    assert tuple(mesh_device.shape) == (8, 4)
    grid = mesh_device.compute_with_storage_grid_size()
    assert (grid.x, grid.y) == (12, 10), f"unexpected compute grid {grid}"
    assert prefix % CHUNK == 0 and prefix+CHUNK <= CAPACITY
    output = Path(os.environ["GLM_PROFILE_OUT"])
    output.mkdir(parents=True, exist_ok=True)
    config = copy.deepcopy(config_only)
    config.max_seq_len = CAPACITY
    rt_config = TtPrefillRuntimeConfig(
        num_layers=4, max_seq_len=CAPACITY, mesh_shape=(8, 4), chunk_size=CHUNK,
        forward_tokens_budget=CHUNK, num_users=1, num_links=2,
        topology=per_axis_topology(device_params["fabric_config"]), capacity_factor=8,
        gate_fallback_mode=GateComputeMode.DEVICE_FP32, model_cfg=GLM53Config,
        routing_use_l1_small_for_semaphores=GLM53Adapter.routing_use_l1_small_for_semaphores,
        sparse_kv_cache_format=MlaKvCacheFormat.SCALED_FP8, use_trace=True, tp_shard_kv=True,
    )
    mesh_device.enable_program_cache()
    torch.manual_seed(7)
    state = glm_random_transformer_state_dict(config, GLM53Config, 4)
    runtime = TtPrefillRuntime(mesh_device, config, state, rt_config)
    del state
    caches = MlaKvCaches(
        kvpe=init_mla_kv_cache(
            cache_format=MlaKvCacheFormat.SCALED_FP8, hf_config=config, mesh_device=mesh_device,
            seq_len=CAPACITY, mesh_shape=[8, 4], sp_axis=0, tp_axis=1,
            num_kvpe_cache_layers=4, num_users=rt_config.cache_num_users),
        index=init_kvpe_cache(
            kvpe_cache_head_dim=config.index_head_dim, mesh_device=mesh_device,
            seq_len=CAPACITY, mesh_shape=[8, 4], sp_axis=0, tp_axis=1,
            num_kvpe_cache_layers=full_indexer_rank(config, 4), num_users=rt_config.cache_num_users,
            dtype=ttnn.bfloat8_b),
    )
    ledger = HostLedger(output / "host.jsonl", mesh_device=mesh_device)
    metadata = None
    try:
        runtime.compile(caches)
        runtime.capture_trace(caches)
        tokens = torch.randint(0, config.vocab_size, (CHUNK,), generator=torch.Generator().manual_seed(7)).tolist()
        metadata = _metadata_msg(mesh_device, (0, prefix, prefix+CHUNK))
        # Set the trace's persistent input and metadata OUTSIDE timing.
        runtime.prefill_chunk(runtime.make_chunk_input(tokens), caches, slot_id=0,
                              actual_start=prefix, actual_end=prefix+CHUNK, metadata_msg=metadata)
        ttnn.synchronize_device(mesh_device)
        assert runtime._controller is not None and runtime._controller.num_segments > 0
        write_json(output / "geometry.json", dict(
            prefix=prefix, capacity=CAPACITY, chunk=CHUNK, mesh=[8, 4], grid=[grid.x, grid.y],
            kv_dtype="scaled_fp8", users=1, layers=4, trace_segments=runtime._controller.num_segments,
            initialized_real_prefix=0, data_kind="synthetic weights, zero prefix, one written current chunk",
            representative_routing=False, representative_sdpa_locality=False, representative_power=False,
            actual_factory_geometry="factory assertions enabled; see GLM_PROFILE_GEOMETRY log records",
        ))
        replays = int(os.getenv("GLM_PROFILE_REPLAYS", "3"))
        assert 1 <= replays <= 5, "bounded profiling replay count required"
        for replay in range(replays):
            ledger.replay(lambda: runtime._controller.replay(sync=False),
                          lambda: ttnn.synchronize_device(mesh_device), replay=replay, prefix=prefix)
    finally:
        ledger.close()
        runtime.release_trace()
        if metadata is not None:
            ttnn.deallocate(metadata)
