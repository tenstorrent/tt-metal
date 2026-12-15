# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Trace-capture safety of the MLA (DFlash2) drafter's tap + latent KV finalize.

Production prefill runs ``TtDFlashMlaDrafter.tap()`` and ``forward(metadata=...)`` inside the captured
verifier trace using on-device uint32 metadata scalars ``(slot_idx, actual_start, actual_end)``. This runs
the identical 3-chunk sequence (with slot 1 of 2, changing offsets, and a partial final chunk) twice against
two separate bank-aligned latent caches: once eager with host scalars, once captured and replayed with
refreshed metadata tensors, across TP-replicated, TP-deduped and sliding-window caches. The two caches must be
BIT-IDENTICAL (0 differing elements).

    MESH_DEVICE=8x4 pytest models/demos/deepseek_v3_d_p/tests/dflash_prefill/test_dflash_mla_trace.py -svv
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.reference.dflash_prefill.mla_latent import synthetic_prefill_state_dict
from models.demos.deepseek_v3_d_p.tests.dflash_prefill.test_dflash_mla import _bank_aligned_cache_seq
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import (
    kimi_k3_1_dflash2_mla_config,
    kimi_k3_dflash2_mla_config,
)
from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tt_dflash_mla_drafter import TtDFlashMlaDrafter
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    allocate_dflash_mla_kv_cache,
    allocate_dflash_mla_sliding_window_kv_cache,
)

TRACE_REGION_SIZE = 64 * 1024 * 1024


def _meta_scalar(mesh_device, val: int):
    """A 1-element uint32 replicated-DRAM tensor, matching the runtime's traced metadata scalars."""
    return ttnn.from_torch(
        torch.tensor([val], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _raw_device_shards(cache) -> list[torch.Tensor]:
    """Read every chip's raw latent cache shard for bit-exact device-to-device comparison."""
    return [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(cache)]


@pytest.mark.timeout(0)
@pytest.mark.parametrize("cache_mode", ["tp-replicated", "tp-dedup", "snapshot"])
@pytest.mark.parametrize(
    "mesh_device, device_params, num_links, chunk_global",
    [
        pytest.param(
            (8, 4),
            {
                **torus_xy_device_params(fabric_payload_size=DeepSeekV3Config.FABRIC_PAYLOAD_SIZE),
                "trace_region_size": TRACE_REGION_SIZE,
            },
            2,
            PREFILL_CHUNK_TOKENS,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
        pytest.param(
            (4, 4),
            {
                **torus_x_device_params(fabric_payload_size=DeepSeekV3Config.FABRIC_PAYLOAD_SIZE),
                "trace_region_size": TRACE_REGION_SIZE,
            },
            2,
            2560,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_dflash_mla_finalize_trace_matches_eager(mesh_device, device_params, num_links, chunk_global, cache_mode):
    """Taps + MLA latent finalize captured with device metadata must match eager bit-exactly on every chip."""
    topology = per_axis_topology(device_params["fabric_config"])[1]
    snapshot = cache_mode == "snapshot"
    tp_shard_kv = cache_mode != "tp-replicated"
    cfg = kimi_k3_1_dflash2_mla_config() if snapshot else kimi_k3_dflash2_mla_config()
    sd = synthetic_prefill_state_dict(cfg)
    mesh_shape = tuple(mesh_device.shape)
    sp_axis, tp_axis = 0, 1
    n_chunks = 3
    ctx_len = n_chunks * chunk_global
    cache_seq = _bank_aligned_cache_seq(mesh_device, ctx_len, chunk_global, tp_shard_kv=tp_shard_kv)
    num_users, slot = 2, 1
    windows = [(c * chunk_global, (c + 1) * chunk_global) for c in range(n_chunks)]
    windows[-1] = (windows[-1][0], windows[-1][1] - 100)

    gen = torch.Generator().manual_seed(0)
    taps = [torch.randn(ctx_len, cfg.hidden_size, generator=gen) for _ in cfg.target_layer_ids]

    drafter = TtDFlashMlaDrafter(
        mesh_device,
        cfg,
        state_dict=sd,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        max_seq_len=cache_seq,
        chunk_size=chunk_global,
        num_links=num_links,
        topology=topology,
        tp_shard_kv=tp_shard_kv,
        sliding_window=cfg.uniform_sliding_window if snapshot else None,
    )

    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_shape, dims=(2, 3))

    def host_hidden(chunk_idx: int, tap_idx: int):
        lo = chunk_idx * chunk_global
        return taps[tap_idx][lo : lo + chunk_global].to(torch.bfloat16).reshape(1, 1, chunk_global, cfg.hidden_size)

    def to_device(t):
        return ttnn.from_torch(
            t,
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )

    def alloc_cache():
        if snapshot:
            return allocate_dflash_mla_sliding_window_kv_cache(
                mesh_device, cfg, cfg.uniform_sliding_window, num_users=num_users
            )
        return allocate_dflash_mla_kv_cache(
            mesh_device,
            cfg,
            cache_seq,
            sp_axis=sp_axis,
            tp_axis=tp_axis,
            num_users=num_users,
            tp_shard_kv=tp_shard_kv,
            bank_aligned=True,
        )

    # ---------------- pass A: eager, host scalars ----------------
    cache_a = alloc_cache()
    for c, (lo, hi) in enumerate(windows):
        drafter.reset()
        for j, tid in enumerate(cfg.target_layer_ids):
            h = to_device(host_hidden(c, j))
            drafter.tap(h, tid)
            ttnn.deallocate(h)
        drafter.forward(cache_a, lo, slot_idx=slot, actual_end=hi)
    ttnn.synchronize_device(mesh_device)
    eager_shards = _raw_device_shards(cache_a)
    ttnn.deallocate(cache_a)

    # ---------------- pass B: taps + finalize captured, metadata-driven ----------------
    cache_b = alloc_cache()
    persistent = [to_device(host_hidden(0, j)) for j in range(len(cfg.target_layer_ids))]
    # Seeded with values no real chunk uses, so a replay that ignores refresh cannot match pass A.
    metadata = tuple(_meta_scalar(mesh_device, v) for v in (0, 0, chunk_global))

    def captured_region():
        drafter.reset()
        for j, tid in enumerate(cfg.target_layer_ids):
            drafter.tap(persistent[j], tid)
        drafter.forward(cache_b, metadata=metadata)

    # Warm on a scratch cache so warmup cannot pre-populate cache_b.
    cache_w = alloc_cache()
    drafter.reset()
    for j, tid in enumerate(cfg.target_layer_ids):
        drafter.tap(persistent[j], tid)
    drafter.forward(cache_w, metadata=metadata)
    ttnn.synchronize_device(mesh_device)
    ttnn.deallocate(cache_w)

    tid_trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    captured_region()
    ttnn.end_trace_capture(mesh_device, tid_trace, cq_id=0)
    ttnn.synchronize_device(mesh_device)
    logger.info(f"captured MLA taps + {cfg.num_hidden_layers}-layer finalize (tp_shard_kv={tp_shard_kv})")

    try:
        for c, (lo, hi) in enumerate(windows):
            for j in range(len(cfg.target_layer_ids)):
                fresh = to_device(host_hidden(c, j))
                ttnn.copy(fresh, persistent[j])
                ttnn.deallocate(fresh)
            for dst, val in zip(metadata, (slot, lo, hi)):
                fresh = _meta_scalar(mesh_device, val)
                ttnn.copy(fresh, dst)
                ttnn.deallocate(fresh)
            ttnn.execute_trace(mesh_device, tid_trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        traced_shards = _raw_device_shards(cache_b)
    finally:
        ttnn.release_trace(mesh_device, tid_trace)
        for t in (*persistent, *metadata, cache_b):
            ttnn.deallocate(t)

    total_written = sum(s.abs().sum().item() for s in traced_shards)
    assert total_written > 0, "the traced MLA pass wrote nothing at all"

    for chip_idx, (a, b) in enumerate(zip(eager_shards, traced_shards)):
        if snapshot:
            assert torch.equal(b, traced_shards[0]), f"snapshot differs on chip {chip_idx}"
        diff = (a != b).sum().item()
        assert diff == 0, (
            f"chip {chip_idx} traced MLA finalize != eager (tp_shard_kv={tp_shard_kv}): {diff} of {a.numel()} "
            f"elements differ (max |delta| {(a.float() - b.float()).abs().max().item()})"
        )
    logger.info(f"traced MLA taps + finalize are bit-identical to eager across all {len(traced_shards)} chips")
