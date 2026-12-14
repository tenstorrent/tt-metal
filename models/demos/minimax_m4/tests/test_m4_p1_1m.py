# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""P1 (reports/1m/prefill_plan.md §7): one [8,1] column runs the worst-case prefill rank at full 1M depth.

The rank is the last 6-layer one (default L62-67, all MoE, not first, last): weights, then N_pf slot caches at
max_seq = long_context.cache_len (1,049,600), with the DRAM free per chip logged after each step. Then compile (one
warm-up per prefix bucket), then ONE request of the full context limit (1,048,576 tokens = 205 chunks, last one partial),
each chunk timed, then per-bucket means: the depth slope of the per-chunk cost.

Weights are a synthetic seed-51 draw (N=0, all experts distinct), NOT the checkpoint: the checkpoint is FP4-rounded and
its shards for these layers may not exist yet. Fit and timing do not depend on the values. The MoE FFN comes from a
CPU-built tensorbin cache (M4_P1_WCACHE, tt/wcache_builder.py, M4_WCACHE_CACHE_ONLY=1); attention is drawn at start.
A not-first rank takes a payload; it is random (fixed seed), so the router spreads tokens as on real activations.

Env: M4_P1_FIRST [62], M4_P1_LAYERS [6], M4_P1_SLOTS [17], M4_P1_CHUNKS [all], M4_P1_CHUNK [5120], M4_P1_WCACHE.
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_y_device_params
from models.demos.minimax_m4.reference.weights_source import load_config, load_weights
from models.demos.minimax_m4.tt.chunked import prefix_buckets
from models.demos.minimax_m4.tt.long_context import cache_len, kv_bytes_per_slot, max_context
from models.demos.minimax_m4.tt.runtime import M4RuntimeConfig, TtM4PrefillRuntime, allocate_runtime_caches

FIRST = int(os.getenv("M4_P1_FIRST", "62"))
NLAYERS = int(os.getenv("M4_P1_LAYERS", "6"))
SLOTS = int(os.getenv("M4_P1_SLOTS", "17"))
CHUNK = int(os.getenv("M4_P1_CHUNK", "5120"))
WCACHE = os.getenv("M4_P1_WCACHE", "/scratch/handrews/m4-prefill/wcache-p1-syn/minimax_m4_seed51_w2_8x1")


def _dram(mesh_device, what):
    v = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)  # lock-step allocation: one chip stands for all
    gb = lambda b: b * v.num_banks / 1e9  # noqa: E731
    free, used = gb(v.total_bytes_free_per_bank), gb(v.total_bytes_allocated_per_bank)
    big = gb(v.largest_contiguous_bytes_free_per_bank)
    logger.info(f"[P1 dram] {what}: used {used:.2f} GB, free {free:.2f} GB (largest contiguous {big:.2f} GB) per chip")
    return free


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 1),
            torus_y_device_params(fabric_payload_size=moe_fabric_payload(DeepSeekV3Config)),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 1), topology="ring"),
            id="torus-y-8x1",
        )
    ],
    indirect=True,
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(10800)
def test_m4_p1_1m(mesh_device, device_params):
    assert os.path.isdir(WCACHE), f"P1 needs the CPU-built cache {WCACHE} (tt/wcache_builder.py --layers ...)"
    os.environ["M4_WCACHE_CACHE_ONLY"] = "1"
    cfg = load_config()
    layers = list(range(FIRST, FIRST + NLAYERS))
    assert all(cfg.is_moe(l) for l in layers), f"P1 wants the worst-case all-MoE rank, got {layers}"
    sp = mesh_device.shape[0]
    max_seq = cache_len(CHUNK)
    nchunks = -(-max_context() // CHUNK)
    nchunks = min(nchunks, int(os.getenv("M4_P1_CHUNKS", nchunks)))
    logger.info(
        f"[P1] layers L{layers[0]}-L{layers[-1]}, slots {SLOTS}, chunk {CHUNK}, max_seq {max_seq}, "
        f"request {min(nchunks * CHUNK, max_context())} tokens ({nchunks} chunks); weights: synthetic draw seed 51 N=0, "
        f"NOT checkpoint; MoE FFN cache-only from {WCACHE}"
    )
    free0 = _dram(mesh_device, "empty")
    rc = M4RuntimeConfig(
        num_layers=NLAYERS,
        first_layer_idx=FIRST,
        is_first_rank=False,
        is_last_rank=FIRST + NLAYERS == cfg.n_layers,
        chunk_size=CHUNK,
        max_seq_len=max_seq,
        num_users=SLOTS,
        mesh_shape=tuple(mesh_device.shape),
        num_links=int(os.getenv("M4_NUM_LINKS", "1")),
    )
    t = time.time()
    rt = TtM4PrefillRuntime(mesh_device, cfg, load_weights(cfg, []), rc, weight_cache_path=WCACHE)
    logger.info(f"[P1] weights up in {time.time() - t:.0f} s")
    free_w = _dram(mesh_device, "weights")
    kv = allocate_runtime_caches(mesh_device, cfg, rc)
    free_kv = _dram(mesh_device, f"weights + {SLOTS} slots")
    per_slot = (free_w - free_kv) / SLOTS
    logger.info(
        f"[P1 fit] weights {free0 - free_w:.2f} GB, KV {free_w - free_kv:.2f} GB = {per_slot:.3f} GB/slot "
        f"(model {kv_bytes_per_slot(NLAYERS, max_seq, sp) / 1e9:.3f})"
    )
    t = time.time()
    rt.compile(kv)
    logger.info(f"[P1] compile (every prefix bucket) {time.time() - t:.0f} s")
    free_c = _dram(mesh_device, "after compile")

    gen = torch.Generator().manual_seed(87)
    x0 = torch.randn(sp, rt.in_planes, CHUNK // sp, cfg.hidden, generator=gen, dtype=torch.float32)
    payload = rt._shard(x0.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    times, slot = [], SLOTS - 1  # the last slot: its rows sit at the top of each cache tensor
    t_all = time.time()
    for k in range(nchunks):
        s, e = k * CHUNK, min((k + 1) * CHUNK, max_context())
        ttnn.synchronize_device(mesh_device)
        t = time.time()
        rt.prefill_chunk(payload, kv, slot_id=slot, actual_start=s, actual_end=e)
        ttnn.synchronize_device(mesh_device)
        times.append(time.time() - t)
        if k % 16 == 0 or k == nchunks - 1:
            logger.info(f"[P1] chunk {k} [{s}, {e}) {times[-1] * 1e3:.0f} ms")
    total = time.time() - t_all
    free_r = _dram(mesh_device, "after the 1M request")
    logger.info(f"[P1] request {nchunks} chunks in {total:.1f} s on this rank ({NLAYERS} layers)")
    lo = 0
    for b in prefix_buckets(max_seq // CHUNK):
        sel = times[lo:b]
        if sel:
            logger.info(
                f"[P1 slope] chunks [{lo}, {b}): {len(sel)} x mean {sum(sel) / len(sel) * 1e3:.0f} ms "
                f"(max {max(sel) * 1e3:.0f})"
            )
        lo = b

    lat, keys = rt.read_layer_cache(kv, slot, NLAYERS - 1, (nchunks - 1) * CHUNK)
    deep = lat[-CHUNK:].float()
    logger.info(
        f"[P1 kv] L{layers[-1]} slot {slot} deepest full chunk: latent finite {bool(deep.isfinite().all())}, "
        f"nonzero rows {(deep.abs().sum(-1) > 0).float().mean():.3f}, keys finite {bool(keys.float().isfinite().all())}"
    )
    logger.info(
        f"P1_RESULT slots={SLOTS} max_seq={max_seq} headroom_after_run_GB={free_r:.2f} min_free_GB="
        f"{min(free_kv, free_c, free_r):.2f} per_slot_GB={per_slot:.3f} request_s={total:.1f} "
        f"first_chunk_ms={times[0] * 1e3:.0f} last_chunk_ms={times[-1] * 1e3:.0f}"
    )
    assert deep.isfinite().all()
