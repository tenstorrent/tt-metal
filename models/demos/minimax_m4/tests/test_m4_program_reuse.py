# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill: chunk programs are reused across chunk indices / context lengths (PERF_GAPS P12).

After TtM4PrefillRuntime.compile() (one warm-up chunk per prefix bucket, slot 0), a full request on another slot,
every chunk index 0 .. max_seq/C - 1, must add NO program-cache entries: the shapes of the chunk forward depend only
on the prefix bucket. Logs each chunk's wall time (a compile shows up as seconds). Accuracy with padded buckets is
covered by test_m4_chunked_layer (T8192: the 3-slab prefix reads a 4-slab bucket) and test_m4_runtime.
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from m4ref import M4Config
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_y_device_params
from models.demos.minimax_m4.tt.chunked import prefix_buckets, prefix_slabs
from models.demos.minimax_m4.tt.expert_bank import BankedSyntheticM4Weights
from models.demos.minimax_m4.tt.runtime import M4RuntimeConfig, TtM4PrefillRuntime, allocate_runtime_caches


def test_prefix_buckets_host():
    assert prefix_buckets(8) == [1, 2, 4, 8]
    assert prefix_buckets(64) == [1, 2, 4, 8, 16, 32, 64]
    assert prefix_buckets(12) == [1, 2, 4, 8, 12]
    assert [prefix_slabs(n, 8) for n in range(1, 9)] == [1, 2, 4, 4, 8, 8, 8, 8]
    assert prefix_buckets(8, "full") == [8] and prefix_buckets(3, "exact") == [1, 2, 3]


@pytest.mark.parametrize("max_seq, chunk", [(16384, 2048)], ids=["S16384-C2048"])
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
@pytest.mark.timeout(3600)
def test_m4_program_reuse(mesh_device, device_params, max_seq, chunk):
    cfg = M4Config.load()
    w = BankedSyntheticM4Weights(cfg, seed=51, layers=[0])
    rc = M4RuntimeConfig(num_layers=1, first_layer_idx=0, is_first_rank=True, is_last_rank=True, chunk_size=chunk,
                         max_seq_len=max_seq, num_users=2, mesh_shape=tuple(mesh_device.shape),
                         num_links=int(os.getenv("M4_NUM_LINKS", "1")))
    rt = TtM4PrefillRuntime(mesh_device, cfg, w, rc, weight_cache_path=os.getenv("M4_WEIGHT_CACHE"))
    kv = allocate_runtime_caches(mesh_device, cfg, rc)
    t0 = time.perf_counter()
    rt.compile(kv)
    logger.info(f"compile(): {time.perf_counter() - t0:.1f}s for buckets {prefix_buckets(max_seq // chunk)}")
    before = mesh_device.num_program_cache_entries()

    tokens = torch.randint(0, cfg.vocab, (max_seq,), generator=torch.Generator().manual_seed(9))
    times = []
    for k in range(max_seq // chunk):
        s, e = k * chunk, (k + 1) * chunk
        t = time.perf_counter()
        rt.prefill_chunk(rt.make_chunk_input(tokens[s:e].tolist(), s), kv, slot_id=1, actual_start=s, actual_end=e)
        ttnn.synchronize_device(mesh_device)
        times.append(time.perf_counter() - t)
        logger.info(f"chunk {k} (prefix bucket {prefix_slabs(k + 1, max_seq // chunk)} slabs): {times[-1] * 1e3:.0f} ms, "
                    f"program cache entries +{mesh_device.num_program_cache_entries() - before}")
    added = mesh_device.num_program_cache_entries() - before
    assert added == 0, f"{added} new programs after compile(): programs still depend on the chunk index or the slot"
    assert max(times) < 30, f"slowest chunk {max(times):.1f}s looks like a compile"
