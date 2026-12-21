# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Probe: the largest paged global-layer KV pool one galaxy holds next to the shipped runtime and a trace region.

The pool comes in backing slots of the served depth (1,049,600 tokens = 205 blocks of one 5,120-token chunk), as
tt-d-gen's chunk table contract sizes it, beside ``REQUEST_SLOTS`` request slots (their local-layer slabs and rings).
The scan allocates the runner's cache (``ErgoPrefillAdapter.allocate_kv_cache`` with ``kv_pool_slots``) for growing
pool sizes until one fails, recording per-bank DRAM. The largest pool that allocates then warms up as the runner does
and prefills the deepest chunk of the last request slot into the pool's last block, which proves it runs, not only
allocates. Reported per pool: blocks, slot units (pool tokens / 524,288) and whole 524,288-token requests
(blocks / 103). Results go to ``RESULTS/pool-probe.json``.
"""

import json
import time
from dataclasses import replace

import pytest
from loguru import logger

import ttnn
from models.demos.common.prefill.adapter import get_adapter
from models.demos.ergo_d_p.tests.common import CHUNK_SIZE, DEVICE_PARAMS, MESH_SHAPE, TTFT_DOC
from models.demos.ergo_d_p.tests.test_ergo_capacity_probe import RESULTS, _chunk, _dram, _free, _runtime
from models.demos.ergo_d_p.tests.test_ergo_users_probe import DOC_DEPTH, _params
from models.demos.gpt_oss_d_p.tt.attention.kv_cache import KV_SLOT_UNIT_TOKENS

# The runner's default trace region (PREFILL_TRACE_REGION_SIZE when PREFILL_USE_TRACE=1).
RUNNER_TRACE_REGION_SIZE = 256 * 1024 * 1024
# Concurrent prefill requests the serving config admits.
REQUEST_SLOTS = 6
MAX_POOL_SLOTS = 8


def _pool_row(pool_slots: int, depth: int) -> dict:
    blocks = pool_slots * (depth // CHUNK_SIZE)
    request_blocks = -(-KV_SLOT_UNIT_TOKENS // CHUNK_SIZE)
    return {
        "pool_slots": pool_slots,
        "blocks": blocks,
        "slot_units": round(blocks * CHUNK_SIZE / KV_SLOT_UNIT_TOKENS, 4),
        "whole_524288_requests": blocks // request_blocks,
    }


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize(
    "device_params", [{**DEVICE_PARAMS, "trace_region_size": RUNNER_TRACE_REGION_SIZE}], indirect=True
)
@pytest.mark.timeout(5400)
def test_pool_size_probe(mesh_device, device_params):
    adapter = get_adapter("ergo_d_p")
    params = replace(_params(adapter, 64, DOC_DEPTH, REQUEST_SLOTS), kv_pool_slots=1)
    hf_config, runtime = _runtime(mesh_device, adapter, params)
    report = {"request_slots": REQUEST_SLOTS, "depth": DOC_DEPTH, "runtime": _dram(mesh_device), "scan": []}
    logger.info(f"[ergo-pool] runtime built at {DOC_DEPTH}, {REQUEST_SLOTS} request slots: {report['runtime']}")
    fits = 0
    for pool_slots in range(1, MAX_POOL_SLOTS + 1):
        row = _pool_row(pool_slots, DOC_DEPTH)
        try:
            kv = adapter.allocate_kv_cache(
                mesh_device=mesh_device, hf_config=hf_config, params=replace(params, kv_pool_slots=pool_slots)
            )
        except RuntimeError as error:
            row["error"] = str(error).splitlines()[0][:300]
            report["scan"].append(row)
            logger.info(f"[ergo-pool] {row}")
            break
        row["after_kv"] = _dram(mesh_device)
        report["scan"].append(row)
        logger.info(f"[ergo-pool] {row}")
        _free(kv)
        fits = pool_slots
    assert fits, "not even one backing slot allocates"

    kv = adapter.allocate_kv_cache(
        mesh_device=mesh_device, hf_config=hf_config, params=replace(params, kv_pool_slots=fits)
    )
    t = time.perf_counter()
    runtime.compile(kv)
    ttnn.synchronize_device(mesh_device)
    report["warmup_s"] = round(time.perf_counter() - t, 1)
    width = DOC_DEPTH // CHUNK_SIZE
    last = fits * width - 1
    row = [-1] * width
    row[width - 1] = last
    tokens = json.loads(TTFT_DOC.read_text())["ids"][:CHUNK_SIZE]
    t = time.perf_counter()
    _chunk(runtime, tokens, DOC_DEPTH - CHUNK_SIZE, DOC_DEPTH, REQUEST_SLOTS - 1, kv, block_table_row=row)
    ttnn.synchronize_device(mesh_device)
    report["deep_chunk_s"] = round(time.perf_counter() - t, 2)
    report["after_chunk"] = _dram(mesh_device)
    report["largest"] = _pool_row(fits, DOC_DEPTH)
    _free(kv)
    (RESULTS / "pool-probe.json").write_text(json.dumps(report, indent=1))
    logger.info(f"[ergo-pool] PASS largest pool {report['largest']}, deep chunk {report['deep_chunk_s']} s")
