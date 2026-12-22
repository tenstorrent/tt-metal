# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Probe: the largest paged global-layer KV pool one galaxy holds next to the shipped runtime and a trace region.

The pool comes in backing slots of the served depth (1,049,600 tokens = 205 blocks of one 5,120-token chunk), as
tt-d-gen's chunk table contract sizes it, beside ``REQUEST_SLOTS`` request slots (their local-layer slabs and rings).
The runtime warms up first on a one-slot pool, so the runner's lazily allocated buffers (the ring SDPA's gather
buffers, CCL scratch) are resident as they are in serving; the trace region is reserved at device open. The scan then
allocates the runner's cache (``ErgoPrefillAdapter.allocate_kv_cache`` with ``kv_pool_slots``) for growing pool
sizes, and each pool that allocates prefills the deepest chunk of the last request slot into its last block, so a
pool counts only if it runs. The scan stops at the first pool that does not allocate. Reported per pool: blocks, slot units (pool tokens / 524,288) and whole 524,288-token requests
(blocks / 103). Results go to ``RESULTS/pool-probe.json``.
"""

import gc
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
    width = DOC_DEPTH // CHUNK_SIZE
    tokens = json.loads(TTFT_DOC.read_text())["ids"][:CHUNK_SIZE]
    report = {"request_slots": REQUEST_SLOTS, "depth": DOC_DEPTH, "runtime": _dram(mesh_device), "scan": []}

    def allocate(pool_slots):
        return adapter.allocate_kv_cache(
            mesh_device=mesh_device, hf_config=hf_config, params=replace(params, kv_pool_slots=pool_slots)
        )

    # Warm up first: the runner's lazy buffers (ring gathers, CCL) stay allocated.
    kv = allocate(1)
    t = time.perf_counter()
    runtime.compile(kv)
    ttnn.synchronize_device(mesh_device)
    report["warmup_s"] = round(time.perf_counter() - t, 1)
    _free(kv)
    report["warmed"] = _dram(mesh_device)
    logger.info(f"[ergo-pool] warmed up at {DOC_DEPTH}, {REQUEST_SLOTS} request slots: {report['warmed']}")
    largest = 0
    for pool_slots in range(1, MAX_POOL_SLOTS + 1):
        row = _pool_row(pool_slots, DOC_DEPTH)
        try:
            kv = allocate(pool_slots)
        except RuntimeError as error:
            row["error"] = str(error).splitlines()[0][:300]
        else:
            row["after_kv"] = _dram(mesh_device)
            table = [-1] * width
            table[-1] = pool_slots * width - 1
            t = time.perf_counter()
            _chunk(runtime, tokens, DOC_DEPTH - CHUNK_SIZE, DOC_DEPTH, REQUEST_SLOTS - 1, kv, block_table_row=table)
            ttnn.synchronize_device(mesh_device)
            row["deep_chunk_s"] = round(time.perf_counter() - t, 2)
            _free(kv)
            largest = pool_slots
        # A failed allocation's partial tensors die with its frames.
        gc.collect()
        row["after_free"] = _dram(mesh_device)
        report["scan"].append(row)
        report["largest"] = _pool_row(largest, DOC_DEPTH)
        (RESULTS / "pool-probe.json").write_text(json.dumps(report, indent=1))
        logger.info(f"[ergo-pool] {row}")
        if "error" in row:
            break
    assert largest, "not even one backing slot allocates beside the warmed-up runtime"
    logger.info(f"[ergo-pool] PASS largest pool {report['largest']}")
