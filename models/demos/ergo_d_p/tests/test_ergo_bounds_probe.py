# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Scratch probe: the expert-buffer overrun behind the > 3-user prefill hangs.

4 users at 419,840 plus a ballast leave a set DRAM headroom per bank (the lead's 159 MiB, then the 63.8 MiB that
hung PF-USERS), the runtime warms up as the runner does (5,120 identical tokens) and one real chunk runs at the
deepest position of the last slot, then a chunk of one repeated real token (the skewed-routing case real text can
hit). While warming up and in the repeated chunk, every MoE layer's routing counts are read back and the largest
expert-region end on any chip is logged against the dispatch buffer's rows: an end past it is the overflow that the
expert norm and FFN ran past the buffer with before the fix.
"""

import json
import time
from dataclasses import replace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.adapter import get_adapter
from models.demos.ergo_d_p.tests.common import CHUNK_SIZE, DEVICE_PARAMS, MESH_SHAPE, TTFT_DOC
from models.demos.ergo_d_p.tests.test_ergo_capacity_probe import MIB, RESULTS, _chunk, _dram, _free, _runtime
from models.demos.ergo_d_p.tests.test_ergo_users_probe import RUNTIME_DEPTH, _params
from models.demos.ergo_d_p.tt.moe import ErgoMoE

USERS = 4
HEADROOM_MIB = (159.0, 63.8)
BALLAST_WIDTH = 1024


def _ballast(mesh_device, free_mib: float) -> list:
    """bf16 DRAM tensors, each taking the largest free block, until ``free_mib`` per bank is left free."""
    held = []
    while (d := _dram(mesh_device))["free_mib"] - free_mib > 1:
        view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
        per_bank = min(view.total_bytes_free_per_bank - free_mib * MIB, view.largest_contiguous_bytes_free_per_bank)
        rows = int(per_bank // (BALLAST_WIDTH * 2)) * d["banks"]
        if rows == 0:
            break
        held.append(
            ttnn.empty(
                [1, 1, rows, BALLAST_WIDTH], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
            )
        )
    return held


def _watch_regions(runtime, ends: list) -> None:
    """Record each MoE layer's largest expert-region end (rows) while ``ends`` is armed."""
    for i, layer in enumerate(runtime.model.layers):
        moe = layer.ffn
        if not isinstance(moe, ErgoMoE):
            continue
        rows = moe.dispatch.max_dispatch_buffer_token_size

        def routed(*args, _setup=moe.routing_setup, _layer=i, _rows=rows, **kwargs):
            out = _setup(*args, **kwargs)
            if ends.armed:
                counts = torch.stack([ttnn.to_torch(t).flatten() for t in ttnn.get_device_tensors(out[1])])
                starts = torch.stack([ttnn.to_torch(t).flatten() for t in ttnn.get_device_tensors(out[2])])
                end = int((starts.long() + (counts.long() + 31) // 32 * 32).max())
                ends.append({"layer": _layer, "region_end": end, "buffer_rows": _rows})
            return out

        moe.routing_setup = routed


class _Ends(list):
    armed = False


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(3600)
def test_headroom_after_bounds(mesh_device, device_params):
    adapter = get_adapter("ergo_d_p")
    params = _params(adapter, 64, RUNTIME_DEPTH, USERS)
    hf_config, runtime = _runtime(mesh_device, adapter, replace(params, num_users=1))
    ends = _Ends()
    _watch_regions(runtime, ends)
    tokens = json.loads(TTFT_DOC.read_text())["ids"][:CHUNK_SIZE]
    logger.info(f"[ergo-bounds] runtime built at {RUNTIME_DEPTH}: {_dram(mesh_device)}")
    for headroom in HEADROOM_MIB:
        kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
        ballast = _ballast(mesh_device, headroom)
        row = {"users": USERS, "depth": RUNTIME_DEPTH, "headroom_mib": headroom, "after_alloc": _dram(mesh_device)}
        logger.info(f"[ergo-bounds] {headroom} MiB: allocated, {row['after_alloc']}")
        assert row["after_alloc"]["free_mib"] <= headroom + 1, f"the ballast left more than {headroom} MiB/bank free"
        ends.clear()
        ends.armed = True
        t = time.perf_counter()
        runtime.compile(kv)
        ttnn.synchronize_device(mesh_device)
        ends.armed = False
        row["warmup_s"] = round(time.perf_counter() - t, 1)
        over = [e for e in ends if e["region_end"] > e["buffer_rows"]]
        row["moe_calls"] = len(ends)
        row["overflowing_calls"] = len(over)
        row["max_region_end"] = max(e["region_end"] for e in ends)
        row["region_ends"] = list(ends)
        logger.info(
            f"[ergo-bounds] {headroom} MiB: warm-up done in {row['warmup_s']} s; {len(over)} of {len(ends)} MoE calls "
            f"ran expert regions past the {ends[0]['buffer_rows']}-row buffer (largest end {row['max_region_end']})"
        )
        t = time.perf_counter()
        _chunk(runtime, tokens, RUNTIME_DEPTH - CHUNK_SIZE, RUNTIME_DEPTH, USERS - 1, kv)
        ttnn.synchronize_device(mesh_device)
        row["deep_chunk_s"] = round(time.perf_counter() - t, 2)
        row["after_chunk"] = _dram(mesh_device)
        logger.info(f"[ergo-bounds] {headroom} MiB: PASS deep chunk in {row['deep_chunk_s']} s, {row['after_chunk']}")
        ends.clear()
        ends.armed = True
        _chunk(runtime, [tokens[0]] * CHUNK_SIZE, 0, CHUNK_SIZE, 0, kv)
        ttnn.synchronize_device(mesh_device)
        ends.armed = False
        row["repeat_overflowing_calls"] = sum(e["region_end"] > e["buffer_rows"] for e in ends)
        row["repeat_max_region_end"] = max(e["region_end"] for e in ends)
        logger.info(
            f"[ergo-bounds] {headroom} MiB: PASS repeated-token chunk, {row['repeat_overflowing_calls']} of {len(ends)} "
            f"MoE calls past the buffer (largest end {row['repeat_max_region_end']}), {_dram(mesh_device)}"
        )
        (RESULTS / f"bounds-{headroom:g}.json").write_text(json.dumps(row, indent=1))
        for t in ballast:
            ttnn.deallocate(t)
        _free(kv)
