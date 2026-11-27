# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused shared expert decode matmul on one Galaxy chip: its DRAM-sharded gate | up | scale weight read with 1, 2 or 3
readers per DRAM bank (Task 65.4). Answers whether more readers pay off on the shared expert.

Per-chip shape of Qwen3.8-Flash-Next at TP 4 (hidden 2560; shared expert intermediate 640, 160 per chip), one tile
row (decode):
  shared  [32, 2560] x [2560, 352]  gate | up | scale | 0 (moe.concat_shared_weights, QWEN38_FUSED_SHARED_EXPERT)
          as moe._shared_projections_fused: reshard x to L1 over SHARED_FUSED_ACT_CORES cores, DRAM-sharded matmul,
          result to DRAM

The 352 columns are 11 tiles, 2 per bank over the 8 banks (the last banks padding). dram1 is what the model runs;
dram2 splits each bank's 2 tiles over 2 readers on the same weight; dram3 needs 3 tiles per bank, a wider padded
weight. The case times the reshard too (part of the price of the layout).

Case ids: shared-<variant>, variant dram1 | dram2 | dram3. Each case checks its output against torch, then runs 2
warm-up calls and 3 profiled calls between the PROFILE_START / PROFILE_END signposts. One case per process:

    python -m tracy -r -p --no-op-info-cache -m pytest \
        models/demos/qwen38_flash_next/tests/test_profile_shared_expert_dram_readers.py -k shared-dram2
    python models/demos/qwen38_flash_next/perf/analyze_profile_moe.py --calls 3 generated/profiler/reports/<run> ...

test_shared_expert_dram_readers_identical (no Tracy) checks that dram2 and dram3 give the same output as dram1, bit
for bit.
"""
import math

import pytest
import torch
from loguru import logger
from tracy import signpost

import ttnn
from models.common.utility_functions import comp_pcc, is_blackhole
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.qwen38_flash_next.tt.moe import COMPUTE_HIFI2, SHARED_FUSED_ACT_CORES

WARMUP_CALLS = 2
PROFILED_CALLS = 3
M = 32  # one tile row: the row's users at decode
K = 2560  # hidden
N = 2 * (640 // 4) + tpc.TILE_SIZE  # gate | up | scale | 0 per chip at TP 4
VARIANTS = ("dram1", "dram2", "dram3")


def _bank_width(n, readers):
    """Weight width the DRAM banks hold: whole tiles per bank and per reader (the multi-reader kernel splits a
    bank's shard evenly)."""
    tiles_per_bank = math.ceil(math.ceil(n / tpc.TILE_SIZE) / tpc.DRAM_CORES)
    tiles_per_bank = math.ceil(tiles_per_bank / readers) * readers
    return tiles_per_bank * tpc.DRAM_CORES * tpc.TILE_SIZE


def _setup(device, variant):
    """Device tensors and the call for one case. Returns (golden, call, tensors to free)."""
    assert device.dram_grid_size().x == tpc.DRAM_CORES, "tp_common assumes 8 DRAM banks"
    readers = int(variant[len("dram") :])
    torch.manual_seed(0)
    x = torch.randn(1, 1, M, K).bfloat16().float()
    w = torch.randn(1, 1, K, N).bfloat16().float()
    golden = x @ w
    x_t = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    # As in the model: the 352-column weight, its bank shards padded by the memory config.
    w_t = ttnn.from_torch(
        w,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=tpc.create_dram_sharded_mem_config(K, _bank_width(N, readers)),
    )
    act_memcfg = ttnn.create_sharded_memory_config(
        shape=(ttnn.TILE_SIZE, K // SHARED_FUSED_ACT_CORES),
        core_grid=ttnn.CoreGrid(x=SHARED_FUSED_ACT_CORES, y=1),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    progcfg = tpc.create_dram_sharded_matmul_program_config(ttnn.TILE_SIZE, K, N, num_cores=SHARED_FUSED_ACT_CORES)
    progcfg.num_workers_per_dram_bank = readers

    def call():
        return tpc.sharded_decode_matmul(x_t, w_t, COMPUTE_HIFI2, progcfg, act_memcfg, None, K)

    return golden, call, [x_t, w_t]


def _output(out):
    """The output on host, freed on device."""
    host = ttnn.to_torch(out)[..., :N]
    ttnn.deallocate(out)
    return host


@pytest.mark.parametrize("variant", VARIANTS, ids=[f"shared-{v}" for v in VARIANTS])
def test_profile_shared_expert_dram_readers(device, variant):
    if variant != "dram1" and not is_blackhole():
        pytest.skip("More than one reader per DRAM bank is Blackhole-only")
    golden, call, tensors = _setup(device, variant)

    passing, pcc = comp_pcc(golden, _output(call()), 0.999)
    logger.info(f"shared-{variant}: {pcc}")
    assert passing, pcc

    for _ in range(WARMUP_CALLS):
        ttnn.deallocate(call())
    ttnn.synchronize_device(device)
    signpost("PROFILE_START")
    for _ in range(PROFILED_CALLS):
        ttnn.deallocate(call())
    ttnn.synchronize_device(device)
    signpost("PROFILE_END")
    for t in tensors:
        ttnn.deallocate(t)


def test_shared_expert_dram_readers_identical(device):
    if not is_blackhole():
        pytest.skip("More than one reader per DRAM bank is Blackhole-only")
    outs = {}
    for variant in VARIANTS:
        _, call, tensors = _setup(device, variant)
        outs[variant] = _output(call())
        for t in tensors:
            ttnn.deallocate(t)
    for variant in ("dram2", "dram3"):
        diff = (outs[variant] - outs["dram1"]).abs().max().item()
        logger.info(f"shared {variant} vs dram1: max abs diff {diff}")
        assert torch.equal(outs[variant], outs["dram1"]), f"shared {variant} differs from dram1 (max abs {diff})"
